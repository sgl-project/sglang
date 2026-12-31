"""SM90 prefill index kernels of DeepSeek-V4.1 against exact scores and the path they replace."""

import os
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4 import indexer_prefill_sm90 as kernels
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
from sglang.srt.layers.attention.dsv4.v41_indexer import (
    make_candidate_indexer,
    make_full_topk_indexer,
    scoring,
    sm90_prefill,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import BlockIds
from sglang.srt.layers.attention.dsv4.v41_indexer.selector import TopKSelector
from sglang.srt.layers.attention.dsv4.v41_indexer.types import PrefillInputs
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4IndexerPool
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=150, stage="base-b-kernel-unit", runner_config="1-gpu-large")

SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
MILLION = 1 << 20
LAYERS = ((2, 2), (20, 1), (24, 1))  # a full layer, the source, a consumer
RATIOS = [0, 0] + [2] * 18 + [1] * 20 + [0] * 3  # DeepSeek-V4.1's layers


def _unpack(table, slots):
    """BF16 rows of an FP4 index-K table by the pool's own code (exact)."""
    pool = SimpleNamespace(use_fp4_indexer=True, index_k_with_scale_buffer=[table],
                           start_layer=0, page_size=table.shape[1] // 68)  # fmt: skip
    return DeepSeekV4IndexerPool.get_index_k_dequant(pool, 0, slots)


class _Indexer:
    index_topk, n_heads, n_local_heads, index_head_dim = 512, 32, 32, 128
    given = None  # (q_fp4, q_sf, weights), what the kernels read
    scores = DeepseekV41Indexer.scores

    def queries(self, q_lora=None, freqs=None):
        code, exp, _ = self.given
        rows = torch.cat([code.reshape(-1, 64), exp.reshape(-1, 1).view(torch.int8)], 1)
        ids = torch.arange(rows.shape[0], device=rows.device)
        return _unpack(rows.view(torch.uint8), ids).view(-1, 32, 128)

    def head_weights(self, x):
        return self.given[2].bfloat16()


class _Pool:
    """The layers of DeepSeek-V4.1; ``sources``: its kv_source layers of ratio 1."""

    table = None

    def __init__(self, sources=(20,)):
        self.compression_ratios, self.layer_mapping = RATIOS, [()] * len(RATIOS)
        self.sources_by_ratio = {2: [2, 8, 14], 1: list(sources)}

    def source_layer_of(self, layer_id):
        ratio = self.compression_ratios[layer_id]
        return max(l for l in self.sources_by_ratio[ratio] if l <= layer_id)

    def get_index_k_with_scale_buffer(self, layer_id):
        return self.table

    def get_low_ratio_index_k_fp4(self, layer_id, slots):
        from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import (
            gather_fp4_index_k,
        )

        return gather_fp4_index_k(self.table, slots, page_size=64)

    def get_low_ratio_index_k_dequant(self, layer_id, slots):
        return _unpack(self.table, slots)


def _backends(
    pool,
    selector=TopKSelector(DSATopKBackend.SGL_KERNEL),
    topk_blocks=2048,
    cp=1,
    topk=512,
):
    null = SimpleNamespace(disaggregation_mode="null")
    parallel = SimpleNamespace(attn_cp_size=cp)
    config = SimpleNamespace(
        candidate_topk_blocks=topk_blocks, candidate_block_size=8,
        index_topk=topk, index_n_heads=32, index_head_dim=128,
    )  # fmt: skip
    with patch.object(sm90_prefill, "get_disagg", return_value=null), \
            patch.object(sm90_prefill, "get_parallel", return_value=parallel):  # fmt: skip
        on = sm90_prefill.enabled(
            token_to_kv_pool=pool, config=config, selector=selector
        )
        dense, _ = make_candidate_indexer(
            token_to_kv_pool=pool, req_to_token=None, page_size=256,
            candidate_topk_blocks=topk_blocks, candidate_block_size=8, selector=selector,
            use_sm90_fused_prefill=on,
        )  # fmt: skip
        full = make_full_topk_indexer(
            token_to_kv_pool=pool, req_to_token=None, index_heads=32, index_topk=512,
            selector=selector, use_sm90_fused_prefill=on,
        )  # fmt: skip
    return dense, full


def _candidate_blocks(p, scratch, rows, contexts, pos):
    """[R, 2048] candidate block ids per row, decoded from the bitmaps the source keeps."""
    out = torch.full((p.rows, 2048), -1, dtype=torch.int32, device=scratch.device)
    shifts = torch.arange(8, device=scratch.device, dtype=torch.uint8)
    segs = kernels.segments(rows, contexts)
    rows, contexts = [r for _, r, _ in segs], [n for _, _, n in segs]
    for b, ids in zip(p.batches, kernels.split(rows, contexts)):
        at, row = b.late, b.row
        for i in ids:
            tiles = -(-contexts[i] // 64)
            for g in range(-(-rows[i] // 12)):
                x = scratch[at : at + tiles * 16].view(tiles, 16)
                at += tiles * 16
                for r in range(min(12, rows[i] - g * 12)):
                    n = -(-(int(pos[row]) + 1) // 8)
                    k = ((x[:, r, None] >> shifts) & 1).flatten()[:n].nonzero()
                    out[row, : k.numel()] = k.flatten().int()
                    row += 1
    return out


class _World:
    """A random FP4 index-K pool on scattered pages and one prefill step; the source and
    the consumers see the last ``tail`` new rows of each request."""

    def __init__(self, rows, lens, seed=0, ties=False, tail=128):
        dev = self.dev = torch.device("cuda")
        g = torch.Generator(dev).manual_seed(seed)

        def rand(lo, hi, *shape):
            return torch.randint(
                lo, hi, shape, dtype=torch.uint8, device=dev, generator=g
            )

        self.rows, self.lens = list(rows), list(lens)
        self.tail = [min(r, tail) for r in rows]
        need = [-(-n // 256) for n in lens]
        perm = torch.randperm(sum(need) + 9, device=dev, generator=g)
        at = torch.tensor([0] + need).cumsum(0).tolist()
        tokens = [(perm[s : s + p, None] * 256 + torch.arange(256, device=dev)).flatten()[:n]
                  for s, p, n in zip(at, need, lens)]  # fmt: skip
        self.k_slots, self.tables = {}, {}
        for r in (1, 2):
            self.k_slots[r] = torch.cat(
                [t[: n // r * r : r] // r for t, n in zip(tokens, lens)]
            )
            t = torch.cat([rand(0, 256, perm.numel() * 4 // r, 4096),
                           rand(118, 124, perm.numel() * 4 // r, 256)], 1)  # fmt: skip
            if ties:  # four different keys in the whole pool
                t[:] = torch.cat(
                    [t[:1, :256].repeat(1, 16), t[:1, 4096:4112].repeat(1, 16)], 1
                )
            self.tables[r] = t
        n = sum(rows)
        weights = torch.randn((n, 32), device=dev, generator=g) * 0.02
        self.q = (rand(0, 256, n, 32, 64).view(torch.int8),
                  rand(124, 128, n, 32, 4).view(torch.int32).squeeze(-1), weights)  # fmt: skip

    def inputs(self, layer, ratio, out, **kw):
        rows = self.rows if layer < 20 else self.tail
        ends = torch.tensor(self.rows).cumsum(0).tolist()
        keep = torch.cat([torch.arange(e - t, e) for e, t in zip(ends, rows)])
        ix = _Indexer()
        # the consumer: another layer's query
        q = self.q if layer < 24 else tuple(x.roll(1, 1) for x in self.q)
        ix.given = tuple(x[keep.to(self.dev)] for x in q)
        pos = torch.cat([torch.arange(n - r, n) for r, n in zip(rows, self.lens)]).to(
            self.dev
        )
        req = torch.arange(len(rows), device=self.dev)
        per_req = torch.tensor(rows, dtype=torch.int32, device=self.dev)
        args = dict(
            indexer=ix, layer_id=layer, compress_ratio=ratio, x=pos[:, None], q_lora=None,
            freqs_cis=pos.new_zeros(1).expand(max(self.lens) + 1), positions=pos,
            req_rows=req.repeat_interleave(per_req), rows_grouped=True, req_pool_indices=req,
            k_slots=self.k_slots[ratio], index_plans={}, kv_page_table=None,
            seq_lens_cpu=self.lens, rows_per_request=rows, rows_per_request_device=per_req,
            out_raw_indices=out[0], out_page_indices=out[1],
        )  # fmt: skip
        return PrefillInputs(**{**args, **kw})

    def exact(self, x):
        """(row, request) -> fp64 scores of the row's visible positions, their slots."""
        q, w, keys = x.indexer.queries().double(), x.indexer.given[2].double(), {}
        starts = torch.tensor([0] + [n // x.compress_ratio for n in self.lens]).cumsum(
            0
        )

        def scores(row, request):
            start = int(starts[request])
            if request not in keys:
                slots = x.k_slots[start : int(starts[request + 1])]
                keys[request] = _unpack(self.tables[x.compress_ratio], slots).double()
            n = (int(x.positions[row]) + 1) // x.compress_ratio
            k = keys[request][:n]
            return w[row] @ (q[row] @ k.T).clamp_min(0), x.k_slots[start : start + n]

        return scores


def _judge(case, world, x, blocks=None, every=1, only=None, ref=None):
    """Right count, own positions and slots, no pick below the exact cut by more than an
    empirical band (FP8 tensor-core error is not modeled) or, with ``ref`` (main's picks
    among the same positions), below main's lowest pick. ``only``: the rows to judge."""
    row, exact = 0, world.exact(x)
    for request, n in enumerate(x.rows_per_request):
        for r in range(n):
            if (r % every and r != n - 1) if only is None else row not in only:
                row += 1
                continue
            s, slots = exact(row, request)
            raw = x.out_raw_indices[row]
            got = raw[raw >= 0].long()
            keep = torch.ones_like(s, dtype=torch.bool)
            if blocks is not None:
                ids = blocks[row][blocks[row] >= 0].long()
                keep = torch.isin(torch.arange(s.numel(), device=s.device) // 8, ids)
            k = min(512, int(keep.sum()))
            case.assertEqual((got.numel(), got.unique().numel()), (k, k), f"row {row}")
            if k:
                case.assertTrue(bool(keep[got].all()), f"row {row}: not a candidate")
                if x.out_page_indices is not None:
                    want = torch.where(raw >= 0, slots[raw.clamp_min(0).long()], -1)
                    case.assertTrue(torch.equal(x.out_page_indices[row], want.int()))
                top = s[keep].topk(k).values
                band = 0.05 * 2**-8 * float(top.abs().median())
                band += 2**-16 * float(s.abs().max())
                floor = float(top[-1]) - band
                if ref is not None:
                    floor = min(floor, float(s[ref[row][ref[row] >= 0].long()].min()))
                case.assertGreaterEqual(float(s[got].min()), floor, f"row {row}")
            row += 1


def _judge_blocks(case, world, x, blocks, every=1):
    """Right count, the newest block, none below the exact cut by more than the band."""
    row, exact = 0, world.exact(x)
    for request, n in enumerate(x.rows_per_request):
        for r in range(n):
            if r % every and r != n - 1:
                row += 1
                continue
            s, _ = exact(row, request)
            nb = -(-s.numel() // 8)
            best = torch.nn.functional.pad(s, (0, nb * 8 - s.numel()), value=-torch.inf)
            best = best.view(nb, 8).amax(1)
            got, k = blocks[row][blocks[row] >= 0].long(), min(2048, nb)
            case.assertEqual((got.numel(), got.unique().numel()), (k, k), f"row {row}")
            case.assertTrue(bool((got == nb - 1).any()), f"row {row}: no newest block")
            others = got[got != nb - 1]
            if others.numel():
                cut = float(best[: nb - 1].topk(others.numel()).values[-1])
                band = 0.05 * 2**-8 * float(best.abs().median())
                band += 2**-16 * float(s.abs().max())
                case.assertGreaterEqual(
                    float(best[others].min()), cut - band, f"row {row}"
                )
            row += 1


def _overlap(a, b):
    shares = [torch.isin(p, q).float().mean() for p, q in zip(a, b)]
    return float(torch.stack(shares).mean())


@unittest.skipUnless(SM90, "needs an SM90 GPU")
class TestKernelsOnGPU(CustomTestCase):
    def setUp(self):
        operands = lambda *, indexer, **_: indexer.given  # noqa: E731
        for p in (
            patch.object(scoring, "index_q_and_weights", operands),
            patch.object(sm90_prefill, "index_q_and_weights", operands),
            patch.object(sm90_prefill, "_scratch", self._dirty),
            patch.object(sm90_prefill, "_last", None),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _dirty(self, plan, device):
        """A scratch of random bytes with a guard behind it."""
        t = torch.randint(
            0, 256, (plan.scratch + 4096,), dtype=torch.uint8, device=device
        )
        t[-4096:] = 0xA5
        self.guard = t[-4096:]
        return t[: plan.scratch]

    def step(self, w, slots=True, on=True, make=_backends, pool=None, check=True):
        """A full layer, the source and a consumer. on=False: without the kernels, None:
        as ``make`` built them. check=False: no host sync between the layers."""
        pool = pool or _Pool()
        dense, full = make(pool)
        if on is not None:
            dense.use_sm90_fused_prefill = full.use_sm90_fused_prefill = on
        self.guard, xs, outs = None, [], []
        # The inputs first: their copies wait for the stream.
        for layer, ratio in LAYERS:
            n = sum(w.rows if layer < 20 else w.tail)
            out = [
                torch.full((n + 2, 512), 7, dtype=torch.int32, device=w.dev)
                for _ in range(2)
            ]
            xs.append(w.inputs(layer, ratio, out if slots else [out[0], None]))
            outs.append((n, out[: 1 + slots]))
        for (layer, ratio), x, (n, out) in zip(LAYERS, xs, outs):
            pool.table = w.tables[ratio]
            if layer < 20:
                full.topk_prefill(x)
            elif layer == 20:
                pub = dense.publish_prefill(x)
            else:
                dense.consume_prefill(x, pub)
            if check:
                self.assertTrue(
                    self.guard is None or bool((self.guard == 0xA5).all()),
                    "past the scratch",
                )
                self.assertTrue(all(bool((o[n:] == -1).all()) for o in out))
        return xs, pub

    def test_gating(self):
        """Backends and calls the kernels do not cover keep the other path, with its exact result."""
        w = _World((5, 128), (900, 3000), seed=1)
        self.assertIsInstance(self.step(w, on=None)[1], sm90_prefill.FusedCandidates)
        for platform, kw, pool in ((dict(is_sm90=False), {}, None),
                                   ({}, dict(selector=TopKSelector(DSATopKBackend.FLASHINFER)), None),
                                   ({}, dict(topk_blocks=1024), None),
                                   ({}, {}, _Pool(sources=(20, 24)))):  # fmt: skip

            def make(pool):
                with override_platform(**platform):
                    return _backends(pool, **kw)

            self.assertIsInstance(
                self.step(w, on=None, make=make, pool=pool)[1], BlockIds
            )
        for env, value in ((envs.SGLANG_TOPK_V2_MODE, 2),
                           (envs.SGLANG_OPT_DSV41_SM90_DEEPGEMM_PREFILL, True),
                           (envs.SGLANG_OPT_DSV41_TRITON_PREFILL_SELECTION, True)):  # fmt: skip
            with env.override(value):
                dense, full = _backends(_Pool())
            self.assertFalse(
                dense.use_sm90_fused_prefill or full.use_sm90_fused_prefill
            )
        for kw in (dict(cp=2), dict(topk=1024)):
            dense, full = _backends(_Pool(), **kw)
            self.assertFalse(
                dense.use_sm90_fused_prefill or full.use_sm90_fused_prefill
            )
        # Past the longest context.
        w = _World((300,), (MILLION + 8,), seed=2, tail=MILLION)
        new, pub = self.step(w)
        self.assertIsInstance(pub, BlockIds)
        for a, b in zip(new, self.step(w, on=False)[0]):  # the order in a row is free
            for x, y in ((a.out_raw_indices, b.out_raw_indices),
                         (a.out_page_indices, b.out_page_indices)):  # fmt: skip
                self.assertTrue(torch.equal(x.sort(1).values, y.sort(1).values))
        w, out = _World((5, 128), (900, 3000), seed=1), [None, None]
        SOURCE, FULL = kernels.Mode.SOURCE, kernels.Mode.FULL
        for want, kw in ((True, {}), (False, dict(rows_grouped=False)),
                         (False, dict(seq_lens_cpu=[900, 3001]))):  # fmt: skip
            plan = sm90_prefill._plan(SOURCE, w.inputs(20, 1, out, **kw))
            self.assertEqual(plan is not None, want)
        x, graph = w.inputs(20, 1, out), torch.cuda.CUDAGraph()
        self.assertTrue(sm90_prefill._takes(x, 1))
        self.assertFalse(
            sm90_prefill._takes(w.inputs(20, 1, out, row_shard=object()), 1)
        )
        with torch.cuda.graph(graph):
            capturing = sm90_prefill._takes(x, 1)
        self.assertFalse(capturing)
        # Most of a short context in one step: the full layer keeps the other path, the source does not.
        # A neighbor that gains more keeps the batch.
        for rows, lens, want in (((16384,), (16384,), False), ((16384,), (20480,), False), ((12288,), (16384,), False),
                                 ((8192,), (8192,), True), ((12288,), (20480,), True), ((16384,), (24576,), True),
                                 ((12288, 4096), (16384, 131072), True), ((12288, 4096), (16384, 32768), False),
                                 ((12288, 1024), (16384, 131072), False), ((12288, 128), (16384, 262144), True)):  # fmt: skip
            w = _World(rows, lens, seed=3)
            full, src = w.inputs(2, 2, out), w.inputs(20, 1, out)
            self.assertEqual(sm90_prefill._plan(FULL, full) is not None, want)
            self.assertIsNotNone(sm90_prefill._plan(SOURCE, src))
        # Block maxima are kept per row and block of its own request, in 64-key tiles.
        for rows, lens, want in (([4096], [300000], False), ([4000], [268432], False),
                                 ([4096] * 3, [200000] * 3, True),
                                 ([512] * 8, [65536] * 8, True)):  # fmt: skip
            plan = kernels.plan(
                rows=rows, contexts=lens, ratio=1, late=True, device=w.dev
            )
            self.assertEqual(plan is not None, want)

    def test_against_exact_scores(self):
        for name, rows, lens, every, kw in (
            ("page and row edges", (1, 1, 2, 13, 12, 11, 64, 65, 129, 3),
             (1, 2, 2, 511, 512, 513, 1023, 1025, 8191, 16385), 1, {}),
            ("requests without new rows", (0, 7, 0, 3), (900, 700, 64, 12000), 1, {}),
            ("35 requests, three plans", (5,) * 35, tuple(311 * i + 5 for i in range(35)), 4, {}),
            ("1M among short requests", (1,) * 15 + (128,), (77,) * 15 + (MILLION,), 64, {}),
            ("a 4096-row chunk", (4096,), (75000,), 16, {}),
            ("positions only", (130, 9), (20000, 3000), 16, dict(slots=False)),
            # four different scores per row: the fp16 scan cannot separate the cut
            ("ties take the exact scan", (25, 300), (9000, 40000), 37, dict(ties=True)),
        ):  # fmt: skip
            with self.subTest(name):
                slots = kw.pop("slots", True)
                w = _World(rows, lens, **kw)
                xs, pub = self.step(w, slots)
                self.assertIsInstance(pub, sm90_prefill.FusedCandidates)
                blocks = _candidate_blocks(
                    pub.plan, pub.scratch, w.tail, w.lens, xs[1].positions
                )
                _judge_blocks(self, w, xs[1], blocks, every=every)
                # Main selects among the same positions in the full layer and the source.
                main = [x.out_raw_indices for x in self.step(w, slots, on=False)[0][:2]]
                for x, b, ref in zip(xs, (None, None, blocks), main + [None]):
                    _judge(self, w, x, b, every=every, ref=ref)

    def test_requests_above_4096_rows(self):
        """Run as segments: the other path's selection, and exact around each split; the
        source and consumers see the last 128 rows (decoder SWA bounded replay) or all."""
        for rows, lens in (((8192,), (75001,)), ((8192,), (8192,)),
                           ((4097, 5), (12700, 900)), ((4097,), (4098,))):  # fmt: skip
            for tail in (128, MILLION):
                with self.subTest(rows=rows, lens=lens, tail=tail):
                    w = _World(rows, lens, seed=6, tail=tail)
                    new, pub = self.step(w)
                    self.assertIsInstance(pub, sm90_prefill.FusedCandidates)
                    blocks = _candidate_blocks(
                        pub.plan, pub.scratch, w.tail, w.lens, new[1].positions
                    )
                    old, _ = self.step(w, on=False)
                    refs = [x.out_raw_indices for x in old[:2]] + [None]
                    for x, b, ref in zip(new, (None, None, blocks), refs):
                        segs = kernels.segments(x.rows_per_request, w.lens)
                        sizes = torch.tensor([0] + [r for _, r, _ in segs])
                        ends = sizes.cumsum(0).tolist()
                        near = {e + d for e in ends for d in (-2, -1, 0, 1)}
                        _judge(self, w, x, b, only=near, ref=ref)
                    for a, b, floor in zip(new, old, (0.999, 0.999, 0.99)):
                        self.assertGreaterEqual(
                            _overlap(a.out_raw_indices, b.out_raw_indices), floor
                        )

    def test_same_selection_as_the_replaced_path(self):
        w = _World((700, 128, 3), (60000, 9000, 20000), seed=4)
        new, _ = self.step(w)
        old, _ = self.step(w, on=False)
        for a, b, floor in zip(new, old, (0.999, 0.999, 0.99)):
            self.assertGreaterEqual(
                _overlap(a.out_raw_indices, b.out_raw_indices), floor
            )

    def test_zero_scores(self):
        """All-zero rows get 512 picks, also from a CTA that starts after another cut at 0."""
        w = _World((4096,), (1 << 18,), seed=7, tail=MILLION)
        w.q = (*w.q[:2], torch.zeros_like(w.q[2]))
        for run in range(10):
            xs, _ = self.step(w, check=run == 0)
            for x in xs:
                picks = (x.out_raw_indices[: x.positions.shape[0]] >= 0).sum(1)
                self.assertTrue(bool((picks == 512).all()), f"run {run}")
        for x in xs:
            _judge(self, w, x, every=1024)

    def test_few_free_sms(self):
        """The step ends, with the same result, while other work holds all but 1 or 12 SMs."""
        from sglang.kernels.jit.utils import load_jit

        spin = """
#include <cstdint>
__global__ void spin(const volatile int* stop, long long cycles) {
  const long long t = clock64();
  while (!*stop && clock64() - t < cycles) {}
}
// Each block takes nearly all shared memory of an SM, so it holds one SM until *stop.
inline int hold(int64_t sms, int64_t stop, int64_t cycles, int64_t stream) {
  cudaFuncSetAttribute(spin, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
  spin<<<sms, 32, 220 * 1024, (cudaStream_t)stream>>>((const int*)stop, cycles);
  return (int)cudaGetLastError();
}
"""
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "spin.cuh"), "w") as f:
                f.write(spin)
            hold = load_jit("dsv41_indexer_prefill_test_spin", cuda_files=[f.name],
                            cuda_wrappers=[("hold", "hold")]).hold  # fmt: skip
        w = _World((2048, 128), (60000, 9000), seed=5)
        want = [x.out_raw_indices for x in self.step(w)[0]]
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        other, copy = torch.cuda.Stream(), torch.cuda.Stream()
        stop = torch.zeros(1, dtype=torch.int32, device="cuda")
        one = torch.ones(1, dtype=torch.int32).pin_memory()
        for free in (12, 1):
            stop.zero_()
            torch.cuda.synchronize()
            # Held until the copy engine sets *stop, at most about a minute.
            self.assertEqual(
                hold(sms - free, stop.data_ptr(), 1 << 37, other.cuda_stream), 0
            )
            xs, _ = self.step(w, check=False)
            done, end = torch.cuda.Event(), time.time() + 60
            done.record()
            while not done.query() and time.time() < end:
                time.sleep(0.01)
            ended, beside = done.query(), not other.query()
            with torch.cuda.stream(copy):
                stop.copy_(one, non_blocking=True)
            torch.cuda.synchronize()
            self.assertTrue(ended, "the step hangs")
            self.assertTrue(beside, "the step did not run beside the other work")
            for x, y in zip(xs, want):
                self.assertGreater(_overlap(x.out_raw_indices, y), 0.999)


if __name__ == "__main__":
    unittest.main()
