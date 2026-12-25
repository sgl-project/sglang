"""Kimi-K3.1 ROCm DSA indexer hooks (dsa_indexer_hip) against their plain paths."""

import contextlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.attention.dsa.dsa_indexer as dsa_indexer
import sglang.srt.layers.attention.dsa.dsa_indexer_hip as indexer_hip
import sglang.srt.layers.attention.dsa.indexer_prologue_hip as prologue_hip
from sglang.kernels.ops.attention.dsa.fp4_index_hip import (
    fp4_paged_mqa_logits,
    fp4_ragged_mqa_logits,
    gather_fp4_index_k_rows,
    indexer_q_fp4_head_gate,
    stage_fp4_index_k_rows,
    store_fp4_index_k,
)
from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.dcp import layout as dcp_layout
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, published_topology

# backend-specific: AITER's preshuffled index-K, paged-MQA logits and NoPE prologue.
register_amd_ci(est_time=24, suite="base-b-test-1-gpu-small-amd-mi35x")

PAGE, HEADS, HEAD_DIM = 64, 32, 128
ROWS = 4096
HIDDEN, Q_LORA = 7168, 1536


def _make_pool() -> DSATokenToKVPool:
    return DSATokenToKVPool(
        size=ROWS,
        page_size=PAGE,
        kv_lora_rank=512,
        dtype=torch.float8_e4m3fn,
        qk_rope_head_dim=64,
        layer_num=1,
        device="cuda",
        index_head_dim=HEAD_DIM,
        enable_memory_saver=False,
        kv_cache_dim=656,
    )


class _IndexerStub:
    _store_index_k_cache = Indexer._store_index_k_cache
    _write_index_k_cache = Indexer._write_index_k_cache
    block_size, scale_fmt = 128, "ue8m0"
    fp4_index_k = False


def _store(pool, loc, key) -> torch.Tensor:
    backend = SimpleNamespace(token_to_kv_pool=pool)
    with forward_context(ForwardContext(attn_backend=backend)):
        _IndexerStub()._store_index_k_cache(SimpleNamespace(out_cache_loc=loc), 0, key)
    return pool.get_index_k_with_scale_buffer(0)


@unittest.skipUnless(
    dsa_indexer._use_aiter_preshuffle, "needs SGLANG_USE_AITER=1 and preshuffle"
)
class TestDSAIndexerHip(CustomTestCase):
    def test_dcp_store_keeps_this_ranks_tokens(self):
        """A rank's index-K equals a DCP1 store of only the tokens it owns
        (slot % N == rank) at row slot // N."""
        dcp_size = 8
        gen = torch.Generator(device="cuda").manual_seed(0)
        loc = torch.randperm(ROWS * dcp_size, device="cuda", generator=gen)[:700]
        loc[::50] = -1  # padded tokens write nothing
        key = torch.randn(loc.numel(), HEAD_DIM, device="cuda", generator=gen)
        key = key.bfloat16()
        rank = dcp_size - 1
        with patch.object(dcp_layout, "_dsa_shards_index_k", True):
            with published_topology(tp_size=dcp_size, dcp_size=dcp_size):
                with get_parallel().override(attn_dcp_rank=rank, dcp_rank=rank):
                    got = _store(_make_pool(), loc, key)
            owned = (loc >= 0) & (loc % dcp_size == rank)
            with published_topology():
                ref = _store(_make_pool(), loc[owned] // dcp_size, key[owned])
        self.assertTrue(ref.any(), "no index-K row was stored")
        self.assertTrue(torch.equal(got, ref))


def _exact_linear(x, weight):
    # fp64 accumulation: the bf16 result does not depend on the GEMM's N or blocking
    return (x.double() @ weight.double().t()).bfloat16()


class _Linear(torch.nn.Module):
    """GEMM stand-in, deterministic (AITER's split-K bf16 GEMMs reduce with atomics)
    and N-independent, so a merged [wk | weights_proj] GEMM matches the separate ones."""

    def __init__(self, n: int, k: int, gen: torch.Generator):
        super().__init__()
        self.weight = (
            torch.randn(n, k, device="cuda", generator=gen) * 0.02
        ).bfloat16()
        self.quant_method = SimpleNamespace(
            apply=lambda layer, x: _exact_linear(x, layer.weight)
        )

    def forward(self, x):
        return _exact_linear(x, self.weight), None


def _kimi_k31_indexer() -> Indexer:
    config = SimpleNamespace(
        architectures=["KimiLinearForCausalLM"],
        index_topk=2048,
        index_rope_dim=0,
        index_apply_hadamard=False,
        index_k_norm_eps=1e-5,
        index_bf16_head_gate=True,
    )
    with published_topology():
        indexer = Indexer(
            hidden_size=HIDDEN,
            index_n_heads=HEADS,
            index_head_dim=HEAD_DIM,
            rope_head_dim=64,
            index_topk=2048,
            q_lora_rank=Q_LORA,
            max_position_embeddings=4096,
            rope_theta=10000.0,
            layer_id=0,
            scale_fmt="ue8m0",
            block_size=128,
            config=config,
        ).cuda()
    gen = torch.Generator(device="cuda").manual_seed(1)
    indexer.wq_b = _Linear(HEADS * HEAD_DIM, Q_LORA, gen)
    indexer.wk = _Linear(HEAD_DIM, HIDDEN, gen)
    indexer.weights_proj = _Linear(HEADS, HIDDEN, gen)
    with torch.no_grad():
        indexer.k_norm.weight.copy_(torch.rand(HEAD_DIM, generator=gen, device="cuda"))
        indexer.k_norm.bias.copy_(torch.randn(HEAD_DIM, generator=gen, device="cuda"))
    return indexer


@unittest.skipUnless(
    dsa_indexer._use_aiter and dsa_indexer._is_gfx95_supported,
    "needs SGLANG_USE_AITER=1 on gfx950",
)
class TestNoPEPrologueHip(CustomTestCase):
    def _forward(self, indexer, pool, mode, x, q_lora, loc, rocm_prologue):
        captured = {}

        def capture_topk(forward_batch, layer_id, q_fp8, weights, metadata):
            captured.update(q_fp8=q_fp8.clone(), weights=weights.clone())
            return torch.zeros(q_fp8.shape[0], 1, dtype=torch.int32, device="cuda")

        num_tokens = loc.numel()
        seq_lens = torch.full((num_tokens,), 3000, dtype=torch.int32, device="cuda")
        forward_batch = SimpleNamespace(
            forward_mode=mode,
            out_cache_loc=loc,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens.cpu(),
            attn_cp_metadata=None,
        )
        backend = SimpleNamespace(
            token_to_kv_pool=pool, get_indexer_metadata=lambda *_: object()
        )
        spy = patch.object(
            prologue_hip, "indexer_q_quant_head_gate", wraps=indexer_q_quant_head_gate
        )
        generic = patch.object(indexer, "rocm_nope_prologue", None)
        with forward_context(ForwardContext(attn_backend=backend)), spy as fused:
            with (
                patch.object(indexer, "_get_topk_paged", capture_topk),
                contextlib.nullcontext() if rocm_prologue else generic,
            ):
                indexer.forward_cuda(
                    x, q_lora, torch.arange(num_tokens, device="cuda"), forward_batch, 0
                )
        self.assertEqual(fused.called, rocm_prologue)
        torch.cuda.synchronize()
        return captured

    def test_nope_prologue_matches_generic_path(self):
        """DCP8 target verify with wk / weights_proj merged by prepare_merged_k_gate
        and AITER's 3-tuple input: q_fp8, head weights and this rank's stored
        index-K equal the generic path's."""
        num_tokens, dcp_size = 48, 8
        gen = torch.Generator(device="cuda").manual_seed(2)
        indexer = _kimi_k31_indexer()
        self.assertIsNotNone(indexer.rocm_nope_prologue)
        indexer.prepare_merged_k_gate()
        self.assertIsNotNone(indexer.rocm_nope_prologue.k_gate_weight)
        x = torch.randn(num_tokens, HIDDEN, device="cuda", generator=gen).bfloat16()
        x[1] *= 1e-3
        q_lora = torch.randn(num_tokens, Q_LORA, device="cuda", generator=gen)
        q_lora = q_lora.bfloat16()
        q_lora[0] = 0  # amax floor of every head
        # AITER's fused RMSNorm output; the fp8 half is never read
        x = (x.view(torch.float8_e4m3fn)[:, :HIDDEN], None, x)
        loc = torch.randperm(ROWS * dcp_size, device="cuda", generator=gen)
        loc = loc[:num_tokens]
        self._check_same(indexer, ForwardMode.TARGET_VERIFY, x, q_lora, loc, dcp_size)

    def _check_same(self, indexer, mode, x, q_lora, loc, dcp_size):
        rank = dcp_size - 1
        with patch.object(dcp_layout, "_dsa_shards_index_k", dcp_size > 1):
            with published_topology(tp_size=dcp_size, dcp_size=dcp_size):
                with get_parallel().override(attn_dcp_rank=rank, dcp_rank=rank):
                    generic_pool, prologue_pool = _make_pool(), _make_pool()
                    generic = self._forward(
                        indexer, generic_pool, mode, x, q_lora, loc, False
                    )
                    prologue = self._forward(
                        indexer, prologue_pool, mode, x, q_lora, loc, True
                    )
        q8, generic_q8 = prologue["q_fp8"], generic["q_fp8"]
        self.assertTrue(torch.equal(q8.view(torch.uint8), generic_q8.view(torch.uint8)))
        weights, generic_weights = prologue["weights"], generic["weights"]
        self.assertTrue(
            torch.equal(weights.view(torch.int32), generic_weights.view(torch.int32))
        )
        generic_k = generic_pool.get_index_k_with_scale_buffer(0)
        prologue_k = prologue_pool.get_index_k_with_scale_buffer(0)
        self.assertTrue(generic_k.any(), "no index-K row was stored")
        self.assertTrue(torch.equal(prologue_k, generic_k), "stored index-K differs")


_E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _fp4_values(codes: torch.Tensor, exps: torch.Tensor) -> torch.Tensor:
    """Packed e2m1 bytes [..., 64] and ue8m0 exponents [..., 4] -> [..., 128] fp32."""
    lut = torch.tensor(_E2M1, device=codes.device)
    nibbles = torch.stack([codes.long() & 15, codes.long() >> 4], -1).flatten(-2)
    return lut[nibbles] * torch.exp2(exps.float() - 127).repeat_interleave(32, -1)


@unittest.skipUnless(
    dsa_indexer._use_aiter and dsa_indexer._is_gfx95_supported,
    "needs SGLANG_USE_AITER=1 on gfx950",
)
class TestFp4IndexKHip(CustomTestCase):
    def test_decode_and_prefill_logits_read_the_stored_fp4_values(self):
        """AITER's decode (row-group) and prefill logits over keys and queries our FP4
        kernels wrote, the prefill keys gathered and staged back into pages, equal torch
        scores of the same FP4 values: a layout drift on either side breaks them."""
        gen = torch.Generator(device="cuda").manual_seed(0)
        lens = torch.tensor([300, 2500, 1, 1730], dtype=torch.int32)
        batch, next_n = lens.numel(), 5
        pages = (lens + PAGE - 1) // PAGE
        perm = torch.randperm(
            int(pages.sum()) + 3, generator=torch.Generator().manual_seed(0)
        )
        table = torch.zeros(batch, int(pages.max()), dtype=torch.int32)
        for b, first in enumerate(torch.cumsum(pages, 0) - pages):
            table[b, : pages[b]] = perm[first : first + pages[b]].int()
        table, lens_d = table.cuda(), lens.cuda()
        payload = torch.zeros(perm.numel(), PAGE * 64, dtype=torch.uint8, device="cuda")
        scale = torch.zeros(perm.numel(), PAGE * 4, dtype=torch.uint8, device="cuda")

        channel = torch.exp(0.5 * torch.randn(HEAD_DIM, device="cuda", generator=gen))
        keys, locs = [], []
        for b in range(batch):
            rows = torch.arange(int(lens[b]), device="cuda")
            keys.append(
                (
                    torch.randn(rows.numel(), HEAD_DIM, device="cuda", generator=gen)
                    * channel
                ).bfloat16()
            )
            locs.append(table[b, rows // PAGE].long() * PAGE + rows % PAGE)
        key, loc = torch.cat(keys), torch.cat(locs)
        # other DCP ranks' tokens (-1) between this rank's write nothing
        store_fp4_index_k(
            torch.stack([key, torch.randn_like(key)], 1).flatten(0, 1),
            payload,
            scale,
            torch.stack([loc, torch.full_like(loc, -1)], 1).flatten(),
        )
        rows = gather_fp4_index_k_rows(
            payload, scale, table, lens_d, int(lens.sum()), int(lens.max())
        )
        key_fp4 = _fp4_values(rows[:, :64], rows[:, 64:])
        group_err = (key_fp4 - key.float()).view(-1, 4, 32).abs().amax(-1)
        group_amax = key.float().view(-1, 4, 32).abs().amax(-1)
        self.assertTrue(
            bool((group_err <= group_amax / 4 + 1e-6).all()), "keys not FP4-rounded"
        )

        query = torch.randn(
            batch * next_n, HEADS, HEAD_DIM, device="cuda", generator=gen
        ).bfloat16()
        gate = torch.randn(
            batch * next_n, HEADS, device="cuda", generator=gen
        ).bfloat16()
        q, weights = indexer_q_fp4_head_gate(query, gate, HEAD_DIM**-0.5)
        heads = torch.arange(HEADS, device="cuda")
        q_exps = q.scale.view(-1, 4, 16, 4)[:, :, heads % 16, heads // 16].transpose(
            1, 2
        )
        query_fp4 = _fp4_values(q.payload, q_exps)
        ends = (
            (lens[:, None] - next_n + 1 + torch.arange(next_n))
            .clamp_min(1)
            .flatten()
            .cuda()
            .int()
        )
        starts = torch.arange(
            0, batch * next_n + 1, next_n, dtype=torch.int32, device="cuda"
        )
        logits = fp4_paged_mqa_logits(
            q,
            weights.squeeze(-1),
            payload,
            scale,
            table,
            starts,
            ends,
            table.shape[1] * PAGE,
        )
        # prefill reads a bf16 gate and takes the softmax scale as its weight scale
        first = (torch.cumsum(lens, 0) - lens).cuda().int()
        ks = first.repeat_interleave(next_n)
        q_prefill, gate_bf16 = indexer_q_fp4_head_gate(query, gate, 1.0, torch.bfloat16)
        prefill = fp4_ragged_mqa_logits(
            q_prefill,
            gate_bf16.squeeze(-1),
            HEAD_DIM**-0.5,
            stage_fp4_index_k_rows(rows),
            ks,
            ks + ends,
        )
        for r in range(batch * next_n):
            start, end = int(ks[r]), int(ends[r])
            ref = (
                torch.relu(query_fp4[r] @ key_fp4[start : start + end].T) * weights[r]
            ).sum(0)
            tol = dict(rtol=1e-5, atol=1e-5 * float(ref.abs().max()))
            torch.testing.assert_close(logits[r, :end], ref, **tol)
            torch.testing.assert_close(prefill[r, start : start + end], ref, **tol)

    def test_fp4_topk_paged_dcp1_fused_transform_returns_physical_slots(self):
        """On ROCm, fused PAGED top-k through fp4_topk_paged must return physical page_table_1 slots."""
        from types import SimpleNamespace
        from unittest.mock import patch

        from sglang.kernels.ops.attention.dsa import fp4_index_hip
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.dsa import dsa_indexer, dsa_indexer_hip
        from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (
            DSAIndexerMetadata,
        )
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
            DSATopKBackend,
            TopkTransformMethod,
        )
        from sglang.srt.layers.attention.dsa_backend import DSAMetadata
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.runtime_context import get_parallel

        device = torch.device("cuda")
        q = fp4_index_hip.Fp4IndexQuery(
            payload=torch.zeros(4, 32, 64, dtype=torch.uint8, device=device),
            scale=torch.zeros(4, 4, 64, dtype=torch.uint8, device=device),
        )
        weights = torch.ones(4, 32, 1, dtype=torch.float32, device=device)
        topk, seq_len, n_pages = 2048, 3000, 48
        max_len = n_pages * 64
        block_tables = torch.arange(
            1, 4 * n_pages + 1, dtype=torch.int32, device=device
        ).view(4, n_pages)
        seqlens_exp = torch.full((4,), seq_len, dtype=torch.int32, device=device)
        seqlens_req = torch.full((4,), seq_len, dtype=torch.int32, device=device)
        page_table_1 = (
            torch.arange(10000, 10000 + max_len, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(4, -1)
            .contiguous()
        )
        dsa_meta = DSAMetadata(
            page_size=64,
            cache_seqlens_int32=seqlens_req,
            max_seq_len_q=1,
            max_seq_len_k=max_len,
            cu_seqlens_q=torch.arange(5, dtype=torch.int32, device=device),
            cu_seqlens_k=torch.zeros(1, dtype=torch.int32, device=device),
            page_table_1=page_table_1,
            real_page_table=block_tables,
            dsa_cache_seqlens_int32=seqlens_exp.clamp(max=topk),
            dsa_cu_seqlens_q=torch.arange(5, dtype=torch.int32, device=device),
            dsa_cu_seqlens_k=torch.zeros(5, dtype=torch.int32, device=device),
            dsa_extend_seq_lens_list=[1, 1, 1, 1],
            dsa_seqlens_expanded=seqlens_exp,
            topk_indices_offset=None,
        )
        meta = DSAIndexerMetadata(
            attn_metadata=dsa_meta,
            topk_transform_method=TopkTransformMethod.PAGED,
            topk_backend=DSATopKBackend.SGL_KERNEL,
            force_unfused_topk=False,
        )
        pool = SimpleNamespace(
            index_page_size=64,
            get_index_k_fp4_buffers=lambda lid: (
                torch.zeros(1, device=device),
                torch.zeros(1, device=device),
            ),
        )
        indexer = SimpleNamespace(
            index_topk=topk,
            _mask_init_and_local_tokens=lambda logits, lengths: (
                dsa_indexer.Indexer._mask_init_and_local_tokens(
                    SimpleNamespace(num_init_tokens=1, num_local_tokens=0),
                    logits,
                    lengths,
                )
            ),
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)

        def fake_logits(q_in, w_in, pay, sc, tables, starts, row_ends, max_len):
            return torch.arange(max_len, dtype=torch.float32, device=device).repeat(
                q_in.shape[0], 1
            )

        with (
            forward_context(
                ForwardContext(attn_backend=SimpleNamespace(token_to_kv_pool=pool))
            ),
            get_parallel().override(attn_dcp_size=1),
            envs.SGLANG_OPT_USE_TOPK_V2.override(False),
            patch.object(
                fp4_index_hip, "fp4_paged_mqa_logits", side_effect=fake_logits
            ),
        ):
            out = dsa_indexer_hip.fp4_topk_paged(indexer, fb, 0, q, weights, meta)
        expected_set = {10000} | set(
            range(10000 + seq_len - (topk - 1), 10000 + seq_len)
        )
        for row in out.cpu().tolist():
            self.assertEqual(set(row), expected_set)


@unittest.skipUnless(
    dsa_indexer._use_aiter and dsa_indexer._is_gfx95_supported,
    "needs SGLANG_USE_AITER=1 on gfx950",
)
class TestPrefillLogitsBufferHip(CustomTestCase):
    def setUp(self):
        indexer_hip._prefill_logits_buffers.clear()

    def tearDown(self):
        indexer_hip._prefill_logits_buffers.clear()

    def test_growing_chunks_reuse_one_buffer(self):
        """Prefill chunks that each see more keys take a few doublings of one buffer,
        not a new block per chunk; another stream gets its own."""
        dev = torch.device("cuda", torch.cuda.current_device())
        ptrs = set()
        for cols in range(16384, 240000, 16384):
            view = indexer_hip.prefill_logits_out(2048, cols, dev, 0)
            self.assertEqual(tuple(view.shape), (2048, cols))
            self.assertEqual(view.stride(), (-(-cols // 256) * 256, 1))
            ptrs.add(indexer_hip._prefill_logits_buffers[(dev.index, 0)].data_ptr())
        # 14 widths, 16384 .. 229376 keys: 4 doublings
        self.assertLessEqual(len(ptrs), 5)
        smaller = indexer_hip.prefill_logits_out(512, 1000, dev, 0)
        self.assertEqual(smaller.data_ptr(), view.data_ptr())
        other = indexer_hip.prefill_logits_out(4, 300, dev, 1)
        self.assertNotEqual(other.data_ptr(), view.data_ptr())

    def test_ragged_logits_and_topk_match_a_fresh_buffer(self):
        """Through the reused buffer, with +inf left in it from before, the in-window
        logits equal the allocating call bit for bit and the top-k picks keys inside
        each row's window with the same scores: nothing reads a stale column."""
        if not indexer_hip._prefill_mqa_logits_takes_out():
            self.skipTest("AITER fp8_mqa_logits without out=")
        from sgl_kernel import fast_topk_v2

        gen = torch.Generator(device="cuda").manual_seed(3)
        fn = indexer_hip._prefill_mqa_logits_fn()
        stub = SimpleNamespace(fp4_index_k=False)
        stream = torch.cuda.current_stream().cuda_stream
        rows, topk = 1024, 2048
        for cols in (6000, 70000, 40000):
            q = torch.randn(rows, HEADS, HEAD_DIM, device="cuda", generator=gen)
            q = q.to(torch.float8_e4m3fn)
            kv = torch.randn(cols, HEAD_DIM, device="cuda", generator=gen)
            kv = kv.to(torch.float8_e4m3fn)
            scale = torch.rand(cols, device="cuda", generator=gen) + 0.5
            weights = torch.randn(rows, HEADS, device="cuda", generator=gen)
            ke = (cols - rows + 1 + torch.arange(rows, device="cuda")).int()
            ks = torch.zeros_like(ke)
            ks[::7] = ke[::7] // 3
            indexer_hip.prefill_logits_out(rows, cols, q.device, stream)
            for buf in indexer_hip._prefill_logits_buffers.values():
                buf.fill_(float("inf"))
            got = indexer_hip.ragged_mqa_logits(stub, q, weights, (kv, scale), ks, ke)
            self.assertIn(
                got.data_ptr(),
                [b.data_ptr() for b in indexer_hip._prefill_logits_buffers.values()],
            )
            ref = fn(q, kv, scale, weights, ks, ke, clean_logits=False)
            col = torch.arange(cols, device="cuda")
            inside = (col[None, :] >= ks[:, None]) & (col[None, :] < ke[:, None])
            self.assertTrue(
                torch.equal(
                    got[inside].view(torch.int32), ref[inside].view(torch.int32)
                )
            )
            lengths = ke - ks
            # fast_topk_v2 orders a row's picks, and breaks exact ties at the k-th
            # score, differently from call to call even for one input, so compare
            # the picked scores rather than the positions
            scores = []
            for x in (got, ref):
                picks = fast_topk_v2(x, lengths, topk, row_starts=ks).long()
                self.assertTrue(bool(((picks >= 0) & (picks < lengths[:, None])).all()))
                picked = ref.gather(1, picks + ks[:, None].long())
                scores.append(picked.sort(dim=1).values.view(torch.int32))
            self.assertTrue(torch.equal(*scores))

    def test_capture_and_old_aiter_allocate_per_call(self):
        """Under stream capture, or with an AITER whose kernel has no out=, the call
        goes out as before and no buffer is kept."""
        seen = []

        def takes_out(*args, clean_logits, out=None):
            seen.append(out)
            return out

        def no_out(*args, clean_logits):
            seen.append("no out")

        q = torch.zeros(8, HEADS, HEAD_DIM, device="cuda")
        kv = (torch.zeros(300, HEAD_DIM, device="cuda"), torch.ones(300, device="cuda"))
        stub, ks = SimpleNamespace(fp4_index_k=False), torch.zeros(8, device="cuda")
        for fn, capturing in ((takes_out, True), (no_out, False)):
            indexer_hip._prefill_mqa_logits_takes_out.cache_clear()
            with (
                patch.object(indexer_hip, "_prefill_mqa_logits_fn", lambda: fn),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", lambda: capturing
                ),
            ):
                indexer_hip.ragged_mqa_logits(stub, q, q[:, 0], kv, ks, ks)
        indexer_hip._prefill_mqa_logits_takes_out.cache_clear()
        self.assertEqual(seen, [None, "no out"])
        self.assertEqual(indexer_hip._prefill_logits_buffers, {})


if __name__ == "__main__":
    sys.exit(unittest.main())
