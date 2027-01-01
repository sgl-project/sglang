"""The device-built FlashInfer batch-prefill plan against ``plan()`` itself:
the same tables, bit for bit, for even and for ragged query blocks."""

import random
import unittest
from functools import partial
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.flashinfer_prefill_plan import (
    SUPPORTED_FLASHINFER_VERSIONS,
    supports_batch_prefill_plan,
    write_batch_prefill_plan,
)
from sglang.srt.layers.attention import flashinfer_backend as fb
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.memory_pool import KVCache
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=40, stage="base-b", runner_config="1-gpu-small")

ROWS, HEADS, DIM, POOL = 16, 16, 128, 60000


def _make_verify_updater(runner_ids, slots, window, device):
    runner = SimpleNamespace(
        model_config=SimpleNamespace(
            get_max_num_attention_heads=lambda: HEADS,
            get_num_kv_heads=lambda tp_size, dcp_size: 1,
            head_dim=DIM,
        ),
        dtype=torch.bfloat16,
        sliding_window_size=window,
    )
    count = 1 if window is None else 2

    def indptrs():
        return [
            torch.zeros(slots + 1, device=device, dtype=torch.int32)
            for _ in range(count)
        ]

    backend = SimpleNamespace(
        runner_ids=runner_ids,
        flashinfer_kv_cache_dtype=torch.bfloat16,
        dq_paged_kernel_lens=None,
        prefill_uses_native_fp4=False,
        num_wrappers=count,
        dispatch_reason=None if window is None else fb.WrapperDispatch.SLIDING_WINDOW,
        kv_last_page_len=torch.ones(slots, device=device, dtype=torch.int32),
        kv_indptr=indptrs(),
        qo_indptr=indptrs(),
        prefill_wrappers_ragged=[None] * count,
        _swa_kv_pool=None,
        _swa_space=None,
    )
    with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
        return fb.FlashInferIndicesUpdaterPrefill(runner, backend)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestFlashInferPrefillPlan(CustomTestCase):
    def _wrapper(self, bs):
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper

        def zeros(n):
            return torch.zeros(n, dtype=torch.int32, device="cuda")

        return BatchPrefillWithPagedKVCacheWrapper(
            self.workspace,
            "NHD",
            use_cuda_graph=True,
            qo_indptr_buf=zeros(bs + 1),
            paged_kv_indptr_buf=zeros(bs + 1),
            paged_kv_indices_buf=zeros(POOL),
            paged_kv_last_page_len_buf=zeros(bs) + 1,
        )

    def _tables(self, w):
        info = [int(x) for x in w._plan_info]
        buf, grid = w._int_workspace_buffer, info[0]

        def table(at, n):
            return buf[at : at + 4 * n].view(torch.int32).tolist()

        valid = buf[info[12] : info[12] + grid].tolist()
        used = sum(valid)
        self.assertEqual(valid, [1] * used + [0] * (grid - used))
        return dict(
            valid=valid,
            requests=table(info[4], used),
            query_tiles=table(info[5], used),
            kv_tiles=table(info[6], used),
            merge=table(info[7], info[1] + 1),
            partial=table(info[8], w._batch_size + 1),
            chunk=table(info[9], 1),
            qo_indptr=w._qo_indptr_buf.tolist(),
            kv_indptr=w._paged_kv_indptr_buf.tolist(),
        )

    def test_tables_match_plan(self):
        self.workspace = torch.empty(384 << 20, dtype=torch.uint8, device="cuda")
        rng = random.Random(0)
        num_sm = torch.cuda.get_device_properties(0).multi_processor_count
        seen = set()
        for heads_kv, slots, tokens in (
            (1, 1, 16), (1, 2, 32), (1, 4, 64), (1, 16, 256), (1, 32, 512),
            (1, 16, 112), (1, 32, 160), (2, 4, 64), (2, 3, 48), (4, 16, 256),
        ):  # fmt: skip
            for window in (-1, 2048):
                want, got = self._wrapper(slots), self._wrapper(slots)

                def plan(w, rows, lens):
                    qo = torch.tensor([0, *rows], device="cuda").cumsum(0).int()
                    kv = torch.tensor([0, *lens], device="cuda").cumsum(0).int()
                    ids = torch.zeros(sum(lens), dtype=torch.int32, device="cuda")
                    last = torch.ones(slots, dtype=torch.int32, device="cuda")
                    shape = (HEADS, heads_kv, DIM, 1)
                    w.plan(qo, kv, ids, last, *shape, causal=True, window_left=window)
                    return qo, kv

                def split_rows():
                    if tokens == slots * ROWS:
                        return [ROWS] * slots
                    rows = [1] * slots
                    while sum(rows) < tokens:
                        i = rng.randrange(slots)
                        rows[i] += rows[i] < ROWS
                    return rows

                first = split_rows()
                for w in (want, got):
                    plan(w, first, [ROWS + 1] * slots)
                captured = list(got._plan_info)
                for _ in range(40):
                    rows = split_rows()
                    top = rng.choice([40, 200, 1500, 2080, (POOL - 64) // slots])
                    top = min(top, (POOL - 64) // slots)
                    lens = [n + rng.randint(1, top - ROWS) for n in rows]
                    if window >= 0:
                        lens = [min(n, window + r) for n, r in zip(lens, rows)]
                    qo, kv = plan(want, rows, lens)
                    self.assertEqual(list(want._plan_info), captured)
                    write_batch_prefill_plan(
                        plan_info=captured,
                        int_workspace=got._int_workspace_buffer,
                        qo_indptr=qo,
                        kv_indptr=kv,
                        qo_indptr_out=got._qo_indptr_buf,
                        kv_indptr_out=got._paged_kv_indptr_buf,
                        max_rows_per_request=max(ROWS, tokens - slots + 1),
                        group_size=HEADS // heads_kv,
                        num_kv_heads=heads_kv,
                        num_sm=num_sm,
                        max_kv_len=POOL,
                        window_left=window,
                    )
                    expected = self._tables(want)
                    self.assertEqual(self._tables(got), expected)
                    seen.add(expected["chunk"][0])
        self.assertGreater(len(seen), 50)

    def test_unknown_layouts_keep_plan(self):
        """A captured plan the writer can't refill is refused, not written over."""
        import flashinfer

        self.assertIn(flashinfer.__version__, SUPPORTED_FLASHINFER_VERSIONS)
        # 4 requests x 16 rows, 16 heads per KV head, tiles of 128: 8 query tiles.
        good = [136, 64, 0, 128, *range(9), True, True]
        shape = dict(rows=16, group_size=16, num_kv_heads=1, num_sm=68)
        self.assertTrue(supports_batch_prefill_plan(good, **shape))
        for name, at, value in (
            ("grid below the split budget", 0, 135),
            ("rows of another block", 1, 60),
            ("no CUDA graph", 13, False),
            ("KV not split", 14, False),
        ):
            with self.subTest(name):
                bad = list(good)
                bad[at] = value
                self.assertFalse(supports_batch_prefill_plan(bad, **shape))
        self.assertFalse(supports_batch_prefill_plan(None, **shape))
        self.assertFalse(supports_batch_prefill_plan(good + [0], **shape))

    def test_replay_path_reads_no_length_on_the_host(self):
        """The updater over a verify graph's wrappers, with only the reserved lengths
        on the host: no blocking read (of those torch's sync debug mode sees), and the
        tables and page ids plan() writes from the device lengths."""
        self.workspace = torch.empty(384 << 20, dtype=torch.uint8, device="cuda")
        slots, width, rng = 8, 2100, random.Random(0)
        table = torch.randperm(slots * width, device="cuda").int().view(slots, width)
        runner_ids = RunnerIds(
            req_to_token=table,
            token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
            token_to_kv_pool=SimpleNamespace(id_spaces=lambda: KVCache.id_spaces(None)),
            page_size=1,
            device="cuda",
        )
        for window in (None, 512):
            with self.subTest(window=window):
                count = 1 if window is None else 2
                updater = _make_verify_updater(runner_ids, slots, window, table.device)

                def replay(wrappers, lens, reserved, blocking):
                    spec_info = DFlashVerifyInput(
                        draft_token=None, positions=None, draft_token_num=ROWS
                    )
                    seq_lens = torch.tensor(lens, device="cuda")
                    requests = torch.arange(slots, device="cuda")
                    ids = IterationIds(
                        source=runner_ids,
                        req_pool_indices=requests,
                        seq_lens=seq_lens,
                        seq_lens_cpu=None,
                        write_virtual=None,
                    )
                    torch.cuda.synchronize()
                    torch.cuda.set_sync_debug_mode("default" if blocking else "error")
                    try:
                        updater.update(
                            requests,
                            seq_lens,
                            torch.tensor(reserved),
                            sum(reserved),
                            None,
                            wrappers,
                            False,
                            None,
                            spec_info,
                            plan=ids,
                        )
                    finally:
                        torch.cuda.set_sync_debug_mode("default")

                want = [self._wrapper(slots) for _ in range(count)]
                got = [self._wrapper(slots) for _ in range(count)]
                for wrappers in (want, got):
                    replay(wrappers, [1] * slots, [1] * slots, blocking=True)
                for w in got:
                    w.begin_forward = partial(fb.device_prefill_plan, w)
                for _ in range(12):
                    live = rng.randint(1, slots)
                    # A slot without a request holds one token.
                    lens = [rng.randint(1, width - ROWS) for _ in range(live)]
                    lens += [1] * (slots - live)
                    # The host is a step behind: it knows what was reserved.
                    reserved = [n + rng.randint(0, ROWS) for n in lens]
                    replay(want, lens, lens, blocking=True)
                    replay(got, lens, reserved, blocking=False)
                    for w, g in zip(want, got):
                        self.assertEqual(list(w._plan_info), list(g._plan_info))
                        self.assertEqual(self._tables(w), self._tables(g))
                        n = int(w._paged_kv_indptr_buf[-1])
                        self.assertTrue(
                            torch.equal(
                                w._paged_kv_indices_buf[:n], g._paged_kv_indices_buf[:n]
                            )
                        )


if __name__ == "__main__":
    unittest.main()
