"""gfx950 AITER paged-MQA logits: one next_n query per request in target verify."""

import itertools
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.dsa import (
    aiter_paged_mqa_logits,
    can_use_aiter_paged_mqa_logits_grouped_schedule,
)
from sglang.srt.layers.attention.dsa import dsa_indexer_hip
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=75, suite="base-b-test-1-gpu-small-amd-mi35x")

HEADS, D, BLOCK_KV, KPOOL = 32, 128, 64, 4
NEXT_NS = (2, 3, 4, 5, 6, 7, 8)
# the draft rows per request the grouped work table is measured for
GROUPED_NEXT_N = 6


def _kv_cache(num_blocks):
    # one page: BLOCK_KV x D fp8 keys, then BLOCK_KV fp32 scales
    page = torch.empty(num_blocks, BLOCK_KV * (D + 4), dtype=torch.uint8)
    page[:, : BLOCK_KV * D] = (
        torch.randn(num_blocks, BLOCK_KV * D).to(torch.float8_e4m3fn).view(torch.uint8)
    )
    page[:, BLOCK_KV * D :] = (
        torch.rand(num_blocks, BLOCK_KV).add(0.5).view(torch.uint8)
    )
    return page.cuda().view(num_blocks, BLOCK_KV, 1, D + 4)


def _row_tables(bs, width, next_n, num_blocks):
    perm = torch.randperm(num_blocks - 1)[: bs * width] + 1
    # the verify page table repeats each request's row for its draft rows
    return (
        perm.view(bs, width).int().cuda().repeat_interleave(next_n, dim=0).contiguous()
    )


def _logits(q_fp8, kv_cache, weights, lens, tables, max_seq_len, next_n=1):
    return aiter_paged_mqa_logits(
        q_fp8,
        kv_cache,
        weights,
        lens,
        tables,
        max_seq_len,
        preshuffle=True,
        kv_block_size=BLOCK_KV,
        next_n=next_n,
    )


def _assert_rows_equal(test, got, want, row_lens):
    test.assertEqual(got.shape, want.shape)
    for r, n in enumerate(row_lens.tolist()):
        test.assertTrue(torch.equal(got[r, :n], want[r, :n]), f"row {r}")


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported(), "requires gfx950"
)
class TestAiterPagedMqaLogitsNextN(CustomTestCase):
    @torch.no_grad()
    def test_next_n_matches_one_row_per_query(self):
        # pooled k lengths of each request's last draft row, around page edges
        batches = [[257], [3, 64, 65, 130, 257], [3 + 61 * i for i in range(16)]]
        for next_n, last_lens in itertools.product(NEXT_NS, batches):
            bs = len(last_lens)
            with self.subTest(next_n=next_n, bs=bs):
                torch.manual_seed(next_n * 100 + bs)
                rows = bs * next_n
                width = (max(last_lens) + next_n + BLOCK_KV - 1) // BLOCK_KV + 1
                num_blocks = bs * width + 1
                kv_cache = _kv_cache(num_blocks)
                q_fp8 = torch.randn(rows, HEADS, D, device="cuda").to(
                    torch.float8_e4m3fn
                )
                weights = torch.randn(rows, HEADS, device="cuda")
                row_tables = _row_tables(bs, width, next_n, num_blocks)
                # earlier draft rows close fewer pools
                row_lens = torch.tensor(
                    [
                        max(n - (next_n - 1 - j) // KPOOL, 0)
                        for n in last_lens
                        for j in range(next_n)
                    ],
                    dtype=torch.int32,
                    device="cuda",
                )
                max_seq_len = width * BLOCK_KV

                want = _logits(
                    q_fp8, kv_cache, weights, row_lens, row_tables, max_seq_len
                )
                ctx_lens = row_lens.view(bs, next_n)[:, -1] + (next_n - 1)
                got = _logits(
                    q_fp8,
                    kv_cache,
                    weights,
                    ctx_lens,
                    row_tables.view(bs, -1),
                    max_seq_len,
                    next_n=next_n,
                )
                _assert_rows_equal(self, got, want, row_lens)

    @torch.no_grad()
    def test_verify_plan_layout_matches_one_row_per_query(self):
        """The target-verify path end to end: the write plan's per-request
        lengths, the indexer's next_n layout and the logits it feeds."""
        from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
        from sglang.srt.layers.attention.dsa.kpool_plan import (
            _alloc_kpool_write_plan_buffers,
            update_kpool_write_plan,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        # tokens before each request's draft rows
        batches = [[1025], [13, 255, 517, 1025], [13 + 67 * i for i in range(16)]]
        for next_n, write_start in itertools.product(NEXT_NS, batches):
            bs = len(write_start)
            with self.subTest(next_n=next_n, bs=bs):
                torch.manual_seed(next_n * 100 + bs)
                plan = _alloc_kpool_write_plan_buffers(
                    max_bs=bs,
                    num_draft_tokens=next_n,
                    kpool=KPOOL,
                    device=torch.device("cuda"),
                    is_verify=True,
                )
                width = (max(write_start) + next_n) // KPOOL // BLOCK_KV + 2
                num_blocks = bs * width + 1
                row_tables = _row_tables(bs, width, next_n, num_blocks)
                update_kpool_write_plan(
                    SimpleNamespace(kpool_write_plan=plan),
                    write_start=torch.tensor(
                        write_start, dtype=torch.int32, device="cuda"
                    ),
                    req_pool_indices=torch.arange(bs, device="cuda"),
                    real_page_table=row_tables[::next_n].contiguous(),
                    kpool=KPOOL,
                    physical_page_size=BLOCK_KV,
                    num_draft_tokens=next_n,
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    index_page_size=BLOCK_KV,
                )
                rows = bs * next_n
                row_lens = plan.pool_seqlens_per_q[:rows]
                lens, tables, got_next_n = IndexerKPool._kpool_verify_next_n_layout(
                    SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY),
                    SimpleNamespace(
                        attn_metadata=SimpleNamespace(kpool_write_plan=plan)
                    ),
                    row_lens,
                    row_tables,
                    rows,
                )
                self.assertEqual(got_next_n, next_n)
                self.assertTrue(
                    torch.equal(lens, row_lens.view(bs, next_n)[:, -1] + next_n - 1)
                )

                kv_cache = _kv_cache(num_blocks)
                q_fp8 = torch.randn(rows, HEADS, D, device="cuda").to(
                    torch.float8_e4m3fn
                )
                weights = torch.randn(rows, HEADS, device="cuda")
                max_seq_len = width * BLOCK_KV
                want = _logits(
                    q_fp8, kv_cache, weights, row_lens, row_tables, max_seq_len
                )
                got = _logits(
                    q_fp8, kv_cache, weights, lens, tables, max_seq_len, got_next_n
                )
                _assert_rows_equal(self, got, want, row_lens)

    def test_layout_falls_back_to_one_row_per_query(self):
        from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
        from sglang.srt.model_executor.forward_mode import ForwardMode

        next_n, bs = 6, 2
        rows = bs * next_n
        lens = torch.arange(rows, dtype=torch.int32, device="cuda")
        tables = torch.zeros(rows, 8, dtype=torch.int32, device="cuda")
        plan = SimpleNamespace(
            num_draft_tokens=next_n,
            pool_context_lens_per_req=torch.zeros(bs, dtype=torch.int32, device="cuda"),
        )

        def layout(mode=ForwardMode.TARGET_VERIFY, plan=plan, tables=tables, n=rows):
            return IndexerKPool._kpool_verify_next_n_layout(
                SimpleNamespace(forward_mode=mode),
                SimpleNamespace(attn_metadata=SimpleNamespace(kpool_write_plan=plan)),
                lens,
                tables,
                n,
            )[2]

        self.assertEqual(layout(), next_n)
        self.assertEqual(layout(mode=ForwardMode.DECODE), 1)
        self.assertEqual(layout(plan=None), 1)
        self.assertEqual(
            layout(
                plan=SimpleNamespace(
                    num_draft_tokens=next_n, pool_context_lens_per_req=None
                )
            ),
            1,
        )
        self.assertEqual(layout(n=rows - 1), 1)
        self.assertEqual(layout(tables=tables[: rows - 1]), 1)
        self.assertEqual(layout(tables=tables.t().contiguous().t()), 1)

    @torch.no_grad()
    def test_grouped_schedule_matches_even_split(self):
        """The grouped work table moves key ranges between workgroups, never a logit:
        mixed lengths with empty and one-page requests, eager and replayed from a CUDA
        graph after the lengths change in place."""
        torch.manual_seed(1)
        cases = [
            [0, 3, 70, 130, 257, 1500, 4000, 20000],
            [20000, 9, 0, 64, 6000, 1, 300, 12000],
            [511, 512, 513, 2048, 2049, 100, 7000, 15000],
        ]
        bs, rows = len(cases[0]), len(cases[0]) * GROUPED_NEXT_N
        width = (max(map(max, cases)) + GROUPED_NEXT_N + BLOCK_KV - 1) // BLOCK_KV + 1
        num_blocks = bs * width + 1
        page = torch.empty(num_blocks, BLOCK_KV * (D + 4), dtype=torch.uint8)
        page[:, : BLOCK_KV * D] = (
            torch.randn(num_blocks, BLOCK_KV * D)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        page[:, BLOCK_KV * D :] = (
            torch.rand(num_blocks, BLOCK_KV).add(0.5).view(torch.uint8)
        )
        kv_cache = page.cuda().view(num_blocks, BLOCK_KV, 1, D + 4)
        q_fp8 = torch.randn(rows, HEADS, D, device="cuda").to(torch.float8_e4m3fn)
        weights = torch.randn(rows, HEADS, device="cuda")
        perm = torch.randperm(num_blocks - 1)[: bs * width] + 1
        req_tables = perm.view(bs, width).int().cuda().contiguous()
        max_seq_len = width * BLOCK_KV
        ctx_lens = torch.zeros(bs, dtype=torch.int32, device="cuda")

        def score(forward_batch=None, layer_id=0):
            schedule, waves_per_eu = None, None
            if forward_batch is not None:
                schedule, waves_per_eu = (
                    dsa_indexer_hip.grouped_logits_persistent_schedule(
                        forward_batch, layer_id, ctx_lens, max_seq_len, GROUPED_NEXT_N
                    )
                )
                self.assertIsNotNone(schedule)
                self.assertIsNotNone(waves_per_eu)
            return aiter_paged_mqa_logits(
                q_fp8,
                kv_cache,
                weights,
                ctx_lens,
                req_tables,
                max_seq_len,
                preshuffle=True,
                kv_block_size=BLOCK_KV,
                persistent_schedule=schedule,
                next_n=GROUPED_NEXT_N,
                waves_per_eu=waves_per_eu,
            )

        def assert_same(got, want, lens, what):
            for b, n in enumerate(lens):
                for j in range(GROUPED_NEXT_N):
                    r, cols = b * GROUPED_NEXT_N + j, max(n - GROUPED_NEXT_N + 1 + j, 0)
                    self.assertTrue(
                        torch.equal(got[r, :cols], want[r, :cols]), f"{what} row {r}"
                    )

        forward_batch = SimpleNamespace()
        # other draft widths and larger batches keep aiter's even split
        self.assertFalse(
            can_use_aiter_paged_mqa_logits_grouped_schedule(bs, GROUPED_NEXT_N - 2)
        )
        self.assertFalse(
            can_use_aiter_paged_mqa_logits_grouped_schedule(81, GROUPED_NEXT_N)
        )
        self.assertTrue(
            can_use_aiter_paged_mqa_logits_grouped_schedule(80, GROUPED_NEXT_N)
        )
        self.assertEqual(
            dsa_indexer_hip.grouped_logits_persistent_schedule(
                forward_batch, 0, ctx_lens, max_seq_len, GROUPED_NEXT_N - 2
            ),
            (None, None),
        )
        self.assertEqual(
            dsa_indexer_hip.grouped_logits_persistent_schedule(
                forward_batch, 0, ctx_lens.repeat(11), max_seq_len, GROUPED_NEXT_N
            ),
            (None, None),
        )

        ctx_lens.copy_(torch.tensor(cases[0], dtype=torch.int32))
        # one table per forward: later layers reuse it, the next forward rebuilds it
        first, _ = dsa_indexer_hip.grouped_logits_persistent_schedule(
            forward_batch, 0, ctx_lens, max_seq_len, GROUPED_NEXT_N
        )
        # 344 key ranges of 6 rows: two resident rounds of 256 CUs at 4 workgroups per CU
        self.assertEqual(tuple(first.shape), (344 * GROUPED_NEXT_N, 4))
        self.assertIs(
            dsa_indexer_hip.grouped_logits_persistent_schedule(
                forward_batch, 1, ctx_lens, max_seq_len, GROUPED_NEXT_N
            )[0],
            first,
        )
        self.assertIsNot(
            dsa_indexer_hip.grouped_logits_persistent_schedule(
                forward_batch, 0, ctx_lens, max_seq_len, GROUPED_NEXT_N
            )[0],
            first,
        )

        for lens in cases:
            ctx_lens.copy_(torch.tensor(lens, dtype=torch.int32))
            assert_same(score(forward_batch), score(), lens, "eager")

        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            layer0 = score(forward_batch, 0)
            layer1 = score(forward_batch, 1)
        for lens in reversed(cases):
            ctx_lens.copy_(torch.tensor(lens, dtype=torch.int32))
            graph.replay()
            torch.cuda.synchronize()
            want = score()
            assert_same(layer0, want, lens, "graph layer 0")
            assert_same(layer1, want, lens, "graph layer 1")


if __name__ == "__main__":
    unittest.main()
