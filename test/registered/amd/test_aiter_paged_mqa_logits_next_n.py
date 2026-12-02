"""gfx950 AITER paged-MQA logits: one next_n query per request in target verify."""

import types
import unittest

import torch

from sglang.kernels.ops.attention.dsa import (
    aiter_paged_mqa_logits,
    can_use_aiter_paged_mqa_logits_grouped_schedule,
)
from sglang.srt.layers.attention.dsa import dsa_indexer_hip
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=45, suite="base-b-test-1-gpu-small-amd-mi35x")

HEADS, D, BLOCK_KV, NEXT_N = 32, 128, 64, 6


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported(), "requires gfx950"
)
class TestAiterPagedMqaLogitsNextN(CustomTestCase):
    @torch.no_grad()
    def test_next_n_matches_one_row_per_query(self):
        torch.manual_seed(0)
        # pooled k lengths of each request's last draft row; earlier rows close fewer pools
        last_lens = [70, 130, 257]
        bs, rows = len(last_lens), len(last_lens) * NEXT_N
        width = (max(last_lens) + NEXT_N + BLOCK_KV - 1) // BLOCK_KV + 1
        num_blocks = bs * width + 1

        # one page: BLOCK_KV x D fp8 keys, then BLOCK_KV fp32 scales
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
        req_tables = perm.view(bs, width).int().cuda()
        # the verify page table repeats each request's row for its draft rows
        row_tables = req_tables.repeat_interleave(NEXT_N, dim=0).contiguous()
        row_lens = torch.tensor(
            [n - (NEXT_N - 1 - j) // 4 for n in last_lens for j in range(NEXT_N)],
            dtype=torch.int32,
            device="cuda",
        )
        max_seq_len = width * BLOCK_KV

        want = aiter_paged_mqa_logits(
            q_fp8,
            kv_cache,
            weights,
            row_lens,
            row_tables,
            max_seq_len,
            preshuffle=True,
            kv_block_size=BLOCK_KV,
        )
        ctx_lens = row_lens.view(bs, NEXT_N)[:, -1] + (NEXT_N - 1)
        got = aiter_paged_mqa_logits(
            q_fp8,
            kv_cache,
            weights,
            ctx_lens,
            row_tables.view(bs, -1),
            max_seq_len,
            preshuffle=True,
            kv_block_size=BLOCK_KV,
            next_n=NEXT_N,
        )
        self.assertEqual(got.shape, want.shape)
        for r, n in enumerate(row_lens.tolist()):
            self.assertTrue(torch.equal(got[r, :n], want[r, :n]), f"row {r}")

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
        bs, rows = len(cases[0]), len(cases[0]) * NEXT_N
        width = (max(map(max, cases)) + NEXT_N + BLOCK_KV - 1) // BLOCK_KV + 1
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
                        forward_batch, layer_id, ctx_lens, max_seq_len, NEXT_N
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
                next_n=NEXT_N,
                waves_per_eu=waves_per_eu,
            )

        def assert_same(got, want, lens, what):
            for b, n in enumerate(lens):
                for j in range(NEXT_N):
                    r, cols = b * NEXT_N + j, max(n - NEXT_N + 1 + j, 0)
                    self.assertTrue(
                        torch.equal(got[r, :cols], want[r, :cols]), f"{what} row {r}"
                    )

        forward_batch = types.SimpleNamespace()
        # other draft widths and larger batches keep aiter's even split
        self.assertFalse(
            can_use_aiter_paged_mqa_logits_grouped_schedule(bs, NEXT_N - 2)
        )
        self.assertFalse(can_use_aiter_paged_mqa_logits_grouped_schedule(81, NEXT_N))
        self.assertTrue(can_use_aiter_paged_mqa_logits_grouped_schedule(80, NEXT_N))
        self.assertEqual(
            dsa_indexer_hip.grouped_logits_persistent_schedule(
                forward_batch, 0, ctx_lens, max_seq_len, NEXT_N - 2
            ),
            (None, None),
        )
        self.assertEqual(
            dsa_indexer_hip.grouped_logits_persistent_schedule(
                forward_batch, 0, ctx_lens.repeat(11), max_seq_len, NEXT_N
            ),
            (None, None),
        )

        ctx_lens.copy_(torch.tensor(cases[0], dtype=torch.int32))
        # one table per forward: later layers reuse it, the next forward rebuilds it
        first, _ = dsa_indexer_hip.grouped_logits_persistent_schedule(
            forward_batch, 0, ctx_lens, max_seq_len, NEXT_N
        )
        # 344 key ranges of 6 rows: two resident rounds of 256 CUs at 4 workgroups per CU
        self.assertEqual(tuple(first.shape), (344 * NEXT_N, 4))
        self.assertIs(
            dsa_indexer_hip.grouped_logits_persistent_schedule(
                forward_batch, 1, ctx_lens, max_seq_len, NEXT_N
            )[0],
            first,
        )
        self.assertIsNot(
            dsa_indexer_hip.grouped_logits_persistent_schedule(
                forward_batch, 0, ctx_lens, max_seq_len, NEXT_N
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
