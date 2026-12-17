"""CPU tests for arch22 paged candidate scoring without an NPU runtime."""

import unittest

import torch

from sglang.srt.hardware_backend.npu.attention.dsv41_a3_paged_indexer import (
    build_a3_candidate_page_plan,
    is_short_a3_extend,
    score_a3_candidate_pages,
    score_a3_short_extend,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestCandidatePages(unittest.TestCase):
    def test_ragged_causal_tail(self):
        # Two queries see 73 and 74 tokens. Block 9 straddles both boundaries.
        # The third query uses a different page table. The last row is padding.
        blocks = torch.tensor(
            [[9, 12, 0, 8], [9, -1, 0, 8], [0, 8, -1, -1], [0, -1, -1, -1]],
            dtype=torch.int32,
        ).unsqueeze(1)
        plan = build_a3_candidate_page_plan(
            blocks,
            torch.tensor([0, 2, 3], dtype=torch.int32),
            torch.tensor([74, 128], dtype=torch.int32),
            torch.tensor([[2, 0], [1, 3]], dtype=torch.int32),
            num_key_pages=3,
        )
        self.assertEqual(plan.query_offsets.tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(plan.used_key_rows.tolist(), [34, 36, 16, 0])
        self.assertEqual(plan.launch_key_rows.tolist(), [34, 36, 16, 1])
        self.assertEqual(plan.logical_blocks[0, :3].tolist(), [0, 8, 9])
        self.assertEqual(plan.physical_pages[0, :3].tolist(), [16, 0, 1])
        self.assertEqual(plan.physical_pages[2, 0].item(), 8)

    def test_plan_reuse_and_pool_resize(self):
        # A sliced table can have a larger storage stride than its logical width.
        table = torch.tensor([[1, 0, -1], [3, 2, -1]], dtype=torch.int32)[:, :2]
        blocks = torch.tensor([[[0, 8]], [[8, 0]]], dtype=torch.int32)
        offsets = torch.tensor([0, 1, 2], dtype=torch.int32)
        lengths = torch.tensor([128, 128], dtype=torch.int32)
        args = blocks, offsets, lengths, table
        plan = build_a3_candidate_page_plan(*args, 4)
        self.assertEqual(plan.physical_pages.tolist(), [[8, 0], [16, 24]])
        self.assertIs(build_a3_candidate_page_plan(*args, 4, cached=plan), plan)
        smaller = build_a3_candidate_page_plan(*args, 3, cached=plan)
        self.assertEqual(smaller.used_key_rows.tolist(), [32, 16])
        self.assertIsNone(
            build_a3_candidate_page_plan(
                blocks, offsets, lengths, table[:1], 4, cached=plan
            )
        )

    def test_unpaired_keys_at_topk_cutoff(self):
        plan = build_a3_candidate_page_plan(
            torch.tensor([[[7, 0]]], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([64], dtype=torch.int32),
            torch.tensor([[0]], dtype=torch.int32),
            num_key_pages=1,
        )
        keys = (
            torch.arange(64, dtype=torch.bfloat16)
            .view(1, 64, 1, 1)
            .expand(-1, -1, -1, 128)
            .contiguous()
        )

        def indexer(q, k, weights, topk, **kwargs):
            # The last block maps to virtual page 7. Both copies must contain
            # the same token, including at the boundary between blocks.
            self.assertEqual(
                k[7, :, 0, 0].tolist(), [i for i in range(56, 64) for _ in range(2)]
            )
            # Keep one of the twins and preserve singletons at both ends of
            # the second block. Neither out-of-range slot may win by score.
            slots = torch.tensor([[[0, 31, 32, 1, -1, 16]]], dtype=torch.int32)
            scores = torch.tensor([[[6.0, 5.0, 99.0, 6.0, 99.0, 5.0]]])
            return slots, scores

        result, _ = score_a3_candidate_pages(
            indexer, torch.zeros(1, 32, 128), keys, torch.ones(1, 32), plan, topk=3
        )
        self.assertEqual(result[0, 0].item(), 56)
        self.assertEqual(set(result[0, 1:].tolist()), {0, 7})

    def test_unordered_slots_and_ties(self):
        plan = build_a3_candidate_page_plan(
            torch.tensor([[[2, 0]], [[-1, -1]]], dtype=torch.int32),
            torch.tensor([0, 1, 2], dtype=torch.int32),
            torch.tensor([24, 0], dtype=torch.int32),
            torch.tensor([[0], [0]], dtype=torch.int32),
            num_key_pages=1,
        )

        def indexer(q, k, weights, topk, **kwargs):
            self.assertEqual(k.shape, (8, 16, 1, 128))
            self.assertEqual(topk, 6)
            # Neither twins nor equal scores have to be adjacent. Invalid
            # slots and the dummy key for an empty row must not survive.
            slots = torch.tensor(
                [[[16, 4, 0, 1, 5, -1]], [[0, -1, -1, -1, -1, -1]]],
                dtype=torch.int32,
            )
            scores = torch.tensor([[[1.0, 4.0, 4.0, 4.0, 4.0, 9.0]], [[2.0] * 6]])
            return slots, scores

        result, _ = score_a3_candidate_pages(
            indexer,
            torch.zeros(2, 32, 128),
            torch.zeros(1, 64, 1, 128),
            torch.ones(2, 32),
            plan,
            topk=3,
        )
        self.assertEqual(set(result[0, :2].tolist()), {16, 18})
        self.assertEqual(result[0, 2].item(), 0)
        self.assertEqual(result[1].tolist(), [-1, -1, -1])

    def test_short_extend_geometry(self):
        self.assertTrue(is_short_a3_extend([32768] * 3, [128] * 3, 384))
        self.assertFalse(is_short_a3_extend([32767], [1], 1))
        self.assertFalse(is_short_a3_extend([32768], [129], 129))
        self.assertFalse(is_short_a3_extend([32768] * 4, [1] * 4, 4))
        self.assertFalse(is_short_a3_extend([32768], [1], 2))

    def test_extend_sparse_fallback(self):
        # Rows 1 and 6 see different prefixes in different requests.
        blocks = torch.zeros(8, 1, 1, dtype=torch.int32)
        table = torch.tensor([[1], [0]], dtype=torch.int32)
        offsets = torch.tensor([0, 5, 8], dtype=torch.int32)
        lengths = torch.tensor([32, 48], dtype=torch.int32)
        plan = build_a3_candidate_page_plan(blocks, offsets, lengths, table, 2)
        q = torch.arange(8).view(8, 1, 1)
        k = torch.zeros(2, 64, 1, 128)
        kwargs = {"cu_seqlens_q": offsets, "seqused_k": lengths, "block_table": table}

        def paged(q, k, weights, topk, **kwargs):
            self.assertEqual(topk, 6)  # Two copies of K + 1 distinct keys.
            slots = torch.arange(6, dtype=torch.int32).repeat(8, 1, 1)
            scores = torch.tensor([3.0, 3.0, 2.0, 2.0, 1.0, 1.0]).repeat(8, 1, 1)
            scores[1, :, 4:] = 2  # Tie across the cutoff.
            scores[6, :, :2] = 2  # Tie inside the selected range.
            if full_batch:
                slots[0, :, 4:] = -1  # Too few distinct keys.
            return slots, scores

        def sparse(q, k, weights, topk, blocks, **metadata):
            if full_batch:
                self.assertEqual(q.shape[0], 8)
                self.assertIs(metadata["seqused_k"], lengths)
            else:
                self.assertEqual(q.flatten().tolist(), [1, 6])
                self.assertEqual(metadata["cu_seqlens_q"].tolist(), [0, 1, 2])
                self.assertEqual(metadata["seqused_k"].tolist(), [29, 47])
                self.assertEqual(metadata["block_table"].tolist(), [[1], [0]])
            return torch.full((len(q), 1, topk), 7, dtype=torch.int32), None

        for full_batch in (False, True):
            result = score_a3_short_extend(
                paged, sparse, q, k, torch.ones(8, 1), blocks, plan, 2, kwargs
            )
            expected = torch.tensor([0, 1], dtype=torch.int32).repeat(8, 1)
            expected[[1, 6]] = 7
            if full_batch:
                expected.fill_(7)
            self.assertTrue(torch.equal(result, expected))


if __name__ == "__main__":
    unittest.main()
