"""Regression tests for QSA pending index-key ring sizing under speculative decoding."""

import unittest
import torch

from sglang.srt.layers.attention.qsa.metadata import (
    build_group_ring_slots,
    build_pending_ring_slots,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _simulate_verify_passes(
    ratio: int, ring_size: int, window: int, steps: int = 120
) -> int:
    """Mirror QSAIndexer write-then-compress order for a single request (req_pool_idx=1)."""
    ring_store = torch.full((2 * ring_size,), -1, dtype=torch.long)
    req_pool_indices = torch.tensor([0, 1], dtype=torch.long)
    corrupted_groups = 0
    pos = 0

    for _ in range(steps):
        logical_positions = torch.arange(pos, pos + window, dtype=torch.long)
        token_to_batch_idx = torch.zeros(window, dtype=torch.long)
        seq_lens = torch.tensor([pos + window], dtype=torch.long)

        # 1. project_qk writes all window tokens into the pending ring first.
        write_slots = build_pending_ring_slots(
            token_to_batch_idx=token_to_batch_idx,
            req_pool_indices=req_pool_indices[1:2],
            sequence_lengths=seq_lens,
            logical_positions=logical_positions,
            compress_ratio=ratio,
            is_extend=False,
            ring_size=ring_size,
        )
        ring_store[write_slots] = logical_positions

        # 2. update_key_state_and_compress reads back each completed group.
        completed_ends = [p for p in range(pos, pos + window) if (p + 1) % ratio == 0]
        if completed_ends:
            group_ends = torch.tensor(completed_ends, dtype=torch.long)
            seq_ids = torch.zeros(len(completed_ends), dtype=torch.long)
            read_slots = build_group_ring_slots(
                req_pool_indices=req_pool_indices[1:2],
                group_end_positions=group_ends,
                sequence_ids=seq_ids,
                compress_ratio=ratio,
                ring_size=ring_size,
            )
            for idx, end_pos in enumerate(completed_ends):
                expected = torch.arange(
                    end_pos - ratio + 1, end_pos + 1, dtype=torch.long
                )
                actual = ring_store[read_slots[idx]]
                if not torch.equal(actual, expected):
                    corrupted_groups += 1

        pos += 1 + (window - 1) // 2

    return corrupted_groups


class TestQSAPendingRing(CustomTestCase):
    def test_small_ring_reproduces_boundary_overwrite(self):
        # With ring_size == compress_ratio (4), windows W in {2, 3, 4} straddling a
        # 4-token boundary overwrite group members before compression.
        for window in (2, 3, 4):
            bad = _simulate_verify_passes(ratio=4, ring_size=4, window=window)
            self.assertGreater(
                bad, 0, f"Expected overwrite for ring_size=4, window={window}"
            )

    def test_widened_ring_prevents_overwrite_up_to_bound(self):
        # With ring_size=16 and compress_ratio=4, windows up to R - ratio + 1 = 13
        # never overwrite a group's members prior to compression.
        for window in range(1, 14):
            bad = _simulate_verify_passes(ratio=4, ring_size=16, window=window)
            self.assertEqual(
                bad, 0, f"Unexpected overwrite for ring_size=16, window={window}"
            )

    def test_extend_non_pending_tokens_dump_into_reserved_slot_zero_range(self):
        # Request 0 is reserved; tokens before the pending tail must map into [0, ring_size).
        slots = build_pending_ring_slots(
            token_to_batch_idx=torch.zeros(6, dtype=torch.long),
            req_pool_indices=torch.tensor([3], dtype=torch.long),
            sequence_lengths=torch.tensor([6], dtype=torch.long),
            logical_positions=torch.arange(6, dtype=torch.long),
            compress_ratio=4,
            is_extend=True,
            ring_size=16,
        )
        # Positions 0..3 belong to completed group 0 -> dump slots 0..3
        # Positions 4..5 belong to pending tail -> request 3 slots 3*16+4, 3*16+5
        expected = torch.tensor([0, 1, 2, 3, 52, 53], dtype=torch.long)
        self.assertTrue(torch.equal(slots, expected))


if __name__ == "__main__":
    unittest.main()
