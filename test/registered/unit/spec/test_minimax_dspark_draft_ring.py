"""MiniMax M3.1 DSpark draft cache layout and lifecycle tests."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.speculative.dspark_components.m31_draft_ring import (
    PAGE,
    RING_PAGES,
    ROWS,
    WINDOW,
    M31DraftRing,
    validate_draft,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def make_ring(device="cpu"):
    pool = SimpleNamespace(
        page_size=128, size=4 * ROWS, maybe_get_custom_mem_pool=lambda: None
    )
    return M31DraftRing(pool=pool, num_slots=4, device=device)


class TestMiniMaxDraftRing(unittest.TestCase):
    def test_geometry(self):
        cfg = SimpleNamespace(
            architectures=["DSparkMiniMaxDraftModel"],
            sliding_window=4096,
            layer_types=["sliding_attention"] * 5,
        )
        validate_draft(cfg, page_size=128, verify_width=8)
        with self.assertRaises(ValueError):
            validate_draft(cfg, page_size=64, verify_width=8)
        cfg.layer_types[-1] = "full_attention"
        with self.assertRaises(ValueError):
            validate_draft(cfg, page_size=128, verify_width=8)
        self.assertEqual((RING_PAGES, ROWS, WINDOW), (33, 4224, 4096))

    def test_wrap_and_transfer(self):
        ring = make_ring()
        slots = torch.tensor([0, 1, 3])
        for start in (0, PAGE - 2, ROWS - 1, 1048570):
            pos = torch.arange(start, start + 8).repeat(3)
            rows = ring.block_locs(slots, pos, 8)
            expected = [
                (1 + s * 33 + p // 128 % 33) * 128 + p % 128
                for s in slots.tolist()
                for p in range(start, start + 8)
            ]
            self.assertEqual(rows.tolist(), expected)
        self.assertEqual(ring.locs(torch.tensor([-1]), torch.tensor([53])).item(), 0)
        self.assertEqual(ring.transfer_rows(2, 5000).tolist(), list(range(
            PAGE + 2 * ROWS, PAGE + 3 * ROWS
        )))

    def test_long_extend_and_adjacent_window(self):
        ring = make_ring()
        slots = torch.tensor([1, 2])
        lengths = torch.tensor([8192, 7])
        positions = torch.cat([torch.arange(8192), torch.arange(4101, 4108)])
        rows = ring.extend_locs(
            req_pool_indices=slots,
            positions=positions,
            extend_lens=lengths,
            seq_ends=torch.tensor([8192, 4108]),
        )
        self.assertTrue(torch.all(rows[: 8192 - ROWS] == 0))
        self.assertEqual(rows[8192 - ROWS :].unique().numel(), ROWS + 7)
        prefix = set(rows[4096:8192].tolist())
        future = ring.block_locs(slots[:1], torch.arange(8192, 8206), 14)
        self.assertFalse(prefix & set(future.tolist()))

    def test_replay_chunking_and_slot_reuse(self):
        ring = make_ring()
        reqs = [
            SimpleNamespace(kv=SimpleNamespace(req_pool_idx=s), m31_draft_restore_tokens=r)
            for s, r in ((1, 8192), (2, 16384))
        ]
        gen = torch.tensor([0, 3, 1, 0])
        ring.record_prefill(reqs, [8192, 8192], gen)
        self.assertEqual(ring.min_pos.tolist(), [0, 0, 8192, 0])
        ring.record_prefill(reqs, [16384, 16384], gen)
        self.assertEqual(ring.min_pos.tolist(), [0, 0, 8192, 0])
        gen[2] += 1
        ring.record_prefill(reqs, [24576, 16384], gen)
        self.assertEqual(ring.min_pos.tolist(), [0, 0, 0, 0])
        slot, pos = torch.tensor([2]), torch.tensor([16938])
        before = ring.locs(slot, pos)
        ring.reset_floor(2, 16800)
        self.assertEqual(ring.relative_seq_lens(slot, pos).item(), 138)
        self.assertTrue(torch.equal(ring.locs(slot, pos), before))


if __name__ == "__main__":
    unittest.main()
