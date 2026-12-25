import unittest

import torch

from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyLayout,
    build_ragged_target_verify_geometry,
    full_coverage_ragged_capture_slots,
    ragged_verify_token_rows,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

_DEVICE = torch.device("cpu")
_GRID = [8, 16, 24, 32, 64]

# The backend capability checks (supports_ragged_verify_graph) live in
# test_ragged_verify_backend_capability.py: importing the backend modules
# pulls GPU-only wheels, which fail to import on the CPU runners.


class TestRaggedTargetVerifyGeometry(CustomTestCase):
    def test_mixed_verify_lens_geometry(self):
        layout = RaggedVerifyLayout.from_verify_lens(
            verify_lens_cpu=[8, 1, 3], device=_DEVICE, grid=_GRID
        )
        seq_lens = torch.tensor([10, 20, 30], dtype=torch.int32)
        geometry = build_ragged_target_verify_geometry(seq_lens=seq_lens, layout=layout)
        self.assertEqual(geometry.cache_seqlens_int32.tolist(), [18, 21, 33])
        self.assertEqual(geometry.cu_seqlens_q.tolist(), [0, 8, 9, 12])
        self.assertEqual(geometry.cu_seqlens_k.tolist(), [0, 18, 39, 72])
        self.assertEqual(geometry.max_seq_len_q, 8)


class TestPaddedRaggedVerifyGeometry(CustomTestCase):
    def test_padded_layout_grows_bs_and_fills_bucket(self):
        raw = RaggedVerifyLayout.from_verify_lens(
            verify_lens_cpu=[8, 1, 3],
            device=_DEVICE,
            grid=[8, 16, 32, 64],
            graph_num_tokens_floor=24,
        )
        self.assertEqual(raw.graph_num_tokens, 32)
        padded = raw.padded_to_bucket(padded_bs=4)
        self.assertEqual(padded.bs, 4)
        self.assertEqual(padded.verify_lens.tolist(), [8, 1, 3, 20])
        self.assertEqual(padded.qo_indptr_device.tolist(), [0, 8, 9, 12, 32])
        seq_lens = torch.tensor([10, 20, 30, 1], dtype=torch.int32)
        geometry = build_ragged_target_verify_geometry(seq_lens=seq_lens, layout=padded)
        self.assertEqual(geometry.cu_seqlens_q.tolist(), [0, 8, 9, 12, 32])
        self.assertEqual(geometry.cache_seqlens_int32.tolist(), [18, 21, 33, 21])
        self.assertEqual(int(geometry.cu_seqlens_k[-1]), 18 + 21 + 33 + 21)


class TestRaggedVerifyTokenRows(CustomTestCase):
    def test_empty_rows_and_padding_tail(self):
        layout = RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=torch.tensor([2, 0, 3, 1, 0], dtype=torch.int32),
            graph_num_tokens=9,
        )
        self.assertEqual(
            ragged_verify_token_rows(layout, 9).tolist(), [0, 0, 2, 2, 2, 3, 5, 5, 5]
        )


class TestFullCoverageCaptureSlots(CustomTestCase):
    def test_focal_and_forced_padding(self):
        for lengths, tier, capacity, width in (
            ([30, 29, 24, 32, 30, 20, 32, 32], 256, 8, 32),
            ([1] * 8, 64, 8, 8),
            ([1] * 8, 256, 8, 32),
            ([8, 1, 3], 32, 4, 8),
        ):
            with self.subTest(lengths=lengths, tier=tier, width=width):
                slots = full_coverage_ragged_capture_slots(
                    num_tokens=tier, max_live_bs=capacity, num_draft_tokens=width
                )
                raw = RaggedVerifyLayout.from_verify_lens(
                    verify_lens_cpu=lengths, device=_DEVICE, grid=[tier]
                )
                padded = raw.padded_to_bucket(padded_bs=slots)
                actual = padded.verify_lens.tolist()
                self.assertEqual(actual[: len(lengths)], lengths)
                self.assertEqual(sum(actual), tier)
                self.assertLessEqual(max(actual), width)

    def test_bound_is_tight_for_all_live_totals(self):
        for width in (1, 2, 8, 16, 32):
            for capacity in (1, 2, 4, 8, 32):
                for tier in range(1, capacity * width + 1):
                    slots = full_coverage_ragged_capture_slots(
                        num_tokens=tier, max_live_bs=capacity, num_draft_tokens=width
                    )
                    self.assertLessEqual(slots, tier)
                    for n in range(1, min(capacity, tier) + 1):
                        self.assertLessEqual(
                            n + (tier - n + width - 1) // width, slots
                        )
                    n = min(capacity, tier)
                    self.assertEqual(n + (tier - n + width - 1) // width, slots)


class TestCaptureVerifyLens(CustomTestCase):
    def test_rejects_overpacked_tier(self):
        from sglang.srt.speculative.ragged_verify import build_capture_verify_lens

        with self.assertRaises(ValueError):
            build_capture_verify_lens(num_tokens=64, num_slots=4, num_draft_tokens=8)
        with self.assertRaises(ValueError):
            build_capture_verify_lens(num_tokens=4, num_slots=8, num_draft_tokens=8)


if __name__ == "__main__":
    unittest.main()
