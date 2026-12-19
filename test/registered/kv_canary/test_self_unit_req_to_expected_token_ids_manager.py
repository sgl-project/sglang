from __future__ import annotations

import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.kv_canary.req_to_expected_token_ids_manager import (
    compute_req_all_ids_info,
    stage_history,
)
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)
from sglang.test.kv_canary.fixtures import (
    DEFAULT_DEVICE,
    make_forward_batch,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=14, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=15, suite="extra-a-test-1-gpu-small-amd")
register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")


def _make_req(*, origin: list[int], output: list[int]) -> SimpleNamespace:
    return SimpleNamespace(
        origin_input_ids=array("q", origin),
        output_ids=array("q", output),
    )


class TestComputeReqAllIdsInfo(CustomTestCase):
    def test_single_req_concatenates_origin_then_output(self) -> None:
        """One req's flat is origin_input_ids followed by output_ids in that order."""
        req = _make_req(origin=[10, 20, 30], output=[40, 50])
        flat, lens = compute_req_all_ids_info([req])
        self.assertEqual(flat.tolist(), [10, 20, 30, 40, 50])
        self.assertEqual(lens.tolist(), [5])

    def test_multi_req_flat_is_concat_across_reqs(self) -> None:
        """Multi-req flat is per-req (origin+output) concatenated in req order."""
        reqs = [
            _make_req(origin=[1, 2], output=[3]),
            _make_req(origin=[100], output=[]),
            _make_req(origin=[7, 8, 9], output=[10, 11]),
        ]
        flat, lens = compute_req_all_ids_info(reqs)
        self.assertEqual(flat.tolist(), [1, 2, 3, 100, 7, 8, 9, 10, 11])
        self.assertEqual(lens.tolist(), [3, 1, 5])

    def test_returned_cpu_tensors_are_pinned(self) -> None:
        """Snapshot tensors live on pinned CPU memory so the manager's async H2D actually overlaps."""
        req = _make_req(origin=[1, 2, 3], output=[4])
        flat, lens = compute_req_all_ids_info([req])
        self.assertTrue(flat.is_pinned())
        self.assertTrue(lens.is_pinned())
        self.assertEqual(flat.device, torch.device("cpu"))
        self.assertEqual(lens.device, torch.device("cpu"))


class TestStageHistory(CustomTestCase):
    def setUp(self) -> None:
        self.device = DEFAULT_DEVICE
        self.history = torch.empty(12, dtype=torch.int64, device=self.device)
        self.offsets = torch.empty(4, dtype=torch.int64, device=self.device)

    def stage(self, fb):
        stage_history(forward_batch=fb, history=self.history, offsets=self.offsets)

    def _fb_with_snapshot(
        self,
        *,
        req_pool_indices: list[int],
        lens: list[int],
        flat: list[int],
    ) -> SimpleNamespace:
        fb = make_forward_batch(
            self.device,
            bs=len(req_pool_indices),
            req_pool_indices=torch.tensor(
                req_pool_indices, dtype=torch.int64, device=self.device
            ),
        )
        fb.req_all_ids_flat = torch.tensor(flat, dtype=torch.int64, pin_memory=True)
        fb.req_all_ids_lens = torch.tensor(lens, dtype=torch.int64, pin_memory=True)
        return fb

    def test_packed_history_uses_lane_order_and_preserves_wide_ids(self):
        wide = 2**60 + 7
        fb = self._fb_with_snapshot(
            req_pool_indices=[3, 1], lens=[2, 3], flat=[wide, 2, 3, 4, 5]
        )
        self.stage(fb)
        self.assertEqual(self.history[:5].tolist(), [wide, 2, 3, 4, 5])
        self.assertEqual(self.offsets.tolist(), [0, 2, 5, 5])
        self.stage(self._fb_with_snapshot(req_pool_indices=[2], lens=[1], flat=[6]))
        self.assertEqual(self.offsets.tolist(), [0, 1, 1, 1])
        self.assertEqual(self.history[0].item(), 6)
        self.stage(self._fb_with_snapshot(req_pool_indices=[], lens=[], flat=[]))
        self.assertEqual(self.offsets.tolist(), [0] * 4)
        self.stage(fb)
        fb.req_all_ids_flat = fb.req_all_ids_lens = None
        self.stage(fb)
        self.assertEqual(self.offsets.tolist(), [0] * 4)

    def test_half_present_snapshot_is_rejected(self):
        for missing in ("req_all_ids_flat", "req_all_ids_lens"):
            fb = self._fb_with_snapshot(req_pool_indices=[1], lens=[1], flat=[17])
            setattr(fb, missing, None)
            with (
                self.subTest(missing=missing),
                self.assertRaisesRegex(ValueError, "inconsistent token snapshot"),
            ):
                self.stage(fb)

    def test_bad_snapshot_cannot_cross_lanes_or_exceed_staging(self):
        for lens, count in (([1], 1), ([2, 1], 2), ([-1, 2], 1), ([5, 8], 13)):
            with self.subTest(lens=lens), self.assertRaises(ValueError):
                self.stage(
                    self._fb_with_snapshot(
                        req_pool_indices=[1, 2], lens=lens, flat=[5] * count
                    )
                )


if __name__ == "__main__":
    unittest.main()
