"""Unit tests for XPU ARC all-reduce graph capture guard — no GPU required."""

import os
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.xpu.graph_runner.arc_allreduce_guard import (
    ARC_LL256_MAX_BYTES,
    arc_allreduce_graph_capture,
    compute_arc_allreduce_pad_sizes,
    record_arc_allreduce,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _is_replay_safe(sizes):
    for bucket in (sizes[0::2], sizes[1::2]):
        if bucket and bucket.count(max(bucket)) < 2:
            return False
    return True


class TestArcAllReduceGuard(CustomTestCase):
    def test_compute_pad_sizes_invariant(self):
        cases = [
            [],
            [8192],
            [8192, 8192],
            [8192, 8192, 8192],
            [8192] * 4,
            [8192] * 64,
            [65536] + [8192] * 10,
            [8192, 65536] + [8192] * 10,
            [65536, 128, 8192],
            [65536, 128, 8192, 128, 8192],
            [2, 2, 2],
            [ARC_LL256_MAX_BYTES],
        ]
        for sizes in cases:
            pads = compute_arc_allreduce_pad_sizes(sizes)
            self.assertLessEqual(len(pads), 3, f"Too many pads for {sizes}: {pads}")
            self.assertTrue(
                _is_replay_safe(sizes + pads),
                f"Result not safe for {sizes} + {pads}",
            )

    def test_zero_overhead_for_homogeneous_multilayer(self):
        self.assertEqual(compute_arc_allreduce_pad_sizes([8192] * 4), [])
        self.assertEqual(compute_arc_allreduce_pad_sizes([8192] * 64), [])
        self.assertEqual(compute_arc_allreduce_pad_sizes([8192] * 65), [])

    def test_exact_pad_counts(self):
        # N=1 -> 3 pads: [step, 8192, step]
        self.assertEqual(compute_arc_allreduce_pad_sizes([8192]), [2, 8192, 2])
        # N=2 -> 2 pads: [8192, 8192]
        self.assertEqual(compute_arc_allreduce_pad_sizes([8192, 8192]), [8192, 8192])
        # N=3 -> 1 pad: [8192]
        self.assertEqual(compute_arc_allreduce_pad_sizes([8192, 8192, 8192]), [8192])
        # Mixed 1x64KB + 10x8KB (N=11, odd next): [2, 65536]
        self.assertEqual(
            compute_arc_allreduce_pad_sizes([65536] + [8192] * 10), [2, 65536]
        )

    def test_disabled_when_env_not_1(self):
        group = MagicMock()
        t = MagicMock(is_xpu=True, nbytes=8192, device=torch.device("cpu"))
        with (
            patch.dict(os.environ, {"CCL_SYCL_ALLREDUCE_ARC": "0"}),
            patch("torch.distributed.all_reduce") as mock_ar,
        ):
            with arc_allreduce_graph_capture():
                record_arc_allreduce(group, t)
            mock_ar.assert_not_called()

    def test_flushes_padding_and_ignores_over_1mb(self):
        group = MagicMock()
        small = MagicMock(is_xpu=True, nbytes=8192, device=torch.device("cpu"))
        large = MagicMock(
            is_xpu=True, nbytes=ARC_LL256_MAX_BYTES + 2, device=torch.device("cpu")
        )
        recorded_bytes = []

        def fake_ar(tensor, group=None):
            recorded_bytes.append((group, tensor.nbytes))

        with (
            patch.dict(os.environ, {"CCL_SYCL_ALLREDUCE_ARC": "1"}),
            patch("torch.distributed.all_reduce", side_effect=fake_ar),
        ):
            with arc_allreduce_graph_capture():
                record_arc_allreduce(group, small)
                record_arc_allreduce(group, large)
        self.assertEqual(recorded_bytes, [(group, 2), (group, 8192), (group, 2)])

    def test_exception_skips_flush_and_resets_state(self):
        group = MagicMock()
        small = MagicMock(is_xpu=True, nbytes=8192, device=torch.device("cpu"))
        with (
            patch.dict(os.environ, {"CCL_SYCL_ALLREDUCE_ARC": "1"}),
            patch("torch.distributed.all_reduce") as mock_ar,
        ):
            with self.assertRaises(RuntimeError):
                with arc_allreduce_graph_capture():
                    record_arc_allreduce(group, small)
                    raise RuntimeError("boom")
            mock_ar.assert_not_called()
            # ContextVar was reset cleanly
            record_arc_allreduce(group, small)
            mock_ar.assert_not_called()


if __name__ == "__main__":
    unittest.main()
