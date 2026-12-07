"""Metal profiling tests for MLX and the scheduler's MPS platform hook."""

from __future__ import annotations

import importlib.util
import platform
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_mlx_ci

register_mlx_ci(est_time=5, suite="extra-unit-test-mlx")

_IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"
_HAS_MLX = importlib.util.find_spec("mlx") is not None
_SKIP_REASON = "requires Apple Silicon and mlx"


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
class TestMetalCaptureProfilerMLX(unittest.TestCase):
    """MLX path: start_mlx produces a .gputrace and stop_capture is called."""

    def test_start_mlx_success(self):
        import mlx.core as mx

        from sglang.srt.hardware_backend.mlx.profiler import MetalCaptureProfiler

        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "test.gputrace"
            with (
                patch.object(mx.metal, "start_capture"),
                patch.object(mx.metal, "stop_capture"),
            ):
                profiler, result = MetalCaptureProfiler.start_mlx(trace_path)

            self.assertTrue(result.success)
            self.assertIsNotNone(profiler)
            self.assertEqual(profiler.label, "MLX")
            self.assertTrue(profiler.standalone)

    def test_start_mlx_runtime_error_returns_failure(self):
        import mlx.core as mx

        from sglang.srt.hardware_backend.mlx.profiler import MetalCaptureProfiler

        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "test.gputrace"
            with patch.object(
                mx.metal,
                "start_capture",
                side_effect=RuntimeError("Capture layer is not inserted"),
            ):
                profiler, result = MetalCaptureProfiler.start_mlx(trace_path)

        self.assertIsNone(profiler)
        self.assertFalse(result.success)
        self.assertIn("MTL_CAPTURE_ENABLED", result.message)

    def test_stop_calls_stop_capture(self):
        import mlx.core as mx

        from sglang.srt.hardware_backend.mlx.profiler import MetalCaptureProfiler

        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "test.gputrace"
            with (
                patch.object(mx.metal, "start_capture"),
                patch.object(mx.metal, "stop_capture") as mock_stop,
            ):
                profiler, _ = MetalCaptureProfiler.start_mlx(trace_path)
                profiler.stop()
                mock_stop.assert_called_once()


@unittest.skipUnless(_IS_APPLE_SILICON, "requires Apple Silicon")
class TestSchedulerProfilerManagerMPS(unittest.TestCase):
    def setUp(self):
        from sglang.srt import platforms
        from sglang.srt.managers.scheduler_components.profiler_manager import (
            SchedulerProfilerManager,
        )
        from sglang.srt.platforms.mps import MpsSRTPlatform

        self.enterContext(
            patch(
                "sglang.srt.hardware_backend.mlx.profiler.use_mlx", return_value=False
            )
        )
        self.enterContext(
            patch.object(platforms, "_current_platform", MpsSRTPlatform())
        )
        self.enterContext(
            patch(
                "sglang.srt.observability.profile_utils.get_device",
                return_value=SimpleNamespace(gpu_id=0, base_gpu_id=0),
            )
        )
        self.enterContext(
            get_parallel().override(
                tp_group=SimpleNamespace(cpu_group=None),
                attn_dp_enabled=False,
                tp_rank=0,
                num_dp_ranks=1,
                pp_size=1,
                moe_ep_size=1,
            )
        )
        self.manager = SchedulerProfilerManager(get_forward_ct=lambda: 0)
        self.output_dir = self.enterContext(tempfile.TemporaryDirectory())

    def test_start_profile_failure_does_not_crash(self):
        import torch

        from sglang.srt.managers.io_struct import ProfileReq

        with patch.object(
            torch.mps.profiler,
            "metal_capture",
            side_effect=RuntimeError("Capture layer is not inserted"),
        ):
            result = self.manager._profile(
                ProfileReq(output_dir=self.output_dir, activities=["GPU"])
            )

        self.assertFalse(result.success)
        self.assertIn("Capture layer is not inserted", result.message)
        self.assertIsNone(self.manager._profile_manager.profiler)

    def test_start_profile_success_with_mock_capture(self):
        from unittest.mock import MagicMock

        import torch

        from sglang.srt.managers.io_struct import ProfileReq, ProfileReqType

        capture_ctx = MagicMock()
        with (
            patch.object(torch.mps.profiler, "metal_capture", return_value=capture_ctx),
            patch("torch.distributed.barrier"),
        ):
            result = self.manager._profile(
                ProfileReq(output_dir=self.output_dir, activities=["GPU"])
            )
            self.assertTrue(result.success, result.message)
            capture_ctx.__enter__.assert_called_once()
            result = self.manager._profile(
                ProfileReq(req_type=ProfileReqType.STOP_PROFILE)
            )
            self.assertTrue(result.success, result.message)
            capture_ctx.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
