"""Unit tests for ROCm rocprofiler-sdk ROCTx profiler control (`roctxProfilerResume`/`Pause`)."""

import ctypes
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.observability import roctx_profiler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeRoctxLib:
    def __init__(self, *, has_pause_resume: bool = True, rc: int = 0):
        self.calls = []
        if has_pause_resume:
            self.roctxProfilerResume = self._make_fn("resume", rc)
            self.roctxProfilerPause = self._make_fn("pause", rc)

    def _make_fn(self, name, rc):
        def _fn(tid):
            self.calls.append((name, tid))
            return rc

        _fn.argtypes = None
        _fn.restype = None
        return _fn


class TestRoctxProfiler(CustomTestCase):
    def setUp(self):
        roctx_profiler._load_roctx_lib.cache_clear()

    def tearDown(self):
        roctx_profiler._load_roctx_lib.cache_clear()

    def test_load_roctx_skips_incomplete_libs_and_binds_signature(self):
        old_lib = _FakeRoctxLib(has_pause_resume=False)
        sdk_lib = _FakeRoctxLib(has_pause_resume=True)

        def fake_cdll(name):
            if name == "librocprofiler-sdk-roctx.so":
                raise OSError("not found")
            if name == "librocprofiler-sdk-roctx.so.1":
                return old_lib
            if name == "libroctx64.so":
                return sdk_lib
            raise OSError("not found")

        with (
            patch.object(
                roctx_profiler,
                "_roctx_library_candidates",
                return_value=[
                    "librocprofiler-sdk-roctx.so",
                    "librocprofiler-sdk-roctx.so.1",
                    "libroctx64.so",
                ],
            ),
            patch.object(roctx_profiler.ctypes, "CDLL", side_effect=fake_cdll),
        ):
            self.assertEqual(roctx_profiler.roctx_profiler_resume(0), 0)
            self.assertEqual(roctx_profiler.roctx_profiler_pause(0), 0)

        self.assertEqual(sdk_lib.calls, [("resume", 0), ("pause", 0)])
        self.assertEqual(sdk_lib.roctxProfilerResume.argtypes, [ctypes.c_uint64])
        self.assertEqual(sdk_lib.roctxProfilerResume.restype, ctypes.c_int)
        self.assertEqual(sdk_lib.roctxProfilerPause.argtypes, [ctypes.c_uint64])
        self.assertEqual(sdk_lib.roctxProfilerPause.restype, ctypes.c_int)

    def test_load_roctx_raises_clear_error_when_unavailable(self):
        with (
            patch.object(
                roctx_profiler,
                "_roctx_library_candidates",
                return_value=["missing.so"],
            ),
            patch.object(roctx_profiler.ctypes, "CDLL", side_effect=OSError("missing")),
            self.assertRaisesRegex(
                RuntimeError, "roctxProfilerResume/roctxProfilerPause"
            ),
        ):
            roctx_profiler.roctx_profiler_resume(0)

    def test_native_profiler_dispatches_roctx_on_all_hip_ranks_and_cudart_on_cuda(self):
        fake_lib = _FakeRoctxLib()
        with (
            patch.object(roctx_profiler, "is_hip", return_value=True),
            patch.object(roctx_profiler, "_load_roctx_lib", return_value=fake_lib),
        ):
            # Non-zero rank processes must also resume/pause because roctx is process-scoped.
            roctx_profiler.start_native_profiler(first_rank_in_node=False)
            roctx_profiler.stop_native_profiler(first_rank_in_node=False)
        self.assertEqual(fake_lib.calls, [("resume", 0), ("pause", 0)])

        cudart = MagicMock()
        with (
            patch.object(roctx_profiler, "is_hip", return_value=False),
            patch.object(roctx_profiler.torch.cuda, "cudart", return_value=cudart),
        ):
            roctx_profiler.start_native_profiler(first_rank_in_node=False)
            roctx_profiler.stop_native_profiler(first_rank_in_node=False)
            cudart.cudaProfilerStart.assert_not_called()
            cudart.cudaProfilerStop.assert_not_called()

            roctx_profiler.start_native_profiler(first_rank_in_node=True)
            roctx_profiler.stop_native_profiler(first_rank_in_node=True)
            cudart.cudaProfilerStart.assert_called_once()
            cudart.cudaProfilerStop.assert_called_once()

    def test_profile_v2_factory_supports_rocprof_and_deduplicates_on_hip(self):
        from sglang.srt.observability import profile_utils

        kwargs = {
            "output_dir": "/tmp",
            "output_prefix": "",
            "output_suffix": "",
            "profile_id": "test",
            "cpu_group": None,
            "first_rank_in_node": False,
        }
        with patch.object(profile_utils, "is_hip", return_value=True):
            p_roc = profile_utils._ProfilerBase.create(
                ["ROCPROF"], False, False, **kwargs
            )
            self.assertEqual(
                [type(x) for x in p_roc.inners], [profile_utils._ProfilerRocprof]
            )

            p_both = profile_utils._ProfilerBase.create(
                ["CUDA_PROFILER", "ROCPROF"], False, False, **kwargs
            )
            self.assertEqual(
                [type(x) for x in p_both.inners], [profile_utils._ProfilerRocprof]
            )

            p_compat = profile_utils._ProfilerBase.create(
                ["CUDA_PROFILER"], False, False, **kwargs
            )
            self.assertEqual(
                [type(x) for x in p_compat.inners], [profile_utils._ProfilerCudart]
            )

    def test_profiler_cli_exposes_rocprof_flag(self):
        result = subprocess.run(
            [sys.executable, "-m", "sglang.profiler", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--rocprof", result.stdout)


if __name__ == "__main__":
    unittest.main()
