"""Serving and graph profiling share the out-of-tree platform contract."""

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from sglang.srt import platforms
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_backend.capture_profile import (
    CaptureProfileOptions,
    GraphCaptureProfileConfig,
    create_capture_profile,
)
from sglang.srt.observability.profile_utils import create_serving_profile
from sglang.srt.platforms.cpu import CpuSRTPlatform
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class ActivityOnlyPlatform(SRTPlatform):
    _enum = PlatformEnum.OOT

    def get_torch_profiler_activity_str(self):
        return "PLUGIN"

    def get_torch_profiler_activity(self):
        return torch.profiler.ProfilerActivity.CUDA


class CustomProfilerPlatform(ActivityOnlyPlatform):
    def __init__(self):
        self.events = []

    def create_torch_profiler(
        self, *, activities, output_dir, graph_capture, **options
    ):
        from types import SimpleNamespace

        def flush():
            if (callback := options.get("on_trace_ready")) is not None:
                callback(None)

        def stop():
            self.events.append("stop")
            flush()

        return SimpleNamespace(
            start=lambda: self.events.append("start"), stop=stop, step=flush
        )

    def export_torch_profiler_trace(self, profiler, path):
        Path(path).write_text("plugin trace")

    def get_graph_capture_profile_config(self):
        return GraphCaptureProfileConfig(
            snapshot="graph-memory.pickle", snapshot_in_trace_dir=True
        )

    @contextmanager
    def _history(self):
        self.events.append("enable history")
        try:
            yield lambda path: Path(path).write_text("snapshot")
        finally:
            self.events.append("disable history")

    def memory_history(self, *, max_entries=None):
        return self._history()


def serving_session(directory, activities):
    return create_serving_profile(
        activities=activities,
        with_stack=False,
        record_shapes=False,
        output_dir=directory,
        output_prefix="",
        output_suffix="-decode",
        profile_id="test",
        cpu_group=None,
        first_rank_in_node=True,
    )


class TestProfilingSession(CustomTestCase):
    def test_activity_only_plugin_has_one_serving_profiler(self):
        with (
            tempfile.TemporaryDirectory() as output,
            patch.object(platforms, "_current_platform", ActivityOnlyPlatform()),
            patch.object(torch.profiler, "profile", return_value=Mock()) as profile,
            patch.object(torch.distributed, "barrier"),
            get_parallel().override(
                tp_rank=0, num_dp_ranks=1, pp_size=1, moe_ep_size=1
            ),
        ):
            with serving_session(output, ["CPU", "GPU", "PLUGIN"]):
                pass
            self.assertEqual(profile.call_count, 1)
            self.assertEqual(
                profile.call_args.kwargs["activities"],
                [
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
            )
            profile.return_value.export_chrome_trace.assert_called_once_with(
                str(Path(output) / "test-TP-0-decode.trace.json.gz")
            )

    def test_activity_only_plugin_has_one_graph_profiler(self):
        with (
            tempfile.TemporaryDirectory() as output,
            patch.object(platforms, "_current_platform", ActivityOnlyPlatform()),
            patch.object(torch.profiler, "profile", return_value=Mock()) as profile,
            envs.SGLANG_TORCH_PROFILER_DIR.override(output),
            envs.SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE.override(True),
            get_parallel().override(tp_rank=3),
        ):
            options = CaptureProfileOptions("Runner", False, lambda: None)
            with create_capture_profile(options) as session:
                pass
            session.finish()
            self.assertEqual(profile.call_count, 1)
            self.assertEqual(
                profile.call_args.kwargs["activities"],
                [
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
            )
            profile.return_value.export_chrome_trace.assert_called_once_with(
                str(
                    Path(output)
                    / "graph_capture_profile/cuda_graph_capture-Runner-TP-3.json.gz"
                )
            )

    def test_plugin_exports_per_shape_and_cleans_up_on_capture_failure(self):
        platform = CustomProfilerPlatform()
        tag = "bs_8"
        with (
            tempfile.TemporaryDirectory() as output,
            patch.object(platforms, "_current_platform", platform),
            envs.SGLANG_TORCH_PROFILER_DIR.override(output),
            envs.SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE.override(False),
            get_parallel().override(tp_rank=1),
        ):
            directory = Path(output) / "graph_capture_profile"
            options = CaptureProfileOptions("Runner", True, lambda: tag)
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                with create_capture_profile(options) as session:
                    session.step()
                    tag = "bs_4"
                    session.step()
                    tag = "incomplete"
                    raise RuntimeError("capture failed")
            self.assertEqual(
                sorted(path.name for path in directory.iterdir()),
                ["Runner_bs_4_rank1.json.gz", "Runner_bs_8_rank1.json.gz"],
            )
            self.assertIn("stop", platform.events)
            self.assertEqual(platform.events.count("disable history"), 1)

    def test_failed_trace_export_disables_allocator_history(self):
        platform = CustomProfilerPlatform()
        with (
            tempfile.TemporaryDirectory() as output,
            patch.object(platforms, "_current_platform", platform),
            patch.object(
                platform,
                "export_torch_profiler_trace",
                side_effect=OSError("export failed"),
            ),
            get_parallel().override(
                tp_rank=0, num_dp_ranks=1, pp_size=1, moe_ep_size=1
            ),
        ):
            with self.assertRaisesRegex(OSError, "export failed"):
                with serving_session(output, ["CPU", "MEM"]):
                    pass
            self.assertEqual(
                platform.events, ["start", "enable history", "stop", "disable history"]
            )
            self.assertEqual(list(Path(output).iterdir()), [])

    def test_cpu_default_and_explicit_unsupported_activity(self):
        with (
            tempfile.TemporaryDirectory() as output,
            patch.object(platforms, "_current_platform", CpuSRTPlatform()),
            patch.object(torch.distributed, "barrier"),
            get_parallel().override(
                tp_rank=0, num_dp_ranks=1, pp_size=1, moe_ep_size=1
            ),
        ):
            with self.assertRaisesRegex(
                ValueError, "Unsupported profiling activity: GPU"
            ):
                serving_session(output, ["GPU"])
            with serving_session(output, None):
                torch.ones(4).square()
            self.assertTrue((Path(output) / "test-TP-0-decode.trace.json.gz").is_file())


if __name__ == "__main__":
    unittest.main()
