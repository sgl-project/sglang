"""Serving and graph profiling share the out-of-tree platform contract."""

import gzip
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt import platforms
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import ProfileReq, ProfileReqType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend.capture_profile import (
    CaptureProfileOptions,
    GraphCaptureProfileConfig,
    create_capture_profile,
)
from sglang.srt.model_executor.step_span_utils import detailed_annotations_enabled
from sglang.srt.observability.profile_utils import (
    ProfileManager,
    create_serving_profile,
)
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
    def test_partial_torch_start_is_rolled_back_without_export(self):
        """A collector that activates then raises must release its resources."""
        active = False
        start_error = RuntimeError("collector start failed")

        def start():
            nonlocal active
            active = True
            raise start_error

        def stop():
            nonlocal active
            active = False
            raise OSError("collector cleanup failed")

        collector = SimpleNamespace(start=start, stop=stop)
        with (
            tempfile.TemporaryDirectory() as output,
            patch.object(platforms, "_current_platform", ActivityOnlyPlatform()),
            patch.object(torch.profiler, "profile", return_value=collector),
            patch.object(torch.distributed, "barrier") as barrier,
            get_parallel().override(
                tp_rank=0, num_dp_ranks=1, pp_size=1, moe_ep_size=1
            ),
            self.assertLogs("sglang.srt.observability.profiling_session", "ERROR"),
        ):
            try:
                with serving_session(output, ["CPU"]):
                    self.fail("partially started collector entered the session")
            except RuntimeError as error:
                self.assertIs(error, start_error)
            self.assertFalse(active)
            self.assertEqual(list(Path(output).iterdir()), [])
            barrier.assert_not_called()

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
            with serving_session(output, ["CPU", "GPU", "PLUGIN"]) as session:
                self.assertEqual(len(session.inners), 1)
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

    def test_rpd_replaces_default_torch_profiler(self):
        from sglang.srt.platforms.rocm import RocmSRTPlatform, _RpdProfiler

        with (
            tempfile.TemporaryDirectory() as output,
            patch.object(platforms, "_current_platform", RocmSRTPlatform()),
            patch.object(torch.profiler, "profile") as torch_profile,
            patch.object(_RpdProfiler, "start") as rpd_start,
            patch.object(_RpdProfiler, "stop") as rpd_stop,
            get_parallel().override(
                tp_rank=0, num_dp_ranks=1, pp_size=1, moe_ep_size=1
            ),
            serving_session(output, ["CPU", "GPU", "RPD"]) as session,
        ):
            self.assertEqual(len(session.inners), 1)
            self.assertIsInstance(session.inners[0], _RpdProfiler)
            rpd_start.assert_called_once()
            torch_profile.assert_not_called()
        rpd_stop.assert_called_once_with(export=True)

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
                self.assertEqual(session.inners, [session.torch])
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


class TestServingProfileManager(CustomTestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.platform = CustomProfilerPlatform()
        self.enterContext(patch.object(platforms, "_current_platform", self.platform))
        self.enterContext(patch("torch.distributed.barrier"))
        self.enterContext(
            patch(
                "sglang.srt.observability.profile_utils.get_device",
                return_value=SimpleNamespace(gpu_id=0, base_gpu_id=0),
            )
        )
        self.enterContext(
            get_parallel().override(tp_rank=0, num_dp_ranks=1, pp_size=1, moe_ep_size=1)
        )
        self.forward_ct = 10
        self.manager = ProfileManager(
            cpu_group=None, get_forward_ct=lambda: self.forward_ct
        )

    def start_profile(self, **options):
        return self.manager.handle_request(
            ProfileReq(output_dir=str(self.directory), profile_id="test", **options)
        )

    def stop_profile(self):
        return self.manager.handle_request(
            ProfileReq(req_type=ProfileReqType.STOP_PROFILE)
        )

    def step(self, mode=ForwardMode.DECODE, batch_size=1):
        self.forward_ct += 1
        self.manager.step(mode, lambda: batch_size)

    def test_immediate_start_manual_stop_and_merge_with_prefix(self):
        # Exercise the real Chrome trace export and merge on CPU.
        with patch.object(platforms, "_current_platform", CpuSRTPlatform()):
            result = self.start_profile(
                activities=["CPU"],
                profile_prefix="run",
                merge_profiles=True,
                with_stack=False,
                detailed_annotations=True,
            )
            self.assertTrue(result.success, result.message)
            self.assertTrue(detailed_annotations_enabled())
            self.assertFalse(self.start_profile().success)
            torch.ones(2).relu()
            result = self.stop_profile()

        self.assertIn("Merged trace", result.message)
        with gzip.open(self.directory / "merged-test.trace.json.gz", "rt") as trace:
            self.assertTrue(json.load(trace)["traceEvents"])
        self.assertFalse(detailed_annotations_enabled())
        self.assertFalse(self.stop_profile().success)

    def test_startup_failure_clears_request_and_detailed_annotations(self):
        with patch.object(self.platform, "create_torch_profiler") as create:
            for error in (OSError("cannot write trace"), KeyboardInterrupt()):
                with self.subTest(error=type(error).__name__):
                    create.side_effect = error
                    if isinstance(error, KeyboardInterrupt):
                        with self.assertRaises(KeyboardInterrupt):
                            self.start_profile(
                                activities=["CPU"], detailed_annotations=True
                            )
                    else:
                        result = self.start_profile(
                            activities=["CPU"], detailed_annotations=True
                        )
                        self.assertFalse(result.success)
                        self.assertEqual(result.message, str(error))
                    self.assertIsNone(self.manager.request)
                    self.assertFalse(detailed_annotations_enabled())

    def test_delayed_start_and_exact_step_limit(self):
        self.assertTrue(self.start_profile(start_step=12, num_steps=2).success)
        self.step()
        self.assertEqual(self.platform.events, [])
        self.step()
        self.step()
        self.assertEqual(self.platform.events, ["start"])
        self.step()
        self.step()
        self.assertEqual(self.platform.events, ["start", "stop"])

        self.assertTrue(self.start_profile(num_steps=1).success)
        self.step()
        self.assertEqual(self.platform.events[-1], "start")
        self.step()
        self.assertEqual(self.platform.events[-1], "stop")

    def test_stage_transition_budget_and_decode_admission(self):
        with envs.SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS.override(2):
            self.assertTrue(
                self.start_profile(profile_by_stage=True, num_steps=2).success
            )
            self.step(ForwardMode.EXTEND)
            self.step(ForwardMode.PREBUILT)
            self.step(ForwardMode.DECODE)
            self.assertEqual(self.platform.events, ["start", "stop"])
            self.step(ForwardMode.DECODE, batch_size=2)
            self.step(ForwardMode.DECODE)
            self.assertEqual(self.platform.events, ["start", "stop", "start"])
            self.step(ForwardMode.DECODE)
        self.assertEqual(self.platform.events, ["start", "stop", "start", "stop"])
        self.assertEqual(
            sorted(path.name for path in self.directory.iterdir()),
            ["test-TP-0-decode.trace.json.gz", "test-TP-0-prefill.trace.json.gz"],
        )

    def test_manual_stop_clears_remaining_stages(self):
        self.assertTrue(self.start_profile(profile_by_stage=True).success)
        self.step(ForwardMode.EXTEND)
        self.assertTrue(self.stop_profile().success)
        self.step(ForwardMode.DECODE)
        self.assertEqual(self.platform.events, ["start", "stop"])

    def test_intervening_prefill_does_not_end_decode_capture(self):
        """An interleaved prefill must leave the remaining decode budget intact."""
        result = self.start_profile(
            profile_by_stage=True, profile_stages=["decode"], num_steps=3
        )
        self.assertTrue(result.success, result.message)
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.EXTEND,
            ForwardMode.DECODE,
            ForwardMode.DECODE,
        ):
            self.step(mode)
            self.assertEqual(self.platform.events, ["start"])

        self.step(ForwardMode.DECODE)
        self.assertEqual(self.platform.events, ["start", "stop"])
        self.assertEqual(
            [path.name for path in self.directory.iterdir()],
            ["test-TP-0-decode.trace.json.gz"],
        )


if __name__ == "__main__":
    unittest.main()
