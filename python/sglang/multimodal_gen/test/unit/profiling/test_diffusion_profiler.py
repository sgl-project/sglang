# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for patched profiler construction and NPU callback ownership."""

import importlib.util
import multiprocessing
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

# The profiler imports it. Modules first imported inside patch.dict would be
# dropped after it, and this one cannot be imported twice.
import torch._inductor
from torch.profiler import profiler as torch_profiler

from sglang.multimodal_gen.runtime.observability import profiler as profiler_module
from sglang.srt.observability import profile_analysis_npu

# The public torch.profiler aliases may already be replaced by torch_npu.
TORCH_PROFILE = torch_profiler.profile
TORCH_SCHEDULE = torch_profiler.schedule


class FakeNPUProfile(TORCH_PROFILE):
    """Exercise the real torch schedule with the NPU callback's extra interface."""

    def __init__(self, **kwargs):
        kwargs["activities"] = [torch.profiler.ProfilerActivity.CPU]
        self.prof_if = SimpleNamespace(analyse=Mock())
        super().__init__(**kwargs)


def cpu_profile(**kwargs):
    # The fake NPU activity maps to CPU: deduplicate it on the old, buggy path.
    kwargs["activities"] = list(dict.fromkeys(kwargs["activities"]))
    return TORCH_PROFILE(**kwargs)


class TestDiffusionProfiler(unittest.TestCase):
    def setUp(self):
        # SRT mutates members of the shared pybind enum, not just public aliases.
        # __members__ retains the native values required by Kineto's C++ bindings.
        self.enterContext(
            patch.multiple(
                torch_profiler.ProfilerActivity,
                CPU=torch_profiler.ProfilerActivity.__members__["CPU"],
                CUDA=torch_profiler.ProfilerActivity.__members__["CUDA"],
            )
        )
        self.directory = self.enterContext(tempfile.TemporaryDirectory(dir=Path.cwd()))
        self.npu_platform = self.enterContext(
            patch.object(profiler_module.current_platform, "is_npu", return_value=True)
        )
        self.enterContext(
            patch.object(
                profiler_module.current_platform, "is_cuda_alike", return_value=False
            )
        )
        self.enterContext(patch.object(torch.cuda, "is_available", return_value=False))
        if hasattr(torch, "xpu"):
            self.enterContext(
                patch.object(torch.xpu, "is_available", return_value=False)
            )
        if hasattr(torch, "musa"):
            self.enterContext(
                patch.object(torch.musa, "is_available", return_value=False)
            )
        self.enterContext(
            patch.object(torch, "npu", SimpleNamespace(synchronize=Mock()), create=True)
        )
        self.callbacks = []
        self.process = self.enterContext(
            patch.object(
                multiprocessing,
                "current_process",
                return_value=SimpleNamespace(daemon=False),
            )
        )

        def trace_handler(directory, analyse_flag=True):
            def trace_ready(instance):
                instance.prof_if.prof_path = str(Path(directory) / "rank0_ascend_pt")
                if analyse_flag:
                    if self.process.return_value.daemon:
                        raise RuntimeError(
                            "Cannot parse profiling data in a daemon process"
                        )
                    instance.prof_if.analyse()
                self.callbacks.append(instance)

            return trace_ready

        self.npu_api = SimpleNamespace(
            profile=Mock(side_effect=FakeNPUProfile),
            schedule=Mock(wraps=TORCH_SCHEDULE),
            ProfilerActivity=SimpleNamespace(
                CPU=torch.profiler.ProfilerActivity.CPU,
                NPU=torch.profiler.ProfilerActivity.CPU,
            ),
            tensorboard_trace_handler=Mock(side_effect=trace_handler),
        )
        self.torch_profile = self.enterContext(
            patch.object(torch.profiler, "profile", side_effect=cpu_profile)
        )
        self.torch_schedule = self.enterContext(
            patch.object(torch.profiler, "schedule", wraps=TORCH_SCHEDULE)
        )

        def apply_patches(patches):
            for destination, replacement in patches:
                self.assertIn(destination, ("profiler.profile", "profiler.schedule"))
                setattr(torch.profiler, destination.split(".")[-1], replacement)

        self.apply_patches = Mock(side_effect=apply_patches)
        self.torch_npu = SimpleNamespace(
            profiler=self.npu_api,
            _apply_all_patches=Mock(),
            _init=SimpleNamespace(
                patches=SimpleNamespace(
                    monkey_patches=SimpleNamespace(_apply_patches=self.apply_patches)
                )
            ),
        )
        self.enterContext(patch.dict(sys.modules, torch_npu=self.torch_npu))
        self.enterContext(patch("sglang.srt.utils.is_npu", return_value=True))
        self.profiler_utils = self.load_profiler_module(npu=True)
        self.analyze = self.enterContext(
            patch.object(profile_analysis_npu, "start_npu_profile_analysis")
        )
        self.parallel_initialized = self.enterContext(
            patch.object(
                self.profiler_utils,
                "model_parallel_is_initialized",
                return_value=False,
            )
        )
        self.enterContext(
            patch.object(
                self.profiler_utils,
                "get_replica_group",
                return_value=SimpleNamespace(cpu_group=object()),
            )
        )

    def load_profiler_module(self, npu):
        # Execute the real module's import-time patch call in an isolated namespace.
        # Restore torch attributes after each test so collection order cannot leak patches.
        spec = importlib.util.spec_from_file_location(
            "diffusion_profiler_under_test", profiler_module.__file__
        )
        module = importlib.util.module_from_spec(spec)
        with patch.object(profiler_module.current_platform, "is_npu", return_value=npu):
            spec.loader.exec_module(module)
        return module

    def make_profiler(self, full=False, steps=5, rank=0, **profile_kwargs):
        wrapper = self.profiler_utils.SGLDiffusionProfiler(
            request_id=f"request-{full}",
            full_profile=full,
            num_steps=steps,
            num_inference_steps=40,
            log_dir=self.directory,
            rank=rank,
            **profile_kwargs,
        )
        self.addCleanup(wrapper.stop, export_trace=False)
        return wrapper

    def test_cpu_fixture_ignores_prepatched_public_profiler(self):
        spec = importlib.util.spec_from_file_location(
            "diffusion_profiler_tests", __file__
        )
        module = importlib.util.module_from_spec(spec)
        patched_cpu, patched_cuda = object(), object()
        with (
            patch.object(torch.profiler, "profile", object()),
            patch.object(torch.profiler, "schedule", object()),
            patch.object(torch_profiler.ProfilerActivity, "CPU", patched_cpu),
            patch.object(torch_profiler.ProfilerActivity, "CUDA", patched_cuda),
        ):
            spec.loader.exec_module(module)
            # Re-enter the fixture after SRT-style in-place enum patches.
            fixture = module.TestDiffusionProfiler()
            try:
                fixture.setUp()
                schedule = module.TORCH_SCHEDULE(wait=0, warmup=1, active=1, repeat=1)
                with module.FakeNPUProfile(schedule=schedule) as profiler:
                    profiler.step()
                    torch.ones(1).add_(1)
                    profiler.step()
            finally:
                fixture.doCleanups()
            self.assertIs(torch_profiler.ProfilerActivity.CPU, patched_cpu)
            self.assertIs(torch_profiler.ProfilerActivity.CUDA, patched_cuda)
        profiler.prof_if.analyse.assert_not_called()
        self.assertTrue(profiler.events())

    def test_npu_scheduled_callback_after_warmup_and_capture(self):
        wrapper = self.make_profiler()
        for step in range(7):
            with torch.profiler.record_function(f"denoising_step_{step}"):
                torch.ones(1).add_(1)
            wrapper.step_denoising_step()
            self.assertEqual(len(self.callbacks), int(step >= 5))
        names = {
            event.name
            for event in wrapper.profiler.events()
            if event.name.startswith("denoising_step_")
        }
        self.assertEqual(names, {f"denoising_step_{step}" for step in range(1, 6)})
        wrapper.step_denoising_step()
        wrapper.stop()  # Idempotent after the short window stops itself.
        self.assertTrue(wrapper.has_stopped)
        self.assertIsNone(self.profiler_utils.SGLDiffusionProfiler.get_instance())
        self.assertIs(self.callbacks[0], wrapper.profiler)
        self.apply_patches.assert_called_once()
        self.torch_npu._apply_all_patches.assert_not_called()
        self.npu_api.profile.assert_called_once()
        self.assertEqual(
            self.npu_api.profile.call_args.kwargs["activities"],
            [torch.profiler.ProfilerActivity.CPU, self.npu_api.ProfilerActivity.NPU],
        )
        self.npu_api.schedule.assert_called_once_with(
            skip_first=0, wait=0, warmup=1, active=5, repeat=1
        )
        self.torch_profile.assert_not_called()
        self.torch_schedule.assert_not_called()

    def test_npu_all_steps_capture_includes_first_step(self):
        wrapper = self.make_profiler(steps=-1)
        for step in range(40):
            with torch.profiler.record_function(f"denoising_step_{step}"):
                torch.ones(1).add_(1)
            wrapper.step_denoising_step()
            self.assertEqual(len(self.callbacks), int(step == 39))
        wrapper.stop()
        names = {
            event.name
            for event in wrapper.profiler.events()
            if event.name.startswith("denoising_step_")
        }
        self.assertEqual(names, {f"denoising_step_{step}" for step in range(40)})
        self.assertEqual(self.callbacks, [wrapper.profiler])
        self.npu_api.schedule.assert_called_once_with(
            skip_first=0, wait=0, warmup=0, active=40, repeat=1
        )

    def test_npu_full_profile_records_both_steps_without_schedule_warmup(self):
        wrapper = self.make_profiler(full=True)
        for step in range(2):
            with torch.profiler.record_function(f"denoising_step_{step}"):
                torch.ones(1).add_(1)
        wrapper.step_stage()
        wrapper.stop()
        names = {event.name for event in wrapper.profiler.events()}
        self.assertTrue({"denoising_step_0", "denoising_step_1"} <= names)
        self.assertEqual(self.callbacks, [wrapper.profiler])
        self.npu_api.profile.assert_called_once()
        self.npu_api.schedule.assert_not_called()
        self.torch_profile.assert_not_called()

    def test_daemon_worker_automatically_analyzes_on_stop(self):
        self.process.return_value.daemon = True
        for full in (False, True):
            with self.subTest(full=full):
                self.analyze.reset_mock()
                wrapper = self.make_profiler(full=full)
                if not full:
                    wrapper.step_denoising_step()
                torch.ones(1).add_(1)
                wrapper.stop()
                self.analyze.assert_called_once_with(wrapper.profiler.prof_if.prof_path)
                wrapper.stop()  # Request cleanup must not parse a second time.
                self.analyze.assert_called_once()
                self.npu_api.tensorboard_trace_handler.assert_called_with(
                    self.directory, analyse_flag=False
                )
                wrapper.profiler.prof_if.analyse.assert_not_called()

    def test_short_capture_submits_analysis_then_continues_generation(self):
        self.process.return_value.daemon = True
        wrapper = self.make_profiler()
        events = []

        def analyze(path):
            self.assertTrue(wrapper.has_stopped)
            self.assertEqual(path, wrapper.profiler.prof_if.prof_path)
            events.append("analysis")

        self.analyze.side_effect = analyze
        for step in range(8):
            torch.ones(1).add_(1)
            wrapper.step_denoising_step()
            if step < 7:
                self.analyze.assert_not_called()
        events.append("remaining generation")
        self.assertEqual(events, ["analysis", "remaining generation"])
        self.assertIsNone(self.profiler_utils.SGLDiffusionProfiler.get_instance())
        wrapper.stop()
        self.analyze.assert_called_once()

    def test_error_cleanup_skips_daemon_analysis_and_collectives(self):
        self.process.return_value.daemon = True
        self.parallel_initialized.return_value = True
        wrapper = self.make_profiler(full=True)
        with patch.object(torch.distributed, "all_gather_object") as gather:
            wrapper.stop_on_error()
        gather.assert_not_called()
        self.analyze.assert_not_called()
        self.assertTrue(wrapper.has_stopped)
        self.assertIsNone(self.profiler_utils.SGLDiffusionProfiler.get_instance())

    def test_cleanup_failure_is_logged_and_instance_is_cleared(self):
        self.process.return_value.daemon = True
        wrapper = self.make_profiler(full=True)
        native_stop = wrapper.profiler.stop

        def stop_then_fail():
            native_stop()
            raise RuntimeError("cleanup failed")

        with (
            patch.object(wrapper.profiler, "stop", side_effect=stop_then_fail),
            self.assertLogs(self.profiler_utils.logger, level="ERROR") as logs,
        ):
            wrapper.stop_on_error()
            wrapper.stop_on_error()
        self.assertIn("cleanup failed", "\n".join(logs.output))
        self.analyze.assert_not_called()
        self.assertTrue(wrapper.has_stopped)
        self.assertIsNone(self.profiler_utils.SGLDiffusionProfiler.get_instance())

    def test_non_npu_error_cleanup_preserves_rank_filtered_export(self):
        self.npu_platform.return_value = False
        for rank in (0, 1):
            with self.subTest(rank=rank):
                wrapper = self.profiler_utils.SGLDiffusionProfiler.__new__(
                    self.profiler_utils.SGLDiffusionProfiler
                )
                wrapper.rank = rank
                wrapper.has_stopped = False
                wrapper.profiler = SimpleNamespace(stop=Mock())
                wrapper._export_trace = Mock()
                wrapper.stop_on_error(dump_rank=0)
                wrapper.profiler.stop.assert_called_once()
                self.assertEqual(wrapper._export_trace.call_count, int(rank == 0))

    def test_non_npu_keeps_torch_profiler_and_chrome_export(self):
        self.npu_platform.return_value = False
        torch.profiler.profile = self.torch_profile
        torch.profiler.schedule = self.torch_schedule
        self.apply_patches.reset_mock()
        self.profiler_utils = self.load_profiler_module(npu=False)
        for full in (False, True):
            with self.subTest(full=full):
                wrapper = self.make_profiler(
                    full=full,
                    activities=["CPU"],
                    with_stack=False,
                    record_shapes=False,
                    is_host=full,
                )
                self.assertFalse(wrapper.with_stack)
                self.assertFalse(wrapper.record_shapes)
                if not full:
                    wrapper.step_denoising_step()
                torch.ones(1).add_(1)
                wrapper.stop()
                wrapper.stop()
                self.assertNotIsInstance(wrapper.profiler, FakeNPUProfile)
        self.apply_patches.assert_not_called()
        self.assertEqual(self.torch_profile.call_count, 2)
        self.torch_schedule.assert_called_once()
        self.npu_api.profile.assert_not_called()
        self.npu_api.schedule.assert_not_called()
        self.npu_api.tensorboard_trace_handler.assert_not_called()
        traces = list(Path(self.directory).glob("*.trace.json.gz"))
        self.assertEqual(
            {path.name for path in traces},
            {"request-False-rank-0.trace.json.gz", "request-True-host.trace.json.gz"},
        )
        self.assertTrue(all(path.stat().st_size > 0 for path in traces))


if __name__ == "__main__":
    unittest.main()
