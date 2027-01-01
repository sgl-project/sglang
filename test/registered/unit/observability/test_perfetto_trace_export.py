"""Unit tests for native Perfetto (.pftrace) trace export selection."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.observability.profile_utils import (
    TRACE_FORMAT_CHROME,
    TRACE_FORMAT_PERFETTO,
    _ProfilerBase,
    ensure_trace_format_supported,
    export_torch_profiler_trace,
    resolve_trace_format,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _ChromeOnlyProfiler:
    def __init__(self):
        self.chrome_paths = []

    def export_chrome_trace(self, path: str) -> None:
        self.chrome_paths.append(path)


class _PerfettoCapableProfiler(_ChromeOnlyProfiler):
    def __init__(self):
        super().__init__()
        self.perfetto_paths = []

    def export_perfetto_trace(self, path: str) -> None:
        self.perfetto_paths.append(path)


class TestPerfettoTraceExport(CustomTestCase):
    def test_resolve_trace_format_defaults_and_env(self):
        with envs.SGLANG_PROFILE_FORMAT.override("chrome"):
            self.assertEqual(resolve_trace_format(), TRACE_FORMAT_CHROME)
            self.assertEqual(resolve_trace_format("Perfetto"), TRACE_FORMAT_PERFETTO)

        with envs.SGLANG_PROFILE_FORMAT.override("perfetto"):
            self.assertEqual(resolve_trace_format(), TRACE_FORMAT_PERFETTO)
            self.assertEqual(resolve_trace_format("chrome"), TRACE_FORMAT_CHROME)

        with self.assertRaises(ValueError):
            resolve_trace_format("invalid_fmt")

    def test_export_torch_profiler_trace_routes_by_format(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prof = _PerfettoCapableProfiler()
            chrome_out = export_torch_profiler_trace(
                prof, tmpdir, "run-TP-0", TRACE_FORMAT_CHROME
            )
            self.assertEqual(chrome_out, os.path.join(tmpdir, "run-TP-0.trace.json.gz"))
            self.assertEqual(prof.chrome_paths, [chrome_out])
            self.assertEqual(prof.perfetto_paths, [])

            perfetto_out = export_torch_profiler_trace(
                prof, tmpdir, "run-TP-0", TRACE_FORMAT_PERFETTO
            )
            self.assertEqual(perfetto_out, os.path.join(tmpdir, "run-TP-0.pftrace"))
            self.assertEqual(prof.perfetto_paths, [perfetto_out])

    def test_perfetto_format_rejects_old_pytorch_without_export_perfetto_trace(
        self,
    ):
        legacy_prof = _ChromeOnlyProfiler()
        with self.assertRaisesRegex(RuntimeError, "export_perfetto_trace"):
            ensure_trace_format_supported(TRACE_FORMAT_PERFETTO, legacy_prof)

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(RuntimeError, "export_perfetto_trace"):
                export_torch_profiler_trace(
                    legacy_prof, tmpdir, "run-TP-0", TRACE_FORMAT_PERFETTO
                )

    def test_default_torch_check_uses_profile_class(self):
        fake_cls = SimpleNamespace(export_perfetto_trace=lambda self, p: None)
        with mock.patch("torch.profiler.profile", fake_cls):
            ensure_trace_format_supported(
                TRACE_FORMAT_PERFETTO, activities=["CPU", "GPU"]
            )
            with self.assertRaisesRegex(ValueError, "NPU"):
                ensure_trace_format_supported(
                    TRACE_FORMAT_PERFETTO,
                    activities=["CPU"],
                    is_npu_backend=True,
                )
            with self.assertRaisesRegex(ValueError, "RPD"):
                ensure_trace_format_supported(
                    TRACE_FORMAT_PERFETTO, activities=["CPU", "RPD"]
                )
            with self.assertRaisesRegex(ValueError, "torch.profiler activity"):
                ensure_trace_format_supported(TRACE_FORMAT_PERFETTO, activities=["MEM"])

    def test_profiler_v2_create_accepts_mixed_non_torch_activities(self):
        prof_list = _ProfilerBase.create(
            activities=["CPU", "MEM", "CUDA_PROFILER"],
            with_stack=False,
            record_shapes=False,
            trace_format=TRACE_FORMAT_PERFETTO,
            output_dir="/tmp",
            output_prefix="",
            output_suffix="",
            profile_id="v2test",
            cpu_group=None,
            first_rank_in_node=True,
        )
        self.assertEqual(len(prof_list.inners), 3)

    def test_scheduler_profiler_manager_perfetto_export_and_merge(self):
        from sglang.srt.managers.scheduler_components.profiler_manager import (
            SchedulerProfilerManager,
        )

        # Minimal valid TracePacket (8 bytes) with machine_id=0x1111 and ClockSnapshot
        preamble = b"\x0a\x08\x90\x06\x91\x22\x32\x02\x10\x06"

        class _FakeTorchProfiler:
            def __init__(self, **kwargs):
                self.exported_perfetto = []

            def start(self):
                pass

            def stop(self):
                pass

            def export_perfetto_trace(self, path: str):
                self.exported_perfetto.append(path)
                with open(path, "wb") as f:
                    f.write(preamble)

        fake_group = SimpleNamespace(cpu_group="cpu_grp")
        fake_parallel = SimpleNamespace(
            tp_rank=0,
            num_dp_ranks=1,
            dp_rank=0,
            pp_size=1,
            pp_rank=0,
            moe_ep_size=1,
            moe_ep_rank=0,
        )
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch(
                "sglang.srt.managers.scheduler_components.profiler_manager.get_dp_tp_group",
                return_value=fake_group,
            ),
            mock.patch(
                "sglang.srt.managers.scheduler_components.profiler_manager.get_parallel",
                return_value=fake_parallel,
            ),
            mock.patch("torch.profiler.profile", _FakeTorchProfiler),
            mock.patch("torch.distributed.barrier"),
        ):
            mgr = SchedulerProfilerManager(get_forward_ct=lambda: 0)
            init_out = mgr._init_profile(
                output_dir=tmpdir,
                start_step=None,
                num_steps=None,
                activities=["CPU", "GPU"],
                with_stack=False,
                record_shapes=False,
                profile_by_stage=False,
                profile_id="prof42",
                merge_profiles=True,
                profile_prefix="sgl",
                trace_format="perfetto",
            )
            self.assertTrue(init_out.success, init_out.message)
            start_out = mgr._start_profile()
            self.assertTrue(start_out.success)
            stop_out = mgr._stop_profile()
            self.assertTrue(stop_out.success, stop_out.message)
            self.assertTrue(
                os.path.exists(os.path.join(tmpdir, "sgl-prof42-TP-0.pftrace"))
            )
            self.assertTrue(
                os.path.exists(os.path.join(tmpdir, "merged-prof42.pftrace.tar"))
            )
            self.assertIn("merged-prof42.pftrace.tar", stop_out.message)


if __name__ == "__main__":
    unittest.main()
