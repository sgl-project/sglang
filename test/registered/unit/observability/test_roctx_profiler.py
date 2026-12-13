"""Unit tests for ROCm rocprofiler-sdk ROCTx profiler control (`roctxProfilerResume`/`Pause`)."""

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.observability import roctx_profiler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeRoctxLib:
    def __init__(
        self,
        *,
        has_pause_resume: bool = True,
        resume_rc: int = 0,
        pause_rc: int = 0,
        event_log: list | None = None,
    ):
        self.calls = [] if event_log is None else event_log
        if has_pause_resume:
            self.roctxProfilerResume = self._make_fn("resume", resume_rc)
            self.roctxProfilerPause = self._make_fn("pause", pause_rc)

    def _make_fn(self, name, rc):
        def _fn(tid):
            self.calls.append((name, tid))
            return rc

        _fn.argtypes = None
        _fn.restype = None
        return _fn


class _FakeModelRunner:
    def __init__(self, events: list):
        self.events = events
        self.decode_step = 0

    def max_batch_size(self, input_len, output_len):
        return 1024

    def clear(self):
        pass

    def synchronize(self):
        pass

    def extend(self, reqs):
        self.events.append(("prefill", 0))
        return [0], None, "batch"

    def decode(self, next_token_ids, batch):
        step = self.decode_step
        self.decode_step += 1
        self.events.append(("decode", step))
        return next_token_ids, None

    def cleanup(self, batch):
        pass


class TestRoctxProfiler(CustomTestCase):
    def setUp(self):
        roctx_profiler._load_roctx_lib.cache_clear()

    def tearDown(self):
        roctx_profiler._load_roctx_lib.cache_clear()

    def test_load_roctx_skips_incomplete_libs_binds_signature_and_raises_on_error(self):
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
            roctx_profiler.roctx_profiler_resume(0)
            roctx_profiler.roctx_profiler_pause(0)

        self.assertEqual(sdk_lib.calls, [("resume", 0), ("pause", 0)])
        self.assertEqual(sdk_lib.roctxProfilerResume.argtypes, [ctypes.c_uint64])
        self.assertEqual(sdk_lib.roctxProfilerResume.restype, ctypes.c_int)
        self.assertEqual(sdk_lib.roctxProfilerPause.argtypes, [ctypes.c_uint64])
        self.assertEqual(sdk_lib.roctxProfilerPause.restype, ctypes.c_int)

        roctx_profiler._load_roctx_lib.cache_clear()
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

        bad_lib = _FakeRoctxLib(resume_rc=1, pause_rc=2)
        with patch.object(roctx_profiler, "_load_roctx_lib", return_value=bad_lib):
            with self.assertRaisesRegex(RuntimeError, "status 1"):
                roctx_profiler.roctx_profiler_resume(0)
            with self.assertRaisesRegex(RuntimeError, "status 2"):
                roctx_profiler.roctx_profiler_pause(0)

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

    def test_model_batch_decode_one_step_boundary_and_multi_rank_control(self):
        from sglang.benchmark import model_batch

        events: list = []
        fake_lib = _FakeRoctxLib(event_log=events)
        runner = _FakeModelRunner(events)
        messages: list[str] = []

        with (
            patch.object(model_batch, "use_mlx", return_value=False),
            patch.object(roctx_profiler, "_load_roctx_lib", return_value=fake_lib),
        ):
            model_batch.latency_test_run_once(
                run_name="test",
                model_runner=runner,
                rank_print=messages.append,
                reqs=[object()],
                batch_size=1,
                input_len=4,
                output_len=16,
                log_decode_step=0,
                profile=True,
                profile_record_shapes=False,
                profile_activities=("ROCPROF",),
                profile_prefix="",
                profile_stage="decode",
                tp_rank=0,
                profile_start_step=8,
                profile_steps=1,
            )

        # Decode step 8 is bracketed by resume/pause; steps 9..14 run outside capture.
        resume_idx = events.index(("resume", 0))
        pause_idx = events.index(("pause", 0))
        self.assertEqual(
            events[resume_idx - 1 : pause_idx + 2],
            [
                ("decode", 7),
                ("resume", 0),
                ("decode", 8),
                ("pause", 0),
                ("decode", 9),
            ],
        )
        self.assertEqual(events.count(("resume", 0)), 1)
        self.assertEqual(events.count(("pause", 0)), 1)

        # When profile_end exceeds output_len - 1, post-loop guard still pauses capture.
        tail_events: list = []
        tail_lib = _FakeRoctxLib(event_log=tail_events)
        with (
            patch.object(model_batch, "use_mlx", return_value=False),
            patch.object(roctx_profiler, "_load_roctx_lib", return_value=tail_lib),
        ):
            model_batch.latency_test_run_once(
                run_name="tail",
                model_runner=_FakeModelRunner(tail_events),
                rank_print=lambda *args, **kwargs: None,
                reqs=[object()],
                batch_size=1,
                input_len=4,
                output_len=10,
                log_decode_step=0,
                profile=True,
                profile_record_shapes=False,
                profile_activities=("ROCPROF",),
                profile_prefix="",
                profile_stage="decode",
                tp_rank=0,
                profile_start_step=8,
                profile_steps=5,
            )
        self.assertEqual(tail_events[-3:], [("resume", 0), ("decode", 8), ("pause", 0)])

        # Failed resume returns None and stop_profile does not pause or claim completion.
        fail_lib = _FakeRoctxLib(resume_rc=1)
        fail_messages: list[str] = []
        with (
            patch.object(model_batch, "use_mlx", return_value=False),
            patch.object(roctx_profiler, "_load_roctx_lib", return_value=fail_lib),
        ):
            prof = model_batch.start_profile(
                ("ROCPROF",), rank_print=fail_messages.append
            )
            self.assertIsNone(prof)
            model_batch.stop_profile(
                prof,
                ("ROCPROF",),
                rank_print=fail_messages.append,
                save_trace=True,
                stage="decode",
            )
        self.assertEqual(fail_lib.calls, [("resume", 0)])
        self.assertFalse(any("completed" in m for m in fail_messages))

        # Non-zero TP ranks participate for process-scoped ROCTx but not torch/CUDA-only profiling.
        with patch.object(roctx_profiler, "is_hip", return_value=True):
            self.assertTrue(model_batch._should_profile_rank(True, ("ROCPROF",), 1))
            self.assertTrue(
                model_batch._should_profile_rank(True, ("CUDA_PROFILER",), 1)
            )
            self.assertFalse(model_batch._should_profile_rank(True, ("CPU", "GPU"), 1))
        with patch.object(roctx_profiler, "is_hip", return_value=False):
            self.assertFalse(
                model_batch._should_profile_rank(True, ("CUDA_PROFILER",), 1)
            )

    def test_v2_profile_manager_validates_upfront_and_brackets_one_step_without_dup(
        self,
    ):
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.observability import profile_utils

        fake_device = SimpleNamespace(gpu_id=1, base_gpu_id=0)
        with patch.object(profile_utils, "get_device", return_value=fake_device):
            manager = profile_utils.ProfileManager(cpu_group=None)

        # Missing ROCTx fails immediately at configure() and leaves no pending trigger.
        with (
            patch.object(
                roctx_profiler,
                "_roctx_library_candidates",
                return_value=["missing.so"],
            ),
            patch.object(roctx_profiler.ctypes, "CDLL", side_effect=OSError("missing")),
        ):
            res = manager.configure(
                output_dir="/tmp",
                start_step=None,
                num_steps=1,
                activities=["ROCPROF"],
                with_stack=False,
                record_shapes=False,
                profile_by_stage=True,
                profile_id="test",
                merge_profiles=False,
                profile_prefix="",
            )
        self.assertFalse(res.success)
        self.assertIn("roctxProfilerResume/roctxProfilerPause", res.message)
        manager.step(ForwardMode.DECODE)  # safe no-op

        # On HIP, ["CUDA_PROFILER", "ROCPROF"] invokes ROCTx exactly once per boundary.
        fake_lib = _FakeRoctxLib()
        with (
            patch.object(profile_utils, "is_hip", return_value=True),
            patch.object(roctx_profiler, "is_hip", return_value=True),
            patch.object(roctx_profiler, "_load_roctx_lib", return_value=fake_lib),
        ):
            res = manager.configure(
                output_dir="/tmp",
                start_step=None,
                num_steps=1,
                activities=["CUDA_PROFILER", "ROCPROF"],
                with_stack=False,
                record_shapes=False,
                profile_by_stage=True,
                profile_id="test",
                merge_profiles=False,
                profile_prefix="",
                profile_stages=["decode"],
            )
            self.assertTrue(res.success)
            manager.step(ForwardMode.DECODE)  # starts
            self.assertEqual(fake_lib.calls, [("resume", 0)])
            manager.step(ForwardMode.DECODE)  # counts 1 step (still inside region)
            self.assertEqual(fake_lib.calls, [("resume", 0)])
            manager.step(ForwardMode.DECODE)  # exceeds num_steps=1 -> pauses
            self.assertEqual(fake_lib.calls, [("resume", 0), ("pause", 0)])

    def test_scheduler_profiler_manager_error_propagation_and_group_agreement(self):
        from sglang.srt.managers.io_struct import ProfileReq, ProfileReqType
        from sglang.srt.managers.scheduler_components import profiler_manager

        fake_group = SimpleNamespace(cpu_group=None)
        fake_device = SimpleNamespace(gpu_id=0, base_gpu_id=0)

        with (
            patch.object(
                profiler_manager.envs.SGLANG_PROFILE_V2, "get", return_value=False
            ),
            patch.object(profiler_manager, "get_dp_tp_group", return_value=fake_group),
            patch.object(profiler_manager, "get_device", return_value=fake_device),
            profiler_manager.get_parallel().override(pp_size=1),
        ):
            mgr = profiler_manager.SchedulerProfilerManager(get_forward_ct=lambda: 0)

            # 1. Deferred start_step with missing ROCTx fails upfront without arming state.
            with (
                patch.object(
                    roctx_profiler,
                    "_roctx_library_candidates",
                    return_value=["missing.so"],
                ),
                patch.object(
                    roctx_profiler.ctypes, "CDLL", side_effect=OSError("missing")
                ),
            ):
                res = mgr._profile(
                    ProfileReq(
                        req_type=ProfileReqType.START_PROFILE,
                        output_dir="/tmp",
                        start_step=3,
                        num_steps=2,
                        activities=["ROCPROF"],
                        profile_id="p1",
                    )
                )
            self.assertFalse(res.success)
            self.assertIsNone(mgr.profiler_start_forward_ct)
            self.assertFalse(mgr.profile_in_progress)

            # 2. Combined ["MEM", "ROCPROF"] with failing resume never enables memory history.
            bad_resume_lib = _FakeRoctxLib(resume_rc=1)
            with (
                patch.object(
                    roctx_profiler, "_load_roctx_lib", return_value=bad_resume_lib
                ),
                patch.object(
                    profiler_manager.torch.cuda.memory, "_record_memory_history"
                ) as mock_mem,
            ):
                res = mgr._profile(
                    ProfileReq(
                        req_type=ProfileReqType.START_PROFILE,
                        output_dir="/tmp",
                        activities=["MEM", "ROCPROF"],
                        profile_id="p2",
                    )
                )
            self.assertFalse(res.success)
            self.assertIn("status 1", res.message)
            mock_mem.assert_not_called()
            self.assertFalse(mgr.profile_in_progress)

            # 3. Peer rank failure in ["CPU", "ROCPROF"] unwinds local ROCTx and skips torch.profiler.
            ok_lib = _FakeRoctxLib()
            with (
                patch.object(roctx_profiler, "_load_roctx_lib", return_value=ok_lib),
                patch.object(
                    profiler_manager,
                    "gather_group_error",
                    return_value="peer rank failed",
                ),
                patch.object(
                    profiler_manager.torch.profiler, "profile"
                ) as mock_torch_prof,
            ):
                res = mgr._profile(
                    ProfileReq(
                        req_type=ProfileReqType.START_PROFILE,
                        output_dir="/tmp",
                        activities=["CPU", "ROCPROF"],
                        profile_id="p3",
                    )
                )
            self.assertFalse(res.success)
            self.assertEqual(res.message, "peer rank failed")
            self.assertEqual(ok_lib.calls, [("resume", 0), ("pause", 0)])
            mock_torch_prof.assert_not_called()
            self.assertFalse(mgr.profile_in_progress)

            # 4. Non-zero pause rc on /stop_profile still clears state and reports failure.
            bad_pause_lib = _FakeRoctxLib(resume_rc=0, pause_rc=3)
            with patch.object(
                roctx_profiler, "_load_roctx_lib", return_value=bad_pause_lib
            ):
                start_res = mgr._profile(
                    ProfileReq(
                        req_type=ProfileReqType.START_PROFILE,
                        output_dir="/tmp",
                        activities=["ROCPROF"],
                        profile_id="p4",
                    )
                )
                self.assertTrue(start_res.success)
                self.assertTrue(mgr.profile_in_progress)

                stop_res = mgr._profile(
                    ProfileReq(req_type=ProfileReqType.STOP_PROFILE)
                )
            self.assertFalse(stop_res.success)
            self.assertIn("status 3", stop_res.message)
            self.assertFalse(mgr.profile_in_progress)
            self.assertIsNone(mgr._native_profiler_active)

            # A peer can fail Torch startup after both ranks have resumed ROCTx.
            ok_lib.calls.clear()
            with (
                patch.object(roctx_profiler, "_load_roctx_lib", return_value=ok_lib),
                patch.object(
                    profiler_manager,
                    "gather_group_error",
                    side_effect=[None, "peer Torch startup failed"],
                ),
                patch.object(
                    profiler_manager.torch.profiler, "profile"
                ) as mock_torch_prof,
                patch.object(profiler_manager.torch.distributed, "barrier") as barrier,
            ):
                res = mgr._profile(
                    ProfileReq(
                        req_type=ProfileReqType.START_PROFILE,
                        output_dir="/tmp",
                        activities=["CPU", "ROCPROF"],
                        profile_id="p5",
                    )
                )
            self.assertFalse(res.success)
            self.assertEqual(res.message, "peer Torch startup failed")
            self.assertEqual(ok_lib.calls, [("resume", 0), ("pause", 0)])
            mock_torch_prof.return_value.stop.assert_called_once()
            mock_torch_prof.return_value.export_chrome_trace.assert_not_called()
            barrier.assert_not_called()
            self.assertFalse(mgr.profile_in_progress)
            self.assertIsNone(mgr.torch_profiler)

            # Stage 0 must reject ROCTx even when its local library is available.
            with (
                profiler_manager.get_parallel().override(pp_size=2),
                patch.object(roctx_profiler, "is_hip", return_value=True),
                patch.object(roctx_profiler, "_load_roctx_lib", return_value=ok_lib),
            ):
                for activity in ("ROCPROF", "CUDA_PROFILER"):
                    with self.subTest(activity=activity):
                        res = mgr._profile(
                            ProfileReq(
                                req_type=ProfileReqType.START_PROFILE,
                                output_dir="/tmp",
                                start_step=3,
                                num_steps=2,
                                activities=[activity],
                                profile_id="p6",
                            )
                        )
                        self.assertFalse(res.success)
                        self.assertIn("pipeline parallel size 1", res.message)
                        self.assertIsNone(mgr.profiler_start_forward_ct)
            self.assertFalse(mgr.profile_in_progress)


if __name__ == "__main__":
    unittest.main()
