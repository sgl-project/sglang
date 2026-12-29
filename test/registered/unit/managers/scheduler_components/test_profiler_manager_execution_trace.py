"""A profile started with ``record_execution_trace`` writes a parseable
``*.et.json`` next to its chrome trace, and a failed torch profiler start
releases torch's single process-global ExecutionTraceObserver so the next
profile's execution trace is still written. (While an observer stays
registered, torch silently ignores the next registration and never writes
its file.)"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import ProfileReq, ProfileReqType  # noqa: E402
from sglang.srt.managers.scheduler_components import profiler_manager  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _start_req(output_dir: str, profile_id: str) -> ProfileReq:
    return ProfileReq(
        req_type=ProfileReqType.START_PROFILE,
        output_dir=output_dir,
        activities=["CPU"],
        profile_id=profile_id,
        record_execution_trace=True,
    )


class TestProfilerManagerExecutionTrace(CustomTestCase):
    def setUp(self):
        self.output_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(
            patch.object(
                profiler_manager.envs.SGLANG_PROFILE_V2, "get", return_value=False
            )
        )
        self.enterContext(
            patch.object(
                profiler_manager,
                "get_dp_tp_group",
                return_value=SimpleNamespace(cpu_group=None),
            )
        )
        self.enterContext(
            patch.object(
                profiler_manager,
                "get_device",
                return_value=SimpleNamespace(gpu_id=0, base_gpu_id=0),
            )
        )
        # A single rank: the stop barrier has no process group to wait on.
        self.enterContext(
            profiler_manager.get_parallel().override(
                tp_rank=0, pp_size=1, num_dp_ranks=1, moe_ep_size=1
            )
        )
        self.enterContext(patch.object(profiler_manager.torch.distributed, "barrier"))
        self.manager = profiler_manager.SchedulerProfilerManager(
            get_forward_ct=lambda: 0
        )

    def _profile_once(self, profile_id: str) -> list:
        """Start, run one op, stop; return the execution trace's nodes."""
        res = self.manager._profile(_start_req(self.output_dir, profile_id))
        self.assertTrue(res.success, res.message)
        torch.ones(4) @ torch.ones(4, 4)
        res = self.manager._profile(ProfileReq(req_type=ProfileReqType.STOP_PROFILE))
        self.assertTrue(res.success, res.message)
        with open(Path(self.output_dir, f"{profile_id}-TP-0.et.json")) as f:
            return json.load(f)["nodes"]

    def test_execution_trace_written_next_to_chrome_trace(self):
        self.assertTrue(self._profile_once("p1"), "execution trace has no nodes")
        self.assertTrue(Path(self.output_dir, "p1-TP-0.trace.json.gz").exists())
        self.assertIsNone(self.manager._et_observer)

    def test_failed_start_releases_observer_for_next_profile(self):
        with patch.object(
            profiler_manager.torch.profiler, "profile", side_effect=RuntimeError("boom")
        ):
            res = self.manager._profile(_start_req(self.output_dir, "failed"))
        self.assertFalse(res.success)
        self.assertIn("boom", res.message)
        self.assertFalse(self.manager.profile_in_progress)
        self.assertIsNone(self.manager._et_observer)

        self.assertTrue(self._profile_once("p2"), "execution trace has no nodes")

    def test_v2_rejects_execution_trace_instead_of_ignoring_it(self):
        with (
            patch.object(
                profiler_manager.envs.SGLANG_PROFILE_V2, "get", return_value=True
            ),
            patch.object(profiler_manager, "ProfileManager", MagicMock()),
        ):
            manager = profiler_manager.SchedulerProfilerManager(
                get_forward_ct=lambda: 0
            )
            res = manager._profile(_start_req(self.output_dir, "v2"))
        self.assertFalse(res.success)
        self.assertIn("SGLANG_PROFILE_V2", res.message)
        self.assertEqual(list(Path(self.output_dir).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
