# SPDX-License-Identifier: Apache-2.0
"""A diffusion profile with ``record_execution_trace`` writes a parseable
``*.et.json`` beside its chrome trace on both the full-stage and the scheduled
(denoising-only) paths, and a failed start releases torch's single
process-global ExecutionTraceObserver so the next profile's execution trace is
still written. (While an observer stays registered, torch silently ignores the
next registration and never writes its file.)"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.observability import profiler as profiler_module
from sglang.test.test_utils import CustomTestCase


class TestDiffusionProfilerExecutionTrace(CustomTestCase):
    def setUp(self):
        self.log_dir = self.enterContext(tempfile.TemporaryDirectory())
        for name in ("is_npu", "is_cuda_alike", "is_mps"):
            self.enterContext(
                patch.object(profiler_module.current_platform, name, return_value=False)
            )
        self.addCleanup(
            setattr, profiler_module.SGLDiffusionProfiler, "_instance", None
        )

    def _profiler(self, request_id: str, **kwargs):
        return profiler_module.SGLDiffusionProfiler(
            request_id=request_id,
            rank=0,
            log_dir=self.log_dir,
            record_execution_trace=True,
            **kwargs,
        )

    def _et_nodes(self, request_id: str) -> list:
        with open(Path(self.log_dir, f"{request_id}-rank-0.et.json")) as f:
            return json.load(f)["nodes"]

    def test_full_and_scheduled_profiles_write_an_execution_trace(self):
        full = self._profiler("full", full_profile=True)
        torch.ones(4) @ torch.ones(4, 4)
        full.step_stage()
        full.stop()
        self.assertTrue(Path(self.log_dir, "full-rank-0.trace.json.gz").exists())
        self.assertTrue(self._et_nodes("full"), "execution trace has no nodes")

        scheduled = self._profiler("sched", num_steps=1, num_inference_steps=2)
        for _ in range(2):
            torch.ones(4) @ torch.ones(4, 4)
            scheduled.step_denoising_step()
        scheduled.stop()
        self.assertTrue(self._et_nodes("sched"), "execution trace has no nodes")

    def test_failed_start_releases_observer_for_next_profile(self):
        with (
            patch.object(
                torch.profiler.profile, "start", side_effect=RuntimeError("boom")
            ),
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            self._profiler("failed", full_profile=True)

        after = self._profiler("after", full_profile=True)
        torch.ones(4) @ torch.ones(4, 4)
        after.stop()
        self.assertTrue(self._et_nodes("after"), "execution trace has no nodes")


if __name__ == "__main__":
    unittest.main()
