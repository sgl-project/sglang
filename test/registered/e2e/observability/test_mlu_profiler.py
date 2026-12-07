"""Check single-device MLU profiler start/stop and trace export."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from sglang.srt.observability.profile_utils import create_serving_profile
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=30, suite="extra-test-1-mlu")


class TestMLUProfiler(CustomTestCase):
    def test_start_and_stop_profile(self):
        with (
            tempfile.TemporaryDirectory() as output,
            get_parallel().override(
                tp_rank=0, num_dp_ranks=1, pp_size=1, moe_ep_size=1
            ),
            mock.patch.object(torch.distributed, "barrier"),
        ):
            profiler = create_serving_profile(
                activities=["MLU"],
                with_stack=False,
                record_shapes=False,
                output_dir=output,
                output_prefix="",
                output_suffix="",
                profile_id="mlu-profile",
                cpu_group=None,
                first_rank_in_node=True,
            )
            inputs = torch.ones(16, device="mlu")
            profiler.start()
            try:
                self.assertIn(
                    torch.profiler.ProfilerActivity.MLU,
                    profiler.inners[0].torch_profiler.activities,
                )
                inputs.square()
                torch.mlu.synchronize()
            finally:
                profiler.stop()

            self.assertTrue((Path(output) / "mlu-profile-TP-0.trace.json.gz").is_file())


if __name__ == "__main__":
    unittest.main()
