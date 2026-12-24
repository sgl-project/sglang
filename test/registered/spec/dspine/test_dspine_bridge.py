# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.dspine_test_utils import (
    check_fused_bridge_against_eager,
    check_refinement_with_nearly_cancelled_residual,
)

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


class TestDSpineFusedBridge(unittest.TestCase):
    def test_cancellation_repair_and_graph_replay(self):
        check_refinement_with_nearly_cancelled_residual(self, "cuda")

    def test_fused_eager_and_graph_replay(self):
        check_fused_bridge_against_eager(self, "cuda")


if __name__ == "__main__":
    unittest.main()
