"""Nemotron-Labs-Diffusion served autoregressively (no --dllm-algorithm).

The NemotronFastDiffuser run of the same checks is per-commit in
test_nemotron_labs_diffusion.py; this one is the ordinary causal decode path.
"""

import unittest

# Module import, not the classes; unittest would collect an imported test class
# and run the per-commit diffusion tests here too.
import test_nemotron_labs_diffusion as served

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=90, stage="extra-a", runner_config="1-gpu-large")
register_amd_ci(est_time=90, stage="extra-a", runner_config="1-gpu-large-amd")


class TestNemotronLabsDiffusionAutoregressive(
    served.NemotronLabsDiffusionServingMixin, CustomTestCase
):
    algorithm = None


if __name__ == "__main__":
    unittest.main()
