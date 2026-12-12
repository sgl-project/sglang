"""Exercise the shared score lifecycle with actual expert partitioning."""

import unittest

import test_generate as _generate

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="extra-a", runner_config="2-gpu-large")


class TestActivationMonitorGenerateEP(_generate.TestActivationMonitorGenerate):
    engine_options = {
        **_generate.TestActivationMonitorGenerate.engine_options,
        "tp_size": 2,
        "ep_size": 2,
    }


if __name__ == "__main__":
    unittest.main()
