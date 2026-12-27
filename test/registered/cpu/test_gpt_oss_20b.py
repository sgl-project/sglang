"""Nightly accuracy + performance test for openai/gpt-oss-20b on CPU.

20B language model, TP=3 on Xeon.

Registry: nightly-test-cpu-intel suite
"""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import CPU_BASE_ARGS
from sglang.test.test_utils import CustomTestCase
from sglang.test.xeon_nightly import run_xeon_nightly
from sglang.test.xeon_nightly_baselines import XEON_NIGHTLY_BASELINES

# Estimated from a complete run including the automatic retry.
register_cpu_ci(est_time=9900, suite="nightly-test-cpu-intel")

MODEL_PATH = "openai/gpt-oss-20b"
BASELINE = XEON_NIGHTLY_BASELINES[MODEL_PATH]

BASE_ARGS = CPU_BASE_ARGS


class TestGPTOSS20BXeon(CustomTestCase):
    """GPT-OSS-20B on Xeon."""

    def test_gpt_oss_20b(self):
        result = run_xeon_nightly(
            MODEL_PATH,
            test_name="GPT-OSS-20B (Xeon)",
            baseline=BASELINE,
            extra_args=BASE_ARGS,
            tp_size=3,
            api="chat",
        )
        self.assertTrue(result["all_passed"], f"Test failed: {result}")


if __name__ == "__main__":
    unittest.main()
