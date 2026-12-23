"""Nightly accuracy + performance test for Llama-3.1-8B-Instruct on CPU.

Dense 8B instruction model, TP=6 on Xeon.

Registry: nightly-test-cpu-intel suite"""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import CPU_BASE_ARGS
from sglang.test.test_utils import CustomTestCase
from sglang.test.xeon_nightly import run_xeon_nightly
from sglang.test.xeon_nightly_baselines import XEON_NIGHTLY_BASELINES

register_cpu_ci(est_time=900, suite="nightly-test-cpu-intel")

MODEL_PATH = "meta-llama/Llama-3.1-8B-Instruct"
BASELINE = XEON_NIGHTLY_BASELINES[MODEL_PATH]

BASE_ARGS = CPU_BASE_ARGS


class TestLlama31_8BXeon(CustomTestCase):
    """Meta Llama-3.1-8B-Instruct on Xeon."""

    def test_llama31_8b(self):
        result = run_xeon_nightly(
            MODEL_PATH,
            test_name="Llama-3.1-8B-Instruct (Xeon)",
            baseline=BASELINE,
            extra_args=BASE_ARGS,
            tp_size=6,
            api="completion",
        )
        self.assertTrue(result["all_passed"], f"Test failed: {result}")


if __name__ == "__main__":
    unittest.main()
