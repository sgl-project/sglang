"""Nightly accuracy + performance test for Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 on CPU.

35B language model, TP=1 on Xeon.

Registry: nightly-test-cpu-intel suite
"""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import CPU_BASE_ARGS
from sglang.test.test_utils import CustomTestCase
from sglang.test.xeon_nightly import run_xeon_nightly
from sglang.test.xeon_nightly_baselines import XEON_NIGHTLY_BASELINES

# Estimated from the complete GPTQ performance and GSM8K run.
register_cpu_ci(est_time=4200, suite="nightly-test-cpu-intel")

MODEL_PATH = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
BASELINE = XEON_NIGHTLY_BASELINES[MODEL_PATH]

BASE_ARGS = CPU_BASE_ARGS


class TestQwen35_35BXeon(CustomTestCase):
    """Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 on Xeon."""

    def test_qwen_35_35b_a3b_gptq_int4(self):
        result = run_xeon_nightly(
            MODEL_PATH,
            test_name="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 (Xeon)",
            baseline=BASELINE,
            extra_args=BASE_ARGS,
            tp_size=1,
            api="completion",
        )
        self.assertTrue(result["all_passed"], f"Test failed: {result}")


if __name__ == "__main__":
    unittest.main()
