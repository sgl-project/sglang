"""Nightly accuracy + performance test for DeepSeek-Coder-V2-Lite-Instruct on CPU.

16B MoE coder model (2.4B active params), TP=6 on Xeon.

Registry: nightly-test-cpu-intel suite
"""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import CPU_BASE_ARGS
from sglang.test.test_utils import CustomTestCase
from sglang.test.xeon_nightly import run_xeon_nightly
from sglang.test.xeon_nightly_baselines import XEON_NIGHTLY_BASELINES

register_cpu_ci(est_time=1200, suite="nightly-test-cpu-intel")

MODEL_PATH = "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct"
BASELINE = XEON_NIGHTLY_BASELINES[MODEL_PATH]

BASE_ARGS = CPU_BASE_ARGS


class TestDeepSeekCoderV2LiteXeon(CustomTestCase):
    """DeepSeek-Coder-V2-Lite-Instruct on Xeon."""

    def test_deepseek_coder_v2_lite(self):
        result = run_xeon_nightly(
            MODEL_PATH,
            test_name="DeepSeek-Coder-V2-Lite-Instruct (Xeon)",
            baseline=BASELINE,
            extra_args=BASE_ARGS,
            tp_size=6,
            api="completion",
        )
        self.assertTrue(result["all_passed"], f"Test failed: {result}")


if __name__ == "__main__":
    unittest.main()
