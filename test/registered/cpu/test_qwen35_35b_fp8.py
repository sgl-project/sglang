"""Nightly accuracy + performance test for Qwen3.5-35B-A3B-FP8 on CPU.

35B MoE with 3B active params, FP8 weight quantization, TP=6 on Xeon.

Registry: nightly-test-cpu-intel suite"""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import CPU_BASE_ARGS
from sglang.test.test_utils import CustomTestCase
from sglang.test.xeon_nightly import run_xeon_nightly
from sglang.test.xeon_nightly_baselines import XEON_NIGHTLY_BASELINES

register_cpu_ci(est_time=3900, suite="nightly-test-cpu-intel")

# export SGLANG_DEEPSEEK_FP8A8=1
# build sgl-kernel using SGLANG_CPU_FP8_BRGEMM=1 on DMR
MODEL_PATH = "Qwen/Qwen3.5-35B-A3B-FP8"
BASELINE = XEON_NIGHTLY_BASELINES[MODEL_PATH]

BASE_ARGS = CPU_BASE_ARGS


class TestQwen35_35BFP8Xeon(CustomTestCase):
    """Qwen3.5-35B-A3B-FP8 on Xeon."""

    def test_qwen35_35b_fp8(self):
        result = run_xeon_nightly(
            MODEL_PATH,
            test_name="Qwen3.5-35B-A3B-FP8 (Xeon)",
            baseline=BASELINE,
            extra_args=BASE_ARGS,
            tp_size=6,
            api="completion",
        )
        self.assertTrue(result["all_passed"], f"Test failed: {result}")


if __name__ == "__main__":
    unittest.main()
