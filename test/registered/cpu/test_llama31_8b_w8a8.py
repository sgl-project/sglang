"""Nightly accuracy + performance test for RedHatAI Llama-3.1-8B-Instruct w8a8 on CPU.

8B dense model with int8 weight+activation quantization (llmcompressor), TP=6 on Xeon.
Quantization config is embedded in the HF repo; SGLang auto-detects it.

Registry: nightly-test-cpu-intel suite"""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import CPU_BASE_ARGS
from sglang.test.test_utils import CustomTestCase
from sglang.test.xeon_nightly import run_xeon_nightly
from sglang.test.xeon_nightly_baselines import XEON_NIGHTLY_BASELINES

register_cpu_ci(est_time=1500, suite="nightly-test-cpu-intel")

MODEL_PATH = "RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8"
BASELINE = XEON_NIGHTLY_BASELINES[MODEL_PATH]

BASE_ARGS = CPU_BASE_ARGS + ["--quantization", "w8a8_int8"]


class TestLlama31_8BW8A8Xeon(CustomTestCase):
    """RedHatAI Llama-3.1-8B-Instruct-quantized.w8a8 on Xeon."""

    def test_llama31_8b_w8a8(self):
        result = run_xeon_nightly(
            MODEL_PATH,
            test_name="Llama-3.1-8B-Instruct-quantized.w8a8 (Xeon)",
            baseline=BASELINE,
            extra_args=BASE_ARGS,
            tp_size=6,
            api="completion",
        )
        self.assertTrue(result["all_passed"], f"Test failed: {result}")


if __name__ == "__main__":
    unittest.main()
