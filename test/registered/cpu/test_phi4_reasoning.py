"""Nightly accuracy + performance test for Microsoft Phi-4-reasoning on CPU.

Dense 14B reasoning model with <think> chain-of-thought, TP=2 on Xeon.
Uses deepseek-r1 reasoning parser (compatible <think>/</think> format).

Registry: nightly-test-cpu-intel suite"""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import CPU_BASE_ARGS
from sglang.test.test_utils import CustomTestCase
from sglang.test.xeon_nightly import run_xeon_nightly
from sglang.test.xeon_nightly_baselines import XEON_NIGHTLY_BASELINES

register_cpu_ci(est_time=5400, suite="nightly-test-cpu-intel")

MODEL_PATH = "microsoft/Phi-4-reasoning"
BASELINE = XEON_NIGHTLY_BASELINES[MODEL_PATH]

# Cap the TP2 KV pool at 25 GiB per rank. Auto-sizing (~194 GiB per rank
# on GNR) left little free memory on both active NUMA nodes and slowed prefill.
BASE_ARGS = [*CPU_BASE_ARGS, "--max-total-tokens", "262144"]


class TestPhi4ReasoningCPU(CustomTestCase):
    """Microsoft Phi-4-reasoning on Xeon."""

    def test_phi4_reasoning(self):
        result = run_xeon_nightly(
            MODEL_PATH,
            test_name="Phi-4-reasoning (Xeon)",
            baseline=BASELINE,
            extra_args=BASE_ARGS,
            tp_size=2,
            api="completion",
        )
        self.assertTrue(result["all_passed"], f"Test failed: {result}")


if __name__ == "__main__":
    unittest.main()
