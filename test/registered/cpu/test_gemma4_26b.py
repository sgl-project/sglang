"""Nightly accuracy + performance test for Google Gemma-4-26B-A4B-it on CPU.

26B MoE model with 4B active params, TP=2 on Xeon.

Registry: nightly-test-cpu-intel suite"""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import CPU_BASE_ARGS
from sglang.test.test_utils import CustomTestCase
from sglang.test.xeon_nightly import run_xeon_nightly
from sglang.test.xeon_nightly_baselines import XEON_NIGHTLY_BASELINES

register_cpu_ci(est_time=6300, suite="nightly-test-cpu-intel")

MODEL_PATH = "google/gemma-4-26B-A4B-it"
BASELINE = XEON_NIGHTLY_BASELINES[MODEL_PATH]

BASE_ARGS = CPU_BASE_ARGS + [
    "--context-length",
    "4096",
    "--skip-server-warmup",
]


class TestGemma4_26BCPU(CustomTestCase):
    """Google Gemma-4-26B-A4B-it on Xeon."""

    def test_gemma4_26b(self):
        result = run_xeon_nightly(
            MODEL_PATH,
            test_name="Gemma-4-26B-A4B (Xeon)",
            baseline=BASELINE,
            extra_args=BASE_ARGS,
            # 16 attention heads are not divisible by 6, so tp=6 fails the
            # ensure_divisibility check on GNR; 16 % 2 == 0.
            tp_size=2,
            api="chat",
        )
        self.assertTrue(result["all_passed"], f"Test failed: {result}")


if __name__ == "__main__":
    unittest.main()
