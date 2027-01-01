"""MI35x Kimi-K2.5 GSM8K Completion Evaluation Test (8-GPU)

Tests moonshotai/Kimi-K2.5 with GSM8K few-shot benchmark on MI35x.

Registry: nightly-accuracy-test-8-gpu-amd-mi35x-kimi-k25 suite
"""

import unittest

from sglang.srt.utils import kill_process_tree
from sglang.test.amd.few_shot import check_kimi_accuracy, launch_kimi
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
)

# Register for AMD CI - Kimi K2.5 accuracy test on MI35x (~60 min)
register_amd_ci(
    est_time=3600,
    suite="nightly-accuracy-test-8-gpu-amd-mi35x-kimi-k25",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)

KIMI_K25_MODEL_PATH = "moonshotai/Kimi-K2.5"
SERVER_LAUNCH_TIMEOUT = 3600
ACCURACY_THRESHOLD = 0.92
TP_SIZE = 8


class TestKimiK25EvalMI35x(CustomTestCase):
    """Kimi-K2.5 GSM8K Completion Evaluation Test for AMD MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST

    def test_kimi_k25_gsm8k_accuracy(self):
        """Test Kimi-K2.5 with GSM8K few-shot completion benchmark."""
        process = launch_kimi(
            KIMI_K25_MODEL_PATH,
            self.base_url,
            TP_SIZE,
            SERVER_LAUNCH_TIMEOUT,
            watchdog_timeout=1200,
        )
        try:
            check_kimi_accuracy(
                self,
                "Kimi-K2.5",
                "MI35x",
                KIMI_K25_MODEL_PATH,
                TP_SIZE,
                ACCURACY_THRESHOLD,
            )
        finally:
            kill_process_tree(process.pid)


if __name__ == "__main__":
    unittest.main()
