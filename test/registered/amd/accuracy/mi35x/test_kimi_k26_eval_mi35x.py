"""MI35x Kimi-K2.6 GSM8K Completion Evaluation Test (8-GPU)

Tests moonshotai/Kimi-K2.6 with GSM8K few-shot benchmark on MI35x.

Kimi-K2.6 shares the same architecture as Kimi-K2.5 (per the model card the
deployment method is directly reused), so the AMD server arguments match the
existing Kimi-K2.5 MI35x test.

Registry: nightly-accuracy-test-8-gpu-amd-mi35x-kimi-k26 suite
"""

import unittest

from sglang.srt.utils import kill_process_tree
from sglang.test.amd.few_shot import check_kimi_accuracy, launch_kimi
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
)

# Register for AMD CI - Kimi K2.6 accuracy test on MI35x (~90 min)
register_amd_ci(
    est_time=5400,
    suite="nightly-accuracy-test-8-gpu-amd-mi35x-kimi-k26",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)

KIMI_K26_MODEL_PATH = "moonshotai/Kimi-K2.6"
SERVER_LAUNCH_TIMEOUT = 5400
ACCURACY_THRESHOLD = 0.92
TP_SIZE = 8


class TestKimiK26EvalMI35x(CustomTestCase):
    """Kimi-K2.6 GSM8K Completion Evaluation Test for AMD MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST

    def test_kimi_k26_gsm8k_accuracy(self):
        """Test Kimi-K2.6 with GSM8K few-shot completion benchmark."""
        process = launch_kimi(
            KIMI_K26_MODEL_PATH,
            self.base_url,
            TP_SIZE,
            SERVER_LAUNCH_TIMEOUT,
            watchdog_timeout=1200,
        )
        try:
            check_kimi_accuracy(
                self,
                "Kimi-K2.6",
                "MI35x",
                KIMI_K26_MODEL_PATH,
                TP_SIZE,
                ACCURACY_THRESHOLD,
            )
        finally:
            kill_process_tree(process.pid)


if __name__ == "__main__":
    unittest.main()
