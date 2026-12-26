"""AMD Kimi-K2.6 GSM8K Completion Evaluation Test (8-GPU)

Tests moonshotai/Kimi-K2.6 with GSM8K few-shot benchmark on MI325.

Kimi-K2.6 shares the same architecture as Kimi-K2.5 (per the model card the
deployment method is directly reused), so the AMD server arguments match the
existing Kimi-K2.5 MI30x test.

Registry: nightly-accuracy-test-8-gpu-amd-kimi-k26 suite
"""

import unittest

from sglang.srt.utils import kill_process_tree
from sglang.test.amd.few_shot import check_kimi_accuracy, launch_kimi
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
)

# Register for AMD CI - Kimi K2.6 accuracy test (~60 min)
register_amd_ci(
    est_time=3600, suite="nightly-accuracy-test-8-gpu-amd-kimi-k26", nightly=True
)

KIMI_K26_MODEL_PATH = "moonshotai/Kimi-K2.6"
SERVER_LAUNCH_TIMEOUT = 3600
ACCURACY_THRESHOLD = 0.92
TP_SIZE = 8


class TestKimiK26EvalAMD(CustomTestCase):
    """Kimi-K2.6 GSM8K Completion Evaluation Test for AMD MI325."""

    @classmethod
    def setUpClass(cls):
        cls.model = KIMI_K26_MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = launch_kimi(
            cls.model, cls.base_url, TP_SIZE, SERVER_LAUNCH_TIMEOUT
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_kimi_k26_gsm8k_accuracy(self):
        """Test Kimi-K2.6 with GSM8K few-shot completion benchmark."""
        check_kimi_accuracy(
            self, "Kimi-K2.6", "MI325", KIMI_K26_MODEL_PATH, TP_SIZE, ACCURACY_THRESHOLD
        )


if __name__ == "__main__":
    unittest.main()
