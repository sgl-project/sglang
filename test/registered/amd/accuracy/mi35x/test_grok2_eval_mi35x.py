"""MI35x GROK2 GSM8K Completion Evaluation Test (8-GPU)

Tests Grok-2 model using few-shot completion benchmark on MI35x.

Registry: nightly-accuracy-test-8-gpu-amd-mi35x-grok2 suite
"""

import os
import unittest

from sglang.test.amd.gsm8k import check_grok_accuracy
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

# Register for AMD CI - GROK2 accuracy tests on MI35x (~25 min)
register_amd_ci(
    est_time=1500, suite="nightly-accuracy-test-8-gpu-amd-mi35x-grok2", nightly=True
)


GROK2_MODEL_PATH = os.environ.get("GROK2_MODEL_PATH", "xai-org/grok-2")
GROK2_TOKENIZER_PATH = os.environ.get(
    "GROK2_TOKENIZER_PATH", "alvarobartt/grok-2-tokenizer"
)


class TestGrok2EvalMI35x(unittest.TestCase):
    """GROK2 GSM8K Completion Evaluation Test for MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))
        cls.accuracy_threshold = 0.90

    def test_grok2_accuracy(self):
        """Test Grok-2 with GSM8K completion benchmark."""
        check_grok_accuracy(
            self,
            "GROK2 (MI35x)",
            GROK2_MODEL_PATH,
            GROK2_TOKENIZER_PATH,
            int4_weight="0",
            mem_fraction_static="0.72",
        )


if __name__ == "__main__":
    unittest.main()
