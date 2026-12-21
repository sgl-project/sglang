"""AMD GROK1-INT4 GSM8K Completion Evaluation Test (8-GPU)

Tests Grok-1 INT4 (W4A8KV8) model using few-shot completion benchmark on MI300X.

Registry: nightly-accuracy-test-8-gpu-amd-grok1-int4 suite
"""

import os
import unittest

from sglang.test.amd.gsm8k import check_grok_accuracy
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

# Register for AMD CI - GROK1-INT4 accuracy tests (~25 min)
register_amd_ci(
    est_time=1500, suite="nightly-accuracy-test-8-gpu-amd-grok1-int4", nightly=True
)


GROK1_INT4_MODEL_PATH = os.environ.get("GROK1_INT4_MODEL_PATH", "amd/grok-1-W4A8KV8")
GROK1_TOKENIZER_PATH = os.environ.get("GROK1_TOKENIZER_PATH", "Xenova/grok-1-tokenizer")


class TestGrok1INT4EvalAMD(unittest.TestCase):
    """GROK1-INT4 GSM8K Completion Evaluation Test for AMD MI300X."""

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))
        cls.accuracy_threshold = 0.80

    def test_grok1_int4_accuracy(self):
        """Test Grok-1 INT4 with GSM8K completion benchmark."""
        check_grok_accuracy(
            self,
            "GROK1-INT4 (MI300X)",
            GROK1_INT4_MODEL_PATH,
            GROK1_TOKENIZER_PATH,
            int4_weight="1",
        )


if __name__ == "__main__":
    unittest.main()
