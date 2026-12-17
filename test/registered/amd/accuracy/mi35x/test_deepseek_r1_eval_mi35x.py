"""MI35x DeepSeek-R1 GSM8K Completion Evaluation Test (8-GPU)

Tests DeepSeek-R1-0528 with basic configuration using few-shot completion
benchmark on MI35x.

Registry: nightly-accuracy-test-8-gpu-amd-mi35x-deepseek-r1 suite
"""

import os
import unittest

from sglang.test.amd.gsm8k import ModelConfig, check_gsm8k_models
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

# Register for AMD CI - MI35x DeepSeek-R1-0528 accuracy test (~30 min for basic only)
register_amd_ci(
    est_time=1800,
    suite="nightly-accuracy-test-8-gpu-amd-mi35x-deepseek-r1",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)


# DeepSeek-R1 models for MI35x - only basic variant for faster CI
# MTP, DP, and TC variants removed to reduce test time from ~2h to ~30min
MI35X_DEEPSEEK_R1_MODELS = [
    # DeepSeek-R1-0528 basic
    ModelConfig(
        model_path="deepseek-ai/DeepSeek-R1-0528",
        tp_size=8,
        accuracy_threshold=0.93,
        timeout=3600,
        variant="basic",
        other_args=[
            "--attention-backend",
            "aiter",
            "--chunked-prefill-size",
            "131072",
            "--disable-radix-cache",
            "--mem-fraction-static",
            "0.85",
            "--trust-remote-code",
            "--watchdog-timeout",
            "1200",  # 20 minutes for weight loading
        ],
        env_vars={"SGLANG_USE_AITER": "1"},
    ),
]


class TestDeepSeekR1EvalMI35x(unittest.TestCase):
    """DeepSeek-R1 GSM8K Completion Evaluation Test for AMD MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.models = MI35X_DEEPSEEK_R1_MODELS
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))

    def test_deepseek_r1_accuracy(self):
        """Test DeepSeek-R1 models with GSM8K completion benchmark."""
        check_gsm8k_models(self, "DeepSeek-R1 Models (MI35x)")


if __name__ == "__main__":
    unittest.main()
