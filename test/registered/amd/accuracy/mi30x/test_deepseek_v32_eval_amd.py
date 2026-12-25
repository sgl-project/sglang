"""AMD DeepSeek-V3.2 GSM8K Completion Evaluation Test (8-GPU)

Tests DeepSeek-V3.2 with basic configuration using few-shot completion
benchmark on MI325/MI300X.

Registry: nightly-accuracy-test-8-gpu-amd-deepseek-v32 suite
"""

import os
import unittest

from sglang.test.amd.gsm8k import ModelConfig, check_gsm8k_models
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

# Register for AMD CI - DeepSeek-V3.2 accuracy test (~60 min for basic only)
register_amd_ci(
    est_time=3600,
    suite="nightly-accuracy-test-8-gpu-amd-deepseek-v32",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)


# DeepSeek-V3.2 models for MI325/MI300X - basic variant
DEEPSEEK_V32_MODELS = [
    # DeepSeek-V3.2 basic (TP=8 only)
    ModelConfig(
        model_path="deepseek-ai/DeepSeek-V3.2",
        tp_size=8,
        accuracy_threshold=0.93,
        timeout=3600,
        variant="basic",
        other_args=[
            "--trust-remote-code",
            "--attention-backend",
            "aiter",
            "--chunked-prefill-size",
            "131072",
            "--mem-fraction-static",
            "0.85",
            "--model-loader-extra-config",
            '{"enable_multithread_load": true}',
            "--watchdog-timeout",
            "1200",  # 20 minutes for weight loading
        ],
        env_vars={"SGLANG_USE_AITER": "1"},
    ),
]


class TestDeepSeekV32EvalAMD(unittest.TestCase):
    """DeepSeek-V3.2 GSM8K Completion Evaluation Test for AMD MI325/MI300X."""

    @classmethod
    def setUpClass(cls):
        cls.models = DEEPSEEK_V32_MODELS
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))

    def test_deepseek_v32_accuracy(self):
        """Test DeepSeek-V3.2 models with GSM8K completion benchmark."""
        check_gsm8k_models(self, "DeepSeek-V3.2 Models (MI325)")


if __name__ == "__main__":
    unittest.main()
