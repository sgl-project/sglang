"""MI35x Qwen3 MoE (unquantized) GSM8K Completion Evaluation Test (8-GPU)

Tests unquantized (bf16) Qwen3 MoE (Qwen/Qwen3-30B-A3B) using a few-shot GSM8K
completion benchmark on MI35x with aiter enabled (SGLANG_USE_AITER=1).

Registry: nightly-test-8-gpu-amd-mi35x suite
"""

import os
import unittest

from sglang.test.amd.gsm8k import ModelConfig, check_gsm8k_models
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

# Register for AMD CI - MI35x Qwen3 MoE accuracy test (~15 min)
register_amd_ci(
    est_time=1200,
    suite="nightly-test-8-gpu-amd-mi35x",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)


# Unquantized (bf16) Qwen3 MoE on MI35x with aiter enabled.
MI35X_QWEN3_MOE_MODELS = [
    ModelConfig(
        model_path="Qwen/Qwen3-30B-A3B",
        tp_size=8,
        accuracy_threshold=0.75,
        other_args=[
            "--max-running-requests",
            "128",
            "--mem-fraction-static",
            "0.68",
            "--trust-remote-code",
        ],
        # ServerArgs routes the unquantized Qwen3 MoE runner to triton on ROCm with
        # aiter (aiter CK can't run the TP-sharded intermediate, e.g. 768 // 8).
        env_vars={"SGLANG_USE_AITER": "1"},
    ),
]


class TestQwen3MoeEvalMI35x(unittest.TestCase):
    """Unquantized Qwen3 MoE GSM8K Completion Evaluation Test for AMD MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.models = MI35X_QWEN3_MOE_MODELS
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))

    def test_qwen3_moe_accuracy(self):
        """Test unquantized Qwen3 MoE with GSM8K completion benchmark."""
        check_gsm8k_models(self, "Qwen3 MoE Models (MI35x)", show_variant=False)


if __name__ == "__main__":
    unittest.main()
