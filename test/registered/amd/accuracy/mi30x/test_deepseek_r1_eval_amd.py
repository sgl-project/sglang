"""AMD DeepSeek-R1 GSM8K Completion Evaluation Test (8-GPU)

Tests DeepSeek-R1-0528 with multiple configurations (basic, MTP, DP, TC)
using few-shot completion benchmark on MI300X.

Registry: nightly-accuracy-test-8-gpu-amd-deepseek-r1 suite
"""

import os
import unittest

from sglang.test.amd.gsm8k import ModelConfig, check_gsm8k_models
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

# Register for AMD CI - DeepSeek-R1 accuracy tests (~120 min)
register_amd_ci(
    est_time=7200,
    suite="nightly-accuracy-test-8-gpu-amd-deepseek-r1",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)


# DeepSeek-R1 models for MI300X
DEEPSEEK_R1_MODELS = [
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
            "0.72",
            "--trust-remote-code",
        ],
        env_vars={"SGLANG_USE_AITER": "1"},
    ),
    # DeepSeek-R1-0528 with MTP (EAGLE)
    ModelConfig(
        model_path="deepseek-ai/DeepSeek-R1-0528",
        tp_size=8,
        accuracy_threshold=0.93,
        timeout=3600,
        variant="MTP",
        other_args=[
            "--chunked-prefill-size",
            "131072",
            "--speculative-algorithm",
            "EAGLE",
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
            "--mem-fraction-static",
            "0.59",
            "--trust-remote-code",
        ],
        env_vars={"SGLANG_USE_AITER": "1"},
    ),
    # DeepSeek-R1-0528 with DP attention
    ModelConfig(
        model_path="deepseek-ai/DeepSeek-R1-0528",
        tp_size=8,
        accuracy_threshold=0.93,
        timeout=3600,
        variant="DP",
        other_args=[
            "--chunked-prefill-size",
            "131072",
            "--attn-dp-size",
            "8",
            "--mem-fraction-static",
            "0.72",
            "--trust-remote-code",
        ],
        env_vars={
            "SGLANG_USE_ROCM700A": "1",
            "SGLANG_USE_AITER": "1",
        },
    ),
    # DeepSeek-R1-0528 with torch compile
    ModelConfig(
        model_path="deepseek-ai/DeepSeek-R1-0528",
        tp_size=8,
        accuracy_threshold=0.93,
        timeout=7200,
        variant="TC",
        other_args=[
            "--chunked-prefill-size",
            "131072",
            "--mem-fraction-static",
            "0.59",
            "--cuda-graph-max-bs-decode",
            "8",
            "--enable-torch-compile",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
            "--trust-remote-code",
        ],
        env_vars={
            "SGLANG_USE_ROCM700A": "1",
            "SGLANG_USE_AITER": "1",
        },
    ),
]


class TestDeepSeekR1EvalAMD(unittest.TestCase):
    """DeepSeek-R1 GSM8K Completion Evaluation Test for AMD MI300X."""

    @classmethod
    def setUpClass(cls):
        cls.models = DEEPSEEK_R1_MODELS
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))

    def test_deepseek_r1_accuracy(self):
        """Test DeepSeek-R1 models with GSM8K completion benchmark."""
        check_gsm8k_models(self, "DeepSeek-R1 Models (MI300X)")


if __name__ == "__main__":
    unittest.main()
