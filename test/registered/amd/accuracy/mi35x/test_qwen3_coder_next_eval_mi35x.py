"""MI35x Qwen3-Coder-Next GSM8K Completion Evaluation Test (8-GPU)

Tests Qwen3-Coder-Next model with basic and MTP configurations
using few-shot completion benchmark on MI35x.

Registry: nightly-test-8-gpu-amd-mi35x suite
"""

import os
import unittest
from typing import List

from sglang.test.amd.gsm8k import ModelConfig, check_gsm8k_models
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

# Register for AMD CI - MI35x Qwen3-Coder-Next accuracy test
register_amd_ci(
    est_time=3600,
    suite="nightly-test-8-gpu-amd-mi35x",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)


def get_qwen3_coder_next_models() -> List[ModelConfig]:
    """Get Qwen3-Coder-Next model configurations for MI35x."""
    common_kwargs = {
        "model_path": "Qwen/Qwen3-Coder-Next",
        "tp_size": 8,
        "accuracy_threshold": 0.90,
        "timeout": 3600,
    }
    common_args = [
        "--attention-backend",
        "aiter",
        "--chunked-prefill-size",
        "131072",
        "--disable-radix-cache",
        "--mem-fraction-static",
        "0.68",
        "--trust-remote-code",
    ]
    return [
        # Basic — matches run_qwen3-coder-next_spec.sh
        ModelConfig(
            **common_kwargs,
            variant="basic",
            other_args=common_args
            + [
                "--kv-cache-dtype",
                "fp8_e4m3",
            ],
        ),
        # MTP (speculative decoding)
        # TODO: Support MTP with fp8 kv cache on gfx950.
        # Note: no --kv-cache-dtype fp8_e4m3 because Triton extend_attention
        # used by MTP does not support fp8 kv cache on gfx950.
        ModelConfig(
            **common_kwargs,
            variant="mtp",
            other_args=common_args
            + [
                "--speculative-algorithm",
                "EAGLE",
                "--speculative-num-steps",
                "3",
                "--speculative-eagle-topk",
                "1",
                "--speculative-num-draft-tokens",
                "4",
            ],
        ),
    ]


class TestQwen3CoderNextEvalMI35x(unittest.TestCase):
    """Qwen3-Coder-Next GSM8K Completion Evaluation Test for AMD MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.models = get_qwen3_coder_next_models()
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))

    def test_qwen3_coder_next_accuracy(self):
        """Test Qwen3-Coder-Next models with GSM8K completion benchmark."""
        check_gsm8k_models(self, "Qwen3-Coder-Next Models (MI35x)", plain_status=True)


if __name__ == "__main__":
    unittest.main()
