"""MI35x DeepSeek-R1-MXFP4 GSM8K Completion Evaluation Test with KV Cache FP8 (8-GPU)

Tests DeepSeek-R1-MXFP4 quantized model with --kv-cache-dtype fp8_e4m3
using few-shot completion benchmark on MI35x.

Registry: nightly-test-8-gpu-amd-mi35x-deepseek-r1-mxfp4-kv-fp8 suite
"""

import os
import unittest
from typing import List

from sglang.test.amd.gsm8k import ModelConfig, check_gsm8k_models
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

# Register for AMD CI - MI35x DeepSeek-R1-MXFP4 KV FP8 accuracy test (~60 min)
register_amd_ci(
    est_time=3600,
    suite="nightly-test-8-gpu-amd-mi35x-deepseek-r1-mxfp4-kv-fp8",
    nightly=True,
)


def get_mxfp4_models() -> List[ModelConfig]:
    """Get DeepSeek-R1-MXFP4 model configurations for MI35x with KV cache FP8."""
    return [
        ModelConfig(
            model_path="amd/DeepSeek-R1-MXFP4-Preview",
            tp_size=8,
            accuracy_threshold=0.93,
            timeout=3600,
            variant="kv-fp8",
            other_args=[
                "--attention-backend",
                "aiter",
                "--chunked-prefill-size",
                "131072",
                "--disable-radix-cache",
                "--mem-fraction-static",
                "0.85",
                "--trust-remote-code",
                "--kv-cache-dtype",
                "fp8_e4m3",
            ],
            env_vars={"SGLANG_USE_AITER": "1"},
        ),
    ]


class TestDeepSeekR1MXFP4KvFp8EvalMI35x(unittest.TestCase):
    """DeepSeek-R1-MXFP4 GSM8K Evaluation with KV Cache FP8 for AMD MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.models = get_mxfp4_models()
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))

    def test_deepseek_r1_mxfp4_kv_fp8_accuracy(self):
        """Test DeepSeek-R1-MXFP4 models with KV cache FP8 on GSM8K."""
        check_gsm8k_models(self, "DeepSeek-R1-MXFP4 KV FP8 Models (MI35x)")


if __name__ == "__main__":
    unittest.main()
