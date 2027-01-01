"""AMD GPT-OSS GSM8K Completion Evaluation Test (8-GPU)

Tests GPT-OSS models (lmsys/gpt-oss-20b-bf16, lmsys/gpt-oss-120b-bf16) using
few-shot completion benchmark on MI300X.

Registry: nightly-test-8-gpu-amd suite
"""

import os
import unittest

from sglang.test.amd.gsm8k import ModelConfig, check_gsm8k_models
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

# Register for AMD CI - GPT-OSS accuracy tests (~30 min)
register_amd_ci(
    est_time=1800, suite="nightly-accuracy-test-8-gpu-amd-gpt-oss", nightly=True
)


# GPT-OSS models for MI300X
GPT_OSS_MODELS = [
    ModelConfig(
        model_path="lmsys/gpt-oss-20b-bf16",
        tp_size=8,
        accuracy_threshold=0.45,
        other_args=[
            "--chunked-prefill-size",
            "130172",
            "--max-running-requests",
            "128",
            "--mem-fraction-static",
            "0.85",
            "--attention-backend",
            "triton",
            "--trust-remote-code",
        ],
        env_vars={"SGLANG_USE_AITER": "1"},
    ),
    ModelConfig(
        model_path="lmsys/gpt-oss-120b-bf16",
        tp_size=8,
        accuracy_threshold=0.75,
        timeout=900,
        other_args=[
            "--chunked-prefill-size",
            "130172",
            "--max-running-requests",
            "128",
            "--mem-fraction-static",
            "0.85",
            "--attention-backend",
            "triton",
            "--trust-remote-code",
        ],
        env_vars={"SGLANG_USE_AITER": "1"},
    ),
]


class TestGptOssEvalAMD(unittest.TestCase):
    """GPT-OSS GSM8K Completion Evaluation Test for AMD MI300X."""

    @classmethod
    def setUpClass(cls):
        cls.models = GPT_OSS_MODELS
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))

    def test_gpt_oss_accuracy(self):
        """Test GPT-OSS models with GSM8K completion benchmark."""
        check_gsm8k_models(self, "GPT-OSS Models (MI300X)", show_variant=False)


if __name__ == "__main__":
    unittest.main()
