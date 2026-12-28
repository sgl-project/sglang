"""MI35x GPT-OSS GSM8K Completion Evaluation Test (8-GPU)

Tests GPT-OSS models (openai/gpt-oss-20b, openai/gpt-oss-120b) using
few-shot completion benchmark on MI35x.

Note: MI35x uses openai/* paths, not lmsys/* paths like MI300X.

Registry: nightly-test-8-gpu-amd-mi35x suite
"""

import os
import unittest

from sglang.test.amd.gsm8k import ModelConfig, check_gsm8k_models
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

# Register for AMD CI - MI35x GPT-OSS accuracy tests (~30 min)
register_amd_ci(est_time=1800, suite="nightly-test-8-gpu-amd-mi35x", nightly=True)


# GPT-OSS models for MI35x (different paths from MI300X)
MI35X_GPT_OSS_MODELS = [
    ModelConfig(
        model_path="openai/gpt-oss-20b",
        tp_size=8,
        accuracy_threshold=0.47,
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
        # AITER MXFP4 fused-MoE for gpt-oss uses the SEPARATED gate/up tile
        # layout (matches `gptoss_fp4_tuned_fmoe.csv` flydsl entries and the
        # Mxfp4MoEMethod weight shuffle). Other AITER MXFP4 callers default
        # to INTERLEAVE, so opt out explicitly here.
        env_vars={
            "SGLANG_USE_AITER": "1",
            "SGLANG_USE_AITER_MOE_GU_ITLV": "1",
        },
    ),
    ModelConfig(
        model_path="openai/gpt-oss-120b",
        tp_size=8,
        accuracy_threshold=0.79,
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
        env_vars={
            "SGLANG_USE_AITER": "1",
            "SGLANG_USE_AITER_MOE_GU_ITLV": "1",
        },
    ),
]


class TestGptOssEvalMI35x(unittest.TestCase):
    """GPT-OSS GSM8K Completion Evaluation Test for AMD MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.models = MI35X_GPT_OSS_MODELS
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))

    def test_gpt_oss_accuracy(self):
        """Test GPT-OSS models with GSM8K completion benchmark."""
        check_gsm8k_models(self, "GPT-OSS Models (MI35x)", show_variant=False)


if __name__ == "__main__":
    unittest.main()
