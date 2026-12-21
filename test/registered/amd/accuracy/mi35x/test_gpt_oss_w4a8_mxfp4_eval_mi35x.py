"""MI35x GPT-OSS W4A8 MXFP4-FP8 GSM8K Completion Evaluation Test (8-GPU)

Tests the AMD Quark `gpt-oss-120b-w-mxfp4-a-fp8` checkpoint (MXFP4
weights + static per-tensor FP8 activations) using few-shot completion
benchmark on MI35x.

Registry: nightly-test-8-gpu-amd-mi35x suite
"""

import os

# Set HF cache for MI35x
os.environ.setdefault("HF_HOME", "/data2/models/huggingface")
os.environ.setdefault("HF_HUB_CACHE", "/data2/models/huggingface/hub")

import unittest

from sglang.test.amd.gsm8k import ModelConfig, check_gsm8k_models
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

# Register for AMD CI - MI35x GPT-OSS W4A8 MXFP4-FP8 accuracy test (~15 min)
register_amd_ci(est_time=900, suite="nightly-test-8-gpu-amd-mi35x", nightly=True)


# GPT-OSS Quark W4A8 MXFP4-FP8 models for MI35x
MI35X_GPT_OSS_W4A8_MXFP4_MODELS = [
    ModelConfig(
        model_path="amd/gpt-oss-120b-w-mxfp4-a-fp8",
        tp_size=8,
        # Match the peer `openai/gpt-oss-120b` GSM8K threshold in
        # `test_gpt_oss_eval_mi35x.py` (0.79). The AMD Quark W4A8 MXFP4-FP8
        # measures ~0.855 on this host, comfortably above 0.79.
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
        # AITER MXFP4 fused-MoE for gpt-oss uses the SEPARATED gate/up tile
        # layout (matches `gptoss_fp4_tuned_fmoe.csv` flydsl entries, the
        # `QuarkW4A8MXFp4MoE.process_weights_after_loading` shuffle and the
        # Mxfp4MoEMethod weight shuffle, both uses `shuffle_weight_a16w4`
        # and + `shuffle_scale_a16w4`) Other AITER MXFP4 callers default
        # to INTERLEAVE, so opt out explicitly here.
        env_vars={
            "SGLANG_USE_AITER": "1",
            "SGLANG_USE_AITER_MOE_GU_ITLV": "1",
        },
    ),
]


class TestGptOssW4A8Mxfp4EvalMI35x(unittest.TestCase):
    """GPT-OSS W4A8 MXFP4-FP8 GSM8K Completion Evaluation Test for AMD MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.models = MI35X_GPT_OSS_W4A8_MXFP4_MODELS
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))

    def test_gpt_oss_accuracy(self):
        """Test GPT-OSS W4A8 MXFP4-FP8 models with GSM8K completion benchmark."""
        check_gsm8k_models(
            self, "GPT-OSS W4A8 MXFP4-FP8 Models (MI35x)", show_variant=False
        )


if __name__ == "__main__":
    unittest.main()
