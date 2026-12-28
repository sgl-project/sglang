"""MI35x GLM-5-MXFP4 GSM8K Completion Evaluation Test (8-GPU)

Tests the AMD Quark MXFP4-quantized GLM-5 model using few-shot
completion benchmark on MI35x.

Model: amd/GLM-5-MXFP4 (MOE-only MXFP4 quantization of zai-org/GLM-5)
Reference: https://huggingface.co/amd/GLM-5-MXFP4

Registry: nightly-test-8-gpu-amd-mi35x-glm5-mxfp4 suite
"""

import os
import unittest
from typing import List

from sglang.test.amd.gsm8k import ModelConfig, check_gsm8k_models
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

register_amd_ci(
    est_time=5400,
    suite="nightly-test-8-gpu-amd-mi35x-glm5-mxfp4",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)


def get_glm5_mxfp4_models() -> List[ModelConfig]:
    """Get GLM-5-MXFP4 model configurations for MI35x."""
    return [
        ModelConfig(
            model_path="amd/GLM-5-MXFP4",
            tp_size=8,
            accuracy_threshold=0.90,
            timeout=5400,
            variant="mxfp4",
            other_args=[
                "--trust-remote-code",
                "--chunked-prefill-size",
                "131072",
                "--disable-radix-cache",
                "--mem-fraction-static",
                "0.85",
                "--context-length",
                "4096",
                "--model-loader-extra-config",
                '{"enable_multithread_load": true}',
                "--watchdog-timeout",
                "1200",
            ],
            env_vars={"SGLANG_USE_AITER": "1"},
        ),
    ]


class TestGLM5MXFP4EvalMI35x(unittest.TestCase):
    """GLM-5-MXFP4 GSM8K Completion Evaluation Test for AMD MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.models = get_glm5_mxfp4_models()
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "1319"))

    def test_glm5_mxfp4_accuracy(self):
        """Test GLM-5-MXFP4 with GSM8K completion benchmark."""
        check_gsm8k_models(self, "GLM-5-MXFP4 Models (MI35x)", plain_status=True)


if __name__ == "__main__":
    unittest.main()
