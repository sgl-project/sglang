"""AMD GLM-5.1 GSM8K Completion Evaluation Test (8-GPU)

Tests GLM-5.1-FP8 with DSA attention backend using few-shot
completion benchmark on MI325/MI300X.

Registry: nightly-accuracy-test-8-gpu-amd-glm51 suite
"""

import os
import unittest

from sglang.test.amd.gsm8k import ModelConfig, check_gsm8k_models
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

register_amd_ci(
    est_time=3600,
    suite="nightly-accuracy-test-8-gpu-amd-glm51",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)


GLM51_MODELS = [
    ModelConfig(
        model_path="zai-org/GLM-5.1-FP8",
        tp_size=8,
        accuracy_threshold=0.93,
        timeout=3600,
        variant="dsa",
        other_args=[
            "--trust-remote-code",
            "--reasoning-parser",
            "glm45",
            "--tool-call-parser",
            "glm47",
            "--dsa-prefill-backend",
            "tilelang",
            "--dsa-decode-backend",
            "tilelang",
            "--chunked-prefill-size",
            "131072",
            "--mem-fraction-static",
            "0.80",
            "--model-loader-extra-config",
            '{"enable_multithread_load": true}',
            "--watchdog-timeout",
            "1200",
        ],
        env_vars={"SGLANG_USE_AITER": "1"},
    ),
]


class TestGLM51EvalAMD(unittest.TestCase):
    """GLM-5.1 GSM8K Completion Evaluation Test for AMD MI325/MI300X."""

    @classmethod
    def setUpClass(cls):
        cls.models = GLM51_MODELS
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "1319"))

    def test_glm51_accuracy(self):
        all_results = []
        check_gsm8k_models(self, "GLM-5.1 Models (MI325)")


if __name__ == "__main__":
    unittest.main()
