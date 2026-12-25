"""AMD MiniMax-M2.7 GSM8K Completion Evaluation Test (8-GPU)

Tests MiniMax-M2.7 with TP=8 + EP=8 configuration using few-shot completion
benchmark on MI325/MI300X.

Registry: nightly-accuracy-test-8-gpu-amd-minimax-m27 suite
"""

import os
import unittest

from sglang.test.amd.gsm8k import ModelConfig, check_gsm8k_models
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

register_amd_ci(
    est_time=3600,
    suite="nightly-accuracy-test-8-gpu-amd-minimax-m27",
    nightly=True,
)


MINIMAX_M27_MODELS = [
    ModelConfig(
        model_path="MiniMaxAI/MiniMax-M2.7",
        tp_size=8,
        # MI300: mean 0.9216 over 10x full GSM8K (exact CI config); 0.93 never passes.
        accuracy_threshold=0.91,
        timeout=3600,
        variant="TP8+EP8",
        other_args=[
            "--ep-size",
            "8",
            "--trust-remote-code",
            "--attention-backend",
            "aiter",
            "--mem-fraction-static",
            "0.85",
            "--model-loader-extra-config",
            '{"enable_multithread_load": true}',
            "--watchdog-timeout",
            "1200",
        ],
        env_vars={"SGLANG_USE_AITER": "1"},
    ),
]


class TestMiniMaxM27EvalAMD(unittest.TestCase):
    """MiniMax-M2.7 GSM8K Completion Evaluation Test for AMD MI325/MI300X."""

    @classmethod
    def setUpClass(cls):
        cls.models = MINIMAX_M27_MODELS
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "1319"))

    def test_minimax_m27_accuracy(self):
        """Test MiniMax-M2.7 with GSM8K completion benchmark."""
        check_gsm8k_models(self, "MiniMax-M2.7 Models (MI325)", plain_status=True)


if __name__ == "__main__":
    unittest.main()
