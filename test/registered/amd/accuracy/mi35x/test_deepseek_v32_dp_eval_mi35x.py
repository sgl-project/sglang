"""MI35x DeepSeek-V3.2 DP GSM8K Accuracy Evaluation Test (8-GPU)

Tests DeepSeek-V3.2 with DP=8 + TP=8 + dp-attention using few-shot
completion benchmark on MI35x.

Registry: nightly-accuracy-test-8-gpu-amd-mi35x-deepseek-v32-dp suite
"""

import unittest

from sglang.srt.utils import kill_process_tree
from sglang.test.amd.few_shot import check_decode_speed, check_gsm8k
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

# Register for AMD CI - MI35x DeepSeek-V3.2 DP accuracy test
register_amd_ci(
    est_time=3600,
    suite="nightly-accuracy-test-8-gpu-amd-mi35x-deepseek-v32-dp",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)

DEEPSEEK_V32_MODEL_PATH = "deepseek-ai/DeepSeek-V3.2"

# Accuracy threshold
GSM8K_ACCURACY_THRESHOLD = 0.935


class TestDeepseekV32DP(CustomTestCase):
    """Test DeepSeek V3.2 with DP=8 + TP=8 + dp-attention.

    This test runs GSM8K evaluation and measures accuracy on MI35x.
    """

    @classmethod
    def setUpClass(cls):
        cls.model = DEEPSEEK_V32_MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = [
            "--trust-remote-code",
            "--tp",
            "8",
            "--attn-dp-size",
            "8",
            "--model-loader-extra-config",
            '{"enable_multithread_load": true}',
            "--dsa-prefill-backend",
            "tilelang",
            "--dsa-decode-backend",
            "tilelang",
        ]
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_a_gsm8k(self):
        """GSM8K evaluation for DP configuration.

        Named with 'a' prefix to run first (alphabetically) to warm up the server.
        """
        check_gsm8k(
            self,
            "deepseek-v32 DP MI35x",
            num_shots=20,
            num_questions=1400,
            min_accuracy=GSM8K_ACCURACY_THRESHOLD,
        )

    def test_bs_1_speed(self):
        """Single batch speed test for DP configuration."""
        check_decode_speed(self, "deepseek-v32 DP MI35x", min_speed=10)


if __name__ == "__main__":
    unittest.main()
