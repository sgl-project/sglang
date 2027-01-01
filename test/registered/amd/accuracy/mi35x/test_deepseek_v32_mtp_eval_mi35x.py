"""MI35x DeepSeek-V3.2 TP+MTP GSM8K Accuracy Evaluation Test (8-GPU)

Tests DeepSeek-V3.2 with TP=8 + MTP (EAGLE speculative decoding) using few-shot
completion benchmark on MI35x.

Registry: nightly-accuracy-test-8-gpu-amd-mi35x-deepseek-v32-mtp suite
"""

import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.amd.few_shot import check_decode_speed, check_gsm8k
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

# Register for AMD CI - MI35x DeepSeek-V3.2 TP+MTP accuracy test
register_amd_ci(
    est_time=5400,
    suite="nightly-accuracy-test-8-gpu-amd-mi35x-deepseek-v32-mtp",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)

DEEPSEEK_V32_MODEL_PATH = "deepseek-ai/DeepSeek-V3.2"

# Accuracy and performance thresholds
GSM8K_ACCURACY_THRESHOLD = 0.94
AVG_SPEC_ACCEPT_LENGTH_THRESHOLD = 2.7


class TestDeepseekV32TPMTP(CustomTestCase):
    """Test DeepSeek V3.2 with TP=8 + MTP (EAGLE speculative decoding).

    This test runs GSM8K evaluation and measures both accuracy and
    speculative decoding acceptance length on MI35x.
    """

    @classmethod
    def setUpClass(cls):
        cls.model = DEEPSEEK_V32_MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        # Use same args as perf test (which passes successfully)
        other_args = [
            "--trust-remote-code",
            "--tp",
            "8",
            "--dsa-prefill-backend",
            "tilelang",
            "--dsa-decode-backend",
            "tilelang",
            "--speculative-algorithm",
            "EAGLE",
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
            "--mem-fraction-static",
            "0.7",
            "--model-loader-extra-config",
            '{"enable_multithread_load": true}',
            "--watchdog-timeout",
            "1200",
        ]
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=5400,
            other_args=other_args,
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_a_gsm8k(self):
        """GSM8K evaluation for TP+MTP configuration.

        Named with 'a' prefix to run first (alphabetically) to warm up the server.
        """
        requests.post(self.base_url + "/flush_cache")
        check_gsm8k(
            self,
            "deepseek-v32 TP+MTP MI35x",
            num_shots=20,
            num_questions=200,
            parallel=64,
            min_accuracy=GSM8K_ACCURACY_THRESHOLD,
            min_accept_length=AVG_SPEC_ACCEPT_LENGTH_THRESHOLD,
        )

    def test_bs_1_speed(self):
        """Single batch speed test for TP+MTP configuration."""
        check_decode_speed(
            self,
            "deepseek-v32 TP+MTP MI35x",
            min_accept_length=AVG_SPEC_ACCEPT_LENGTH_THRESHOLD,
            min_speed=55,
        )


if __name__ == "__main__":
    unittest.main()
