"""AMD DeepSeek-V3.2 TP+MTP GSM8K Accuracy Evaluation Test (8-GPU)

Tests DeepSeek-V3.2 with TP=8 + MTP (EAGLE speculative decoding) using few-shot
completion benchmark on MI325/MI300X.

Registry: nightly-accuracy-test-8-gpu-amd-deepseek-v32-mtp suite
"""

import os
import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.amd.few_shot import check_decode_speed, check_gsm8k
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

# Register for AMD CI - DeepSeek-V3.2 TP+MTP accuracy test
register_amd_ci(
    est_time=3600,
    suite="nightly-accuracy-test-8-gpu-amd-deepseek-v32-mtp",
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
    speculative decoding acceptance length on MI325/MI300X.
    """

    @classmethod
    def setUpClass(cls):
        cls.model = DEEPSEEK_V32_MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = [
            "--trust-remote-code",
            "--tp",
            "8",
            "--attention-backend",
            "aiter",
            "--chunked-prefill-size",
            "131072",
            "--speculative-algorithm",
            "EAGLE",
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
            "--mem-fraction-static",
            "0.59",
            "--model-loader-extra-config",
            '{"enable_multithread_load": true}',
            "--watchdog-timeout",
            "1200",
        ]
        env = os.environ.copy()
        env["SGLANG_USE_AITER"] = "1"
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            env=env,
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_a_gsm8k(self):
        """GSM8K evaluation for TP+MTP configuration.

        Named with 'a' prefix to run first (alphabetically) to warm up the server.
        """
        requests.get(self.base_url + "/flush_cache")
        check_gsm8k(
            self,
            "deepseek-v32 TP+MTP MI325",
            num_shots=20,
            num_questions=1400,
            min_accuracy=GSM8K_ACCURACY_THRESHOLD,
            min_accept_length=AVG_SPEC_ACCEPT_LENGTH_THRESHOLD,
        )

    def test_bs_1_speed(self):
        """Single batch speed test for TP+MTP configuration."""
        check_decode_speed(
            self,
            "deepseek-v32 TP+MTP MI325",
            min_accept_length=AVG_SPEC_ACCEPT_LENGTH_THRESHOLD,
            min_speed=55,
        )


if __name__ == "__main__":
    unittest.main()
