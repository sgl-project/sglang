"""AMD DeepSeek-V3.2 TC GSM8K Accuracy Evaluation Test (8-GPU)

Tests DeepSeek-V3.2 with Torch Compile configuration using few-shot
completion benchmark on MI325/MI300X.

Registry: nightly-accuracy-test-8-gpu-amd-deepseek-v32-tc suite
"""

import os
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

# Register for AMD CI - DeepSeek-V3.2 TC accuracy test
register_amd_ci(
    est_time=7200,
    suite="nightly-accuracy-test-8-gpu-amd-deepseek-v32-tc",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)

DEEPSEEK_V32_MODEL_PATH = "deepseek-ai/DeepSeek-V3.2"

# Accuracy threshold
GSM8K_ACCURACY_THRESHOLD = 0.935


class TestDeepseekV32TC(CustomTestCase):
    """Test DeepSeek V3.2 with Torch Compile.

    This test runs GSM8K evaluation and measures accuracy on MI325/MI300X.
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
            "--mem-fraction-static",
            "0.70",
            "--cuda-graph-max-bs-decode",
            "8",
            "--enable-torch-compile",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
            "--model-loader-extra-config",
            '{"enable_multithread_load": true}',
            "--watchdog-timeout",
            "1200",
        ]
        env = os.environ.copy()
        env["SGLANG_USE_AITER"] = "1"
        env["SGLANG_USE_ROCM700A"] = "1"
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
        """GSM8K evaluation for TC configuration.

        Named with 'a' prefix to run first (alphabetically) to warm up the server.
        """
        check_gsm8k(
            self,
            "deepseek-v32 TC MI325",
            num_shots=20,
            num_questions=1400,
            min_accuracy=GSM8K_ACCURACY_THRESHOLD,
        )

    def test_bs_1_speed(self):
        """Single batch speed test for TC configuration."""
        check_decode_speed(self, "deepseek-v32 TC MI325", min_speed=10)


if __name__ == "__main__":
    unittest.main()
