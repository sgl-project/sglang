import os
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

register_amd_ci(
    est_time=3600,
    suite="nightly-test-8-gpu-amd",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)

KIMI_K2_MODEL_PATH = "moonshotai/Kimi-K2-Instruct-0905"
SERVER_LAUNCH_TIMEOUT = 3600


class TestKimiK2Instruct0905(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = KIMI_K2_MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = [
            "--tp",
            "8",
            "--decode-attention-backend",
            "triton",
            "--prefill-attention-backend",
            "aiter",
            "--trust-remote-code",
            "--model-loader-extra-config",
            '{"enable_multithread_load": true}',
        ]
        env = os.environ.copy()
        env["SGLANG_USE_AITER"] = "1"
        env["SGLANG_ROCM_FUSED_DECODE_MLA"] = "0"
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=SERVER_LAUNCH_TIMEOUT,
            other_args=other_args,
            env=env,
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_a_gsm8k(self):
        requests.post(self.base_url + "/flush_cache")
        check_gsm8k(self, "Kimi-K2-Instruct-0905", parallel=512, min_accuracy=0.94)

    def test_bs_1_speed(self):
        check_decode_speed(
            self, "Kimi-K2-Instruct-0905", amd_min_speed=30, min_speed=45
        )


if __name__ == "__main__":
    unittest.main()
