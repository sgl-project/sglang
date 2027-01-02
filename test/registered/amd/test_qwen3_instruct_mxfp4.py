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
    suite="nightly-test-8-gpu-amd-mi35x-qwen3-235b-mxfp4",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)

QWEN3_MODEL_PATH = "amd/Qwen3-235B-A22B-Instruct-2507-mxfp4"
SERVER_LAUNCH_TIMEOUT = 3600


class TestQwen3Instruct2507MXFP4(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = QWEN3_MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = [
            "--tp",
            "4",
            "--ep",
            "2",
            "--trust-remote-code",
            "--attention-backend",
            "aiter",
        ]
        env = os.environ.copy()
        env["SGLANG_USE_AITER"] = "1"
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
        check_gsm8k(self, self.model, min_accuracy=0.93)

    def test_bs_1_speed(self):
        check_decode_speed(self, self.model, amd_min_speed=60, min_speed=90)


if __name__ == "__main__":
    unittest.main()
