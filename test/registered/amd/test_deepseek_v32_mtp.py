import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.amd.few_shot import check_decode_speed, check_gsm8k
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    is_in_amd_ci,
    popen_launch_server,
)

register_amd_ci(
    est_time=3600,
    suite="base-c-test-large-8-gpu-amd-mi35x",
    disabled="move to nightly for saving time",
)

FULL_DEEPSEEK_V32_MODEL_PATH = "deepseek-ai/DeepSeek-V3.2"


@unittest.skipIf(is_in_amd_ci(), "Skip DP test for AMD CI, run TP only.")
class TestDeepseekV32DPMTP(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = FULL_DEEPSEEK_V32_MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = [
            "--trust-remote-code",
            "--tp",
            "8",
            "--attn-dp-size",
            "8",
            "--speculative-algorithm",
            "EAGLE",
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
            "--mem-frac",
            "0.7",
            "--model-loader-extra-config",
            '{"enable_multithread_load": true}',
        ]
        if is_in_amd_ci():
            other_args += [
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
        requests.post(self.base_url + "/flush_cache")
        check_gsm8k(
            self,
            "deepseek-v32 mtp",
            num_shots=20,
            num_questions=1400,
            min_accuracy=0.94,
            min_accept_length=2.7,
        )

    def test_bs_1_speed(self):
        check_decode_speed(
            self,
            "deepseek-v32 mtp",
            min_accept_length=2.7,
            amd_min_speed=35,
            min_speed=75,
        )


class TestDeepseekV32TPMTP(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = FULL_DEEPSEEK_V32_MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = [
            "--trust-remote-code",
            "--tp",
            "8",
            "--speculative-algorithm",
            "EAGLE",
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
            "--mem-frac",
            "0.7",
            "--model-loader-extra-config",
            '{"enable_multithread_load": true}',
        ]
        if is_in_amd_ci():
            other_args += [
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
        requests.post(self.base_url + "/flush_cache")
        check_gsm8k(
            self,
            "deepseek-v32 mtp",
            num_shots=20,
            num_questions=1400,
            min_accuracy=0.94,
            min_accept_length=2.7,
        )

    def test_bs_1_speed(self):
        check_decode_speed(
            self,
            "deepseek-v32 mtp",
            min_accept_length=2.7,
            amd_min_speed=55,
            min_speed=130,
        )


if __name__ == "__main__":
    unittest.main()
