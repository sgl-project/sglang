import unittest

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
    suite="nightly-accuracy-test-8-gpu-amd-deepseek-v32",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)

DEEPSEEK_V32_MODEL_PATH = "deepseek-ai/DeepSeek-V3.2"


@unittest.skipIf(is_in_amd_ci(), "Skip DP test for AMD CI, run TP only.")
class TestDeepseekV32DP(CustomTestCase):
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
        check_gsm8k(
            self, "deepseek-v32", num_shots=20, num_questions=1400, min_accuracy=0.935
        )

    def test_bs_1_speed(self):
        check_decode_speed(self, "deepseek-v32", amd_min_speed=10, min_speed=50)


class TestDeepseekV32TP(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DEEPSEEK_V32_MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = [
            "--trust-remote-code",
            "--tp",
            "8",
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
        check_gsm8k(
            self, "deepseek-v32", num_shots=20, num_questions=1400, min_accuracy=0.935
        )

    def test_bs_1_speed(self):
        check_decode_speed(self, "deepseek-v32", amd_min_speed=15, min_speed=70)


if __name__ == "__main__":
    unittest.main()
