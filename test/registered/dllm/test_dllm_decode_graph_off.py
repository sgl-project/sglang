import unittest

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=160, stage="extra-a", runner_config="1-gpu-large")

_MODEL = "inclusionAI/LLaDA2.0-mini"


class TestDllmDecodeGraphOff(CustomTestCase):
    """With decode CUDA graphs off, a dLLM server answers instead of crashing."""

    @classmethod
    def setUpClass(cls):
        cls.process = popen_launch_server(
            _MODEL,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--mem-fraction-static",
                "0.9",
                "--max-running-requests",
                "4",
                "--attention-backend",
                "flashinfer",
                "--dllm-algorithm",
                "LowConfidence",
                "--dllm-fdfo",
                "--cuda-graph-backend-decode",
                "disabled",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        terminate_and_kill_process_tree(cls.process)

    def test_generate(self):
        response = requests.post(
            DEFAULT_URL_FOR_TEST + "/generate",
            json={
                "text": "Question: What is 17 times 23? Answer:",
                "sampling_params": {"max_new_tokens": 64, "temperature": 0},
            },
            timeout=120,
        )
        response.raise_for_status()
        self.assertIn("391", response.json()["text"])


if __name__ == "__main__":
    unittest.main(verbosity=3)
