import unittest
from types import SimpleNamespace

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

# FA3 runs on Hopper only, so this file has no AMD registration.
register_cuda_ci(est_time=450, stage="extra-a", runner_config="1-gpu-large")

_MODEL = "inclusionAI/LLaDA2.0-mini"
_SERVER_ARGS = (
    "--trust-remote-code",
    "--mem-fraction-static",
    "0.9",
    "--max-running-requests",
    "4",
    "--attention-backend",
    "fa3",
    "--dllm-algorithm",
    "LowConfidence",
    "--dllm-fdfo",
)
# Same bar as the FlashInfer dLLM test; FA3 scored 0.92 on H200 (sgl-eval, 200 examples).
_GSM8K_MIN_SCORE = 0.88


class TestDllmFa3CudaGraph(CustomTestCase):
    """A dLLM server on FA3 answers GSM8K through captured denoising graphs."""

    cuda_graph_args: tuple = ("--cuda-graph-bs-decode", "1", "2", "3", "4")

    @classmethod
    def setUpClass(cls):
        cls.process = popen_launch_server(
            _MODEL,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[*_SERVER_ARGS, *cls.cuda_graph_args],
        )

    @classmethod
    def tearDownClass(cls):
        terminate_and_kill_process_tree(cls.process)

    def test_attention_backend(self):
        # A server that fell back to FlashInfer would pass test_gsm8k too.
        server_info = requests.get(DEFAULT_URL_FOR_TEST + "/server_info", timeout=10)
        self.assertEqual(server_info.json()["attention_backend"], "fa3")

    def test_gsm8k(self):
        args = SimpleNamespace(
            base_url=DEFAULT_URL_FOR_TEST,
            model=_MODEL,
            eval_name="gsm8k",
            num_examples=200,
            num_threads=128,
            max_tokens=512,
        )
        metrics = run_sgl_eval(args)
        self.assertGreater(metrics["score"], _GSM8K_MIN_SCORE)


class TestDllmFa3Eager(TestDllmFa3CudaGraph):
    """With CUDA graphs off, denoising forwards on FA3 must not crash."""

    cuda_graph_args = (
        "--cuda-graph-backend-decode",
        "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
    )


if __name__ == "__main__":
    unittest.main(verbosity=3)
