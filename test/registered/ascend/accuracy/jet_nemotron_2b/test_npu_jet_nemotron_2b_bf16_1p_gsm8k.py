import os
import unittest
from types import SimpleNamespace

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.run_eval import run_eval
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=150, suite="nightly-test-1-npu-a3", nightly=True)

MODEL_PATH = os.environ.get("JET_NEMOTRON_2B_MODEL_PATH", "jet-ai/Jet-Nemotron-2B")


class TestNPUJetNemotron2BGSM8K(CustomTestCase):
    def test_gsm8k_decode_graph(self):
        process = popen_launch_server(
            MODEL_PATH,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            device="npu",
            env={"SGLANG_USE_MODELSCOPE": "false"},
            other_args=[
                "--device",
                "npu",
                "--tp-size",
                "1",
                "--dtype",
                "bfloat16",
                "--mem-fraction-static",
                "0.70",
                "--attention-backend",
                "ascend",
                "--linear-attn-backend",
                "triton",
                "--cuda-graph-backend-prefill",
                "disabled",
                "--cuda-graph-backend-decode",
                "full",
            ],
        )
        try:
            metrics = run_eval(
                SimpleNamespace(
                    base_url=DEFAULT_URL_FOR_TEST,
                    model=MODEL_PATH,
                    eval_name="gsm8k",
                    api="completion",
                    num_shots=5,
                    num_examples=100,
                    num_threads=8,
                    max_tokens=512,
                    temperature=0.0,
                )
            )
            self.assertGreaterEqual(metrics["score"], 0.65)
        finally:
            kill_process_tree(process.pid)


if __name__ == "__main__":
    unittest.main()
