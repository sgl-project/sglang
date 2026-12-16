from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=173, stage="extra-a", runner_config="1-gpu-large")
register_amd_ci(est_time=330, suite="extra-a-test-1-gpu-large-amd")

import unittest
from types import SimpleNamespace

import requests

from sglang.srt.utils import is_hip
from sglang.test.run_eval import run_eval
from sglang.test.send_one import BenchArgs, send_one_prompt
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    is_in_amd_ci,
    is_in_ci,
    popen_launch_server,
    terminate_and_kill_process_tree,
    write_github_step_summary,
)


class TestBatchingFDFO(CustomTestCase):
    """End-to-end dLLM coverage on the default First-Done-First-Out scheduler."""

    @classmethod
    def setUpClass(cls):
        cls.model = "inclusionAI/LLaDA2.0-mini"
        cls.base_url = DEFAULT_URL_FOR_TEST

        other_args = [
            "--trust-remote-code",
            "--tp-size",
            "1",
            "--mem-fraction-static",
            "0.9",
            "--max-running-requests",
            "4",
            "--attention-backend",
            "flashinfer",
            "--dllm-algorithm",
            "LowConfidence",
            "--dllm-fdfo",
            "--cuda-graph-bs-decode",
            "1",
            "2",
            "3",
            "4",
        ]

        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            terminate_and_kill_process_tree(cls.process)

    def test_overlap_block_boundaries(self):
        response = requests.get(self.base_url + "/server_info", timeout=10)
        response.raise_for_status()
        state = response.json()["internal_states"][0]
        self.assertEqual(state["disable_overlap_schedule"], is_hip())

        # Exercise aligned, partial and multi-block prompts, then replay them
        # against the warm cache. A literal mask inside the prompt is immutable.
        prompts = [[12] * 32, [13] * 30 + [156895], [14] * 65]
        for _ in range(2):
            response = requests.post(
                self.base_url + "/generate",
                json={
                    "input_ids": prompts,
                    "sampling_params": {
                        "temperature": 0,
                        "ignore_eos": True,
                        "max_new_tokens": 33,
                    },
                },
                timeout=120,
            )
            response.raise_for_status()
            results = response.json()
            self.assertEqual(len(results), len(prompts))
            for result in results:
                self.assertEqual(result["meta_info"]["completion_tokens"], 33)
                self.assertNotIn(156895, result["output_ids"])

    def test_gsm8k(self):
        args = SimpleNamespace(
            base_url=self.base_url,
            model=self.model,
            eval_name="gsm8k",
            api="completion",
            max_tokens=512,
            num_examples=200,
            num_threads=128,
        )
        metrics = run_eval(args)
        print(f"{metrics=}")

        self.assertGreater(metrics["score"], 0.88)
        if is_in_amd_ci():
            self.assertGreater(metrics["output_throughput"], 80)
        else:
            self.assertGreater(metrics["output_throughput"], 450)

    def test_bs_1_speed(self):
        args = BenchArgs(port=int(self.base_url.split(":")[-1]), max_new_tokens=2048)
        acc_length, speed = send_one_prompt(args)

        print(f"{speed=:.2f}")

        if is_in_ci():
            write_github_step_summary(
                f"### test_bs_1_speed (llada2-mini FDFO) with tp1\n"
                f"{speed=:.2f} token/s\n"
            )
            if is_in_amd_ci():
                self.assertGreater(speed, 10)
            else:
                # Keep the existing floor for CI hosts with slower CPUs.
                self.assertGreater(speed, 200)


if __name__ == "__main__":
    unittest.main()
