from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=173, stage="extra-a", runner_config="1-gpu-large")
register_amd_ci(est_time=330, suite="extra-a-test-1-gpu-large-amd")

import unittest
from types import SimpleNamespace

import requests

from sglang.test.run_eval import run_eval
from sglang.test.send_one import BenchArgs, send_one_prompt
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    is_in_amd_ci,
    is_in_ci,
    parse_sse_stream,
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
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)

    def test_committed_stream_matches_non_streaming(self):
        url = f"{self.base_url}/generate"
        payload = {
            "text": "List the numbers from one to twenty in English:",
            "sampling_params": {
                "max_new_tokens": 69,
                "temperature": 0,
                "ignore_eos": True,
            },
        }
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        expected = response.json()
        with requests.post(
            url, json={**payload, "stream": True}, stream=True, timeout=120
        ) as response:
            response.raise_for_status()
            events, _ = parse_sse_stream(response)

        self.assertEqual(len(expected["output_ids"]), 69)
        self.assertTrue(any(0 < len(event["output_ids"]) < 69 for event in events[:-1]))
        previous_ids, previous_text = [], ""
        for event in events:
            ids, text = event["output_ids"], event["text"]
            self.assertEqual(ids[: len(previous_ids)], previous_ids)
            self.assertTrue(text.startswith(previous_text))
            previous_ids, previous_text = ids, text
        self.assertEqual(previous_ids, expected["output_ids"])
        self.assertEqual(previous_text, expected["text"])
        for event in events[:-1]:
            self.assertIsNone(event["meta_info"]["finish_reason"])
        self.assertEqual(
            events[-1]["meta_info"]["finish_reason"],
            expected["meta_info"]["finish_reason"],
        )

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
                # bs=1 dLLM decode is host-CPU bound (no overlap schedule, a sync
                # per denoising step); relax for CI hosts with slower CPUs
                self.assertGreater(speed, 200)


if __name__ == "__main__":
    unittest.main()
