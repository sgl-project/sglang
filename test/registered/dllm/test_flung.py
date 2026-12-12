import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.run_eval import run_eval
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=900, stage="extra-a", runner_config="1-gpu-large")

MODEL = "black-forest-labs/flung-8b"
MAX_RUNNING_REQUESTS = 16
REQUEST_TIMEOUT_S = 600
GSM8K_EXAMPLES = 200
GSM8K_MIN_SCORE = 0.80
SAMPLING = {"temperature": 0.3, "top_p": 0.9}
QUESTION = (
    "A train leaves at 9:40 and arrives at 13:15. How long is the trip in minutes?"
)


class FlungServerTests:
    extra_args = []

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            MODEL,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--dllm-algorithm",
                "FlungSDE",
                "--max-running-requests",
                str(MAX_RUNNING_REQUESTS),
                "--mem-fraction-static",
                "0.85",
                *cls.extra_args,
            ],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def _chat(self, content=QUESTION, **body):
        return requests.post(
            self.base_url + "/v1/chat/completions",
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 2048,
                **SAMPLING,
                **body,
            },
            timeout=REQUEST_TIMEOUT_S,
        )

    def test_gsm8k(self):
        metrics = run_eval(
            SimpleNamespace(
                base_url=self.base_url,
                model=MODEL,
                eval_name="gsm8k",
                api="chat",
                num_shots=0,
                num_examples=GSM8K_EXAMPLES,
                num_threads=MAX_RUNNING_REQUESTS,
                max_tokens=1024,
                **SAMPLING,
            )
        )
        print(f"{metrics=}")
        self.assertGreater(metrics["score"], GSM8K_MIN_SCORE)

    def test_reply_ends_at_im_end(self):
        response = self._chat(seed=1973)
        response.raise_for_status()
        choice = response.json()["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertIn("215", choice["message"]["content"])

    def test_max_tokens_truncates_the_last_block(self):
        response = self._chat(
            "Count from 1 to 500, separated by commas.", max_tokens=100, seed=1
        )
        response.raise_for_status()
        data = response.json()
        self.assertEqual(data["choices"][0]["finish_reason"], "length")
        self.assertEqual(data["usage"]["completion_tokens"], 100)

    def test_seed_reproduces_the_reply(self):
        replies = [self._chat(seed=1973).json() for _ in range(2)]
        texts = [reply["choices"][0]["message"]["content"] for reply in replies]
        self.assertEqual(texts[0], texts[1])

    def test_concurrent_requests(self):
        with ThreadPoolExecutor(max_workers=MAX_RUNNING_REQUESTS) as pool:
            responses = list(
                pool.map(
                    lambda seed: self._chat(seed=seed), range(MAX_RUNNING_REQUESTS)
                )
            )
        for response in responses:
            response.raise_for_status()
            choice = response.json()["choices"][0]
            self.assertEqual(choice["finish_reason"], "stop")
            self.assertTrue(choice["message"]["content"].strip())

    def test_temperature_zero(self):
        response = self._chat(temperature=0)
        response.raise_for_status()
        self.assertEqual(response.json()["choices"][0]["finish_reason"], "stop")

    def test_refuses_unsupported_requests(self):
        for body in ({"top_k": 5}, {"min_p": 0.1}, {"logprobs": True}):
            with self.subTest(**body):
                response = self._chat(max_tokens=32, **body)
                self.assertEqual(response.status_code, 400)
                self.assertIn("FlungSDE", response.text)


class TestFlungFDFO(FlungServerTests, CustomTestCase):
    pass


class TestFlungSync(FlungServerTests, CustomTestCase):
    extra_args = ["--no-dllm-fdfo"]


if __name__ == "__main__":
    unittest.main()
