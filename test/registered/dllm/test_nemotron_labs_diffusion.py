"""Nemotron-Labs-Diffusion serving with --dllm-algorithm NemotronFastDiffuser.

The same checkpoint served autoregressively is test_nemotron_labs_diffusion_ar.py
(extra-a); the CUDA step's exact parity with the CPU reference is
test_nemotron_labs_diffusion_step_parity.py (nightly).
"""

import unittest
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=743, stage="base-b", runner_config="1-gpu-large")

MODEL = "nvidia/Nemotron-Labs-Diffusion-8B"
CASES = [
    ("Reply with just the answer. What is 15% of 240?", "36"),
    ("Reply with just the name. What is the capital of France?", "Paris"),
    ("Translate to French: The cat is sleeping.", "chat"),
    ("Explain in one short sentence why ice floats on water.", "less dense"),
]
GREEDY_ONLY = "NemotronFastDiffuser supports greedy decoding"


class NemotronLabsDiffusionServingMixin:
    """Checks that hold with and without a dLLM algorithm (subclasses set it)."""

    algorithm = None

    @classmethod
    def setUpClass(cls):
        cls.url = DEFAULT_URL_FOR_TEST
        args = [
            "--context-length",
            "4096",
            "--max-running-requests",
            "4",
            "--max-total-tokens",
            "8192",
            "--cuda-graph-bs-decode",
            "1",
            "2",
            "4",
        ]
        if cls.algorithm is not None:
            args += ["--dllm-algorithm", cls.algorithm]
        cls.process = popen_launch_server(
            MODEL, cls.url, timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH, other_args=args
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)

    def generate(self, case):
        question, answer = case
        response = requests.post(
            self.url + "/v1/chat/completions",
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": question}],
                "temperature": 0,
                "max_tokens": 256,
            },
            timeout=180,
        )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"]
        self.assertIn(answer, text)
        return text

    def test_distinct_concurrent_requests(self):
        for case in CASES:
            self.generate(case)
        for concurrency in (2, 3, 4):
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                list(pool.map(self.generate, CASES[:concurrency]))

    def test_max_new_tokens_is_exact(self):
        for limit in (1, 31, 33):
            response = requests.post(
                self.url + "/generate",
                json={
                    "text": "Count from one to one hundred:",
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": limit,
                        "ignore_eos": True,
                    },
                },
                timeout=180,
            )
            response.raise_for_status()
            data = response.json()
            self.assertEqual(data["meta_info"]["completion_tokens"], limit)
            self.assertNotIn(100, data["output_ids"])


class TestNemotronLabsDiffusion(NemotronLabsDiffusionServingMixin, CustomTestCase):
    algorithm = "NemotronFastDiffuser"

    def test_rejects_non_greedy_requests(self):
        for unsupported in (
            {"temperature": 1},
            {"frequency_penalty": 0.5},
            {"logprobs": True},
        ):
            with self.subTest(unsupported=unsupported):
                response = requests.post(
                    self.url + "/v1/chat/completions",
                    json={
                        "model": MODEL,
                        "messages": [{"role": "user", "content": CASES[0][0]}],
                        "temperature": 0,
                        "max_tokens": 32,
                        **unsupported,
                    },
                    timeout=180,
                )
                self.assertEqual(response.status_code, 400)
                self.assertIn(GREEDY_ONLY, response.text)
        readout = requests.post(
            self.url + "/generate",
            json={
                "text": CASES[0][0],
                "sampling_params": {"temperature": 0, "max_new_tokens": 0},
                "return_logprob": True,
                "logprob_start_len": 0,
                "token_indices_to_pool": [0],
            },
            timeout=180,
        )
        self.assertEqual(readout.status_code, 400)
        self.assertIn(GREEDY_ONLY, readout.text)
        # A rejected request leaves the server able to serve the next one.
        self.generate(CASES[0])

    def test_sessions(self):
        url = self.url
        sid = requests.post(
            url + "/open_session",
            json={"capacity_of_str_len": 1024},
            timeout=60,
        ).json()
        try:
            s0 = requests.post(
                url + "/generate",
                json={
                    "input_ids": [10, 11, 12],
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 4,
                        "ignore_eos": True,
                    },
                    "session_params": {"id": sid},
                },
                timeout=60,
            )
            s0.raise_for_status()
            s0_data = s0.json()
            self.assertEqual(s0_data["meta_info"]["completion_tokens"], 4)
            s1 = requests.post(
                url + "/generate",
                json={
                    "input_ids": [13],
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 4,
                        "ignore_eos": True,
                    },
                    "session_params": {"id": sid, "rid": s0_data["meta_info"]["id"]},
                },
                timeout=60,
            )
            s1.raise_for_status()
            self.assertEqual(s1.json()["meta_info"]["completion_tokens"], 4)
            stop_id = s0_data["output_ids"][0]
            s_stop = requests.post(
                url + "/generate",
                json={
                    "input_ids": [10, 11, 12],
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 32,
                        "stop_token_ids": [stop_id],
                    },
                    "session_params": {"id": sid},
                },
                timeout=60,
            )
            s_stop.raise_for_status()
            s_stop_data = s_stop.json()
            self.assertEqual(s_stop_data["meta_info"]["completion_tokens"], 1)
            s_cont = requests.post(
                url + "/generate",
                json={
                    "input_ids": [13],
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 4,
                        "ignore_eos": True,
                    },
                    "session_params": {
                        "id": sid,
                        "rid": s_stop_data["meta_info"]["id"],
                    },
                },
                timeout=60,
            )
            s_cont.raise_for_status()
            s_cont_data = s_cont.json()
            self.assertEqual(s_cont_data["meta_info"]["prompt_tokens"], 5)
            self.assertEqual(s_cont_data["meta_info"]["completion_tokens"], 4)
            for suffix, extra, expected_err in (
                (
                    "penalty",
                    {
                        "sampling_params": {
                            "temperature": 0,
                            "frequency_penalty": 0.5,
                            "max_new_tokens": 4,
                        }
                    },
                    GREEDY_ONLY,
                ),
                (
                    "logprob",
                    {
                        "return_logprob": True,
                        "sampling_params": {"temperature": 0, "max_new_tokens": 4},
                    },
                    GREEDY_ONLY,
                ),
                (
                    "routed_experts",
                    {
                        "return_routed_experts": True,
                        "routed_experts_start_len": 99,
                        "sampling_params": {"temperature": 0, "max_new_tokens": 4},
                    },
                    "routed_experts_start_len",
                ),
            ):
                with self.subTest(rejected=suffix):
                    bad_rid = f"{sid}-rejected-{suffix}"
                    s_bad = requests.post(
                        url + "/generate",
                        json={
                            "rid": bad_rid,
                            "input_ids": [14, 15, 16],
                            "session_params": {"id": sid},
                            **extra,
                        },
                        timeout=60,
                    )
                    self.assertEqual(s_bad.status_code, 400)
                    self.assertIn(expected_err, s_bad.text)
                    s_bad_child = requests.post(
                        url + "/generate",
                        json={
                            "input_ids": [17],
                            "sampling_params": {"temperature": 0, "max_new_tokens": 4},
                            "session_params": {"id": sid, "rid": bad_rid},
                        },
                        timeout=60,
                    )
                    self.assertEqual(s_bad_child.status_code, 400)
                    self.assertIn("Invalid request session id", s_bad_child.text)
        finally:
            requests.post(url + "/close_session", json={"session_id": sid}, timeout=60)
        bad_stream_open = requests.post(
            url + "/open_session",
            json={"capacity_of_str_len": 1024, "streaming": True},
            timeout=60,
        )
        self.assertEqual(bad_stream_open.status_code, 400)
        bad_stream_msg = bad_stream_open.json()["error"]["message"]
        self.assertIn("ordinary session", bad_stream_msg)
        self.assertNotIn("--enable-streaming-session", bad_stream_msg)


if __name__ == "__main__":
    unittest.main()
