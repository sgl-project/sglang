"""HiDraft end to end: with DFLASH, greedy outputs match native DFLASH on short
prompts and on long prompts that exceed the draft budget (far pages picked, draft
KV tiered to host memory). HiDraft only changes proposals, never verification."""

import random
import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_DRAFT_MODEL_DFLASH,
    DEFAULT_TARGET_MODEL_DFLASH,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=300, stage="extra-a", runner_config="1-gpu-small")

COMMON_ARGS = [
    "--mem-fraction-static",
    "0.7",
    "--context-length",
    "32768",
    "--disable-radix-cache",
    "--speculative-algorithm",
    "DFLASH",
    "--speculative-draft-model-path",
    DEFAULT_DRAFT_MODEL_DFLASH,
]


def _prompts() -> list[str]:
    rng = random.Random(0)
    facts = "\n".join(
        f"Record {i}: the access code for locker {i} is {rng.randint(100000, 999999)}."
        for i in range(700)
    )
    return [
        "The capital of France is",
        "Write a Python function that checks whether a string is a palindrome.",
        f"{facts}\n\nWhat is the access code for locker 41? Answer:",
        f"{facts}\n\nList the access codes for lockers 3, 250 and 611:",
    ]


def _generate(base_url: str, prompts: list[str]) -> list[str]:
    # One request at a time so both servers verify with the same batch shapes.
    return [
        requests.post(
            base_url + "/generate",
            json={
                "text": p,
                "sampling_params": {"temperature": 0, "max_new_tokens": 64},
            },
            timeout=600,
        ).json()["text"]
        for p in prompts
    ]


def _launch(other_args: list[str]):
    return popen_launch_server(
        DEFAULT_TARGET_MODEL_DFLASH,
        DEFAULT_URL_FOR_TEST,
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        other_args=COMMON_ARGS + other_args,
    )


class TestHiDraftDFlash(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompts = _prompts()
        process = _launch([])
        try:
            cls.reference = _generate(DEFAULT_URL_FOR_TEST, cls.prompts)
        finally:
            kill_process_tree(process.pid)
        cls.process = _launch(["--enable-hidraft"])

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_greedy_matches_native(self):
        self.assertEqual(_generate(DEFAULT_URL_FOR_TEST, self.prompts), self.reference)

    def test_repeat_is_deterministic(self):
        first = _generate(DEFAULT_URL_FOR_TEST, self.prompts[2:3])
        second = _generate(DEFAULT_URL_FOR_TEST, self.prompts[2:3])
        self.assertEqual(first, second)
        self.assertIsNone(self.process.poll())


if __name__ == "__main__":
    unittest.main()
