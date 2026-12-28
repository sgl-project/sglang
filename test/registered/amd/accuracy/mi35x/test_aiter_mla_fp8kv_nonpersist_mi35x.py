"""DeepSeek-V2-Lite on the aiter MLA non-persistent decode with an fp8 KV cache.

Regression test for sgl-project/sglang#51278. With ``SGLANG_AITER_MLA_PERSIST=0``
and ``--kv-cache-dtype fp8_e4m3``, decode runs the non-persistent fp8 qh16 MLA
kernel. Under decode CUDA graph its split count comes from the graph-sized
``kv_indices``, so it is larger than the number of KV splits stage 1 fills,
and an aiter whose stage-2 reduce merges splits nobody wrote returns garbage.
It shows when requests come one at a time (batch-size-1 graphs over a short
KV): GSM8K drops to near 0 and generations collapse into repeated tokens.
A concurrent GSM8K run does not catch it, and eager decode hides it, so this
test sends the questions one by one with the decode graph on.
"""

import importlib.metadata
import json
import re
import unittest

import requests

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)
from sglang.utils import download_and_cache_file

register_amd_ci(est_time=180, suite="base-b-test-1-gpu-small-amd-mi35x")

MODEL = "deepseek-ai/DeepSeek-V2-Lite"
GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
NUM_SHOTS = 5
NUM_QUESTIONS = 50
# Healthy runs score 0.24-0.36 on these 50 questions; the bug scores 0-0.04.
ACCURACY_THRESHOLD = 0.15

# The rocm720 images hold aiter at 285579b6 (docker/rocm.Dockerfile), which
# predates the fix, so this test fails there. The skip keys on the commit the
# installed aiter was built from (its version, e.g. 0.1.26.dev144+g285579b62),
# as the AMD CI's aiter check does, not on a probe of the bug: any other aiter
# without the fix still fails the test.
# TODO: remove this skip once the rocm720 aiter pin moves past 285579b6.
ROCM720_HELD_AITER_COMMIT = "285579b6"


def _aiter_is_rocm720_held_pin() -> bool:
    try:
        version = importlib.metadata.version("amd-aiter")
    except importlib.metadata.PackageNotFoundError:
        return False
    return f"+g{ROCM720_HELD_AITER_COMMIT}" in version


def _last_number(text: str):
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return int(nums[-1]) if nums else None


def _is_degenerate(text: str) -> bool:
    """True when the tail of a generation is a run of the same few words."""
    words = text.split()
    return len(words) >= 20 and len(set(words[-40:])) <= 6


@unittest.skipIf(
    _aiter_is_rocm720_held_pin(),
    "aiter is held at 285579b6 on the rocm720 images (docker/rocm.Dockerfile), "
    "which lacks the fix for sgl-project/sglang#51278.",
)
class TestAiterMlaFp8KvNonPersistent(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = MODEL
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--attention-backend",
                "aiter",
                "--kv-cache-dtype",
                "fp8_e4m3",
                "--disable-radix-cache",
            ],
            env={"SGLANG_AITER_MLA_PERSIST": "0"},
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            terminate_and_kill_process_tree(cls.process)

    def test_gsm8k_sequential(self):
        with open(download_and_cache_file(GSM8K_URL)) as f:
            lines = [json.loads(line) for line in f]
        few_shot = "".join(
            f"Question: {l['question']}\nAnswer: {l['answer']}\n\n"
            for l in lines[:NUM_SHOTS]
        )
        correct = 0
        degenerate = []
        for l in lines[NUM_SHOTS : NUM_SHOTS + NUM_QUESTIONS]:
            resp = requests.post(
                self.base_url + "/generate",
                json={
                    "text": few_shot + f"Question: {l['question']}\nAnswer:",
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 384,
                        "stop": ["Question", "\n\n\n"],
                    },
                },
                timeout=120,
            )
            resp.raise_for_status()
            text = resp.json()["text"]
            correct += _last_number(text) == _last_number(l["answer"].split("####")[-1])
            if _is_degenerate(text):
                degenerate.append(text[-200:])
        accuracy = correct / NUM_QUESTIONS
        print(f"{accuracy=:.3f} degenerate={len(degenerate)}/{NUM_QUESTIONS}")
        self.assertEqual(degenerate, [], f"{len(degenerate)} degenerate outputs")
        self.assertGreaterEqual(accuracy, ACCURACY_THRESHOLD)


if __name__ == "__main__":
    unittest.main()
