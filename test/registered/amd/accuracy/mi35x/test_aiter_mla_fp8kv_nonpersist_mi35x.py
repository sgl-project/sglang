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
import os
import re
import unittest
from decimal import Decimal, InvalidOperation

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
GSM8K_CACHE = "/tmp/gsm8k_test_aiter_mla_fp8kv_nonpersist.jsonl"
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

_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_DECODE_GRAPH_METRIC_RE = re.compile(
    r'sglang:cuda_graph_passes_total\{[^}]*mode="decode_cuda_graph"[^}]*\}\s+([0-9.eE+-]+)'
)


def _aiter_is_rocm720_held_pin() -> bool:
    try:
        version = importlib.metadata.version("amd-aiter")
    except importlib.metadata.PackageNotFoundError:
        return False
    return f"+g{ROCM720_HELD_AITER_COMMIT}" in version


def _last_number(text: str):
    target = text.split("####")[-1] if "####" in text else text
    matches = _NUM_RE.findall(target)
    if not matches and "####" in text:
        matches = _NUM_RE.findall(text)
    if not matches:
        return None
    try:
        return Decimal(matches[-1].replace(",", "")).normalize()
    except InvalidOperation:
        return None


def _is_degenerate(text: str, output_ids=None) -> bool:
    """True when a generation collapses into repeated tokens or words."""
    if output_ids and len(output_ids) >= 64:
        tail = output_ids[-64:]
        for period in (1, 2):
            if all(tail[i] == tail[i % period] for i in range(len(tail))):
                return True
    if len(text) >= 64 and len(set(text[-64:])) <= 3:
        return True
    words = text.split()
    return len(words) >= 20 and len(set(words[-40:])) <= 6


def _load_gsm8k_rows(cache_path: str = GSM8K_CACHE):
    path = download_and_cache_file(GSM8K_URL, filename=cache_path)
    with open(path) as f:
        lines = [json.loads(line) for line in f if line.strip()]
    if len(lines) < NUM_SHOTS + NUM_QUESTIONS and cache_path == GSM8K_CACHE:
        os.remove(path)
        path = download_and_cache_file(GSM8K_URL, filename=cache_path)
        with open(path) as f:
            lines = [json.loads(line) for line in f if line.strip()]
    if len(lines) < NUM_SHOTS + NUM_QUESTIONS:
        raise AssertionError(
            f"Expected at least {NUM_SHOTS + NUM_QUESTIONS} GSM8K rows, got {len(lines)}"
        )
    return lines[:NUM_SHOTS], lines[NUM_SHOTS : NUM_SHOTS + NUM_QUESTIONS]


def _decode_graph_passes(base_url: str) -> float:
    resp = requests.get(base_url + "/metrics", timeout=30)
    resp.raise_for_status()
    return sum(float(m) for m in _DECODE_GRAPH_METRIC_RE.findall(resp.text))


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
                "--enable-metrics",
            ],
            env={"SGLANG_AITER_MLA_PERSIST": "0"},
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            terminate_and_kill_process_tree(cls.process)

    def test_helpers(self):
        self.assertEqual(_last_number("#### 64"), Decimal("64"))
        self.assertEqual(_last_number("#### $64.00"), Decimal("64"))
        self.assertNotEqual(_last_number("#### $0.64"), Decimal("64"))
        self.assertEqual(_last_number("#### 1,234.00"), Decimal("1234"))
        self.assertEqual(_last_number("#### -42"), Decimal("-42"))
        self.assertIsNone(_last_number("no numbers here"))

        self.assertTrue(_is_degenerate("!" * 120))
        self.assertTrue(_is_degenerate("x", output_ids=[1, 2] * 36))
        self.assertTrue(_is_degenerate(" ".join(["repeat"] * 25)))
        self.assertFalse(
            _is_degenerate(
                "First add 12 and 15 to get 27, then multiply by 3 for 81, "
                "and finally subtract 17 leaving 64 as the remaining total."
            )
        )

    def test_gsm8k_sequential(self):
        shot_rows, eval_rows = _load_gsm8k_rows()
        self.assertEqual(len(shot_rows), NUM_SHOTS)
        self.assertEqual(len(eval_rows), NUM_QUESTIONS)

        few_shot = "".join(
            f"Question: {l['question']}\nAnswer: {l['answer']}\n\n" for l in shot_rows
        )
        passes_before = _decode_graph_passes(self.base_url)
        correct = 0
        degenerate = []
        for l in eval_rows:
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
            payload = resp.json()
            text = payload["text"]
            correct += _last_number(text) == _last_number(l["answer"].split("####")[-1])
            if _is_degenerate(text, payload.get("output_ids")):
                degenerate.append(text[-200:])
        passes_after = _decode_graph_passes(self.base_url)
        accuracy = correct / NUM_QUESTIONS
        print(
            f"{accuracy=:.3f} degenerate={len(degenerate)}/{NUM_QUESTIONS} "
            f"decode_graph_passes={passes_after - passes_before:.0f}"
        )
        self.assertGreater(
            passes_after,
            passes_before,
            "decode CUDA graph did not replay during sequential requests",
        )
        self.assertEqual(degenerate, [], f"{len(degenerate)} degenerate outputs")
        self.assertGreaterEqual(accuracy, ACCURACY_THRESHOLD)


if __name__ == "__main__":
    unittest.main()
