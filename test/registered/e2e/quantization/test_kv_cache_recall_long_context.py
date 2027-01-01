"""Exact recall of 32 key lookups at 8k and 32k context, BF16 against fp4_mx_block16 KV.

The context is a list of random records such as k3f9a2: 48213907, and each request asks
for the value of one key spread evenly through it. GSM8K style accuracy tests use short
prompts, so KV cache error that grows with context length never reaches them.
fp4_mx_block16 at 32k is an expected failure (issue 56197); it flips to an unexpected
success, and fails this file, once the format keeps recall at long context.
"""

import random
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

import requests
from transformers import AutoTokenizer

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=240, stage="extra-a", runner_config="1-gpu-large")
register_amd_ci(est_time=240, stage="extra-a", runner_config="1-gpu-large-amd")

MODEL = "Qwen/Qwen3-4B"
LENGTHS = (8192, 32768)
LOOKUPS = 32
MIN_CORRECT = 30


def build_recall_prompts(tokenizer, target_tokens, seed=0, lookups=LOOKUPS):
    # target_tokens bounds records + blank line + all lookup lines with their values,
    # in a fixed shuffled order, so a single request stays a few tokens under it.
    # With seed 0 and Qwen3-4B's tokenizer this reproduces the 8k and 32k prompts of
    # issue 56197 (context sha256 655fbd47... and 4c2ad15d...).
    rng = random.Random(seed)
    pool = max(target_tokens // 4, lookups)
    keys = [f"k{x:05x}" for x in rng.sample(range(16**5), pool)]
    values = [f"{rng.randrange(10**8):08d}" for _ in range(pool)]
    order = list(range(lookups))
    random.Random(seed + 1).shuffle(order)

    def picks(n):
        return [round(i * (n - 1) / (lookups - 1)) for i in range(lookups)]

    def build(n):
        context = "".join(f"{keys[j]}: {values[j]}\n" for j in range(n)) + "\n"
        p = picks(n)
        return context, context + "".join(
            f"{keys[p[i]]}: {values[p[i]]}\n" for i in order
        )

    lo, hi = lookups, pool
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(tokenizer(build(mid)[1]).input_ids) <= target_tokens:
            lo = mid
        else:
            hi = mid - 1
    context, _ = build(lo)
    return context, [(keys[j], values[j]) for j in picks(lo)]


def count_correct(outputs, expected):
    return sum(out.startswith(value) for out, value in zip(outputs, expected))


class _KVRecallBase(CustomTestCase):
    kv_cache_dtype = None
    process = None

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        tokenizer = AutoTokenizer.from_pretrained(MODEL)
        cls.process = popen_launch_server(
            MODEL,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--attention-backend",
                "triton",
                "--kv-cache-dtype",
                cls.kv_cache_dtype,
                "--context-length",
                "40960",
                "--max-total-tokens",
                "40000",
            ],
        )
        # Generate everything here, once: CustomTestCase retries a failing test method
        # in CI, and the expected failure must not pay for a second 32k pass.
        cls.correct = {}
        for length in LENGTHS:
            start = time.perf_counter()
            context, pairs = build_recall_prompts(
                tokenizer=tokenizer, target_tokens=length
            )
            prompts = [f"{context}{key}: " for key, _ in pairs]
            # The first request fills the radix cache with the shared context.
            outputs = [cls._generate(prompts[0])]
            with ThreadPoolExecutor(len(prompts) - 1) as pool:
                outputs += list(pool.map(cls._generate, prompts[1:]))
            expected = [value for _, value in pairs]
            cls.correct[length] = count_correct(outputs=outputs, expected=expected)
            print(
                f"{cls.kv_cache_dtype} {length}: {cls.correct[length]}/{LOOKUPS} "
                f"correct, {time.perf_counter() - start:.1f} s",
                flush=True,
            )
            for out, value in zip(outputs, expected):
                if not out.startswith(value):
                    print(f"  expected {value}, got {out!r}", flush=True)

    @classmethod
    def tearDownClass(cls):
        if cls.process is not None:
            terminate_and_kill_process_tree(cls.process)

    @classmethod
    def _generate(cls, text):
        response = requests.post(
            cls.base_url + "/generate",
            json={
                "text": text,
                "sampling_params": {"temperature": 0, "max_new_tokens": 16},
            },
            timeout=600,
        )
        response.raise_for_status()
        return response.json()["text"]


class TestKVRecallBF16(_KVRecallBase):
    kv_cache_dtype = "auto"

    def test_recall_8k(self):
        self.assertGreaterEqual(self.correct[8192], MIN_CORRECT)

    def test_recall_32k(self):
        self.assertGreaterEqual(self.correct[32768], MIN_CORRECT)


class TestKVRecallFP4MXBlock16(_KVRecallBase):
    kv_cache_dtype = "fp4_mx_block16"

    def test_recall_8k(self):
        self.assertGreaterEqual(self.correct[8192], MIN_CORRECT)

    # https://github.com/sgl-project/sglang/issues/56197: the power of two block scale
    # loses exact recall at 32k (10 of 32 on an H100).
    @unittest.expectedFailure
    def test_recall_32k(self):
        self.assertGreaterEqual(self.correct[32768], MIN_CORRECT)


if __name__ == "__main__":
    unittest.main()
