"""Measure warm TTFT against a fresh benchmark/glm52/launch_a5.sh server."""

import json
import random
import statistics
import time
import unittest

import requests

PREFIX = 990_000
TOTAL = 1_000_000
CACHE_BLOCK = 128 * 8  # One page across the DCP group.


class TestGLM52A5(unittest.TestCase):
    def generate(self, tokens):
        payload = {
            "input_ids": tokens,
            "sampling_params": {"temperature": 0, "max_new_tokens": 1},
            "stream": True,
        }
        start = time.perf_counter()
        ttft = None
        with requests.post(
            "http://127.0.0.1:30115/generate",
            json=payload,
            stream=True,
            timeout=(10, 1800),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b"data: "):
                    continue
                if line == b"data: [DONE]":
                    break
                event = json.loads(line[6:])
                if event.get("output_ids") and ttft is None:
                    ttft = time.perf_counter() - start
                meta = event["meta_info"]
                if meta.get("finish_reason"):
                    self.assertNotEqual(meta["finish_reason"]["type"], "abort")
                    self.assertEqual(meta["prompt_tokens"], len(tokens))
                    self.assertEqual(meta["completion_tokens"], 1)
                    self.assertIsNotNone(ttft)
                    return ttft, meta["cached_tokens"]
        self.fail("Stream ended without a finished response")

    def test_shared_prefix(self):
        rng = random.Random(4)
        prefix = rng.choices(range(1000, 30000), k=PREFIX)
        cold, cached = self.generate(prefix)
        print(f"Prime {cold:.3f}s, cached {cached}", flush=True)
        self.assertLess(cached, CACHE_BLOCK)
        samples = []
        for i in range(16):
            # Diverge immediately so no previous suffix can be reused.
            suffix = [100 + i] + rng.choices(range(1000, 30000), k=TOTAL - PREFIX - 1)
            ttft, cached = self.generate(prefix + suffix)
            print(f"Request {i + 1} {ttft:.3f}s, cached {cached}", flush=True)
            self.assertGreaterEqual(cached, PREFIX // CACHE_BLOCK * CACHE_BLOCK)
            self.assertLessEqual(cached, PREFIX)
            samples.append(ttft)
        mean = statistics.mean(samples)
        print(f"Warm mean TTFT {mean:.3f}s")
        self.assertLessEqual(mean, 14.0)


if __name__ == "__main__":
    unittest.main()
