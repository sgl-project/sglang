"""--kv-cache-dtype nvfp4 on Hopper with a static K mean (--kv-cache-k-mean-path) on a Qwen2-family model.

Qwen2.5-7B-Instruct carries a large key bias in its first layer; without the mean its GSM8K score collapses under a
low-precision K cache (FP8 or NVFP4). The test computes the mean with the in-tree tool, then checks
- GSM8K through the server;
- a long prompt prefilled in chunks and sent again as a radix hit: the cached prefix holds K - mean and the new rows
  are shifted to match.
"""

import os
import random
import subprocess
import sys
import tempfile
import unittest

import requests

from sglang.srt.utils import get_device_sm, kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.run_eval import gsm8k_completion_args, run_eval
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    popen_launch_server,
)

register_cuda_ci(est_time=420, stage="base-b", runner_config="1-gpu-large")

MODEL = "Qwen/Qwen2.5-7B-Instruct"
# Measured on H200: see the PR description.
GSM8K_MIN_SCORE = 0.80
CHUNK = 1024


def _needle_prompt(secret: int, n_sentences: int = 600) -> str:
    rng = random.Random(0)
    words = (
        "river stone lamp orchard window harbor meadow lantern copper violet".split()
    )
    filler = [
        " ".join(rng.choice(words) for _ in range(9)).capitalize() + "."
        for _ in range(n_sentences)
    ]
    filler.insert(n_sentences // 2, f"The secret number is {secret}.")
    return (
        "Read the notes and answer the question.\n\n"
        + " ".join(filler)
        + "\n\nQuestion: What is the secret number? Answer with the number only.\nAnswer:"
    )


@unittest.skipIf(get_device_sm() != 90, "Test requires an SM90 (Hopper) GPU")
class TestSM90NVFP4KMean(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.dir = tempfile.TemporaryDirectory()
        cls.k_mean = os.path.join(cls.dir.name, "k_mean.safetensors")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sglang.srt.layers.quantization.kv_cache_k_mean",
                "--model-path",
                MODEL,
                "--output",
                cls.k_mean,
            ],
            check=True,
        )
        cls.process = popen_launch_server(
            MODEL,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--kv-cache-dtype",
                "nvfp4",
                "--kv-cache-k-mean-path",
                cls.k_mean,
                "--chunked-prefill-size",
                str(CHUNK),
            ],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)
        cls.dir.cleanup()

    def _generate(self, text: str) -> dict:
        resp = requests.post(
            self.base_url + "/generate",
            json={
                "text": text,
                "sampling_params": {"temperature": 0, "max_new_tokens": 8},
            },
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()

    def test_chunked_prefill_and_radix_hit(self):
        secret = 5926
        prompt = _needle_prompt(secret)
        first = self._generate(prompt)
        self.assertGreater(first["meta_info"]["prompt_tokens"], 4 * CHUNK)
        self.assertIn(str(secret), first["text"])
        second = self._generate(prompt)
        self.assertGreater(second["meta_info"]["cached_tokens"], 3 * CHUNK)
        self.assertIn(str(secret), second["text"])

    def test_gsm8k(self):
        args = gsm8k_completion_args(
            self.base_url, MODEL, num_examples=1319, num_threads=128
        )
        metrics = run_eval(args)
        print(metrics)
        self.assertGreater(metrics["score"], GSM8K_MIN_SCORE)


if __name__ == "__main__":
    unittest.main()
