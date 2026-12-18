"""--kv-cache-dtype nvfp4 on Hopper (SM90): the sm90_nvfp4 backend end to end.

- GSM8K through the server (decode CUDA graphs, radix-cache hits on the shared few-shot prefix);
- a long prompt with a fact in its middle, prefilled in several chunks (continuation chunks attend to NVFP4 pages),
  then sent again (radix-cache hit: the whole prefix is read from the pages); both answers must contain the fact.
"""

import random
import unittest

import requests

from sglang.srt.utils import get_device_sm, kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.run_eval import gsm8k_completion_args, run_eval
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    popen_launch_server,
)

register_cuda_ci(est_time=300, stage="base-b", runner_config="1-gpu-large")

# Measured on H200 with Llama-3.1-8B-Instruct: see the PR description.
GSM8K_MIN_SCORE = 0.70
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
class TestSM90NVFP4KVCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--kv-cache-dtype",
                "nvfp4",
                "--chunked-prefill-size",
                str(CHUNK),
            ],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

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

    def test_server_uses_sm90_nvfp4(self):
        info = requests.get(self.base_url + "/get_server_info", timeout=60).json()
        self.assertEqual(info.get("kv_cache_dtype"), "nvfp4")
        self.assertEqual(info.get("decode_attention_backend"), "sm90_nvfp4")
        self.assertEqual(info.get("page_size"), 64)

    def test_chunked_prefill_and_radix_hit(self):
        secret = 7481
        prompt = _needle_prompt(secret)
        first = self._generate(prompt)
        self.assertGreater(first["meta_info"]["prompt_tokens"], 4 * CHUNK)
        self.assertIn(str(secret), first["text"])
        second = self._generate(prompt)
        self.assertGreater(second["meta_info"]["cached_tokens"], 3 * CHUNK)
        self.assertIn(str(secret), second["text"])

    def test_gsm8k(self):
        args = gsm8k_completion_args(
            self.base_url, self.model, num_examples=1319, num_threads=128
        )
        metrics = run_eval(args)
        print(metrics)
        self.assertGreater(metrics["score"], GSM8K_MIN_SCORE)


if __name__ == "__main__":
    unittest.main()
