import importlib.util
import os
import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_mlx_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    try_cached_model,
)

register_mlx_ci(est_time=60, suite="extra-e2e-test-mlx")

_HAS_MLX = importlib.util.find_spec("mlx") is not None

MODEL_PATH = os.environ.get("SGLANG_MLX_TEST_MODEL", "mlx-community/Qwen3-0.6B-4bit")
# Long enough that most answer tokens come from chained decode steps.
ANSWER_TOKENS = 64
PROMPT_IDS = list(range(1000, 1032))


@unittest.skipUnless(_HAS_MLX, "requires mlx (Apple Silicon only)")
class TestMlxChainedDecodePrefixCache(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        env = os.environ.copy()
        env["SGLANG_USE_MLX"] = "1"
        cls.process = popen_launch_server(
            try_cached_model(MODEL_PATH),
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=["--context-length", "2048", "--mem-fraction-static", "0.5"],
            env=env,
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def _generate(self, input_ids):
        resp = requests.post(
            f"{self.base_url}/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": ANSWER_TOKENS,
                    "ignore_eos": True,
                },
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()

    def test_next_turn_reads_the_answer_from_the_prefix_cache(self):
        """Chained decode steps booked no KV slot, so a next turn replaying the
        answer recomputed it in prefill instead of reading the cache (#54545)."""
        answer_ids = self._generate(PROMPT_IDS)["output_ids"]
        self.assertEqual(len(answer_ids), ANSWER_TOKENS)

        next_turn = self._generate(PROMPT_IDS + answer_ids + PROMPT_IDS[:8])

        # The last answer token is sampled but never fed, so it has no KV.
        self.assertGreaterEqual(
            next_turn["meta_info"]["cached_tokens"],
            len(PROMPT_IDS) + ANSWER_TOKENS - 1,
        )


if __name__ == "__main__":
    unittest.main()
