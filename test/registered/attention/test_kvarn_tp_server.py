# SPDX-License-Identifier: Apache-2.0
"""Exercise real TP workers, collective communication and prefix reuse."""

import unittest
from typing import ClassVar

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.default_fixture import DefaultServerBase

register_cuda_ci(est_time=120, stage="base-b", runner_config="2-gpu-large")


class TestKVarNTPServer(DefaultServerBase):
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    other_args: ClassVar[list[str]] = [
        "--tp-size",
        "2",
        "--attention-backend",
        "kvarn",
        "--kv-cache-dtype",
        "kvarn_k4v4_g128",
        "--page-size",
        "128",
        "--max-running-requests",
        "4",
        "--dtype",
        "float16",
        "--context-length",
        "4096",
        "--chunked-prefill-size",
        "512",
        "--max-prefill-tokens",
        "1024",
        "--mem-fraction-static",
        "0.50",
        "--cuda-graph-bs-decode",
        "1",
        "2",
        "4",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--sampling-backend",
        "pytorch",
    ]

    def test_chunked_prefix(self):
        text = (
            "<|im_start|>user\nThe library access code is 59321. "
            + "Books are stored on wooden shelves. " * 100
            + "What is the library access code? Answer with digits only."
            "<|im_end|>\n<|im_start|>assistant\n"
        )
        self.flush_cache()
        for repeat in (False, True):
            response = requests.post(
                self.base_url + "/generate",
                json={
                    "text": text,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 16},
                },
                timeout=120,
            )
            response.raise_for_status()
            result = response.json()
            self.assertIn("59321", result["text"])
            cached = result["meta_info"]["cached_tokens"]
            if repeat:
                self.assertGreaterEqual(cached, 128)
            else:
                self.assertEqual(cached, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
