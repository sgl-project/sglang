# SPDX-License-Identifier: Apache-2.0
import unittest
from concurrent.futures import ThreadPoolExecutor
from typing import ClassVar

import requests
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.default_fixture import DefaultServerBase

register_cuda_ci(est_time=200, stage="base-b", runner_config="1-gpu-small")


class TestKVarNServer(DefaultServerBase):
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    other_args: ClassVar[list[str]] = [
        "--attention-backend",
        "kvarn",
        "--kv-cache-dtype",
        "kvarn_k4v4",
        "--page-size",
        "64",
        "--max-running-requests",
        "4",
        "--dtype",
        "float16",
        "--context-length",
        "8704",
        "--chunked-prefill-size",
        "1024",
        "--max-prefill-tokens",
        "2048",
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

    def test_shared_prefix_and_reset(self):
        prefix = (
            "The library's access code is 59321. "
            + "In this library, books are stored on wooden shelves. " * 40
        )

        def generate(question, context=prefix):
            response = requests.post(
                self.base_url + "/generate",
                json={
                    "text": "<|im_start|>user\n"
                    + context
                    + question
                    + "<|im_end|>\n<|im_start|>assistant\n",
                    "sampling_params": {"temperature": 0, "max_new_tokens": 16},
                },
                timeout=120,
            )
            response.raise_for_status()
            output = response.json()
            if "--speculative-algorithm" in self.other_args:
                self.assertGreater(output["meta_info"]["spec_verify_ct"], 0)
            return output

        code = "What is the access code? Answer with digits only."
        material = "Which material are the shelves made from? One word."
        self.flush_cache()
        self.assertIn("59321", generate(code)["text"])
        with ThreadPoolExecutor(2) as executor:
            first, second = executor.map(generate, [code, material])
        self.assertIn("59321", first["text"])
        self.assertIn("wood", second["text"].lower())
        self.assertGreaterEqual(second["meta_info"]["cached_tokens"], 64)
        long_prefix = (
            "The meeting room is named Juniper. " + "The garden has many trees. " * 800
        )
        answer = generate(
            "What is the name of the meeting room? Answer with one word.", long_prefix
        )
        self.assertIn("juniper", answer["text"].lower())
        self.flush_cache()
        reset = generate(code)
        self.assertEqual(reset["meta_info"]["cached_tokens"], 0)
        self.assertIn("59321", reset["text"])


class TestKVarNSpecServer(TestKVarNServer):
    other_args = TestKVarNServer.other_args + [
        "--speculative-algorithm",
        "STANDALONE",
        "--speculative-draft-model-path",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "--speculative-num-steps",
        "3",
        "--speculative-eagle-topk",
        "1",
        "--speculative-num-draft-tokens",
        "4",
        "--max-total-tokens",
        "16384",
    ]


if __name__ == "__main__":
    unittest.main(verbosity=2)
