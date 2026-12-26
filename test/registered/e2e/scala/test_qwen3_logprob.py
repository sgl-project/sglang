# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native and streamed KV through chunked prefill and greedy decode."""

import unittest

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")

NEW_TOKENS = 32


class TestScalaQwen3Logprob(CustomTestCase):
    @staticmethod
    def _transfer_stats():
        response = requests.get(DEFAULT_URL_FOR_TEST + "/server_info", timeout=30)
        response.raise_for_status()
        return response.json()["internal_states"][0]["scala_transfer_stats"]

    def _generate(self, *, enable_scala: bool):
        args = [
            "--tp-size",
            "1",
            "--page-size",
            "64",
            "--chunked-prefill-size",
            "128",
            "--max-total-tokens",
            "4096",
            "--context-length",
            "1024",
            "--max-running-requests",
            "2",
            "--cuda-graph-backend-prefill",
            "breakable",
            "--cuda-graph-max-bs-prefill",
            "128",
            "--cuda-graph-max-bs-decode",
            "2",
            "--disable-cuda-graph-padding",
            "--enable-tokenizer-batch-encode",
            "--disable-flashinfer-autotune",
        ]
        if enable_scala:
            args.append("--enable-scala")
        process = popen_launch_server(
            "Qwen/Qwen3-0.6B",
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=args,
        )
        try:
            if enable_scala:
                before = self._transfer_stats()
            # Both prompts cross a page boundary during decode. Counting keeps
            # the greedy continuations stable even with BF16 rounding.
            prompts = [
                f"Continue counting in order: {', '.join(map(str, range(1, 49)))},",
                f"List the even numbers: {', '.join(map(str, range(2, 56, 2)))},",
            ]
            response = requests.post(
                DEFAULT_URL_FOR_TEST + "/generate",
                json={
                    "text": prompts,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": NEW_TOKENS,
                        "ignore_eos": True,
                    },
                    "return_logprob": True,
                    "logprob_start_len": 0,
                },
                timeout=120,
            )
            response.raise_for_status()
            results = response.json()
            self.assertEqual(len(results), len(prompts))
            if enable_scala:
                after = self._transfer_stats()
                self.assertGreater(
                    after["prefill_programs"] - before["prefill_programs"], 1
                )
                self.assertGreaterEqual(
                    after["decode_programs"] - before["decode_programs"], NEW_TOKENS - 1
                )
            return [result["meta_info"] for result in results]
        finally:
            terminate_and_kill_process_tree(process)

    def test_logprob_parity(self):
        native = self._generate(enable_scala=False)
        scala = self._generate(enable_scala=True)
        for i, (ref, actual) in enumerate(zip(native, scala, strict=True)):
            for key, length in (
                ("input_token_logprobs", ref["prompt_tokens"]),
                ("output_token_logprobs", NEW_TOKENS),
            ):
                with self.subTest(prompt=i, field=key):
                    self.assertEqual(len(ref[key]), length)
                    self.assertEqual(len(actual[key]), length)
                    # The first prompt token has no preceding logit.
                    start = 1 if key == "input_token_logprobs" else 0
                    for j in range(start, length):
                        ref_lp, ref_id, _ = ref[key][j]
                        lp, token_id, _ = actual[key][j]
                        self.assertEqual(token_id, ref_id, f"token {j}")
                        self.assertLessEqual(abs(lp - ref_lp), 0.05, f"token {j}")


if __name__ == "__main__":
    unittest.main()
