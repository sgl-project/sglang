"""E2E tests for EAGLE3 sampled draft trees (topk > 1) with rejection sampling.

Runs Llama-3.1-8B + EAGLE3 (32K hot draft vocab -> 128K target vocab) with
``spec_topk=4, spec_steps=5, spec_tokens=60`` and
``--speculative-use-rejection-sampling`` under ``SGLANG_ENABLE_ASYNC_ASSERT=1``.
Verifies:
1. Sampled batch (T=1.0, 9 requests exercising padded CUDA-graph replay).
2. Mixed greedy (T=0.0) + sampled (T=1.0, top_p=0.95) batch in one call.
3. Pure greedy (T=0.0) batch exercising the greedy CUDA-graph variant.
"""

import unittest

import requests

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.spec_server_kits import SpecCorrectnessKit
from sglang.test.server_fixtures.spec_eagle_fixture import Eagle3Base

register_cuda_ci(est_time=180, stage="base-b", runner_config="1-gpu-small")


class TestEagle3SampledTreeRS(Eagle3Base, SpecCorrectnessKit):
    spec_steps = 5
    spec_topk = 4
    spec_tokens = 60
    extra_args = ("--speculative-use-rejection-sampling",)
    env_overrides = ((envs.SGLANG_ENABLE_ASYNC_ASSERT, True),)

    def test_sampled_tree_batch(self):
        # Encode chat-templated prompts with add_special_tokens=False and pass
        # input_ids so Llama-3.1's template BOS is not duplicated by /generate.
        input_ids = [
            self.tokenizer.encode(
                self.tokenizer.apply_chat_template(
                    [
                        {
                            "role": "user",
                            "content": f"Write a short story about the number {i}.",
                        }
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                ),
                add_special_tokens=False,
            )
            for i in range(9)
        ]
        results = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "max_new_tokens": 64,
                },
            },
        ).json()
        total_completion, total_verify = 0, 0
        for r in results:
            self.assertIn("text", r, f"Server error: {r}")
            total_completion += r["meta_info"]["completion_tokens"]
            total_verify += r["meta_info"].get("spec_verify_ct", 0)
        self.assertGreater(total_verify, 0)
        acc_len = total_completion / total_verify
        print(f"sampled tree acc_length={acc_len:.4f}")
        self.assertGreater(acc_len, 2.5)

    def test_mixed_greedy_and_sampled_batch(self):
        prompts = [
            "Explain Newton's first law of motion in two sentences.",
            "Write a haiku about autumn leaves.",
            "What is the capital of France?",
            "Invent a short fable about a clever fox.",
        ]
        sampling_params = [
            {"temperature": 0.0, "max_new_tokens": 48},
            {"temperature": 1.0, "top_p": 0.95, "max_new_tokens": 48},
            {"temperature": 0.0, "max_new_tokens": 48},
            {"temperature": 1.0, "top_p": 0.95, "max_new_tokens": 48},
        ]
        results = requests.post(
            self.base_url + "/generate",
            json={"text": prompts, "sampling_params": sampling_params},
        ).json()
        for r in results:
            self.assertIn("text", r, f"Server error: {r}")
            self.assertGreater(r["meta_info"]["completion_tokens"], 0)
        self.assertIn("Paris", results[2]["text"])


if __name__ == "__main__":
    unittest.main()
