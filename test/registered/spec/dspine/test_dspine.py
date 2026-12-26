# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.

import unittest
from pathlib import Path

from huggingface_hub import hf_hub_download

import sglang as sgl
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=600, stage="base-b", runner_config="1-gpu-small")

TARGET = "Qwen/Qwen3-8B"
DRAFT = "tencent/Qwen3-8B-DSpine-b16"
DRAFT_REVISION = "3b1e69d0354f9281fd6d9e3ca0cbf39c8185db63"
PROMPTS = [
    "The capital of France is",
    "Write a Python function that returns Fibonacci numbers:",
    "Explain why the sky is blue:",
    "The sum of the first ten positive integers is",
]


class TestDSpine(unittest.TestCase):
    tp_size = 1
    launch_kwargs = dict(
        attention_backend="flashinfer", page_size=1, mem_fraction_static=0.65
    )
    # Applied only to the graph/overlap arm, e.g. a platform's graph opt-in.
    graph_launch_kwargs = {}

    def test_greedy_sampling_and_graph_batch_changes(self):
        hf_hub_download(DRAFT, "config.json", revision=DRAFT_REVISION)
        weights = hf_hub_download(DRAFT, "model.safetensors", revision=DRAFT_REVISION)
        common = dict(
            model_path=TARGET,
            tp_size=self.tp_size,
            dtype="bfloat16",
            context_length=4096,
            max_running_requests=4,
            disable_radix_cache=True,
            **self.launch_kwargs,
        )
        params = {"temperature": 0.0, "max_new_tokens": 64, "ignore_eos": True}
        # Different execution modes can resolve near-tied logits differently.
        # Fixed-input numerical comparisons live in test_dspine_bridge.py.
        for eager in (True, False):
            with self.subTest(eager=eager):
                engine = sgl.Engine(
                    **common,
                    speculative_algorithm="DSPINE",
                    speculative_draft_model_path=str(Path(weights).parent),
                    speculative_num_draft_tokens=16,
                    disable_cuda_graph=eager,
                    disable_overlap_schedule=eager,
                    cuda_graph_bs_decode=[1, 2, 4],
                    **({} if eager else self.graph_launch_kwargs),
                )
                try:
                    draft_capture_s = engine.get_server_info()["startup_time"][
                        "cuda_graph"
                    ]["draft_decode"]
                    if eager:
                        self.assertEqual(draft_capture_s, 0.0)
                    else:
                        self.assertGreater(draft_capture_s, 0.0)
                    accepted_drafts = 0
                    for batch_size in (4, 1, 2):
                        results = engine.generate(PROMPTS[:batch_size], params)
                        self.assertEqual(len(results), batch_size)
                        self.assertTrue(
                            all(len(r["output_ids"]) == 64 for r in results)
                        )
                        self._check_metrics(results)
                        accepted_drafts += sum(
                            r["meta_info"]["spec_num_correct_drafts"] for r in results
                        )
                    self.assertGreater(accepted_drafts, 0)
                    # A sampled batch must carry the realized proposal to verify,
                    # including a greedy request and target-side top-k/top-p filters.
                    mixed = [
                        params,
                        {
                            "temperature": 0.8,
                            "top_p": 0.9,
                            "top_k": 40,
                            "max_new_tokens": 64,
                            "ignore_eos": True,
                        },
                    ]
                    results = engine.generate(PROMPTS[:2], mixed)
                    self.assertEqual(len(results), len(mixed))
                    self.assertTrue(all(len(r["output_ids"]) == 64 for r in results))
                    self._check_metrics(results)
                finally:
                    engine.shutdown()

    def _check_metrics(self, results):
        for result in results:
            meta = result["meta_info"]
            self.assertGreater(meta["spec_verify_ct"], 0)
            self.assertGreater(meta["spec_num_proposed_drafts"], 0)
            self.assertGreaterEqual(meta["spec_num_correct_drafts"], 0)
            self.assertLessEqual(
                meta["spec_num_correct_drafts"], meta["spec_num_proposed_drafts"]
            )
            self.assertTrue(0.0 <= meta["spec_accept_rate"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
