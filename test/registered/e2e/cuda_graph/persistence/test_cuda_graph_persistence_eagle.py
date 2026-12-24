"""EAGLE3 coverage for CUDA graph persistence."""

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.foundry_graph_persistence import (
    FoundryGraphPersistenceBase,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=613, stage="extra-a", runner_config="1-gpu-large")


class TestFoundryGraphPersistenceSpecPrefill(
    FoundryGraphPersistenceBase, CustomTestCase
):
    """EAGLE3 with full prefill graphs: the prefill set plus three decode-type kinds;
    dummy weights avoid a 31 GB download, so draft acceptance is not exercised."""

    # Ungated target and draft (the default EAGLE3 pair's Llama target is gated).
    model = "Qwen/Qwen3-30B-A3B-FP8"
    attention_backend = "flashinfer"
    # Tokens per bucket. A prefill replays only when bucket padding is at most 2x,
    # so the smallest bucket must cover the 5-12 token prompts.
    prefill_bs = [8, 16, 32, 64]
    decode_kinds = ["target_verify", "draft_decode", "draft_extend"]
    extra_server_args = [
        "--speculative-algorithm",
        "EAGLE3",
        "--speculative-draft-model-path",
        "Tengyunw/qwen3_30b_moe_eagle3",
        "--speculative-num-steps",
        "3",
        "--speculative-eagle-topk",
        "1",
        "--speculative-num-draft-tokens",
        "4",
        "--load-format",
        "dummy",
    ]
    # Prefill's per-shape prep runs on LOAD too and is most of its capture loop.
    load_capture_ratio = 0.5


if __name__ == "__main__":
    unittest.main(verbosity=3)
