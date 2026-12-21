from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from sglang.test.test_utils import (
    DEFAULT_DRAFT_MODEL_EAGLE,
    DEFAULT_MLA_MODEL_NAME_FOR_TEST,
    DEFAULT_TARGET_MODEL_EAGLE,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class _ModeConfig:
    model_path: str
    json_model_override_args: Optional[str] = None
    server_args: tuple[str, ...] = ()


_MODE_CONFIGS: dict[str, _ModeConfig] = {
    "mha": _ModeConfig(
        model_path="Qwen/Qwen3-0.6B",
    ),
    "swa": _ModeConfig(
        model_path="google/gemma-4-E2B-it",
    ),
    "dsv4": _ModeConfig(
        model_path="deepseek-ai/DeepSeek-V4-Flash",
    ),
    # Hybrid linear pools: labels cover the full-attention layers' KV, MHA here.
    "hybrid_linear": _ModeConfig(
        model_path="yujiepan/qwen3.5-tiny-random",
    ),
    # ... and MLA latent rows here.
    "hybrid_linear_mla": _ModeConfig(
        model_path="yujiepan/kimi-linear-tiny-random",
        server_args=("--trust-remote-code",),
    ),
    "eagle": _ModeConfig(
        model_path=DEFAULT_TARGET_MODEL_EAGLE,
        server_args=(
            "--speculative-algorithm",
            "EAGLE",
            "--speculative-draft-model-path",
            DEFAULT_DRAFT_MODEL_EAGLE,
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
            "--context-length",
            "4096",
            # The fp16 checkpoint overflows fp16 in a late layer on drafts that
            # repeat </s>, which sampled ignore_eos requests reach; the NaN then
            # trips the verify-logits NaN assert.
            "--dtype",
            "bfloat16",
        ),
    ),
    # An ungated target with a public EAGLE3 draft, which reads the target's
    # hidden states from three of its layers.
    "eagle3": _ModeConfig(
        model_path="Qwen/Qwen3-1.7B",
        server_args=(
            "--speculative-algorithm",
            "EAGLE3",
            "--speculative-draft-model-path",
            "AngelSlim/Qwen3-1.7B_eagle3",
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
        ),
    ),
    # Dummy weights: the labels check where rows land, not what they hold.
    "mla_mock": _ModeConfig(
        model_path=DEFAULT_MLA_MODEL_NAME_FOR_TEST,
        json_model_override_args=json.dumps({"num_hidden_layers": 2}),
        server_args=(
            "--trust-remote-code",
            "--load-format",
            "dummy",
            # Two latent layers make slots so small that an uncapped pool holds
            # ~10^8 rows, and the canary's per-forward plans grow with it.
            "--max-total-tokens",
            "65536",
        ),
    ),
    # An EAGLE draft labels its own pool, whose rows ride with the target's.
    "eagle_mock": _ModeConfig(
        model_path="Qwen/Qwen3-0.6B",
        server_args=(
            "--load-format",
            "dummy",
            "--speculative-algorithm",
            "EAGLE",
            "--speculative-draft-model-path",
            "Qwen/Qwen3-0.6B",
            "--speculative-num-steps",
            "1",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "2",
        ),
    ),
}
