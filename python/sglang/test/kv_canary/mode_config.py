from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from sglang.srt.utils import is_sm100_supported, is_sm120_supported
from sglang.test.test_utils import (
    DEFAULT_DRAFT_MODEL_EAGLE,
    DEFAULT_TARGET_MODEL_EAGLE,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class _ModeConfig:
    model_path: str
    json_model_override_args: Optional[str] = None
    server_args: tuple[str, ...] = ()


# Triton decode can omit the oldest cached SWA token. The SM120 FA4 kernel
# cannot fit Gemma 4's 512-wide global heads. Use dummy weights with narrower
# heads there, preserving both the sliding and full attention pools.
def _swa_config() -> _ModeConfig:
    model = "google/gemma-4-E2B-it"
    if is_sm120_supported():
        return _ModeConfig(
            model_path=model,
            json_model_override_args=json.dumps(
                {
                    "text_config": {
                        "head_dim": 256,
                        "v_head_dim": 256,
                        "swa_head_dim": 128,
                        "swa_v_head_dim": 128,
                    }
                }
            ),
            server_args=("--attention-backend", "fa4", "--load-format", "dummy"),
        )
    backend = "trtllm_mha" if is_sm100_supported() else "fa3"
    return _ModeConfig(model_path=model, server_args=("--attention-backend", backend))


_MODE_CONFIGS: dict[str, _ModeConfig] = {
    "mha": _ModeConfig(
        model_path="Qwen/Qwen3-0.6B",
    ),
    "swa": _swa_config(),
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
