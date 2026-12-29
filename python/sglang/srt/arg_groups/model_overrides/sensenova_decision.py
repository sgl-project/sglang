# SPDX-License-Identifier: Apache-2.0
"""Config-time override declarations for SenseNova-Decision checkpoints."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    register_model_override,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform


@register_model_override("SenseNovaDecisionModel")
def _sensenova_decision_overrides(server_args: Any, hf_config: Any) -> dict[str, Any]:
    cfg = resolving_view(server_args)
    if get_platform().is_hip:
        # The default ROCm attention backend runs causal prefill unconditionally.
        raise ValueError("SenseNova-Decision is not supported on ROCm.")
    if cfg.pp_size != 1:
        raise ValueError("SenseNova-Decision checkpoints are served with --pp-size 1.")
    if cfg.dllm_algorithm is not None or cfg.speculative_algorithm is not None:
        raise ValueError(
            "SenseNova-Decision scores each question in one prefill pass and "
            "does not support diffusion generation or speculative decoding."
        )
    if cfg.attn_cp_size > 1 or cfg.dcp_size > 1:
        raise ValueError(
            "SenseNova-Decision does not support context parallelism or "
            "decode context parallelism (attn_cp_size > 1 or dcp_size > 1)."
        )
    return {"disable_radix_cache": True}
