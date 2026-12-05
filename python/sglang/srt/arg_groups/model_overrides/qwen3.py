"""Config-time defaults for dense Qwen3."""

from typing import Any

import torch

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    model_config_of,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform


@_register_for("Qwen3ForCausalLM")
def _qwen3_hopper_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    if (
        cfg.enable_fused_qk_norm_rope is None
        and getattr(hf_config, "model_type", None) == "qwen3"
        and get_platform().is_sm90
        and model_config_of(server_args).dtype == torch.bfloat16
    ):
        return {"enable_fused_qk_norm_rope": True}
    return {}
