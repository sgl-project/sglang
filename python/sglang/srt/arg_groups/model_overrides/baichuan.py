"""Attention defaults for Baichuan checkpoints with ALiBi."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    register_model_override,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform


@register_model_override("BaichuanForCausalLM")
def _baichuan_overrides(server_args: Any, hf_config: Any) -> dict:
    # BaichuanForCausalLM uses RoPE on the 7B variant.
    if hf_config.hidden_size == 4096 or not get_platform().is_cuda:
        return {}

    cfg = resolving_view(server_args)
    if any(backend not in (None, "triton") for backend in attention_backends_of(cfg)):
        raise ValueError(
            "Baichuan ALiBi requires --attention-backend triton on CUDA "
            "for both prefill and decode."
        )
    return {"attention_backend": "triton"} if cfg.attention_backend is None else {}
