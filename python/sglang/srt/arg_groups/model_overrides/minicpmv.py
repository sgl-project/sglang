"""Config-time override declarations for minicpmv."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    resolving_view,
)
from sglang.srt.configs.minicpmo import is_minicpm_o_hybrid_config
from sglang.srt.runtime_context import get_platform


@_register_for("MiniCPMV4_6ForConditionalGeneration")
@_register_for("MiniCPMV4_7ForConditionalGeneration")
def _minicpm_v4_6_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    if get_platform().is_sm100 and cfg.attention_backend is None:
        return {"attention_backend": "triton"}
    return {}


@_register_for("MiniCPMO")
def _minicpmo_overrides(server_args: Any, hf_config: Any) -> dict:
    # Dense 2.6/4.5 share the MiniCPMO architecture name but run Qwen2/Qwen3;
    # only the hybrid MiniCPM-o 5.5 needs the SM100 triton attention backend.
    if not is_minicpm_o_hybrid_config(hf_config):
        return {}
    cfg = resolving_view(server_args)
    if get_platform().is_sm100 and cfg.attention_backend is None:
        return {"attention_backend": "triton"}
    return {}
