"""Config-time override declarations for olmo2."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    apply_platform_attention_fallback,
    is_out_of_tree_platform,
    oot_triton_attention_fallback,
    resolve_platform_attention_overrides,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


@_register_for("Olmo2ForCausalLM")
def _olmo2_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    overrides: Dict[str, Any] = {}
    if is_out_of_tree_platform():
        if cfg.attention_backend is None and (
            cfg.prefill_attention_backend is None
            or cfg.decode_attention_backend is None
        ):
            platform_overrides = resolve_platform_attention_overrides(
                server_args, hf_config
            )
            overrides.update(
                apply_platform_attention_fallback(
                    cfg,
                    platform_overrides,
                    lambda: oot_triton_attention_fallback("Olmo2 attention backend"),
                )
            )
    elif cfg.attention_backend is None:
        if get_platform().is_cuda and get_platform().is_sm100:
            overrides["attention_backend"] = "trtllm_mha"
        elif get_platform().is_cuda and 80 <= get_platform().device_sm < 100:
            overrides["attention_backend"] = "fa3"
        else:
            overrides["attention_backend"] = "triton"
    return overrides
