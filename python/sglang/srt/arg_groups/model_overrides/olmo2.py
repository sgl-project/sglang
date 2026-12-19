"""Config-time override declarations for olmo2."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


@_register_for("Olmo2ForCausalLM")
def _olmo2_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    overrides: Dict[str, Any] = {}
    if cfg.attention_backend is None:
        if get_platform().is_cuda and get_platform().is_sm100:
            overrides["attention_backend"] = "trtllm_mha"
        elif get_platform().is_cuda and 80 <= get_platform().device_sm < 100:
            # FlashAttention on Ampere/Ada (sm80/sm89) only supports
            # fp16/bf16 KV cache; fp8 KV needs Hopper (sm90+) or triton.
            if get_platform().device_sm < 90 and cfg.kv_cache_dtype in (
                "fp8_e4m3",
                "fp8_e5m2",
            ):
                overrides["attention_backend"] = "triton"
            else:
                overrides["attention_backend"] = "fa3"
        else:
            overrides["attention_backend"] = "triton"
    return overrides
