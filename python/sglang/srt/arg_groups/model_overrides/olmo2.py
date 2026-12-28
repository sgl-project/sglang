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
            # FA3 FP8 KV is Hopper-only. Ampere/Ada FA kernels accept fp16/bf16,
            # so an FP8 cache on SM80/SM89 falls back to Triton (SWA + FP8 KV).
            if get_platform().device_sm < 90 and str(cfg.kv_cache_dtype).startswith(
                "fp8"
            ):
                overrides["attention_backend"] = "triton"
            else:
                overrides["attention_backend"] = "fa3"
        else:
            overrides["attention_backend"] = "triton"
    return overrides
