"""Config-time override declarations for BF16 MoE families on SM100 that have no
family-specific MoE runner rule."""

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    resolving_view,
)
from sglang.srt.configs.quant_utils import get_quantization_config
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


# Validated on B200 with BF16 checkpoints only; quantized checkpoints keep auto.
@_register_for(
    "MixtralForCausalLM",
    "Qwen2MoeForCausalLM",
    "DeepseekV2ForCausalLM",
)
def _bf16_moe_sm100_runner_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    if not get_platform().is_sm100:
        return {}
    if cfg.moe_runner_backend != "auto" or cfg.moe_a2a_backend != "none":
        return {}
    if cfg.quantization is not None or get_quantization_config(hf_config) is not None:
        return {}
    logger.info(
        "Use flashinfer_trtllm as MoE runner backend on sm100 for "
        f"{hf_config.architectures[0]}"
    )
    return {"moe_runner_backend": "flashinfer_trtllm"}
