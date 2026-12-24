"""Config-time override declarations for bailing_moe_v3."""

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    model_config_of,
    register_dspark_dp_a2a_backends,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

register_dspark_dp_a2a_backends(
    "BailingMoeV3ForCausalLM", ("none", "megamoe", "mori", "deepep")
)
register_dspark_dp_a2a_backends(
    "BailingMoeV3VLForConditionalGeneration", ("none", "megamoe", "mori", "deepep")
)


@_register_for(
    "BailingMoeV3ForCausalLM",
    "BailingMoeV3VLForConditionalGeneration",
)
def _bailing_moe_v3_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    if (
        cfg.moe_runner_backend != "auto"
        or cfg.device != "cuda"
        or cfg.moe_a2a_backend not in (None, "none")
        or get_platform().is_hip
    ):
        return {}
    if not (
        get_platform().is_sm90 or get_platform().is_sm100 or get_platform().is_sm120
    ):
        return {}

    model_config = model_config_of(server_args)
    if model_config.quantization != "fp8" or not model_config.is_fp4_experts:
        return {}

    model_arch = hf_config.architectures[0]
    if not get_platform().has_flashinfer:
        raise ValueError(
            f"{model_arch} with FP8 weights and MXFP4 experts requires FlashInfer "
            "for automatic MoE runner selection. Choose a compatible "
            "--moe-runner-backend or enable FlashInfer."
        )
    logger.info(
        "Bailing V3 mixed FP8/MXFP4 checkpoint: "
        "moe_runner_backend=flashinfer_mxfp4 for %s.",
        model_arch,
    )
    return {"moe_runner_backend": "flashinfer_mxfp4"}


@_register_for("BailingMoeV3VLForConditionalGeneration")
def _bailing_moe_v3_vl_nextn_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    if (
        cfg.speculative_algorithm not in ("NEXTN", "EAGLE")
        or cfg.speculative_draft_model_path not in (None, cfg.model_path)
        or cfg.speculative_draft_attention_backend is not None
        or cfg.page_size is not None
        or not get_platform().is_sm100
    ):
        return {}

    # The FlashInfer MLA draft-extend forward has no CUDA graph; trtllm_mla has
    # one and requires page_size 32 or 64.
    logger.info(
        "Bailing V3 VL with NEXTN: speculative_draft_attention_backend=trtllm_mla, "
        "page_size=64."
    )
    return {"speculative_draft_attention_backend": "trtllm_mla", "page_size": 64}
