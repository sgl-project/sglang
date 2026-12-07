"""Config-time override declarations for gemma4."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    build_attention_backend_request,
    effective_attention_backends,
    is_attention_backend_not_set,
    is_out_of_tree_platform,
    model_config_of,
    resolve_platform_attention_backend,
    resolve_platform_attention_overrides,
    resolving_view,
)
from sglang.srt.platforms.interface import AttentionBackendRequest, AttentionPhase
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

GEMMA4_BUILTIN_ATTENTION_BACKENDS = (
    "trtllm_mha",
    "triton",
    "fa4",
    "fa3",
    "ascend",
    "intel_xpu",
    "intel_amx",
    "aiter",
)
_BUILTIN_ATTENTION_BACKENDS = GEMMA4_BUILTIN_ATTENTION_BACKENDS


def gemma4_attention_backends(
    server_args: Any = None,
    hf_config: Any = None,
    *,
    model_config: Any = None,
) -> tuple[str, ...]:
    """Return the attention backends accepted by Gemma4 on this platform.

    An OOT platform owns the compatibility of its resolved attention backend.
    Built-in platforms keep Gemma4's model-specific allowlist unchanged.
    """
    if not is_out_of_tree_platform():
        return GEMMA4_BUILTIN_ATTENTION_BACKENDS

    req = (
        build_attention_backend_request(
            server_args,
            hf_config,
            model_config=model_config,
            has_sliding_window=True,
        )
        if server_args is not None
        else AttentionBackendRequest(
            model_arch="Gemma4ForCausalLM",
            has_sliding_window=True,
        )
    )
    return effective_attention_backends(GEMMA4_BUILTIN_ATTENTION_BACKENDS, req)


def _gemma4_default_attention_backend(
    server_args: Any,
    hf_config: Any,
    is_diffusion: bool,
    *,
    phase: AttentionPhase = "both",
) -> str:
    """Preserve built-in defaults while honoring the active platform hook."""
    platform_backend = resolve_platform_attention_backend(
        build_attention_backend_request(
            server_args,
            hf_config,
            phase=phase,
            has_sliding_window=True,
            is_diffusion=is_diffusion,
        )
    )
    if platform_backend is not None:
        return platform_backend
    if is_diffusion:
        return "triton"
    return "trtllm_mha" if get_platform().is_sm100 else "triton"


@_register_for(
    "Gemma4ForConditionalGeneration",
    "Gemma4ForCausalLM",
    "Gemma4UnifiedForConditionalGeneration",
    "DiffusionGemmaForBlockDiffusion",
)
def _gemma4_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    overrides: Dict[str, Any] = {}
    is_diffusion = (
        hf_config is not None
        and hf_config.architectures[0] == "DiffusionGemmaForBlockDiffusion"
    )
    if is_attention_backend_not_set(cfg):
        platform_overrides = resolve_platform_attention_overrides(
            server_args,
            hf_config,
            has_sliding_window=True,
            is_diffusion=is_diffusion,
        )
        if platform_overrides:
            overrides.update(platform_overrides)
            logger.info(
                "Use %s as default attention backend for Gemma4",
                platform_overrides,
            )
        else:
            default_attention_backend = (
                "triton"
                if is_diffusion
                else ("trtllm_mha" if get_platform().is_sm100 else "triton")
            )
            logger.info(
                f"Use {default_attention_backend} as default attention backend for Gemma4"
            )
            overrides["attention_backend"] = default_attention_backend
    # If only one split backend is set, keep the other side on a
    # Gemma4-compatible fallback instead of letting generic backend selection
    # choose an unsupported backend later.
    elif cfg.attention_backend is None and (
        cfg.prefill_attention_backend is None or cfg.decode_attention_backend is None
    ):
        missing_phase: AttentionPhase = (
            "decode" if cfg.decode_attention_backend is None else "prefill"
        )
        fallback = _gemma4_default_attention_backend(
            server_args, hf_config, is_diffusion, phase=missing_phase
        )
        if is_out_of_tree_platform():
            overrides[f"{missing_phase}_attention_backend"] = fallback
        else:
            overrides["attention_backend"] = fallback
    if get_platform().is_sm100 and cfg.moe_runner_backend == "auto":
        if model_config_of(server_args).quantization == "modelopt_fp4":
            overrides["quantization"] = "modelopt_fp4"
            overrides["moe_runner_backend"] = "flashinfer_trtllm"
            logger.info(
                "Use flashinfer_trtllm as MoE runner backend on "
                "SM100 for Gemma-4 (modelopt_fp4)"
            )
    return overrides
