"""Config-time override declarations for gemma4."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    apply_platform_attention_fallback,
    build_attention_backend_request,
    effective_attention_backends,
    is_attention_backend_not_set,
    is_out_of_tree_platform,
    model_config_of,
    oot_triton_attention_fallback,
    resolve_platform_attention_overrides,
    resolving_view,
)
from sglang.srt.platforms.interface import AttentionBackendRequest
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


def _gemma4_builtin_default_attention_backend(is_diffusion: bool) -> str:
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
    if is_out_of_tree_platform():
        if cfg.attention_backend is None and (
            cfg.prefill_attention_backend is None
            or cfg.decode_attention_backend is None
        ):
            platform_overrides = resolve_platform_attention_overrides(
                server_args,
                hf_config,
                has_sliding_window=True,
                is_diffusion=is_diffusion,
            )
            fallback = (
                "triton"
                if is_diffusion
                else lambda: oot_triton_attention_fallback("Gemma4 attention backend")
            )
            resolved = apply_platform_attention_fallback(
                cfg, platform_overrides, fallback
            )
            if resolved:
                overrides.update(resolved)
                logger.info(
                    "Use %s as default attention backend for Gemma4",
                    resolved,
                )
    elif is_attention_backend_not_set(cfg):
        default_attention_backend = _gemma4_builtin_default_attention_backend(
            is_diffusion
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
        overrides["attention_backend"] = _gemma4_builtin_default_attention_backend(
            is_diffusion
        )
    if get_platform().is_sm100 and cfg.moe_runner_backend == "auto":
        if model_config_of(server_args).quantization == "modelopt_fp4":
            overrides["quantization"] = "modelopt_fp4"
            overrides["moe_runner_backend"] = "flashinfer_trtllm"
            logger.info(
                "Use flashinfer_trtllm as MoE runner backend on "
                "SM100 for Gemma-4 (modelopt_fp4)"
            )
    return overrides
