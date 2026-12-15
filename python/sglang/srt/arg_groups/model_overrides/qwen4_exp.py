"""Config-time override declarations for qwen4_exp."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    get_default_attn_backend,
    mamba_extra_buffer_of,
    model_config_of,
    resolved_view,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


def _checkpoint_kv_cache_quant_algo(hf_config: Any):
    for config in (hf_config, getattr(hf_config, "text_config", None)):
        quant = getattr(config, "quantization_config", None)
        if not isinstance(quant, dict):
            continue
        for scope in (quant, quant.get("quantization") or {}):
            if scope.get("kv_cache_quant_algo"):
                return scope["kv_cache_quant_algo"]
    return None


@_register_for("Qwen4ExpForConditionalGeneration")
def _qwen4_exp_overrides(server_args: Any, hf_config: Any) -> dict:
    """Compressed QSA must own ``page_size`` here,
    so the qwen3_5 hybrid attention-shape policy is restated rather than shared.
    page_size=64 needs page-aligned full-KV allocation (slots are full_slot // ratio),
    which in turn needs the mamba extra-buffer strategy or --disable-radix-cache.
    """
    cfg = resolving_view(server_args)
    if (
        cfg.disaggregation_mode != "null"
        and cfg.disaggregation_transfer_backend == "mori"
        and cfg.pp_size > 1
    ):
        raise ValueError(
            "Qwen4-Exp PD with MORI requires --pp-size 1; MORI does not yet "
            "exchange the global QSA layer metadata needed to pair compact "
            "state descriptors across pipeline stages."
        )
    if cfg.enable_unified_memory:
        raise ValueError("Qwen4-Exp does not support --enable-unified-memory yet")
    overrides: Dict[str, Any] = {}

    if cfg.ple_offload_embedding is None:
        import torch

        overrides["ple_offload_embedding"] = (
            get_platform().is_cuda
            and model_config_of(server_args).dtype == torch.bfloat16
        )

    text_config = getattr(hf_config, "text_config", hf_config)
    if cfg.enable_layernorm_sp and getattr(text_config, "num_experts", None) is None:
        raise ValueError("--enable-layernorm-sp does not support dense Qwen4-Exp yet")
    if (
        getattr(text_config, "num_experts", None) is not None
        and cfg.moe_dense_tp_size == 1
    ):
        overrides["moe_dense_tp_size"] = None

    if get_platform().is_sm100 and cfg.attention_backend is None:
        sm100_default_attn_backend = "triton"
        default_attn_backend = get_default_attn_backend(
            server_args,
            use_mla_backend=use_mla_backend(server_args),
            model_config=model_config_of(server_args),
        )
        if default_attn_backend == "trtllm_mha" and not (
            not mamba_extra_buffer_of(resolved_view(server_args))
            and not cfg.disable_radix_cache
            and cfg.speculative_algorithm is None
        ):
            sm100_default_attn_backend = "trtllm_mha"
        overrides["attention_backend"] = sm100_default_attn_backend
        overrides["page_size"] = 64 if sm100_default_attn_backend == "trtllm_mha" else 1

    from sglang.srt.configs.qwen4_exp import QWEN4_MODEL_TYPES
    from sglang.srt.layers.attention.qsa.config import (
        parse_qsa_profile,
    )

    profile = parse_qsa_profile(hf_config)
    if cfg.qsa_indexer_dtype == "fp8_e4m3":
        # fp8 scoring runs on TileLang fp8 GEMMs, validated on Hopper and Blackwell.
        platform = get_platform()
        if not (
            platform.is_cuda
            and (platform.is_sm90 or platform.is_sm100 or platform.is_sm120)
        ):
            raise ValueError(
                "--qsa-indexer-dtype fp8_e4m3 requires a CUDA SM90/SM100/SM120 GPU"
            )
        if profile is None:
            raise ValueError(
                "--qsa-indexer-dtype fp8_e4m3 requires the compressed QSA indexer"
            )
    import torch

    platform = get_platform()
    fp4_kv_supported = platform.is_cuda and platform.is_blackwell
    fp4_kv_unsupported_features = (
        cfg.attn_cp_size > 1
        or cfg.enable_nvidia_megakernel
        or cfg.disaggregation_mode != "null"
        or cfg.enable_hierarchical_cache
        or cfg.enable_lmcache
    )
    draft_kv_cache_dtype = cfg.speculative_draft_kv_cache_dtype
    if draft_kv_cache_dtype == "auto":
        draft_kv_cache_dtype = None
    kv_cache_dtype = cfg.kv_cache_dtype
    if profile is not None and kv_cache_dtype in ("nvfp4", "fp4_mx_block16"):
        hint = "Use --kv-cache-dtype=auto."
        if (
            fp4_kv_supported
            and not fp4_kv_unsupported_features
            and draft_kv_cache_dtype in (None, "fp4_e4m3_block16")
        ):
            hint = "Use --kv-cache-dtype=fp4_e4m3_block16 for FP4 KV cache."
        raise ValueError(
            f"--kv-cache-dtype={kv_cache_dtype} is not supported by the "
            f"compressed QSA backend (Qwen4-Exp). {hint}"
        )
    if (
        kv_cache_dtype == "auto"
        and fp4_kv_supported
        and hasattr(torch, "float4_e2m1fn_x2")
        and profile is not None
        and getattr(text_config, "source_model_type", None) in QWEN4_MODEL_TYPES
        and not _checkpoint_kv_cache_quant_algo(hf_config)
        and not fp4_kv_unsupported_features
        and not cfg.prefill_only_disable_kv_cache
        and cfg.dcp_size <= 1
        and draft_kv_cache_dtype in (None, "fp4_e4m3_block16")
    ):
        kv_cache_dtype = overrides["kv_cache_dtype"] = "fp4_e4m3_block16"
        logger.info("Use fp4_e4m3_block16 KV cache by default for Qwen4 on Blackwell")
    if kv_cache_dtype == "fp4_e4m3_block16":
        if not fp4_kv_supported:
            raise ValueError(
                "--kv-cache-dtype fp4_e4m3_block16 requires a Blackwell GPU"
            )
        if fp4_kv_unsupported_features:
            raise ValueError(
                "--kv-cache-dtype fp4_e4m3_block16 does not support prefill context "
                "parallelism, --enable-nvidia-megakernel, PD disaggregation or host "
                "KV tiers yet"
            )
    if "fp4_e4m3_block16" in (
        kv_cache_dtype,
        draft_kv_cache_dtype,
    ) and draft_kv_cache_dtype not in (None, kv_cache_dtype):
        raise ValueError(
            "--kv-cache-dtype fp4_e4m3_block16 needs the same "
            "--speculative-draft-kv-cache-dtype, since the shared layers pick K/V "
            "rounding from it"
        )
    if profile is not None:
        # Compressed slot = full_slot // ratio; all backends need page-aligned pages.
        # mamba_radix_cache_strategy resolves later, so do not gate on it.
        overrides["page_size"] = 64
        logger.info(
            "Setting page size to 64 for compressed QSA "
            "(full//ratio compressed addressing)."
        )
    return overrides
