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
from sglang.srt.environ import envs
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


def _is_small_qwen4_on_large_gpu(text_config: Any, platform: Any) -> bool:
    """Return True for H<=2048 Qwen4 checkpoints on >=180 GiB CUDA GPUs."""
    if not platform.is_cuda:
        return False
    try:
        hidden_size = text_config.hidden_size
    except AttributeError:
        return False
    if hidden_size is None or hidden_size > 2048:
        return False
    try:
        total_mem = current_platform.get_device_total_memory()
    except (AssertionError, RuntimeError):
        return False
    return total_mem >= 180 * (1024**3)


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
    platform = get_platform()

    text_config = getattr(hf_config, "text_config", hf_config)
    if (
        getattr(text_config, "num_experts", None) is not None
        and cfg.moe_dense_tp_size == 1
    ):
        overrides["moe_dense_tp_size"] = None

    if cfg.ple_offload_embedding is None:
        import torch

        auto_ple_offload = (
            platform.is_cuda and model_config_of(server_args).dtype == torch.bfloat16
        )
        if auto_ple_offload and cfg.ple_offload_backend != "file":
            if (
                envs.SGLANG_QWEN4_DISABLE_AUTO_PLE_OFFLOAD.get()
                or _is_small_qwen4_on_large_gpu(text_config, platform)
            ):
                auto_ple_offload = False
        overrides["ple_offload_embedding"] = auto_ple_offload

    if platform.is_sm100 and cfg.attention_backend is None:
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

    from sglang.srt.layers.attention.qsa.config import (
        parse_qsa_profile,
    )

    profile = parse_qsa_profile(hf_config)
    if cfg.qsa_indexer_dtype == "fp8_e4m3":
        # fp8 scoring runs on TileLang fp8 GEMMs, validated on Hopper and Blackwell.
        if not (platform.is_cuda and (platform.is_sm90 or platform.is_sm100)):
            raise ValueError(
                "--qsa-indexer-dtype fp8_e4m3 requires a CUDA SM90/SM100 GPU"
            )
        if profile is None:
            raise ValueError(
                "--qsa-indexer-dtype fp8_e4m3 requires the compressed QSA indexer"
            )
    if profile is not None:
        # Compressed slot = full_slot // ratio; all backends need page-aligned pages.
        # mamba_radix_cache_strategy resolves later, so do not gate on it.
        overrides["page_size"] = 64
        logger.info(
            "Setting page size to 64 for compressed QSA "
            "(full//ratio compressed addressing)."
        )
    if (
        cfg.qsa_indexer_dtype in ("auto", None)
        and profile is not None
        and platform.is_cuda
        and (platform.is_sm90 or platform.is_sm100)
        and cfg.kv_cache_dtype in ("auto", None, "fp4_e4m3_block16")
    ):
        overrides["qsa_indexer_dtype"] = "fp8_e4m3"
        logger.info(
            "Use fp8_e4m3 qsa_indexer_dtype by default for Qwen4-Exp on SM90/SM100"
        )
    if _is_small_qwen4_on_large_gpu(text_config, platform):
        # Avoid speculative_hook's max_running_requests=48 fallback and reserve a
        # balanced Mamba fraction instead of the 0.9 fallback (47.4% of free VRAM).
        if cfg.max_running_requests is None:
            overrides["max_running_requests"] = 256
        if cfg.max_mamba_cache_size is None and cfg.mamba_full_memory_ratio is None:
            overrides["mamba_full_memory_ratio"] = 0.4
        from sglang.srt.arg_groups.overrides import supports_mamba_cache_extra_buffer

        if (
            cfg.mamba_radix_cache_strategy in (None, "auto")
            and supports_mamba_cache_extra_buffer(cfg, hf_config)
            and not cfg.disable_radix_cache
            and cfg.disaggregation_mode == "null"
            and not cfg.disable_overlap_schedule
            and cfg.pp_size == 1
        ):
            overrides["mamba_radix_cache_strategy"] = "extra_buffer_lazy"
    return overrides
