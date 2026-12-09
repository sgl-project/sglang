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
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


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
    overrides: Dict[str, Any] = {}

    if cfg.ple_offload_embedding is None:
        import torch

        overrides["ple_offload_embedding"] = (
            get_platform().is_cuda
            and model_config_of(server_args).dtype == torch.bfloat16
        )

    text_config = getattr(hf_config, "text_config", hf_config)
    if cfg.enable_layernorm_sp and text_config.num_experts is None:
        raise ValueError("--enable-layernorm-sp does not support dense Qwen4-Exp yet")
    if text_config.num_experts is not None and cfg.moe_dense_tp_size == 1:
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

    from sglang.srt.layers.attention.qsa.config import (
        parse_qsa_profile,
    )

    profile = parse_qsa_profile(hf_config)
    if cfg.enable_unified_memory:
        if not get_platform().is_cuda:
            raise ValueError(
                "Qwen4-Exp --enable-unified-memory is only supported on CUDA platforms."
            )
        if cfg.enable_mixed_chunk or cfg.enable_streaming_session:
            raise ValueError(
                "Qwen4-Exp unified memory does not support --enable-mixed-chunk or --enable-streaming-session."
            )
        spec_algo = (
            cfg.speculative_algorithm.upper()
            if cfg.speculative_algorithm is not None
            else None
        )
        if (
            profile is None
            or cfg.disaggregation_mode != "null"
            or cfg.pp_size > 1
            or cfg.dcp_size > 1
            or cfg.enable_prefill_cp
            or cfg.attn_cp_size > 1
            or cfg.enable_hierarchical_cache
            or spec_algo not in (None, "NEXTN", "EAGLE")
        ):
            raise ValueError(
                "Qwen4-Exp --enable-unified-memory requires compressed QSA and colocated "
                "inference, with optional NEXTN/EAGLE and without PP, prefill CP, DCP, or HiCache."
            )
        if cfg.speculative_algorithm is not None and cfg.enable_multi_layer_eagle:
            raise ValueError(
                "Qwen4-Exp unified memory does not support --enable-multi-layer-eagle."
            )
        if cfg.kv_cache_dtype == "mxfp8":
            raise ValueError(
                "Qwen4-Exp unified memory does not support --kv-cache-dtype mxfp8."
            )
        if (
            cfg.cuda_graph_config.decode.backend != Backend.DISABLED
            or cfg.cuda_graph_config.prefill.backend != Backend.DISABLED
        ):
            raise ValueError("Qwen4-Exp unified memory requires eager inference.")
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
    if profile is not None:
        # Compressed slot = full_slot // ratio; all backends need page-aligned pages.
        # mamba_radix_cache_strategy resolves later, so do not gate on it.
        overrides["page_size"] = 64
        logger.info(
            "Setting page size to 64 for compressed QSA "
            "(full//ratio compressed addressing)."
        )
    return overrides
