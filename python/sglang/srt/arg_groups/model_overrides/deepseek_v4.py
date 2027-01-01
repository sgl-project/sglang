"""Config-time override declarations for deepseek_v4."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    apply_platform_attention_fallback,
    attention_backends_of,
    is_out_of_tree_platform,
    model_config_of,
    register_dspark_dp_a2a_backends,
    resolve_platform_attention_overrides,
    resolving_view,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import derive_attn_tp_size, get_platform
from sglang.srt.utils import is_flashinfer_available

logger = logging.getLogger(__name__)

register_dspark_dp_a2a_backends(
    "DeepseekV4ForCausalLM", ("none", "megamoe", "mori", "deepep")
)

# The compressed-KV pool's page; its C128 sub-pool hardcodes 256-token pages.
DSV4_PAGE_SIZE = 256
# Used when --swa-full-tokens-ratio is at its default and cap mode is unusable.
DSV4_DEFAULT_SWA_FULL_TOKENS_RATIO = 0.1


def deepseek_v4_attention_is_tensor_parallel(cfg: Any) -> bool:
    """Whether DeepSeek-V4 attention keeps attn_tp_size > 1 after CP resolution."""
    # validate_deepseek_v4_cp sets attn_cp_size to the whole TP group after overrides run
    if cfg.enable_prefill_cp or cfg.attn_dp_size <= 0 or cfg.attn_cp_size <= 0:
        return False
    attn_tp_size = derive_attn_tp_size(
        tp_size=cfg.tp_size,
        attn_cp_size=cfg.attn_cp_size,
        attn_dp_size=cfg.attn_dp_size,
    )
    return attn_tp_size > 1


@_register_for("DeepseekV4ForCausalLM")
def _deepseek_v4_overrides(server_args: Any, hf_config: Any) -> dict:
    """Attention, page and MoE defaults; the rest lives in deepseek_v4_hook."""
    cfg = resolving_view(server_args)

    model_arch = hf_config.architectures[0]
    overrides: Dict[str, Any] = {}
    if is_out_of_tree_platform():
        if cfg.attention_backend is None and (
            cfg.prefill_attention_backend is None
            or cfg.decode_attention_backend is None
        ):
            platform_overrides = resolve_platform_attention_overrides(
                server_args,
                hf_config,
                is_mla=True,
                is_dsv4=True,
                has_sliding_window=True,
            )
            overrides.update(
                apply_platform_attention_fallback(cfg, platform_overrides, "dsv4")
            )
    else:
        overrides["attention_backend"] = "dsv4"

    # MXFP8 serves this checkpoint's 32-wide ue8m0 blocks on SM100/SM103;
    # explicit backend choices, including Triton, take precedence.
    quant = getattr(hf_config, "quantization_config", None) or {}
    if (
        getattr(hf_config, "model_type", None) == "deepseek_v41"
        and cfg.device == "cuda"
        and not get_platform().is_hip
        and get_platform().is_sm100
        and cfg.fp8_gemm_runner_backend == "auto"
        and quant.get("quant_method") == "fp8"
        and quant.get("weight_block_size") == [32, 32]
        and quant.get("scale_fmt") == "ue8m0"
        and is_flashinfer_available()
    ):
        overrides["fp8_gemm_runner_backend"] = "flashinfer_cutedsl"
        logger.info("Use flashinfer_cutedsl for DeepSeek-V4.1 MXFP8 dense GEMMs.")

    # Left unset, the pool configurator sizes the SWA pool from the request cap.
    if (
        cfg.swa_full_tokens_ratio is None
        and getattr(hf_config, "model_type", None) != "deepseek_v41"
    ):
        overrides["swa_full_tokens_ratio"] = DSV4_DEFAULT_SWA_FULL_TOKENS_RATIO
        logger.info(
            f"Setting swa_full_tokens_ratio to "
            f"{DSV4_DEFAULT_SWA_FULL_TOKENS_RATIO} for {model_arch}."
        )

    # vision weights are already replicated across TP ranks, so image-sharded DP
    # adds zero weight VRAM while scaling multi-image batches across attn TP
    if (
        cfg.mm_enable_dp_encoder is None
        and getattr(hf_config, "model_type", None) == "deepseek_v41"
        and (getattr(hf_config, "vision_n_layers", 0) or 0) > 0
        and cfg.tp_size > 1
        and not cfg.language_model_only
        and not cfg.language_only
        and deepseek_v4_attention_is_tensor_parallel(cfg)
    ):
        overrides["mm_enable_dp_encoder"] = True
        logger.info(
            "Enable --mm-enable-dp-encoder by default for DeepSeek-V4.1 "
            "(vision encoder weights are already replicated across TP ranks)."
        )

    page_size = DSV4_PAGE_SIZE
    if cfg.device == "npu":
        # NPU keeps the device-aware "dsv4" backend (the registry routes it to
        # the Ascend V4 subclass); only the pool geometry / dtype differ.
        # set_default_server_args() pins all three backends to "ascend" for
        # generic NPU models; override that here so V4 stays consistently on
        # dsv4.
        page_size = 128
        overrides["prefill_attention_backend"] = "dsv4"
        overrides["decode_attention_backend"] = "dsv4"
    if cfg.page_size is None or not is_out_of_tree_platform():
        overrides["page_size"] = page_size
    resolved_page_size = overrides.get("page_size", cfg.page_size)
    prefill_backend, decode_backend = attention_backends_of(cfg)
    prefill_backend = overrides.get("prefill_attention_backend", prefill_backend)
    decode_backend = overrides.get("decode_attention_backend", decode_backend)
    resolved_backend = overrides.get("attention_backend") or (
        prefill_backend
        if prefill_backend == decode_backend
        else f"prefill={prefill_backend}, decode={decode_backend}"
    )
    logger.info(
        f"Use {resolved_backend} attention backend for {model_arch}, setting page_size to {resolved_page_size}."
    )

    if cfg.moe_runner_backend == "auto":
        model_config = model_config_of(server_args)
        if model_config.nvfp4_moe_meta is not None:
            # trtllm-gen ships SM100-family cubins only.
            # ModelOpt checks NVFP4 support on the worker's GPU at load time.
            platform = get_platform()
            if platform.is_sm100 or not platform.is_cuda or cfg.device != "cuda":
                runner = "flashinfer_trtllm_routed"
            else:
                runner = "flashinfer_cutlass"
            overrides["moe_runner_backend"] = runner
            logger.info(
                "Use %s as MoE runner backend for %s hybrid FP8+NVFP4 checkpoint.",
                runner,
                model_arch,
            )
        elif (
            cfg.device == "cuda"
            and not get_platform().is_hip
            and cfg.moe_a2a_backend == "none"
            and not envs.SGLANG_DSV4_FP4_DEQUANT.get()
            and model_config.is_fp4_experts
            and (
                get_platform().is_sm90
                or get_platform().is_sm100
                or get_platform().is_sm120
            )
        ):
            overrides["moe_runner_backend"] = "flashinfer_mxfp4"
            logger.info(f"Use flashinfer_mxfp4 as MoE runner backend for {model_arch}.")
    return overrides
