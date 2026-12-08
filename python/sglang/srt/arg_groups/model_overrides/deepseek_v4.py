"""Config-time override declarations for deepseek_v4."""

import importlib.util
import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    model_config_of,
    resolving_view,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import is_flashinfer_available

logger = logging.getLogger(__name__)


def _is_humming_available() -> bool:
    return importlib.util.find_spec("humming") is not None


# The compressed-KV pool's page; its C128 sub-pool hardcodes 256-token pages.
DSV4_PAGE_SIZE = 256
# Used when --swa-full-tokens-ratio is at its default and cap mode is unusable.
DSV4_DEFAULT_SWA_FULL_TOKENS_RATIO = 0.1


@_register_for("DeepseekV4ForCausalLM")
def _deepseek_v4_overrides(server_args: Any, hf_config: Any) -> dict:
    """Attention, page and MoE defaults; the rest lives in deepseek_v4_hook."""
    cfg = resolving_view(server_args)

    model_arch = hf_config.architectures[0]
    overrides: Dict[str, Any] = {"attention_backend": "dsv4"}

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
    overrides["page_size"] = page_size
    logger.info(
        f"Use dsv4 attention backend for {model_arch}, setting page_size to {page_size}."
    )

    if (
        getattr(hf_config, "model_type", None) == "deepseek_v41"
        and cfg.device == "cuda"
        and not get_platform().is_hip
        and get_platform().is_sm90
        and cfg.prefill_decode_interval is None
    ):
        dp_size = int(cfg.attn_dp_size or 1)
        overrides["prefill_decode_interval"] = 4 if dp_size > 1 else 8
        logger.info(
            "Setting prefill_decode_interval to %d for %s on SM90 (attn_dp_size=%d).",
            overrides["prefill_decode_interval"],
            model_arch,
            dp_size,
        )

    if cfg.moe_runner_backend == "auto":
        model_config = model_config_of(server_args)
        # nvidia/DeepSeek-V4-Pro-NVFP4 uses the routed TRT-LLM runner.
        if model_config.nvfp4_moe_meta is not None:
            overrides["moe_runner_backend"] = "flashinfer_trtllm_routed"
            logger.info(
                "Use flashinfer_trtllm_routed as MoE runner backend for "
                f"{model_arch} hybrid FP8+NVFP4 checkpoint."
            )
        elif (
            cfg.device == "cuda"
            and not get_platform().is_hip
            and cfg.moe_a2a_backend == "none"
            and not envs.SGLANG_DSV4_FP4_DEQUANT.get()
            and model_config.is_fp4_experts
            and get_platform().is_sm90
        ):
            moe_tp_size = max(1, int(cfg.tp_size or 1) // max(1, int(cfg.ep_size or 1)))
            inter_size = int(getattr(hf_config, "moe_intermediate_size", 0) or 0)
            inter_per_partition = inter_size // moe_tp_size if inter_size > 0 else 0
            hidden_size = int(getattr(hf_config, "hidden_size", 0) or 0)
            cutlass_aligned = (
                hidden_size > 0
                and inter_per_partition > 0
                and hidden_size % 128 == 0
                and inter_per_partition % 128 == 0
            )
            if _is_humming_available():
                overrides["moe_runner_backend"] = "humming"
                logger.info(
                    "Use humming as MoE runner backend for %s on SM90 "
                    "(intermediate_per_partition=%d).",
                    model_arch,
                    inter_per_partition,
                )
            elif cutlass_aligned and is_flashinfer_available():
                overrides["moe_runner_backend"] = "flashinfer_mxfp4"
                logger.info(
                    f"Use flashinfer_mxfp4 as MoE runner backend for {model_arch}."
                )
            else:
                overrides["moe_runner_backend"] = "marlin"
                logger.info(
                    "Use marlin as MoE runner backend for %s on SM90 "
                    "(intermediate_per_partition=%d is not 128-aligned for "
                    "flashinfer_mxfp4 and humming is unavailable).",
                    model_arch,
                    inter_per_partition,
                )
        elif (
            cfg.device == "cuda"
            and not get_platform().is_hip
            and cfg.moe_a2a_backend == "none"
            and not envs.SGLANG_DSV4_FP4_DEQUANT.get()
            and model_config.is_fp4_experts
            and (get_platform().is_sm100 or get_platform().is_sm120)
        ):
            overrides["moe_runner_backend"] = "flashinfer_mxfp4"
            logger.info(f"Use flashinfer_mxfp4 as MoE runner backend for {model_arch}.")
    return overrides
