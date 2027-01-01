"""Config-time override declarations for gpt_oss."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    apply_platform_attention_fallback,
    is_attention_backend_not_set,
    is_out_of_tree_platform,
    oot_triton_attention_fallback,
    resolve_platform_attention_overrides,
    resolving_view,
)
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlx.runtime import use_mlx
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.device import get_device_sm, is_cpu, is_mps, is_sail

logger = logging.getLogger(__name__)


@_register_for("GptOssForCausalLM")
def _gpt_oss_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    overrides: Dict[str, Any] = {}
    quantization_config = getattr(hf_config, "quantization_config", None)
    is_mxfp4_quant_format = (
        quantization_config is not None
        and quantization_config.get("quant_method") == "mxfp4"
    )
    # Set attention backend for GPT-OSS
    if is_out_of_tree_platform():
        if cfg.attention_backend is None and (
            cfg.prefill_attention_backend is None
            or cfg.decode_attention_backend is None
        ):
            platform_overrides = resolve_platform_attention_overrides(
                server_args,
                hf_config,
                has_sliding_window=True,
                has_attention_sinks=True,
            )
            overrides.update(
                apply_platform_attention_fallback(
                    cfg,
                    platform_overrides,
                    lambda: oot_triton_attention_fallback("GPT-OSS attention backend"),
                )
            )
    elif is_attention_backend_not_set(cfg):
        if get_platform().is_sm100:
            overrides["attention_backend"] = "trtllm_mha"
        elif get_platform().is_sm90 or is_sail():
            overrides["attention_backend"] = "fa3"
        # FA4 on SM120 fails to start with an FP8 KV cache (#45871). "auto" is BF16
        # for MXFP4 checkpoints, while others can declare an FP8 cache.
        # Tree drafts need Triton, FA4 rejects them with page_size > 1.
        elif (
            get_platform().is_sm120
            and (
                cfg.kv_cache_dtype in ("bf16", "bfloat16")
                or (cfg.kv_cache_dtype == "auto" and is_mxfp4_quant_format)
            )
            and (cfg.speculative_algorithm is None or cfg.speculative_eagle_topk == 1)
        ):
            overrides["attention_backend"] = "fa4"
            # The draft inherits FA4, which can't read its own FP8 KV cache either.
            if (
                cfg.speculative_draft_attention_backend is None
                and cfg.speculative_draft_kv_cache_dtype in ("fp8_e4m3", "fp8_e5m2")
            ):
                overrides["speculative_draft_attention_backend"] = "triton"
        elif is_cpu() and get_platform().has_amx:
            overrides["attention_backend"] = "intel_amx"
        elif get_platform().is_xpu:
            overrides["attention_backend"] = "intel_xpu"
        elif get_platform().is_hip:
            overrides["attention_backend"] = "aiter"
        elif not (is_mps() and use_mlx()):
            # Exempt MLX only -- it owns attention in its own runner.  macOS
            # without MLX still falls through to triton and fails fast below,
            # rather than landing on torch_native (no sliding window, no sinks).
            overrides["attention_backend"] = "triton"
    if get_platform().is_xpu:
        # Intel XPU requires bfloat16.
        if cfg.dtype == "auto":
            logger.warning(
                "GptOssForCausalLM on Intel XPU currently supports bfloat16 dtype only"
            )
        elif cfg.dtype not in ["bfloat16"]:
            raise NotImplementedError(
                f"GptOssForCausalLM on Intel XPU only supports bfloat16 dtype, "
                f"but got '{cfg.dtype}'. Please use --dtype bfloat16 or remove --dtype to use auto."
            )
    if is_mxfp4_quant_format:
        # use bf16 for mxfp4 triton kernels
        overrides["dtype"] = "bfloat16"
    if cfg.moe_runner_backend == "auto":
        if get_platform().is_sm100 and is_mxfp4_quant_format:
            overrides["moe_runner_backend"] = "flashinfer_mxfp4"
            logger.warning(
                "Detected SM100 and MXFP4 quantization format for GPT-OSS model, enabling FlashInfer MXFP4 MOE kernel."
            )
        elif get_platform().is_sm120 and is_mxfp4_quant_format:
            overrides["moe_runner_backend"] = "flashinfer_mxfp4"
            logger.warning(
                "Detected SM120 and MXFP4 quantization format for GPT-OSS model, "
                "enabling FlashInfer CUTLASS MXFP4 MOE kernel."
            )
        elif get_platform().is_sm90 and is_mxfp4_quant_format:
            overrides["moe_runner_backend"] = "marlin"
            logger.warning(
                "Detected SM90 and MXFP4 quantization format for GPT-OSS model, "
                "enabling Marlin MXFP4 MOE kernel."
            )
        elif (
            is_sail()
            and get_device_sm() >= 89
            and envs.SGLANG_SAIL_DEEPGEMM_MOE.get()
            and is_mxfp4_quant_format
        ):
            # SAIL MXFP4 uses the DeepGEMM MoE runner.
            overrides["moe_runner_backend"] = "deep_gemm"
            logger.warning(
                "Detected SAIL and GPT-OSS MXFP4 format, enabling DeepGEMM MoE kernel."
            )
        elif use_aiter() and is_mxfp4_quant_format:
            overrides["moe_runner_backend"] = "auto"
            logger.warning(
                "Detected ROCm and MXFP4 quantization format for GPT-OSS model, enabling aiter MXFP4 MOE kernel."
            )
            ## The AITER MXFP4 fused-MoE path for GPT-OSS expects the
            ## SEPARATED gate/up tile layout (matches the
            ## `gptoss_fp4_tuned_fmoe.csv` flydsl entries and the
            ## Mxfp4MoEMethod weight shuffle). Other AITER MXFP4
            ## callers default to INTERLEAVE; opt this path out
            ## unless the user explicitly overrode it.
            # envs.SGLANG_USE_AITER_MOE_GU_ITLV.set(False)
        elif use_aiter():
            # For GPT-OSS bf16 on ROCm with aiter, use triton backend
            # because aiter CK kernel doesn't support all GEMM dimensions
            overrides["moe_runner_backend"] = "triton"
            logger.warning(
                "Detected ROCm with SGLANG_USE_AITER for GPT-OSS bf16 model, using triton MOE kernel."
            )
        elif get_platform().is_musa and envs.SGLANG_DEEPEP_BF16_DISPATCH.get():
            overrides["moe_runner_backend"] = "deep_gemm"
            logger.warning(
                "Detected MUSA with SGLANG_DEEPEP_BF16_DISPATCH for bf16 model, using deep_gemm kernel."
            )
        elif (
            cfg.ep_size == 1
            and cfg.quantization is None
            and not (is_cpu() and get_platform().has_amx)
        ):
            overrides["moe_runner_backend"] = "triton"
            logger.warning("Detected GPT-OSS model, enabling triton MOE kernel.")
    return overrides
