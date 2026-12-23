"""Config-time override declarations for qwen3_moe."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    resolving_view,
)
from sglang.srt.configs.quant_utils import (
    LOADER_RESOLVED_QUANT_METHODS,
    get_quantization_config,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


def _mixed_precision_moe_quant_algos(hf_config: Any) -> set:
    """quant_algo values ModelOpt MIXED_PRECISION assigns to `*.experts` layers."""
    quantization_config = getattr(hf_config, "quantization_config", None)
    if not isinstance(quantization_config, dict):
        return set()
    return {
        str(info.get("quant_algo", "")).upper()
        for name, info in quantization_config.get("quantized_layers", {}).items()
        if ".experts" in name and isinstance(info, dict)
    }


@_register_for(
    "Qwen3MoeForCausalLM",
    "Qwen3VLMoeForConditionalGeneration",
    "Qwen3NextForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "InternS2PreviewForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",
    # Include Qwen3_5MoeForCausalLM to cover Qwen3.8-2.4T-A95B
    "Qwen3_5MoeForCausalLM",
    "Qwen3_5ForCausalLM",
    "Qwen4ExpForConditionalGeneration",
)
def _qwen3_moe_family_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    overrides: Dict[str, Any] = {}
    if get_platform().is_sm100:
        quant_method = get_quantization_config(hf_config)
        quantization = cfg.quantization
        if (
            quantization is None
            and not server_args._quantization_explicitly_unset
            and quant_method is not None
        ):
            if quant_method not in LOADER_RESOLVED_QUANT_METHODS:
                overrides["quantization"] = quant_method
            quantization = quant_method
        has_w4a16_moe_layers = (
            quantization == "modelopt_mixed"
            and "W4A16_NVFP4" in _mixed_precision_moe_quant_algos(hf_config)
        )
        if has_w4a16_moe_layers:
            # trtllm-gen only has the W4A4 NVFP4 MoE path.
            # CuTe DSL v2 also supports W4A16 with BF16 activations when opted in.
            use_cutedsl_w4a16 = (
                cfg.moe_runner_backend == "flashinfer_cutedsl"
                and cfg.moe_a2a_backend in ("none", "flashinfer_nvlink_one_sided")
                and envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get()
            )
            use_lora_w4a16 = (
                cfg.moe_runner_backend in ("lora_marlin", "lora_cutedsl")
                and cfg.moe_a2a_backend == "none"
            )
            if (
                cfg.moe_runner_backend not in ("auto", "marlin")
                and not use_cutedsl_w4a16
                and not use_lora_w4a16
            ):
                raise ValueError(
                    "W4A16_NVFP4 MoE layers require --moe-runner-backend=marlin, "
                    "lora_marlin, lora_cutedsl, or flashinfer_cutedsl with "
                    "--moe-a2a-backend=none/flashinfer_nvlink_one_sided "
                    "and SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16=1."
                )
            if cfg.moe_runner_backend == "auto":
                overrides["moe_runner_backend"] = "marlin"
                logger.info(
                    "Use marlin as MoE runner backend for "
                    f"{hf_config.architectures[0]} with W4A16_NVFP4 MoE layers"
                )
        elif (
            (
                quantization in ("fp8", "modelopt_fp4", "modelopt_mixed")
                or quantization is None
            )
            and cfg.moe_a2a_backend == "none"
            and cfg.moe_runner_backend == "auto"
        ):
            # The fused TRT-LLM BF16 path cannot inject expert LoRA deltas.
            use_lora = quantization is None and (
                cfg.enable_lora or (cfg.enable_lora is None and bool(cfg.lora_paths))
            )
            overrides["moe_runner_backend"] = (
                "triton" if use_lora else "flashinfer_trtllm"
            )
            logger.info(
                f"Use {overrides['moe_runner_backend']} as MoE runner backend on sm100 for "
                f"{hf_config.architectures[0]}"
            )
    return overrides
