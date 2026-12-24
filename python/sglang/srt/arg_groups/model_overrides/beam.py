"""Config-time override declarations for beam.

Architectures: BeamForCausalLM, BeamForTokenClassification.
"""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    can_default_to_flashinfer_moe,
    is_attention_backend_not_set,
    resolving_view,
)
from sglang.srt.configs.quant_utils import get_quantization_config
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


@_register_for("BeamForCausalLM", "BeamForTokenClassification")
def _beam_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    overrides: Dict[str, Any] = {}
    if get_platform().is_sm120 and cfg.kv_cache_dtype == "nvfp4":
        raise ValueError(
            "Beam does not support --kv-cache-dtype nvfp4 on SM120: trtllm_mha "
            "prefills an NVFP4 KV cache only on SM100, and Beam's hybrid SWA "
            "KV pool cannot allocate NVFP4 buffers for FlashInfer prefill. "
            "Use --kv-cache-dtype fp8_e4m3."
        )
    # Beam serves on TRT-LLM MHA (FMHA-v2/XQA on Hopper and SM120, trtllm-gen
    # on Blackwell) rather than the generic Hopper default (fa3). Other
    # platforms keep the generic selection, and deterministic inference picks
    # its own batch-invariant backend, which excludes trtllm_mha.
    # --rl-on-policy-target turns deterministic inference on only after model
    # overrides run, so it counts here too.
    deterministic = (
        cfg.enable_deterministic_inference or cfg.rl_on_policy_target is not None
    )
    if (
        is_attention_backend_not_set(cfg)
        and not deterministic
        and get_platform().has_flashinfer
        and (
            get_platform().is_sm90 or get_platform().is_sm100 or get_platform().is_sm120
        )
    ):
        # FMHA-v2 prefill on SM120 cannot read an fp8_e4m3 KV cache
        # (attention_hook.py rejects it); decode stays on XQA.
        if get_platform().is_sm120 and cfg.kv_cache_dtype == "fp8_e4m3":
            logger.info(
                "Use flashinfer prefill and trtllm_mha decode for Beam "
                "with an FP8 KV cache on SM120"
            )
            overrides["prefill_attention_backend"] = "flashinfer"
            overrides["decode_attention_backend"] = "trtllm_mha"
        else:
            logger.info("Use trtllm_mha as default attention backend for Beam")
            overrides["attention_backend"] = "trtllm_mha"
    # Select defaults by checkpoint format; explicit runner choices are preserved.
    quantization = cfg.quantization or get_quantization_config(hf_config)
    quant_config = getattr(hf_config, "quantization_config", None) or {}
    if quantization == "modelopt":
        quantization = quant_config.get("quant_algo")
    if (
        quantization in ("modelopt_fp4", "NVFP4")
        and can_default_to_flashinfer_moe(cfg)
        and cfg.moe_a2a_backend in (None, "none")
    ):
        # trtllm-gen MoE kernels are SM100-only; SM120 runs FlashInfer's CUTLASS
        # NVFP4 MoE instead.
        if get_platform().is_sm100:
            runner = "flashinfer_trtllm"
        elif get_platform().is_sm120:
            runner = "flashinfer_cutlass"
        else:
            runner = None
        if runner is not None:
            logger.info("Use %s as MoE runner backend for quantized Beam", runner)
            overrides["moe_runner_backend"] = runner
    return overrides
