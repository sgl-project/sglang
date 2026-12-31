from __future__ import annotations

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.configs.mistral_large_5 import MISTRAL_LARGE_5_TEXT_MODEL_TYPE
from sglang.srt.configs.nemotron_shortcut import TEXT_MODEL_TYPE
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_NVFP4_QUANTIZATIONS = ("modelopt_fp4", "modelopt_mixed")
_CUTEDSL_QUANTIZATIONS = (*_NVFP4_QUANTIZATIONS, "mxfp8", "mistral5_mx")


def apply_nemotron_shortcut_launch_defaults(server_args: Any) -> None:
    """Defaults that serve the checkpoint without backend flags; explicit flags
    take precedence."""
    model_config = model_config_of(server_args)
    text_config = model_config.hf_text_config
    if text_config.model_type not in (TEXT_MODEL_TYPE, MISTRAL_LARGE_5_TEXT_MODEL_TYPE):
        return
    is_mistral_large_5 = text_config.model_type == MISTRAL_LARGE_5_TEXT_MODEL_TYPE
    cfg = resolving_view(server_args)
    defaults = {}
    quantization = cfg.quantization
    if quantization is None and not cfg._quantization_explicitly_unset:
        # The CuTe-DSL MoE check runs before the checkpoint's quantization is
        # detected, so resolve it here.
        quantization = model_config.quantization
        if quantization is not None:
            defaults["quantization"] = quantization
    moe_runner_backend = cfg.moe_runner_backend
    if moe_runner_backend == "auto":
        # The experts' soft-clamped squared ReLU runs on CuTe-DSL (quantized) or
        # Triton (BF16); auto would pick flashinfer_trtllm, which lacks it.
        moe_runner_backend = (
            "flashinfer_cutedsl" if quantization in _CUTEDSL_QUANTIZATIONS else "triton"
        )
        defaults["moe_runner_backend"] = moe_runner_backend
    kv_cache_dtype = cfg.kv_cache_dtype
    if is_mistral_large_5:
        defaults.update(_mistral_large_5_defaults(cfg, text_config))
    elif kv_cache_dtype == "auto" and _checkpoint_kv_cache_is_nvfp4(
        model_config.hf_quant_config
    ):
        kv_cache_dtype = defaults["kv_cache_dtype"] = "nvfp4"
    if cfg.speculative_algorithm is not None:
        defaults.update(
            _mtp_defaults(
                cfg,
                text_config,
                is_mistral_large_5=is_mistral_large_5,
                moe_runner_backend=moe_runner_backend,
            )
        )
        # The checkpoint has no KV-cache scales for the MTP head.
        if kv_cache_dtype == "nvfp4" and cfg.speculative_draft_kv_cache_dtype is None:
            defaults["speculative_draft_kv_cache_dtype"] = "bf16"
    if defaults:
        declare_resolution(server_args, "nemotron_shortcut_launch_defaults", **defaults)
        logger.info("Nemotron Shortcut launch defaults: %s", defaults)
    _default_per_token_activation(moe_runner_backend, quantization)


def _checkpoint_kv_cache_is_nvfp4(quant_config: dict) -> bool:
    """Whether the ModelOpt checkpoint calibrated an NVFP4 KV cache: its
    `kv_cache_scheme` ("NVFP4", or a 4-bit float scheme) or `kv_cache_quant_algo`."""
    scheme = quant_config.get("kv_cache_scheme") or quant_config.get(
        "kv_cache_quant_algo"
    )
    if isinstance(scheme, dict):
        return scheme.get("type") == "float" and scheme.get("num_bits") == 4
    return isinstance(scheme, str) and scheme.upper() == "NVFP4"


def _mistral_large_5_defaults(cfg: Any, text_config: Any) -> dict:
    defaults = {}
    for flag, backend in (
        ("--attention-backend", cfg.attention_backend),
        ("--prefill-attention-backend", cfg.prefill_attention_backend),
        ("--decode-attention-backend", cfg.decode_attention_backend),
    ):
        if backend not in (None, "sparse_mqa"):
            raise ValueError(
                f"Mistral 5 attention runs on the sparse_mqa backend; got {flag} {backend}."
            )
    if cfg.attention_backend is None:
        defaults["attention_backend"] = "sparse_mqa"
    if text_config.lm_head_in_fp32 and not cfg.enable_fp32_lm_head:
        # The checkpoint computes its unembedding logits in FP32.
        defaults["enable_fp32_lm_head"] = True
    if cfg.kv_cache_dtype == "auto" and text_config.dsa_fp8_kv_cache:
        # Sparse MQA reads the checkpoint's fp8_ds_mla rows.
        defaults["kv_cache_dtype"] = "fp8_e4m3"
    if cfg.reasoning_parser is None:
        defaults["reasoning_parser"] = "auto"
    if cfg.tool_call_parser is None:
        defaults["tool_call_parser"] = "auto"
    if cfg.speculative_draft_attention_backend not in (None, "sparse_mqa"):
        raise ValueError("Mistral 5 MTP requires sparse_mqa draft attention.")
    if cfg.page_size is None:
        # The index keys live in DeepGEMM's 64-token pages.
        defaults["page_size"] = 64
    elif cfg.page_size != 64:
        raise ValueError("Sparse MQA requires --page-size 64 for the DSA index.")
    return defaults


def _mtp_defaults(
    cfg: Any,
    text_config: Any,
    *,
    is_mistral_large_5: bool,
    moe_runner_backend: str = "flashinfer_cutedsl",
) -> dict:
    defaults = {}
    if cfg.speculative_draft_model_path is None:
        defaults["speculative_draft_model_path"] = cfg.model_path
    if (
        is_mistral_large_5
        and cfg.speculative_draft_kv_cache_dtype is None
        and not text_config.mtp_fp8_kv_cache
    ):
        defaults["speculative_draft_kv_cache_dtype"] = "bfloat16"
    if cfg.speculative_moe_runner_backend is None:
        if is_mistral_large_5:
            if moe_runner_backend == "marlin":
                draft_backend = "marlin"
            elif moe_runner_backend == "triton":
                # Follow an explicit Triton target (e.g. ROCm/gfx115x).
                draft_backend = "triton"
            else:
                draft_backend = "flashinfer_cutedsl"
            defaults["speculative_moe_runner_backend"] = draft_backend
        else:
            defaults["speculative_moe_runner_backend"] = "triton"
    if (
        cfg.speculative_num_steps is None
        and cfg.speculative_eagle_topk is None
        and cfg.speculative_num_draft_tokens is None
    ):
        steps = text_config.num_nextn_predict_layers
        defaults.update(
            speculative_num_steps=steps,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=steps + 1,
        )
    return defaults


def _default_per_token_activation(moe_runner_backend: str, quantization) -> None:
    """Per-token NVFP4 activation scales for the experts on CuTe-DSL MoE; an
    explicit SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION takes precedence."""
    if (
        moe_runner_backend != "flashinfer_cutedsl"
        or quantization not in _NVFP4_QUANTIZATIONS
        or envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.is_set()
    ):
        return
    # The checkpoint calibrated the down_proj input scale on router-weighted
    # activations; FlashInfer applies the router weight after GEMM2, so a
    # static scale can saturate.
    envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.set(True)
    logger.info(
        "Nemotron Shortcut NVFP4 experts on flashinfer_cutedsl: "
        "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=True"
    )
