"""Startup check of quantization="int_exact": the configurations the mode does not make
exact are refused here, at argument resolution, before any weight is read."""

from __future__ import annotations

from typing import Any, List

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.environ import envs

# Architectures whose every layer the exact forwards are verified on; others may call float
# code directly (a norm's forward_native, a compiled activation, an nn.Linear head).
_VERIFIED_ARCHITECTURES = ("Qwen3ForCausalLM", "Phi3ForCausalLM")

# Attention sums of int8 x int8 products are int32: 127 * 127 * keys < 2^31 (the GEMM's
# INT32_SAFE_TERMS, kept here so argument resolution does not import Triton).
_MAX_KEYS = (2**31 - 1) // (127 * 127)

# One-byte KV caches the int8 codes live in; a two-byte dtype would add an int8 copy
# outside the pool's memory budget.
_KV_CACHE_DTYPES = ("auto", "fp8_e4m3")


def _backend_problems(cfg: Any) -> List[str]:
    problems = []
    if cfg.quantization != "int_exact":
        # its attention reads only the int8 codes its own writes leave beside the KV pool
        problems.append("int_exact attention without --quantization int_exact")
    for flag, backend in (
        ("--attention-backend", cfg.attention_backend),
        ("--prefill-attention-backend", cfg.prefill_attention_backend),
        ("--decode-attention-backend", cfg.decode_attention_backend),
    ):
        if backend is not None and backend != "int_exact":
            problems.append(f"{flag} {backend} (int_exact needs int_exact)")
    if cfg.attention_backend is None:
        problems.append("--attention-backend is not set (int_exact needs int_exact)")
    if envs.SGLANG_USE_AITER.get():
        problems.append("SGLANG_USE_AITER=1 (AITER's fused paths bypass the exact ops)")
    if envs.SGLANG_FORCE_FUSED_OP_BACKEND.get():
        problems.append("SGLANG_FORCE_FUSED_OP_BACKEND (replaces the exact forwards)")
    if envs.SGLANG_RUST_SERVER.get():
        problems.append(
            "SGLANG_RUST_SERVER=1 (its routes skip the request checks of int_exact)"
        )
    if cfg.kv_cache_dtype not in _KV_CACHE_DTYPES:
        problems.append(f"--kv-cache-dtype {cfg.kv_cache_dtype} (int_exact keeps int8)")
    return problems


def _feature_problems(cfg: Any) -> List[str]:
    """Features that run float code beside the exact path, or move KV state out of it."""
    flags = (
        (cfg.enable_torch_compile, "--enable-torch-compile"),
        (cfg.speculative_algorithm is not None, "speculative decoding"),
        (cfg.enable_lora or bool(cfg.lora_paths), "LoRA"),
        (cfg.enable_watermark, "--enable-watermark"),
        (cfg.enable_custom_logit_processor, "--enable-custom-logit-processor"),
        (cfg.enable_mis, "--enable-mis"),
        (cfg.is_embedding, "--is-embedding"),
        (cfg.dllm_algorithm is not None, "--dllm-algorithm"),
        (cfg.enable_two_batch_overlap, "--enable-two-batch-overlap"),
        (cfg.enable_single_batch_overlap, "--enable-single-batch-overlap"),
        (cfg.enable_amd_monokernel, "--enable-amd-monokernel"),
        (cfg.enable_megakernel, "--enable-megakernel"),
        (cfg.enable_hierarchical_cache, "--enable-hierarchical-cache"),
        (cfg.enable_lmcache, "--enable-lmcache"),
        (cfg.enable_flexkv, "--enable-flexkv"),
        (cfg.enable_hisparse, "--enable-hisparse"),
        (cfg.disaggregation_mode not in (None, "null"), "PD disaggregation"),
    )
    problems = [name for on, name in flags if on]
    for flag, size in (
        ("--tp-size", cfg.tp_size),
        ("--pp-size", cfg.pp_size),
        ("--dp-size", cfg.dp_size),
        ("--ep-size", cfg.ep_size),
    ):
        if size > 1:
            problems.append(f"{flag} {size} (int_exact covers 1)")
    return problems


def _model_problems(model_config: Any) -> List[str]:
    problems = []
    archs = model_config.hf_config.architectures or []
    unverified = [a for a in archs if a not in _VERIFIED_ARCHITECTURES]
    if not archs or unverified:
        problems.append(
            f"architecture {', '.join(unverified) or 'unknown'} (verified: "
            f"{', '.join(_VERIFIED_ARCHITECTURES)})"
        )
    if model_config.context_len > _MAX_KEYS:
        problems.append(
            f"context length {model_config.context_len} (attention sums are int32; at most "
            f"{_MAX_KEYS} keys)"
        )
    if model_config.is_hybrid_swa:
        problems.append("a hybrid sliding-window KV pool")
    head_dim = model_config.head_dim
    if head_dim & (head_dim - 1):
        problems.append(
            f"head_dim {head_dim} (the int_exact kernels need a power of two)"
        )
    rope_scaling = model_config.hf_text_config.rope_scaling or {}
    rope_type = rope_scaling.get("rope_type", rope_scaling.get("type"))
    if rope_type in ("longrope", "su") or rope_scaling.get("use_fope", False):
        problems.append(
            f"rope_scaling {rope_type or 'fope'} (no exact form; it switches tables per batch)"
        )
    if model_config.hf_text_config.tie_word_embeddings:
        problems.append(
            "tied input / output embeddings (the LM head would run in bf16)"
        )
    return problems


def _int_exact_problems(cfg: Any, model_config: Any) -> List[str]:
    """What the current settings ask for that int_exact does not cover (empty: none)."""
    return (
        _backend_problems(cfg) + _feature_problems(cfg) + _model_problems(model_config)
    )


def validate_int_exact(server_args: Any) -> None:
    """Refuse every setting int_exact does not make exact, all at once; also when only an
    attention backend names int_exact."""
    cfg = resolving_view(server_args)
    backends = (
        cfg.attention_backend,
        cfg.prefill_attention_backend,
        cfg.decode_attention_backend,
    )
    if cfg.quantization != "int_exact" and "int_exact" not in backends:
        return
    problems = _int_exact_problems(cfg, model_config_of(server_args))
    if problems:
        raise ValueError("int_exact does not support: " + "; ".join(problems))
