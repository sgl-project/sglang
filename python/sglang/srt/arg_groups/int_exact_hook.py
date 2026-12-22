"""Startup check of quantization="int_exact": the configurations the mode does not make
exact are refused here, at argument resolution, before any weight is read."""

from __future__ import annotations

from typing import Any, List

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.environ import envs

# Config keys of the expert count in the model families SGLang serves.
_MOE_EXPERT_KEYS = (
    "num_experts",
    "num_local_experts",
    "n_routed_experts",
    "moe_num_experts",
)


def _int_exact_problems(cfg: Any, hf_text_config: Any) -> List[str]:
    """What the current settings ask for that int_exact does not cover (empty: none)."""
    problems = []
    for name in (
        "attention_backend",
        "prefill_attention_backend",
        "decode_attention_backend",
    ):
        backend = getattr(cfg, name)
        if backend is not None and backend != "int_exact":
            problems.append(
                f"--{name.replace('_', '-')} {backend} (int_exact needs int_exact)"
            )
    if cfg.attention_backend is None:
        problems.append("--attention-backend is not set (int_exact needs int_exact)")
    if envs.SGLANG_USE_AITER.get():
        problems.append("SGLANG_USE_AITER=1 (AITER's fused paths bypass the exact ops)")
    if cfg.enable_torch_compile:
        problems.append("--enable-torch-compile (replaces the exact forwards)")
    if envs.SGLANG_FORCE_FUSED_OP_BACKEND.get():
        problems.append("SGLANG_FORCE_FUSED_OP_BACKEND (replaces the exact forwards)")
    if cfg.speculative_algorithm is not None:
        problems.append("speculative decoding")
    for name in ("tp_size", "pp_size", "dp_size", "ep_size"):
        if getattr(cfg, name) > 1:
            problems.append(
                f"--{name.replace('_', '-')} {getattr(cfg, name)} (int_exact covers 1)"
            )
    if cfg.enable_hierarchical_cache:
        problems.append(
            "--enable-hierarchical-cache (the KV scales live outside the pool)"
        )
    if cfg.disaggregation_mode not in (None, "null"):
        problems.append("PD disaggregation (the KV scales live outside the pool)")
    if any((getattr(hf_text_config, key, None) or 0) > 0 for key in _MOE_EXPERT_KEYS):
        problems.append("a mixture-of-experts model (its experts would run in bf16)")
    if getattr(hf_text_config, "tie_word_embeddings", False):
        problems.append(
            "tied input / output embeddings (the LM head would run in bf16)"
        )
    return problems


def validate_int_exact(server_args: Any) -> None:
    """Refuse every setting int_exact does not make exact, all at once."""
    cfg = resolving_view(server_args)
    if cfg.quantization != "int_exact":
        return
    problems = _int_exact_problems(cfg, model_config_of(server_args).hf_text_config)
    if problems:
        raise ValueError(
            "--quantization int_exact does not support: " + "; ".join(problems)
        )
