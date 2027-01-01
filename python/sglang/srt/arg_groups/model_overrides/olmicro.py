"""Serving defaults for the Olmicro model family."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view

# Olmicro has no EAGLE/MTP draft heads, so only drafters that need none.
_SPECULATIVE_ALGORITHMS = (None, "NGRAM", "STANDALONE")


@_register_for("OlmicroForCausalLM")
def _olmicro_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    algorithm = cfg.speculative_algorithm
    if (algorithm and algorithm.upper()) not in _SPECULATIVE_ALGORITHMS:
        raise ValueError(
            "Olmicro supports only NGRAM and STANDALONE speculative decoding, "
            f"got {algorithm!r}"
        )
    if cfg.enable_mis or cfg.enable_linear_replayssm:
        raise ValueError("Olmicro does not support multi-item scoring or ReplaySSM")
    # Only the Triton GDN kernels apply beta_scale (negative-eigenvalue beta).
    backends = (
        cfg.linear_attn_backend,
        cfg.linear_attn_decode_backend,
        cfg.linear_attn_prefill_backend,
        cfg.linear_attn_verify_backend,
    )
    if any(backend not in (None, "triton") for backend in backends):
        raise ValueError("Olmicro requires the Triton linear-attention backend")
    if cfg.mamba_ssm_dtype not in (None, "float32"):
        raise ValueError("Olmicro requires a float32 GDN recurrent state")
    return {
        **({"dtype": "bfloat16"} if cfg.dtype == "auto" else {}),
        "disable_radix_cache": True,
    }
