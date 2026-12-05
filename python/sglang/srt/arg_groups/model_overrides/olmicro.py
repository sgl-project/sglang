"""Serving defaults for the Olmicro model family."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view


@_register_for("OlmicroForCausalLM")
def _olmicro_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    if cfg.speculative_algorithm or cfg.enable_mis or cfg.enable_linear_replayssm:
        raise ValueError(
            "Olmicro does not support speculative decoding, multi-item scoring, "
            "or ReplaySSM"
        )
    # Only the Triton GDN gating kernels apply beta_scale (negative-eigenvalue beta).
    backends = (
        cfg.linear_attn_backend,
        cfg.linear_attn_decode_backend,
        cfg.linear_attn_prefill_backend,
    )
    if any(backend not in (None, "triton") for backend in backends):
        raise ValueError("Olmicro requires the Triton linear-attention backend")
    if cfg.mamba_ssm_dtype not in (None, "float32"):
        raise ValueError("Olmicro requires a float32 GDN recurrent state")
    return {
        **({"dtype": "bfloat16"} if cfg.dtype == "auto" else {}),
        "disable_radix_cache": True,
    }
