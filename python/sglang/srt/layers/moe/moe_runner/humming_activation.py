"""Translate gated MoE activations into Humming CUDA C++ expressions."""

import math

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig


def get_humming_activation(
    config: MoeRunnerConfig, dtype: torch.dtype
) -> dict[str, str]:
    """Build a gated CUDA activation expression for Humming ``process_input``.

    When ``config.silu_mul_keep_fp32`` is False (default), the output expression
    rounds back to ``dtype`` (BF16/FP16) before quantization so fused execution
    matches the unfused activation materialization.
    """
    if not config.is_gated:
        raise ValueError("Humming MoE input processing requires a gated activation")
    if dtype == torch.bfloat16:
        cast = "__bfloat162float(__float2bfloat16_rn({}))"
    elif dtype == torch.float16:
        cast = "__half2float(__float2half_rn({}))"
    else:
        raise ValueError(f"Unsupported Humming activation dtype: {dtype}")

    if config.activation == "silu":
        gate, up = "a", "b"
        if config.swiglu_limit is not None:
            if not math.isfinite(config.swiglu_limit):
                raise ValueError("Humming swiglu_limit must be finite")
            # Triton rounds a same-kind scalar to the input dtype before clamp.
            limit = cast.format(f"{float(config.swiglu_limit)!r}f")
            gate = f"fminf(a, {limit})"
            up = f"fmaxf(fminf(b, {limit}), -({limit}))"
        activated = f"({gate}) / (1.0f + expf(-({gate})))"
        if config.swiglu_limit is not None and not config.silu_mul_keep_fp32:
            # The clamped Triton path also rounds SiLU before multiplying by up.
            activated = cast.format(activated)
        expression = f"({activated}) * ({up})"
    elif config.activation == "gelu":
        expression = "(a * (0.5f * (1.0f + erff(a * 0.7071067811865476f)))) * b"
    else:
        raise ValueError(f"Unsupported Humming activation: {config.activation}")

    if not config.silu_mul_keep_fp32:
        expression = cast.format(expression)

    return {
        "activation_type": "binary_split",
        "activation_impl": expression,
    }
