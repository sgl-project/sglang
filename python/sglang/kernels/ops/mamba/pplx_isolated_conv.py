"""Depthwise convolution with explicit logical history for isolated questions.

Layout contract: x is [1, channels, tokens], weight is [channels, taps],
prev[s - 1, t] is the packed index s steps before t, or -1 for zero padding.
The layout builder, not this operator, determines which context each question
sees. Inference-only; no backward is registered.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _conv(
        X,
        W,
        PREV,
        Y,
        T,
        C: tl.constexpr,
        K: tl.constexpr,
        XC: tl.constexpr,
        XT: tl.constexpr,
        WC: tl.constexpr,
        WK: tl.constexpr,
        PS: tl.constexpr,
        PT: tl.constexpr,
        SILU: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # Adjacent lanes span channels, matching token-major projection storage.
        offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(
            tl.int64
        )
        token, channel = offset // C, offset % C
        valid = token < T
        value = tl.load(X + channel * XC + token * XT, valid, other=0).to(tl.float32)
        weight = tl.load(W + channel * WC + (K - 1) * WK).to(tl.float32)
        total = value * weight
        for shift in tl.static_range(1, K):
            previous = tl.load(
                PREV + (shift - 1) * PS + token * PT, valid, other=-1
            ).to(tl.int64)
            history = tl.load(
                X + channel * XC + previous * XT,
                valid & (previous >= 0) & (previous < T),
                other=0,
            ).to(tl.float32)
            weight = tl.load(W + channel * WC + (K - 1 - shift) * WK).to(tl.float32)
            total = total + history * weight
        # Native convolution rounds to x.dtype before applying SiLU.
        rounded = total.to(Y.dtype.element_ty)
        if SILU:
            value = rounded.to(tl.float32)
            rounded = value / (1.0 + tl.exp(-value))
        tl.store(Y + offset, rounded, valid)


def _validate(
    x: torch.Tensor,
    weight: torch.Tensor,
    prev: torch.Tensor,
    activation: str | None,
) -> None:
    if x.ndim != 3 or x.shape[0] != 1 or weight.ndim != 2:
        raise ValueError("Expected x [1,C,T] and weight [C,K]")
    if weight.shape[0] != x.shape[1] or not 1 <= weight.shape[1] <= 16:
        raise ValueError("Expected matching channels and 1..16 convolution taps")
    if prev.shape != (weight.shape[1] - 1, x.shape[2]):
        raise ValueError("Expected prev [K-1,T]")
    if prev.dtype not in (torch.int32, torch.int64):
        raise ValueError("History indices must be int32 or int64")
    if (
        x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or weight.dtype != x.dtype
    ):
        raise ValueError("Expected matching FP16, BF16 or FP32 inputs")
    if x.device != weight.device or x.device != prev.device:
        raise ValueError("Inputs must be on the same device")
    if activation not in (None, "silu"):
        raise ValueError("Supported activations: None, silu")


def pplx_isolated_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    prev: torch.Tensor,
    activation: str | None = None,
) -> torch.Tensor:
    """CUDA inference depthwise conv1d over explicit packed history indices.

    Metadata checks are host-only; bounds masks guard loads, while the caller
    validates the logical history layout before launching model layers.
    """
    _validate(x, weight, prev, activation)
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise ValueError("pplx_isolated_conv is inference-only")
    if x.device.type != "cuda":
        raise ValueError("The Triton isolated convolution requires CUDA")
    if triton is None:
        raise RuntimeError("triton is required for pplx_isolated_conv")

    channels, tokens = x.shape[1:]
    output = torch.empty((tokens, channels), dtype=x.dtype, device=x.device)
    if tokens and channels:
        with torch.cuda.device(x.device):
            _conv[(triton.cdiv(tokens * channels, 256),)](
                x,
                weight,
                prev,
                output,
                tokens,
                channels,
                weight.shape[1],
                x.stride(1),
                x.stride(2),
                *weight.stride(),
                *prev.stride(),
                activation == "silu",
                256,
                enable_fp_fusion=False,
            )
    return output.T.unsqueeze(0)


__all__ = ["pplx_isolated_conv"]
