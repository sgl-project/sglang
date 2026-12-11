"""One GPU launch for indexed history, FP32 convolution and optional SiLU."""

import torch
import triton
import triton.language as tl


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
    # Adjacent lanes span channels, matching the projection's token-major storage.
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token, channel = offset // C, offset % C
    valid = token < T
    value = tl.load(X + channel * XC + token * XT, valid, other=0).to(tl.float32)
    weight = tl.load(W + channel * WC + (K - 1) * WK).to(tl.float32)
    total = value * weight
    for shift in tl.static_range(1, K):
        previous = tl.load(PREV + (shift - 1) * PS + token * PT, valid, other=-1)
        history = tl.load(
            X + channel * XC + previous * XT,
            valid & (previous >= 0) & (previous < T),
            other=0,
        ).to(tl.float32)
        weight = tl.load(W + channel * WC + (K - 1 - shift) * WK).to(tl.float32)
        total = total + history * weight
    # Native convolution rounds to x.dtype BEFORE applying SiLU.
    rounded = total.to(Y.dtype.element_ty)
    if SILU:
        value = rounded.to(tl.float32)
        rounded = value / (1.0 + tl.exp(-value))
    tl.store(Y + offset, rounded, valid)


def launch(x, weight, prev, activation):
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
