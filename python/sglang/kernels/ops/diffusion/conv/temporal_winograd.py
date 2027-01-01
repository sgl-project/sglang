# SPDX-License-Identifier: Apache-2.0
"""Four-frame causal Winograd transforms and polyphase upsampling."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.ops.diffusion.conv.winograd_conv3d_triton import (
    _input_1d,
    _output_1d,
)


@triton.jit
def _norm_and_pack(
    X,
    Gamma,
    ConvBias,
    History,
    Next,
    Packed,
    scale,
    pixels,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_TWO: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, BLOCK)
    offsets = rows[:, None] * C + c[None, :]
    valid = (rows[:, None] < pixels) & (c[None, :] < C)
    plane = pixels * C
    gamma = tl.load(Gamma + c, c < C, other=0.0).to(tl.float32)
    if HAS_TWO:
        first = tl.load(History + offsets, valid, other=0.0).to(tl.float32)
        second = tl.load(History + plane + offsets, valid, other=0.0).to(tl.float32)
    else:
        first = tl.full((ROWS, BLOCK), 0.0, tl.float32)
        second = tl.load(History + offsets, valid, other=0.0).to(tl.float32)
    d = (first, second)
    for t in tl.static_range(4):
        x = tl.load(X + t * plane + offsets, valid, other=0.0).to(tl.float32)
        if HAS_BIAS:
            b = tl.load(ConvBias + c, c < C, other=0.0).to(tl.float32)
            x = x + b[None, :]
        norm = tl.sqrt(tl.sum(x * x, axis=1))
        y = x * (scale / tl.maximum(norm, 1.0e-12))[:, None] * gamma[None, :]
        act = y * tl.sigmoid(y)
        if t >= 2:
            tl.store(Next + (t - 2) * plane + offsets, act, valid)
        d += (act,)
    transformed = _input_1d(d, 4)
    for j in tl.static_range(6):
        tl.store(Packed + j * plane + offsets, transformed[j], valid)


@triton.jit
def _inverse_time(
    A, B, C, D, E, Filt, Out, n, Bias, Skip, CHANNELS: tl.constexpr, BLOCK: tl.constexpr
):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + p, p < n, other=0.0).to(tl.float32)
    b = tl.load(B + p, p < n, other=0.0).to(tl.float32)
    c = tl.load(C + p, p < n, other=0.0).to(tl.float32)
    d = tl.load(D + p, p < n, other=0.0).to(tl.float32)
    e = tl.load(E + p, p < n, other=0.0).to(tl.float32)
    f = tl.load(Filt + p, p < n, other=0.0).to(tl.float32)
    vals = _output_1d((a, b, c, d, e, f), 4)
    for t in tl.static_range(4):
        value = vals[t]
        if Skip is not None:
            bias = tl.load(Bias + p % CHANNELS).to(tl.float32)
            skip = tl.load(Skip + t * n + p, p < n, other=0.0).to(tl.float32)
            value = value + bias + skip
        tl.store(Out + t * n + p, value, p < n)


def _time_filters(weight):
    a, b, c = weight.permute(2, 0, 3, 4, 1).float().unbind()
    g = torch.stack(
        (
            a / 4,
            -(a + b + c) / 6,
            (b - a - c) / 6,
            (a + 2 * b + 4 * c) / 24,
            (a - 2 * b + 4 * c) / 24,
            c,
        )
    )
    return g.half().permute(0, 1, 4, 2, 3)


def temporal_winograd(
    x, history, gamma, scale, conv_bias, weight, *, out_bias=None, residual=None
):
    """F(4,3) for four NDHWC frames with one or two cached activations.

    Keep the intermediate convolution in FP16. With a residual, merge
    bias and skip in FP32 before the final BF16 store.
    """
    batch, channels, frames, h, w = x.shape
    out_c = weight.shape[0]
    if (
        (batch, frames) != (1, 4)
        or weight.shape[1:] != (channels, 3, 3, 3)
        or gamma.numel() != channels
        or history.shape[2] not in (1, 2)
        or history.shape != (1, channels, history.shape[2], h, w)
        or not x.is_cuda
        or not x.is_contiguous(memory_format=torch.channels_last_3d)
        or not history.is_contiguous(memory_format=torch.channels_last_3d)
        or not gamma.is_contiguous()
        or (
            conv_bias is not None
            and (conv_bias.numel() != channels or not conv_bias.is_contiguous())
        )
        or (residual is None) != (out_bias is None)
        or (
            residual is not None
            and (
                residual.shape != (1, out_c, 4, h, w)
                or not residual.is_contiguous(memory_format=torch.channels_last_3d)
                or out_bias.numel() != out_c
                or not out_bias.is_contiguous()
            )
        )
        or any(
            t.device != x.device
            for t in (gamma, weight, history, conv_bias, out_bias, residual)
            if t is not None
        )
        or 6 * max(channels, out_c) * h * w >= 2**31
    ):
        raise ValueError(
            "Expected four channels-last CUDA frames and matching 3x3x3 weights"
        )
    packed = x.new_empty((6, h, w, channels), dtype=torch.float16)
    tail = x.new_empty((2, h, w, channels), dtype=torch.bfloat16)
    rows = 4
    block = triton.next_power_of_2(channels)
    _norm_and_pack[(triton.cdiv(h * w, rows),)](
        x,
        gamma,
        conv_bias if conv_bias is not None else gamma,
        history,
        tail,
        packed,
        scale,
        h * w,
        channels,
        block,
        rows,
        conv_bias is not None,
        history.shape[2] == 2,
        num_warps=4,
    )
    with torch.autocast("cuda", enabled=False):
        filt = _time_filters(weight)
        planes = packed.permute(0, 3, 1, 2)
        products = [
            F.conv2d(planes[i : i + 1], filt[i], padding=1).contiguous(
                memory_format=torch.channels_last
            )
            for i in range(6)
        ]
    out = x.new_empty(
        (1, 4, h, w, out_c),
        dtype=torch.bfloat16 if residual is not None else torch.float16,
    )
    n = h * w * out_c
    _inverse_time[(triton.cdiv(n, 512),)](
        *products, out, n, out_bias, residual, out_c, 512
    )
    return out.permute(0, 4, 1, 2, 3), tail.unsqueeze(0).permute(0, 4, 1, 2, 3)


def _fold(weight):
    # Nearest replication shares the center sample with its right tap
    # at even positions, and with its left tap at odd positions.
    a, b, c = weight.permute(2, 3, 0, 1).float().unbind(0)
    rows = torch.stack((a, b + c, a + b, c)).view(2, 2, 3, *a.shape[1:])
    a, b, c = rows.unbind(2)
    cols = torch.stack((a, b + c, a + b, c), dim=2)
    # [output row phase, output col phase, channels out, 2, 2, channels in]
    phases = cols.view(2, 2, 2, 2, *weight.shape[:2]).permute(0, 2, 4, 1, 3, 5)
    return (
        phases.reshape(-1, 2, 2, weight.shape[1])
        .contiguous()
        .half()
        .permute(0, 3, 1, 2)
    )


@triton.jit
def _shuffle(
    Phases,
    Bias,
    Output,
    n,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = p // C % (2 * W)
    row = p // (C * 2 * W) % (2 * H)
    frame = p // (4 * H * W * C)
    dy = row % 2
    dx = col % 2
    base = (frame * (H + 1) + (row + dy) // 2) * (W + 1) + (col + dx) // 2
    src = (base * 4 + dy * 2 + dx) * C + p % C
    val = tl.load(Phases + src, p < n, other=0.0).to(tl.float32)
    bias = tl.load(Bias + p % C, p < n, other=0.0)
    tl.store(Output + p, val + bias.to(tl.float32), p < n)


def polyphase_upsample(x, weight, bias):
    """Nearest 2x and padded 3x3 convolution via four low-resolution 2x2 filters."""
    b, c, h, w = x.shape
    out_c = weight.shape[0]
    if (
        weight.shape[1:] != (c, 3, 3)
        or bias.shape != (out_c,)
        or not bias.is_contiguous()
        or not x.is_cuda
        or x.device != weight.device
        or x.device != bias.device
        or b * (h + 1) * (w + 1) * 4 * out_c >= 2**31
    ):
        raise ValueError(
            "Expected CUDA input and dense 3x3 convolution weights and bias"
        )
    with torch.autocast("cuda", enabled=False):
        phases = F.conv2d(
            x.to(dtype=torch.float16, memory_format=torch.channels_last),
            _fold(weight),
            padding=1,
        )
    out = x.new_empty((b, h * 2, w * 2, out_c))
    _shuffle[(triton.cdiv(out.numel(), 512),)](
        phases.contiguous(memory_format=torch.channels_last),
        bias,
        out,
        out.numel(),
        h,
        w,
        out_c,
        512,
    )
    return out.permute(0, 3, 1, 2)
