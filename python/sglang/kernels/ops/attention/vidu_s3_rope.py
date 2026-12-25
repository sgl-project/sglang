# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/triton_ops/rope.py).
"""CUDA RoPE tables and split-half rotations for video, audio and segment IDs."""

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice


class RotaryPhases(NamedTuple):
    cos: Tensor
    sin: Tensor
    widths: tuple[int, ...]


@triton.jit
def build_phases(
    COS,
    SIN,
    START,
    TOKENS: tl.constexpr,
    WIDTHS: tl.constexpr,
    GRIDS: tl.constexpr,
    MODE: tl.constexpr,
    PINNED: tl.constexpr,
    INVERSE_TIME: tl.constexpr,
    LOG_BASE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tl.static_assert(MODE == "exp2" or MODE == "pow" or MODE == "exp")
    rotary_width: tl.constexpr = (
        WIDTHS[0] if len(WIDTHS) == 1 else WIDTHS[0] + WIDTHS[1] + WIDTHS[2]
    )
    half_width: tl.constexpr = rotary_width // 2
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token, pair = offsets // half_width, offsets % half_width
    if len(WIDTHS) == 3:
        first = pair < WIDTHS[0] // 2
        second = pair < (WIDTHS[0] + WIDTHS[1]) // 2
        local_pair = tl.where(
            first,
            pair,
            tl.where(
                second, pair - WIDTHS[0] // 2, pair - (WIDTHS[0] + WIDTHS[1]) // 2
            ),
        )
        inverse_width = tl.where(
            first, 1.0 / WIDTHS[0], tl.where(second, 1.0 / WIDTHS[1], 1.0 / WIDTHS[2])
        )
    else:
        local_pair = pair
        inverse_width = 1.0 / WIDTHS[0]

    if len(GRIDS):
        time = tl.full((BLOCK,), 0, tl.int64)
        y = tl.full((BLOCK,), 0, tl.int64)
        x = tl.full((BLOCK,), 0, tl.int64)
        offset = 0
        frame_start = tl.cast(START, tl.int64)
        for i in tl.static_range(len(GRIDS)):
            frames, height, width = GRIDS[i]
            local = token - offset
            inside = (local >= 0) & (local < frames * height * width)
            if not PINNED:
                time = tl.where(inside, local // (height * width) + frame_start, time)
            y = tl.where(inside, (local // width) % height, y)
            x = tl.where(inside, local % width, x)
            offset += frames * height * width
            frame_start += frames
        position = tl.where(first, time, tl.where(second, y, x)).to(tl.float32)
    else:
        position = (token + START).to(tl.float32) * INVERSE_TIME

    # Retain the original family-specific FP32 operation order. In particular,
    # tensor / scalar in PyTorch CUDA multiplies by a rounded reciprocal.
    index = local_pair.to(tl.float32)
    if MODE == "exp2":
        frequency = libdevice.exp2((-16.0 * index) * inverse_width)
    elif MODE == "pow":
        exponent = (2.0 * index) * inverse_width
        frequency = tl.div_rn(1.0, libdevice.pow(256.0, exponent))
    else:
        exponent = (-2.0 * index) * inverse_width
        frequency = libdevice.exp(exponent * LOG_BASE)
    angle = position * frequency
    tl.store(COS + offsets, libdevice.cos(angle), offsets < TOKENS * half_width)
    tl.store(SIN + offsets, libdevice.sin(angle), offsets < TOKENS * half_width)


@triton.jit
def rotate(
    X,
    COS,
    SIN,
    OUTPUT,
    NUMEL: tl.constexpr,
    TOKENS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    X_STRIDES: tl.constexpr,
    COS_STRIDES: tl.constexpr,
    SIN_STRIDES: tl.constexpr,
    WIDTHS: tl.constexpr,
    TOKEN_MAJOR: tl.constexpr,
    BROADCAST: tl.constexpr,
    FUSED: tl.constexpr,
    LOW_PRECISION: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    channel, row = offsets % DIM, offsets // DIM
    if TOKEN_MAJOR:
        token, head = row // HEADS, row % HEADS
        base = token.to(tl.int64) * X_STRIDES[0] + head.to(tl.int64) * X_STRIDES[1]
    else:
        token = row % TOKENS
        head = (row // TOKENS) % HEADS
        batch = row // (TOKENS * HEADS)
        base = (
            batch.to(tl.int64) * X_STRIDES[0]
            + head.to(tl.int64) * X_STRIDES[1]
            + token.to(tl.int64) * X_STRIDES[2]
        )

    if len(WIDTHS) == 3:
        first_axis = channel < WIDTHS[0]
        second_axis = channel < WIDTHS[0] + WIDTHS[1]
        axis_start = tl.where(
            first_axis, 0, tl.where(second_axis, WIDTHS[0], WIDTHS[0] + WIDTHS[1])
        )
        width = tl.where(
            first_axis, WIDTHS[0], tl.where(second_axis, WIDTHS[1], WIDTHS[2])
        )
    else:
        axis_start = 0
        width = WIDTHS[0]
    local = channel - axis_start
    first_half = local < width // 2
    rotary_width: tl.constexpr = (
        WIDTHS[0] if len(WIDTHS) == 1 else WIDTHS[0] + WIDTHS[1] + WIDTHS[2]
    )
    rotating = channel < rotary_width
    partner = tl.where(first_half, channel + width // 2, channel - width // 2)
    partner = tl.where(rotating, partner, channel)
    valid = offsets < NUMEL
    own = tl.load(X + base + channel * X_STRIDES[-1], valid, other=0).to(tl.float32)
    other = tl.load(X + base + partner * X_STRIDES[-1], valid & rotating, other=0).to(
        tl.float32
    )
    table_row = tl.full((BLOCK,), 0, tl.int32) if BROADCAST else token
    table_column = axis_start // 2 + local % (width // 2)
    cosine = tl.load(
        COS + table_row.to(tl.int64) * COS_STRIDES[0] + table_column * COS_STRIDES[1],
        valid & rotating,
        other=1,
    ).to(tl.float32)
    sine = tl.load(
        SIN + table_row.to(tl.int64) * SIN_STRIDES[0] + table_column * SIN_STRIDES[1],
        valid & rotating,
        other=0,
    ).to(tl.float32)
    signed_other = tl.where(first_half, -other, other)
    if LOW_PRECISION:
        cosine_term, sine_term = own * cosine, signed_other * sine
        if X.dtype.element_ty != tl.float32:
            cosine_term = cosine_term.to(
                X.dtype.element_ty, fp_downcast_rounding="rtne"
            ).to(tl.float32)
            sine_term = sine_term.to(
                X.dtype.element_ty, fp_downcast_rounding="rtne"
            ).to(tl.float32)
        value = cosine_term + sine_term
        if X.dtype.element_ty != tl.float32:
            value = value.to(X.dtype.element_ty, fp_downcast_rounding="rtne").to(
                tl.float32
            )
    elif FUSED:
        value = tl.fma(own, cosine, signed_other * sine)
    else:
        value = own * cosine + signed_other * sine
    tl.store(OUTPUT + offsets, tl.where(rotating, value, own), valid)


def video_rotary(
    grids: Sequence[tuple[int, int, int]],
    start: int,
    head_dim: int,
    device: torch.device,
    *,
    mode: str,
    pinned: bool = False,
) -> RotaryPhases:
    """Build all T/H/W tables in one launch, in frame/row/column raster order."""
    if device.type != "cuda":
        raise ValueError("RoPE requires a CUDA device")
    if head_dim <= 0 or head_dim % 16:
        raise ValueError(
            "Video RoPE requires a positive head dimension divisible by 16"
        )
    grids = tuple(tuple(grid) for grid in grids)
    tokens = sum(frames * height * width for frames, height, width in grids)
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    cosine = torch.empty((tokens, head_dim // 2), device=device, dtype=torch.float32)
    sine = torch.empty_like(cosine)
    if tokens:
        with torch.cuda.device(device):
            build_phases[(triton.cdiv(cosine.numel(), 256),)](
                cosine,
                sine,
                start,
                tokens,
                widths,
                grids,
                mode,
                pinned,
                1.0,
                math.log(256),
                256,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return RotaryPhases(cosine, sine, widths)


def temporal_rotary(
    start: int,
    length: int,
    dim: int,
    device: torch.device,
    *,
    mode: str,
    interpolation: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> RotaryPhases:
    """Build an audio interval or a one-row full-head segment table."""
    if device.type != "cuda":
        raise ValueError("RoPE requires a CUDA device")
    if dim <= 0 or dim % 2:
        raise ValueError("Temporal RoPE requires a positive even width")
    cosine = torch.empty((length, dim // 2), device=device, dtype=dtype)
    sine = torch.empty_like(cosine)
    if length:
        with torch.cuda.device(device):
            build_phases[(triton.cdiv(cosine.numel(), 256),)](
                cosine,
                sine,
                start,
                length,
                (dim,),
                (),
                mode,
                False,
                1.0 / interpolation,
                math.log(256),
                256,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return RotaryPhases(cosine, sine, (dim,))


def apply_rotary(
    x: Tensor,
    phases: RotaryPhases,
    *,
    fused: bool = False,
    low_precision: bool = False,
    output_dtype: torch.dtype | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Rotate [T,H,D] or [B,H,T,D], retaining arbitrary input strides and tail channels.

    Segment rotations set low_precision=True: both products and their sum round
    to the input dtype. Fused spatial rotations use FP32 fma instead. ``out``
    must be a contiguous tensor shaped like ``x``.
    """
    if not x.is_cuda or x.ndim not in (3, 4):
        raise ValueError("RoPE requires a CUDA tensor shaped [T,H,D] or [B,H,T,D]")
    tokens = x.shape[0] if x.ndim == 3 else x.shape[2]
    cosine, sine, widths = phases
    if (
        cosine.ndim != 2
        or cosine.shape != sine.shape
        or cosine.shape[0] not in (1, tokens)
        or cosine.shape[1] != sum(widths) // 2
        or sum(widths) > x.shape[-1]
    ):
        raise ValueError(
            "RoPE table shape does not match the token and head dimensions"
        )
    if cosine.device != x.device or sine.device != x.device:
        raise ValueError("RoPE tables and input must share a device")
    dtype = output_dtype or x.dtype
    if out is None:
        output = torch.empty(x.shape, device=x.device, dtype=dtype)
    elif (
        out.shape != x.shape
        or out.dtype != dtype
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError("RoPE output must be contiguous and match the input shape")
    else:
        output = out
    if x.numel():
        with torch.cuda.device(x.device):
            rotate[(triton.cdiv(x.numel(), 256),)](
                x,
                cosine,
                sine,
                output,
                x.numel(),
                tokens,
                x.shape[1],
                x.shape[-1],
                x.stride(),
                cosine.stride(),
                sine.stride(),
                widths,
                x.ndim == 3,
                cosine.shape[0] == 1,
                fused,
                low_precision,
                256,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return output
