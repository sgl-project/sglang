"""DeepSeek-V4.1 MXFP4 KV rows.

Each 368-byte row holds the 448 NoPE values as MXFP4 (224 E2M1 payload bytes,
low nibble first, and 14 UE8M0 scales, one per 32 values), 2 reserved bytes,
and the 64 RoPE values in BF16. Each scale is the smallest power of two that is
at least amax / 6; all-zero blocks and blocks whose scale would be below 2^-30
store scale byte 127 with zero values, and byte 255 is invalid. A row with a
non-finite value or a block scale above 2^30 is stored as all zeros (payload 0,
every scale 127, RoPE 0). E2M1 rounds midpoints to the even code and keeps the
sign bit of a negative value that rounds to zero. The per-block math matches the
512-value DSA MLA row added by sgl-project/sglang#54178; the row size and layout
differ. Row and RoPE starts are 16-byte aligned.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

DSV41_MXFP4_LAYOUT_VERSION = 4
MXFP4_KV_CACHE_LAYOUT_VERSION = 4
DSV41_NOPE_WIDTH = 448
DSV41_PAYLOAD_BYTES = 224
DSV41_SCALE_BYTES = 14
DSV41_ROPE_OFFSET = 240
DSV41_ROW_BYTES = 368


class MXFP4KVCacheViews(NamedTuple):
    payload: torch.Tensor
    scales: torch.Tensor
    logical_width: int
    layout_version: int = MXFP4_KV_CACHE_LAYOUT_VERSION


def require_logical_width(width: int) -> None:
    if width <= 0 or width % 32:
        raise ValueError("MXFP4 logical width must be positive and divisible by 32")


def _validate_packed(payload, scales, width):
    require_logical_width(width)
    if payload.ndim < 1 or scales.ndim != payload.ndim:
        raise ValueError("MXFP4 payload/scales require matching non-scalar ranks")
    if payload.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise ValueError("MXFP4 payload/scales must be uint8")
    if payload.device != scales.device:
        raise ValueError("MXFP4 payload/scales must share a device")
    if payload.stride(-1) != 1 or scales.stride(-1) != 1:
        raise ValueError("MXFP4 payload/scales need stride-one final dimensions")
    if payload.shape[:-1] != scales.shape[:-1]:
        raise ValueError("MXFP4 payload/scales must share leading dimensions")
    if payload.shape[-1] != width // 2 or scales.shape[-1] != width // 32:
        raise ValueError("MXFP4 payload/scale widths do not match the logical domain")


def make_mxfp4_kv_cache_views(
    payload: torch.Tensor,
    scales: torch.Tensor,
    *,
    logical_width: int,
    layout_version: int = MXFP4_KV_CACHE_LAYOUT_VERSION,
) -> MXFP4KVCacheViews:
    if layout_version != MXFP4_KV_CACHE_LAYOUT_VERSION:
        raise ValueError(f"Unsupported MXFP4 layout version {layout_version}")
    _validate_packed(payload, scales, logical_width)
    if payload.ndim != 2:
        raise ValueError("MXFP4 cache views must be two-dimensional")
    if payload.stride(0) < payload.shape[1] or scales.stride(0) < scales.shape[1]:
        raise ValueError("MXFP4 cache rows must not overlap")
    return MXFP4KVCacheViews(payload, scales, logical_width, layout_version)


def validate_mxfp4_kv_cache_views(cache: MXFP4KVCacheViews) -> None:
    make_mxfp4_kv_cache_views(
        cache.payload,
        cache.scales,
        logical_width=cache.logical_width,
        layout_version=cache.layout_version,
    )


class DSV41MXFP4Views(NamedTuple):
    raw: torch.Tensor
    nope: MXFP4KVCacheViews
    rope: torch.Tensor
    layout_version: int = DSV41_MXFP4_LAYOUT_VERSION


def make_dsv41_mxfp4_views(
    raw: torch.Tensor, *, layout_version: int = DSV41_MXFP4_LAYOUT_VERSION
) -> DSV41MXFP4Views:
    if layout_version != DSV41_MXFP4_LAYOUT_VERSION:
        raise ValueError(f"Unsupported V4.1 MXFP4 layout version {layout_version}")
    if raw.ndim != 2 or raw.shape[1] != DSV41_ROW_BYTES or raw.dtype != torch.uint8:
        raise ValueError("V4.1 MXFP4 cache requires uint8 [slots, 368] rows")
    if raw.stride(1) != 1 or raw.stride(0) < DSV41_ROW_BYTES:
        raise ValueError(
            "V4.1 MXFP4 cache rows must be non-overlapping with inner stride one"
        )
    if raw.data_ptr() % 16 or raw.stride(0) % 16:
        raise ValueError("V4.1 MXFP4 rows must be 16-byte aligned")
    nope = make_mxfp4_kv_cache_views(
        raw[:, :DSV41_PAYLOAD_BYTES],
        raw[:, DSV41_PAYLOAD_BYTES : DSV41_PAYLOAD_BYTES + DSV41_SCALE_BYTES],
        logical_width=DSV41_NOPE_WIDTH,
        layout_version=MXFP4_KV_CACHE_LAYOUT_VERSION,
    )
    rope = raw[:, DSV41_ROPE_OFFSET:DSV41_ROW_BYTES].view(torch.bfloat16)
    return DSV41MXFP4Views(raw, nope, rope, layout_version)
