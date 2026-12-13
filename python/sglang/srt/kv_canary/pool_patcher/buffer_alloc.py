from __future__ import annotations

import sys
from typing import Tuple

import torch

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.kernels.ops.kv_canary.verify import (
    CANARY_SLOT_BYTES,
    RealKvSource,
)
from sglang.srt.kv_canary.config import CanaryConfig

_PARTIAL_REAL_KV_READ_BYTES = 16
_REAL_KV_READ_ALIGN = 16


def resolve_real_kv_read_bytes(config: CanaryConfig) -> int:
    if config.real_kv_hash_mode is RealKvHashMode.NONE:
        return 0
    if config.real_kv_hash_mode is RealKvHashMode.ALL:
        return sys.maxsize
    return _PARTIAL_REAL_KV_READ_BYTES


def alloc_canary_buf(
    *,
    num_slots: int,
    device: torch.device,
) -> torch.Tensor:
    return torch.zeros(num_slots, CANARY_SLOT_BYTES, dtype=torch.uint8, device=device)


def _clip_read_bytes_aligned(*, requested: int, num_bytes_per_token: int) -> int:
    """Validate and clip read_bytes for the CUDA fold kernel's 128-bit aligned loads.

    Normalizes sentinels (``sys.maxsize`` -> ``num_bytes_per_token``, ``0`` -> ``0``) and
    rejects negative / unaligned / oversized requests.
    """
    if num_bytes_per_token <= 0 or num_bytes_per_token % _REAL_KV_READ_ALIGN != 0:
        raise ValueError(
            "kv-canary: num_bytes_per_token must be a positive multiple of "
            f"{_REAL_KV_READ_ALIGN}, got {num_bytes_per_token}"
        )
    if requested == 0:
        return 0
    if requested == sys.maxsize:
        return num_bytes_per_token
    if requested < 0:
        raise ValueError(f"kv-canary: read_bytes must be non-negative, got {requested}")
    if requested > num_bytes_per_token:
        raise ValueError(
            "kv-canary: read_bytes must be <= num_bytes_per_token "
            f"({num_bytes_per_token}), got {requested}"
        )
    if requested % _REAL_KV_READ_ALIGN != 0:
        raise ValueError(
            "kv-canary: read_bytes must be a multiple of "
            f"{_REAL_KV_READ_ALIGN}, got {requested}"
        )
    return requested


def make_paged_source(
    *,
    buffer: torch.Tensor,
    page_size: int,
    num_bytes_per_token: int,
    read_bytes: int,
    num_segments: int = 1,
    segment_stride_bytes: int = 0,
) -> Tuple[RealKvSource, ...]:
    """A source over ``buffer``, whose leading dim holds one page of
    ``page_size`` slots each (see :class:`RealKvSource`); none when nothing is
    read. ``read_bytes`` is clipped to a segment."""
    num_pages = int(buffer.shape[0])
    if num_pages == 0 or read_bytes == 0:
        return ()
    return (
        RealKvSource(
            # A view of the pool's bytes, never a copy.
            tensor=buffer.view(torch.uint8).view(num_pages, -1),
            page_size=page_size,
            num_bytes_per_token=num_bytes_per_token,
            read_bytes=_clip_read_bytes_aligned(
                requested=read_bytes, num_bytes_per_token=num_bytes_per_token
            ),
            num_segments=num_segments,
            segment_stride_bytes=segment_stride_bytes,
        ),
    )


def make_row_source(
    *,
    layer_buffer: torch.Tensor,
    read_bytes: int,
) -> Tuple[RealKvSource, ...]:
    """A source over a buffer with one row per slot."""
    if int(layer_buffer.shape[0]) == 0:
        return ()
    return make_paged_source(
        buffer=layer_buffer,
        page_size=1,
        num_bytes_per_token=layer_buffer[0].nbytes,
        read_bytes=read_bytes,
    )


def make_kv_row_sources(
    *,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    read_bytes: int,
    fold_v: bool,
) -> Tuple[RealKvSource, ...]:
    """A band's fingerprint sources: its first layer's K rows, then its V rows
    when ``fold_v``; one fingerprint covers them all."""
    sources = make_row_source(layer_buffer=k_buffer, read_bytes=read_bytes)
    if fold_v:
        sources += make_row_source(layer_buffer=v_buffer, read_bytes=read_bytes)
    return sources
