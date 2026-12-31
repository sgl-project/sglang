"""One fixed label schema, with placement described by the pool's strides.

Slot s is [s // page_size, s % page_size] of a [pages, page_size, bytes] view.
A dedicated label region stores consecutive labels one label width apart. In
token-major storage the token stride spans the entire entry, including KV.
The page stride can include other regions in either layout.
"""

from __future__ import annotations

from typing import Final

import torch

from sglang.kernels.ops.kv_canary import consts

LABEL_BYTES: Final[int] = consts.CANARY_FIELDS_PER_SLOT * torch.int64.itemsize


def as_label_rows(canary_buf: torch.Tensor) -> torch.Tensor:
    """``canary_buf`` as a ``[pages, page_size, label_bytes]`` view; a 2-D
    ``[num_slots, label_bytes]`` buffer is the page-size-1 case."""
    if canary_buf.dtype != torch.uint8:
        raise ValueError(f"kv-canary: label rows must be uint8, got {canary_buf.dtype}")
    if canary_buf.dim() == 2:
        # Slice off any trailing bytes before adding a singleton axis.
        # Otherwise unsqueeze uses the padded width as its int64 view stride.
        rows = canary_buf[:, :LABEL_BYTES].unsqueeze(1)
    elif canary_buf.dim() == 3:
        rows = canary_buf
    else:
        raise ValueError(
            f"kv-canary: label rows must be 2-D or 3-D, got shape {tuple(canary_buf.shape)}"
        )
    if rows.stride(2) != 1:
        raise ValueError(
            f"kv-canary: the bytes of a label row must be packed, got strides {rows.stride()}"
        )
    pages, page_size, width = rows.shape
    if width < LABEL_BYTES:
        raise ValueError(
            f"kv-canary: a label row needs {LABEL_BYTES} bytes, got {width}"
        )
    if page_size == 0:
        raise ValueError("kv-canary: label page size must be positive")
    # Only the label bytes belong to us. The last row needs no trailing padding.
    page_stride, token_stride, _ = rows.stride()
    page_span = (page_size - 1) * token_stride + LABEL_BYTES
    if (page_size > 1 and token_stride < LABEL_BYTES) or (
        pages > 1 and page_stride < page_span
    ):
        raise ValueError(
            f"kv-canary: label rows or pages overlap for shape {rows.shape} "
            f"and strides {rows.stride()}"
        )
    # The kernels read int64 fields. Tensor.view(int64) also checks the
    # storage offset and strides in bytes, including for a sliced slab.
    if (rows.data_ptr() | rows.storage_offset() | page_stride | token_stride) % 8:
        raise ValueError("kv-canary: label base and strides must be 8-byte aligned")
    return rows if width == LABEL_BYTES else rows[..., :LABEL_BYTES]


def num_label_rows(canary_buf: torch.Tensor) -> int:
    """How many label rows ``canary_buf`` holds; row 0 is the padding row."""
    rows = as_label_rows(canary_buf)
    return int(rows.shape[0]) * int(rows.shape[1])


def needs_page_addressing(rows: torch.Tensor) -> bool:
    """Packed pages can use a single stride across all slots."""
    page_size = rows.shape[1]
    return page_size > 1 and rows.stride(0) != page_size * rows.stride(1)


def label_rows_on_host(canary_buf: torch.Tensor) -> torch.Tensor:
    """A host copy of each slot's int64 fields, excluding padding."""
    rows = as_label_rows(canary_buf)
    # A copy even on the host, so a reference may update it before storing it back.
    flat = rows.detach().to("cpu", copy=True).reshape(-1, rows.shape[2]).contiguous()
    return flat.view(torch.int64)


def store_label_rows_from_host(canary_buf: torch.Tensor, host: torch.Tensor) -> None:
    """Write a :func:`label_rows_on_host` copy back, touching only the label bytes."""
    rows = as_label_rows(canary_buf)
    rows.copy_(host.view(torch.uint8).view(rows.shape).to(rows.device))
