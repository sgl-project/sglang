"""Where the canary's labels sit: one row per token slot, in a paged view.

Slot ``s`` is row ``[s // page_size, s % page_size]`` of a
``[pages, page_size, label_bytes]`` uint8 view, with padding allowed between
rows and pages. A flat buffer, a label column inside larger token entries and a label
region of each (page, layer)-major page are all such views.
"""

from __future__ import annotations

import torch

from sglang.kernels.ops.kv_canary import consts

_LABEL_BYTES = consts.CANARY_FIELDS_PER_SLOT * 8


def as_label_rows(canary_buf: torch.Tensor) -> torch.Tensor:
    """``canary_buf`` as a ``[pages, page_size, label_bytes]`` view; a 2-D
    ``[num_slots, label_bytes]`` buffer is the page-size-1 case."""
    if canary_buf.dtype != torch.uint8:
        raise ValueError(f"kv-canary: label rows must be uint8, got {canary_buf.dtype}")
    if canary_buf.dim() == 2:
        num_slots, label_bytes = canary_buf.shape
        slot_stride = canary_buf.stride(0)
        rows = canary_buf.as_strided(
            (num_slots, 1, label_bytes),
            (slot_stride, slot_stride, canary_buf.stride(1)),
        )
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
    if width < _LABEL_BYTES:
        raise ValueError(
            f"kv-canary: a label row needs {_LABEL_BYTES} bytes, got {width}"
        )
    if page_size == 0:
        raise ValueError("kv-canary: label page size must be positive")
    # Only the label bytes belong to us. The last row needs no trailing padding.
    page_stride, row_stride, _ = rows.stride()
    page_span = (page_size - 1) * row_stride + _LABEL_BYTES
    if (page_size > 1 and row_stride < _LABEL_BYTES) or (
        pages > 1 and page_stride < page_span
    ):
        raise ValueError(
            f"kv-canary: label rows or pages overlap for shape {rows.shape} "
            f"and strides {rows.stride()}"
        )
    return rows if width == _LABEL_BYTES else rows[..., :_LABEL_BYTES]


def num_label_rows(canary_buf: torch.Tensor) -> int:
    """How many label rows ``canary_buf`` holds; row 0 is the padding row."""
    rows = as_label_rows(canary_buf)
    return int(rows.shape[0]) * int(rows.shape[1])


def is_paged(rows: torch.Tensor) -> bool:
    """Whether a slot's row needs the page arithmetic: pages are not packed rows."""
    page_size = rows.shape[1]
    return page_size > 1 and rows.stride(0) != page_size * rows.stride(1)


def label_rows_on_host(canary_buf: torch.Tensor) -> torch.Tensor:
    """A host copy of the four int64 fields per slot, excluding padding."""
    rows = as_label_rows(canary_buf)
    # A copy even on the host, so a reference may update it before storing it back.
    flat = rows.detach().to("cpu", copy=True).reshape(-1, rows.shape[2]).contiguous()
    return flat.view(torch.int64)


def store_label_rows_from_host(canary_buf: torch.Tensor, host: torch.Tensor) -> None:
    """Write a :func:`label_rows_on_host` copy back, touching only the label bytes."""
    rows = as_label_rows(canary_buf)
    rows.copy_(host.view(torch.uint8).view(rows.shape).to(rows.device))
