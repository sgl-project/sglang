from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


def _resolve_id_table(
    id_table: Optional[torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, int, bool]:
    """Return the (tensor, length, has_table) triple to launch the plan kernel with.

    Triton requires a valid tensor pointer at every kernel-arg slot even when ``HAS_ID_TABLE`` is False, so
    when the caller passes ``None`` we substitute a one-element sentinel tensor and set the length to 0;
    the kernel's constexpr branch guarantees no dereference happens. An empty table keeps its length 0,
    which leaves every id outside it, over the same sentinel.
    """
    if id_table is None:
        return torch.zeros(1, dtype=torch.int64, device=device), 0, False
    if id_table.shape[0] == 0:
        return torch.zeros(1, dtype=torch.int64, device=device), 0, True
    return id_table, int(id_table.shape[0]), True


def _require_dtype(tensor: torch.Tensor, name: str, dtype: torch.dtype) -> None:
    if tensor.dtype != dtype:
        raise ValueError(
            f"kv-canary: {name} must have dtype {dtype}, got {tensor.dtype}"
        )


def _require_1d(tensor: torch.Tensor, name: str) -> None:
    if tensor.ndim != 1:
        raise ValueError(
            f"kv-canary: {name} must be 1-D, got shape {tuple(tensor.shape)}"
        )


def _require_2d(tensor: torch.Tensor, name: str) -> None:
    if tensor.ndim != 2:
        raise ValueError(
            f"kv-canary: {name} must be 2-D, got shape {tuple(tensor.shape)}"
        )


def _require_len(tensor: torch.Tensor, name: str, expected: int) -> None:
    _require_1d(tensor=tensor, name=name)
    actual = int(tensor.shape[0])
    if actual != expected:
        raise ValueError(f"kv-canary: {name} length must be {expected}, got {actual}")


def _require_min_len(tensor: torch.Tensor, name: str, minimum: int) -> None:
    _require_1d(tensor=tensor, name=name)
    actual = int(tensor.shape[0])
    if actual < minimum:
        raise ValueError(f"kv-canary: {name} length must be >= {minimum}, got {actual}")


def _require_same_device(
    reference: torch.Tensor,
    reference_name: str,
    tensors: tuple[tuple[torch.Tensor, str], ...],
) -> None:
    for tensor, name in tensors:
        if tensor.device != reference.device:
            raise ValueError(
                f"kv-canary: {name} must be on {reference_name}'s device "
                f"{reference.device}, got {tensor.device}"
            )


@triton.jit
def _compute_window_start(prefix_lens, SWA_WINDOW: tl.constexpr):
    """Per-req window start: max(prefix_lens - SWA_WINDOW, 0) when SWA, else 0.
    Works for tile and scalar inputs (broadcasts via prefix_lens shape).
    """
    if SWA_WINDOW > 0:
        clipped = prefix_lens - SWA_WINDOW
        return tl.where(clipped > 0, clipped, 0)
    else:
        return prefix_lens - prefix_lens


@triton.jit
def _resolve_rows_tile(
    raw,
    mask,
    table_ptr,
    table_len,
    table_unit,
    num_label_rows,
    HAS_ID_TABLE: tl.constexpr,
    UNBOUND_ROW: tl.constexpr,
):
    """A tile of request-table ids resolved to the band's label rows, as resolve_row in
    canary_plan_entries.cuh: ``table[id // unit] * unit + id % unit``, or UNBOUND_ROW for an id outside
    the table (any id, for an empty one), a table entry <= 0, or a row outside ``[1, num_label_rows)``.
    An entry past ``(num_label_rows - 1) // unit`` is unbound before the multiply, which could wrap."""
    ids = raw.to(tl.int64)
    if HAS_ID_TABLE:
        in_table = (ids >= 0) & (ids // table_unit < table_len)
        safe = tl.where(in_table, ids, 0)
        entry = tl.load(table_ptr + safe // table_unit, mask=mask & in_table, other=0)
        bound = in_table & (entry > 0) & (entry <= (num_label_rows - 1) // table_unit)
        safe_entry = tl.where(bound, entry, 0)
        rows = tl.where(bound, safe_entry * table_unit + safe % table_unit, UNBOUND_ROW)
    else:
        rows = ids
    return tl.where((rows > 0) & (rows < num_label_rows), rows, UNBOUND_ROW)
