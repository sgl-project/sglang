"""Resolve request-table IDs to physical label rows for one canary band."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.kv_canary.consts import UNBOUND_ROW


def resolve_rows(
    ids: torch.Tensor,
    *,
    id_table: Optional[torch.Tensor],
    id_table_unit: int,
    num_label_rows: int,
    first_slot: int = 1,
    allow_evicted: bool = False,
) -> torch.Tensor:
    """``id_table[id // id_table_unit] * id_table_unit + id % id_table_unit``
    (the id itself without a table) per id, int64, or ``UNBOUND_ROW`` for an id
    outside the table (any id, for an empty one), a table entry <= 0, or a row
    outside ``[first_slot, num_label_rows)``. An entry past
    ``(num_label_rows - 1) // id_table_unit`` is unbound before the multiply,
    which could wrap. Only a sweep treats a valid zero entry as eviction."""
    orig_device = ids.device
    ids = ids.to(torch.int64)
    if id_table is None:
        rows = ids
    elif id_table.shape[0] == 0:
        return torch.full_like(ids, UNBOUND_ROW)
    else:
        # Move the small ids vector to the LUT's device instead of copying a
        # multi-MB GPU LUT to CPU, then restore the caller's device.
        ids_on_table = ids.to(device=id_table.device)
        unit_index = torch.div(ids_on_table, id_table_unit, rounding_mode="floor")
        in_table = (ids_on_table >= first_slot) & (unit_index < id_table.shape[0])
        entry = id_table[torch.where(in_table, unit_index, 0)].long()
        bound = (
            in_table & (entry > 0) & (entry <= (num_label_rows - 1) // id_table_unit)
        )
        rows = torch.where(
            bound,
            torch.where(bound, entry, 0) * id_table_unit
            + ids_on_table.remainder(id_table_unit),
            UNBOUND_ROW,
        )
        if allow_evicted:
            rows = torch.where(in_table & (entry == 0), 0, rows)
        rows = rows.to(device=orig_device)
    return torch.where(
        (allow_evicted & (rows == 0)) | (rows >= first_slot) & (rows < num_label_rows),
        rows,
        UNBOUND_ROW,
    )
