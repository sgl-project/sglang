"""Request-table ids to a band's label rows, in torch: what ``resolve_row`` in
``csrc/kv_canary/canary_plan_entries.cuh`` computes on device, for host-side
callers and the plan's torch reference."""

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
) -> torch.Tensor:
    """``id_table[id // id_table_unit] * id_table_unit + id % id_table_unit``
    (the id itself without a table) per id, int64, or ``UNBOUND_ROW`` for an id
    outside the table (any id, for an empty one), a table entry <= 0, or a row
    outside ``[1, num_label_rows)``. An entry past
    ``(num_label_rows - 1) // id_table_unit`` is unbound before the multiply,
    which could wrap."""
    ids = ids.to(torch.int64)
    if id_table is None:
        rows = ids
    elif id_table.shape[0] == 0:
        return torch.full_like(ids, UNBOUND_ROW)
    else:
        table = id_table.to(device=ids.device, dtype=torch.int64)
        unit_index = torch.div(ids, id_table_unit, rounding_mode="floor")
        in_table = (ids >= 0) & (unit_index < table.shape[0])
        entry = table[torch.where(in_table, unit_index, 0)]
        bound = (
            in_table & (entry > 0) & (entry <= (num_label_rows - 1) // id_table_unit)
        )
        rows = torch.where(
            bound,
            torch.where(bound, entry, 0) * id_table_unit + ids.remainder(id_table_unit),
            UNBOUND_ROW,
        )
    return torch.where((rows > 0) & (rows < num_label_rows), rows, UNBOUND_ROW)
