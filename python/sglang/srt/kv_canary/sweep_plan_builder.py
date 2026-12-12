from __future__ import annotations

from typing import Optional

import msgspec
import torch

from sglang.kernels.ops.kv_canary.consts import UNBOUND_ROW
from sglang.kernels.ops.kv_canary.plan.rows import resolve_rows
from sglang.kernels.ops.kv_canary.verify import VerifyPlan
from sglang.srt.kv_canary.storage.api import IdTranslation


class SweepWorkspace(msgspec.Struct, frozen=True, kw_only=True):
    """One chunk of a sweep: the tree's ids, positions and predecessor ids in
    walk order, and each band's verify plan of them."""

    ids: torch.Tensor
    positions: torch.Tensor
    prev_ids: torch.Tensor
    plans: tuple[VerifyPlan, ...]

    @classmethod
    def allocate(
        cls, *, num_bands: int, chunk_rows: int, device: torch.device
    ) -> SweepWorkspace:
        return cls(
            ids=torch.empty(chunk_rows, dtype=torch.int64, device=device),
            positions=torch.empty(chunk_rows, dtype=torch.int64, device=device),
            prev_ids=torch.empty(chunk_rows, dtype=torch.int64, device=device),
            plans=tuple(
                VerifyPlan.allocate(verify_capacity=chunk_rows, device=device)
                for _ in range(num_bands)
            ),
        )

    @staticmethod
    def allocation_bytes(*, num_bands: int, chunk_rows: int) -> int:
        """What ``allocate`` takes with these arguments."""
        return 3 * chunk_rows * torch.int64.itemsize + num_bands * (
            VerifyPlan.allocation_bytes(chunk_rows)
        )


def resolve_sweep_chunk(
    *,
    plan: VerifyPlan,
    ids: torch.Tensor,
    positions: torch.Tensor,
    prev_ids: torch.Tensor,
    id_translation: Optional[IdTranslation],
    num_label_rows: int,
    drop_unbound: bool,
) -> None:
    """Resolves one chunk of cached rows into ``plan`` as a forward's plan
    resolves its prefix: a row to its band's label row, or ``UNBOUND_ROW``,
    which the verify kernel reports; a predecessor to its row, 0 (its chain link
    unchecked) when it has none, or -1 at position 0.

    ``drop_unbound``: the tree still lists a window band's evicted rows; leave
    the rows without a label row out of the plan instead."""
    table = None if id_translation is None else id_translation.table
    unit = 1 if id_translation is None else id_translation.unit_tokens
    rows = resolve_rows(
        ids, id_table=table, id_table_unit=unit, num_label_rows=num_label_rows
    )
    prev_rows = resolve_rows(
        prev_ids, id_table=table, id_table_unit=unit, num_label_rows=num_label_rows
    )
    prev_rows = torch.where(
        prev_ids < 0, prev_ids, torch.where(prev_rows == UNBOUND_ROW, 0, prev_rows)
    )
    num_rows = int(ids.shape[0])
    if drop_unbound:
        # A stable partition, the kept rows first, without a device sync.
        keep = (rows != UNBOUND_ROW).to(torch.int64)
        kept_before = torch.cumsum(keep, dim=0) - keep
        num_kept = keep.sum()
        order = torch.arange(num_rows, dtype=torch.int64, device=ids.device)
        dest = torch.where(keep.bool(), kept_before, num_kept + order - kept_before)
        plan.verify_slot_indices[:num_rows].index_copy_(0, dest, rows)
        plan.verify_expected_positions[:num_rows].index_copy_(0, dest, positions)
        plan.verify_prev_slot_indices[:num_rows].index_copy_(0, dest, prev_rows)
        plan.verify_num_valid.copy_(num_kept)
    else:
        plan.verify_slot_indices[:num_rows].copy_(rows)
        plan.verify_expected_positions[:num_rows].copy_(positions)
        plan.verify_prev_slot_indices[:num_rows].copy_(prev_rows)
        plan.verify_num_valid.fill_(num_rows)
    plan.enable.fill_(1)
