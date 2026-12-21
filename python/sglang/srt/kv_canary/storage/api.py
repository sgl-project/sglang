"""What the canary core knows of where its labels live.

A band is one chain of labels over one sub-pool's slots. A storage backend
hands out its bands and says which copy paths carry their labels; the core
reads and writes labels only through the bands it is given.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Optional, Protocol

import msgspec
import torch

from sglang.kernels.ops.kv_canary.label_rows import num_label_rows
from sglang.kernels.ops.kv_canary.plan.rows import resolve_rows
from sglang.kernels.ops.kv_canary.verify import RealKvSource


class PoolKind(IntEnum):
    """The attention regime a band covers: ``FULL`` a request's whole sequence,
    ``SWA`` its sliding window ``[max(0, K_req - window), K_req)``."""

    FULL = 0
    SWA = 1


class IdTranslation(msgspec.Struct, frozen=True, kw_only=True):
    """How a band reads a request-table id: its label row is
    ``table[id // unit_tokens] * unit_tokens + id % unit_tokens``. An id past
    the table, or whose entry is <= 0, has none: entry 0 is the padding row, a
    window's evicted rows, a page map's sink.

    ``table``: int64. A static window's full-to-window slot table has
    ``unit_tokens`` 1; a page map has the page size.
    """

    table: torch.Tensor
    unit_tokens: int = 1


class CanaryBand(msgspec.Struct, frozen=True, kw_only=True):
    """One chain of labels over one sub-pool's slots.

    ``labels``: one label row per slot, ``[slots, CANARY_SLOT_BYTES]`` uint8.
    ``real_kv_sources``: the KV bytes each label's fingerprint covers; empty
    for none. ``id_translation``: how request-table ids reach the label rows,
    for a window band; None when they index the labels directly.
    ``kv_token_id_vs_position_offset``: 0 for the target's chain; 1 for an
    EAGLE draft runner's, whose slot ``p`` holds the token at ``p + 1``.
    ``sub_pool``: the sub-pool whose slots the band labels, by the name a
    request's window cursor keys it (``Req.kv.evicted_seqlens``): ``swa`` for
    a static window; None when the band does not say.
    """

    kind: PoolKind
    labels: torch.Tensor
    real_kv_sources: tuple[RealKvSource, ...]
    id_translation: Optional[IdTranslation]
    kv_token_id_vs_position_offset: int
    sub_pool: Optional[str] = None

    def resolve_rows(self, ids: torch.Tensor) -> torch.Tensor:
        """Return a label row for each request-table ID, or ``UNBOUND_ROW``."""
        translation = self.id_translation
        return resolve_rows(
            ids,
            id_table=None if translation is None else translation.table,
            id_table_unit=1 if translation is None else translation.unit_tokens,
            num_label_rows=num_label_rows(self.labels),
        )


class CanaryCarriage(msgspec.Struct, frozen=True, kw_only=True):
    """Which copy paths carry the labels with the KV they label."""

    # Label state can accompany a supported PD transfer. The pool and layout
    # still determine whether the KV data itself can travel.
    pd: bool
    # The ``cpu_tensor`` retraction backup saves and restores them.
    retraction: bool


class CanaryStorage(Protocol):
    def bands(self) -> tuple[CanaryBand, ...]: ...

    def carriage(self) -> CanaryCarriage: ...
