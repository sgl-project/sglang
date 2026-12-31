"""A band holds one chain of canary labels for a KV sub-pool."""

from __future__ import annotations

from enum import IntEnum
from typing import Optional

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


class CanaryBand(msgspec.Struct, frozen=True, kw_only=True):
    """One chain of labels over one sub-pool's slots.

    ``labels``: one label row per slot, ``[slots, CANARY_SLOT_BYTES]`` uint8.
    ``real_kv_sources``: the KV bytes each label's fingerprint covers; empty
    for none. ``first_slot`` excludes the allocator's reserved page.
    ``swa_index_lut`` is the full-to-window slot table (with its trailing -1
    skip sentinel intact) for operations outside a forward.
    ``kv_token_id_vs_position_offset``: 0 for the target's chain; 1 for an
    EAGLE draft runner's, whose slot ``p`` holds the token at ``p + 1``.
    ``sub_pool``: the sub-pool whose slots the band labels, by the name a
    request's window cursor keys it (``Req.kv.evicted_seqlens``): ``swa`` for
    a static window; None when the band does not say.
    """

    kind: PoolKind
    labels: torch.Tensor
    real_kv_sources: tuple[RealKvSource, ...]
    kv_token_id_vs_position_offset: int
    # An indexed latent row also has two sources, but its second is not V.
    fingerprints_v: bool = False
    sub_pool: Optional[str] = None
    first_slot: int = 1
    swa_index_lut: Optional[torch.Tensor] = None

    def resolve_rows(self, ids: torch.Tensor) -> torch.Tensor:
        """Resolve full slots for warmup and fault injection outside a forward."""
        return resolve_rows(
            ids,
            id_table=self.swa_index_lut,
            id_table_unit=1,
            first_slot=self.first_slot,
            num_label_rows=num_label_rows(self.labels),
        )
