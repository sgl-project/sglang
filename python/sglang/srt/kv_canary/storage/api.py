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

from sglang.kernels.ops.kv_canary.verify import RealKvSource
from sglang.kernels.ops.kvcache.physical_ids import AddressSource


class PoolKind(IntEnum):
    """The attention regime a band covers: ``FULL`` a request's whole sequence,
    ``SWA`` its sliding window ``[max(0, K_req - window), K_req)``."""

    FULL = 0
    SWA = 1


class CanaryBand(msgspec.Struct, frozen=True, kw_only=True):
    """One chain of labels over one sub-pool's slots.

    ``labels``: one label row per slot, ``[slots, CANARY_SLOT_BYTES]`` uint8.
    ``real_kv_sources``: the KV bytes each label's fingerprint covers; empty
    for none. The addresses describe this sub-pool's physical coordinates.
    ``kv_token_id_vs_position_offset``: 0 for the target's chain; 1 for an
    EAGLE draft runner's, whose slot ``p`` holds the token at ``p + 1``.
    ``sub_pool``: the sub-pool whose slots the band labels, by the name a
    request's window cursor keys it (``Req.kv.evicted_seqlens``): ``swa`` for
    a static window; None when the band does not say.
    """

    kind: PoolKind
    labels: torch.Tensor
    real_kv_sources: tuple[RealKvSource, ...]
    addresses: AddressSource
    kv_token_id_vs_position_offset: int
    sub_pool: Optional[str] = None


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
