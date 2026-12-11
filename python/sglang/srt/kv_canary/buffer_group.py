from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import torch

from sglang.kernels.ops.kv_canary.verify import RealKvSource


class PoolKind(IntEnum):
    """Which attention regime a canary group belongs to.

    - ``FULL`` covers ``[0, K_req)``. Attached to plain MHA/MLA pools and as one of the two canaries on
      every SWA system.
    - ``SWA`` covers ``[max(0, K_req - window), K_req)``. Attached as the second canary on every
      ``BaseSWAKVPool``.
    """

    FULL = 0
    SWA = 1


@dataclass(frozen=True, slots=True, kw_only=True)
class CanaryBufferGroup:
    """One band's label rows and the real KV its fingerprints cover.

    Every pass reads and writes the same label rows: the head stamps a new row's
    identity, the tail seals it with the fingerprint of the row's bytes, and a
    sweep checks both. SWA pools have two groups (FULL sized to the full
    sub-pool, SWA sized to the swa sub-pool).

    Fields:
        kind: PoolKind.FULL or PoolKind.SWA.
        labels: The band's label rows, shape [num_slots, CANARY_SLOT_BYTES], uint8.
        real_kv_sources: Real KV pieces folded into each label's fingerprint: a pool's K rows, and its V
            rows too with SGLANG_KV_CANARY_ENABLE_MHA_V. Empty tuple = no fingerprint for this band.
        swa_index_lut: SWA full-to-swa index mapping LUT, shape [full_pool_size + 1], int64, or None for FULL
            groups. Used by launch_canary_plan_kernels to translate verify/seed slot indices at plan time, and by
            launch_canary_write_kernel to translate write slots inline. None iff kind == PoolKind.FULL.
        kv_token_id_vs_position_offset: Logical-position offset between a canary slot and the source-of-truth token it
            fingerprints. 0 for target-style pools (slot ``p`` stores K/V for token at position ``p``); 1 for
            EAGLE draft pools where the input_ids rotation makes slot ``p`` store K/V for token at position
            ``p + 1``.
    """

    kind: PoolKind
    labels: torch.Tensor
    real_kv_sources: tuple[RealKvSource, ...]
    swa_index_lut: Optional[torch.Tensor]
    kv_token_id_vs_position_offset: int
