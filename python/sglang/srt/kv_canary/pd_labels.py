"""The canary's label rows as PD state entries.

A prefill's labels travel with the KV they label, as one state component per
band: the full band's at the KV pages a transfer sends (`StateType.KV_CANARY`),
the window band's at its window pages (`StateType.KV_CANARY_SWA`). Each entry's
wire key names the label format and the fingerprint recipe, so a peer that
writes or checks labels another way refuses to pair rather than report every
row it receives.
"""

from __future__ import annotations

from typing import Tuple

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.kv_canary.buffer_group import CanaryBufferGroup, PoolKind
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.mem_cache.kv.decl import Region
from sglang.srt.mem_cache.static_kv_storage import LabelStateEntry

# Names the label rows a band registers: one row per slot, which the head
# stamps and the tail seals. Change it whenever what a peer writes changes.
_LABEL_FORMAT = "kv_canary.v2"

_BAND_STATE_TYPES = {
    PoolKind.FULL: StateType.KV_CANARY,
    PoolKind.SWA: StateType.KV_CANARY_SWA,
}


def label_wire_key(config: CanaryConfig) -> str:
    """The label format, and the bytes the fingerprint covers: K, or K and V,
    of the hash mode; identity-only labels fingerprint none, so V does not
    split them."""
    mode = config.real_kv_hash_mode.name.lower()
    if config.real_kv_hash_mode is RealKvHashMode.NONE:
        return f"{_LABEL_FORMAT}.{mode}"
    halves = "kv" if config.fold_v_into_fingerprint else "k"
    return f"{_LABEL_FORMAT}.{mode}.{halves}"


def label_state_entries(
    groups: Tuple[CanaryBufferGroup, ...], *, page_size: int, wire_key: str
) -> Tuple[LabelStateEntry, ...]:
    """Each band's label rows, a page of ``page_size`` rows per item."""
    return tuple(
        LabelStateEntry(
            state_type=_BAND_STATE_TYPES[group.kind],
            region=_label_region(group, page_size=page_size),
            wire_key=wire_key,
        )
        for group in groups
    )


def _label_region(group: CanaryBufferGroup, *, page_size: int) -> Region:
    labels = group.labels
    return Region(
        ptrs=(labels.data_ptr(),),
        lens=(labels.nbytes,),
        item_lens=(labels[0].nbytes * page_size,),
    )
