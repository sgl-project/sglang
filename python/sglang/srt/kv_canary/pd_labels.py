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

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.environ import envs
from sglang.srt.kv_canary.buffer_group import CanaryBufferGroup, PoolKind
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.mem_cache.kv.decl import Region
from sglang.srt.mem_cache.static_kv_storage import LabelStateEntry

# Names the label rows a band registers: head and tail rows for K, then for V.
# Change it whenever what a peer writes into them changes.
_LABEL_FORMAT = "kv_canary.v1"

_BAND_STATE_TYPES = {
    PoolKind.FULL: StateType.KV_CANARY,
    PoolKind.SWA: StateType.KV_CANARY_SWA,
}


def label_wire_key(config: CanaryConfig) -> str:
    """The label format, and the bytes the fingerprint covers."""
    halves = "kv" if envs.SGLANG_KV_CANARY_ENABLE_MHA_V.get() else "k"
    mode = config.real_kv_hash_mode.name.lower()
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
    buffers = [group.k_head, group.k_tail]
    if group.has_v_half:
        buffers += [group.v_head, group.v_tail]
    return Region(
        ptrs=tuple(buffer.data_ptr() for buffer in buffers),
        lens=tuple(buffer.nbytes for buffer in buffers),
        item_lens=tuple(buffer[0].nbytes * page_size for buffer in buffers),
    )
