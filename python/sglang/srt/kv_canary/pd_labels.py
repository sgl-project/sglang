"""The canary's label rows as PD state entries.

A prefill's labels travel with the KV they label, as one state component per
band: the full band's at the KV pages a transfer sends (`StateType.KV_CANARY`),
the window band's at its window pages (`StateType.KV_CANARY_SWA`). Each entry's
wire key names the label format and the fingerprint recipe, so a peer that
writes or checks labels another way refuses to pair rather than report every
row it receives. A full band's entry that also carries an EAGLE draft's label
rows, after the target's, says so in its key, so it never pairs with an entry
of the target's rows alone.
"""

from __future__ import annotations

from typing import Tuple

import msgspec

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.kernels.ops.kv_canary.label_rows import LABEL_BYTES, as_label_rows
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.mem_cache.kv.decl import Region
from sglang.srt.mem_cache.static_kv_storage import LabelStateEntry

# Names the label rows a band registers: one row per slot, which the head
# stamps and the tail seals. Change it whenever what a peer writes changes.
_LABEL_FORMAT = "kv_canary.v2"

_BAND_STATE_TYPES = {
    PoolKind.FULL: StateType.KV_CANARY,
    PoolKind.SWA: StateType.KV_CANARY_SWA,
}

# Ends the wire key of an entry whose rows are the target's, then a draft's.
_WITH_DRAFT = "+draft"
_NONE_KEY = f"{_LABEL_FORMAT}.{RealKvHashMode.NONE.name.lower()}"
_VALID_BASE_KEYS = frozenset(
    {
        _NONE_KEY,
        *(
            f"{_LABEL_FORMAT}.{mode.name.lower()}.{halves}"
            for mode in (RealKvHashMode.PARTIAL, RealKvHashMode.ALL)
            for halves in ("k", "kv")
        ),
    }
)


def label_wire_key(config: CanaryConfig) -> str:
    """The label format, and the bytes the fingerprint covers: K, or K and V,
    of the hash mode; identity-only labels fingerprint none, so V does not
    split them."""
    mode = config.real_kv_hash_mode.name.lower()
    if config.real_kv_hash_mode is RealKvHashMode.NONE:
        return f"{_LABEL_FORMAT}.{mode}"
    halves = "kv" if config.fold_v_into_fingerprint else "k"
    return f"{_LABEL_FORMAT}.{mode}.{halves}"


def labels_alike_on_every_rank(wire_key: str, *, replicated_rows: bool) -> bool:
    """Whether every attention-TP rank writes the same label rows under
    ``wire_key``. Strictly validates the v2 recipe and optional single
    ``+draft`` suffix before applying the replicated-row shortcut."""
    base = wire_key[: -len(_WITH_DRAFT)] if wire_key.endswith(_WITH_DRAFT) else wire_key
    if base not in _VALID_BASE_KEYS:
        return False
    return replicated_rows or base == _NONE_KEY


def label_state_entries(
    groups: Tuple[CanaryBand, ...], *, page_size: int, wire_key: str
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


def with_draft_labels(
    target: Tuple[LabelStateEntry, ...], draft: Tuple[LabelStateEntry, ...]
) -> Tuple[LabelStateEntry, ...]:
    """``target``'s entries with a draft's label rows after the target's in the
    same component, as a draft's KV rides after the target's KV: the draft's
    rows are indexed by the target's token ids. The merged entry's wire key
    says it carries both, so it pairs only with a peer whose entry does."""
    if not draft:
        return target
    if any(entry.state_type != StateType.KV_CANARY for entry in draft):
        raise ValueError(
            "kv-canary: a draft's window labels do not travel over PD; run the "
            "draft on a full-attention pool, or without --kv-canary"
        )
    if len(draft) != 1:
        raise ValueError("kv-canary: PD expects one full-band draft label entry")
    (draft_entry,) = draft
    merged = list(target)
    for i, entry in enumerate(target):
        if entry.state_type != StateType.KV_CANARY:
            continue
        if entry.wire_key != draft_entry.wire_key:
            raise ValueError("kv-canary: target and draft label formats must match")
        if entry.region.item_lens != draft_entry.region.item_lens:
            raise ValueError("kv-canary: target and draft label page sizes must match")
        merged[i] = msgspec.structs.replace(
            entry,
            region=_concat_regions(entry.region, draft_entry.region),
            wire_key=f"{entry.wire_key}{_WITH_DRAFT}",
        )
        return tuple(merged)
    raise ValueError("kv-canary: draft labels require a full-band target entry")


def _concat_regions(first: Region, second: Region) -> Region:
    return msgspec.structs.replace(
        first,
        ptrs=first.ptrs + second.ptrs,
        lens=first.lens + second.lens,
        item_lens=first.item_lens + second.item_lens,
    )


def _label_region(group: CanaryBand, *, page_size: int) -> Region:
    labels = group.labels
    rows = as_label_rows(labels)
    # The wire transports one dense page per item. A strided slab needs
    # explicit packing so that unrelated bytes cannot cross the wire.
    if page_size <= 0 or (labels.ndim == 3 and rows.shape[1] != page_size):
        raise ValueError("kv-canary: label page size differs from KV page size")
    if not rows.is_contiguous() or rows.nbytes % (page_size * LABEL_BYTES):
        raise ValueError("kv-canary: PD requires contiguous, complete label pages")
    return Region(
        ptrs=(labels.data_ptr(),),
        lens=(rows.nbytes,),
        item_lens=(LABEL_BYTES * page_size,),
    )
