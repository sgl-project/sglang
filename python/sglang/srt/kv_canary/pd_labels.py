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

from typing import TYPE_CHECKING, Tuple

import msgspec

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.kernels.ops.kv_canary.label_rows import LABEL_BYTES, as_label_rows
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.mem_cache.kv.decl import Region
from sglang.srt.mem_cache.static_kv_storage import LabelPageScope, LabelStateEntry

if TYPE_CHECKING:
    from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
    from sglang.srt.speculative.base_spec_worker import BaseSpecWorker


# Names the label rows a band registers: one row per slot, which the head
# stamps and the tail seals. Change it whenever what a peer writes changes.
_LABEL_FORMAT = "kv_canary.v2"

_BAND_STATE_TYPES = {
    PoolKind.FULL: StateType.KV_CANARY,
    PoolKind.SWA: StateType.KV_CANARY_SWA,
}
_BAND_PAGE_SCOPES = {
    PoolKind.FULL: LabelPageScope.SUFFIX,
    PoolKind.SWA: LabelPageScope.WINDOW,
}

# A draft with a different V recipe appends its own suffix after this marker.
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


def _label_wire_key(mode: RealKvHashMode, band: CanaryBand) -> str:
    """Describe the sources selected at attachment, including V only for MHA."""
    if mode is RealKvHashMode.NONE:
        return _NONE_KEY
    halves = "kv" if band.fingerprints_v else "k"
    return f"{_LABEL_FORMAT}.{mode.name.lower()}.{halves}"


def labels_alike_on_every_rank(wire_key: str, *, replicated_rows: bool) -> bool:
    """Whether every attention-TP rank writes the same label rows under
    ``wire_key``. Only a known base recipe, optionally shared by a draft,
    can qualify. A mixed recipe always includes sharded MHA rows."""
    base = wire_key.removesuffix(_WITH_DRAFT)
    if base not in _VALID_BASE_KEYS:
        return False
    return replicated_rows or base == _NONE_KEY


def label_state_entries(
    groups: Tuple[CanaryBand, ...], *, page_size: int, hash_mode: RealKvHashMode
) -> Tuple[LabelStateEntry, ...]:
    """Each band's label rows, a page of ``page_size`` rows per item."""
    return tuple(
        LabelStateEntry(
            state_type=_BAND_STATE_TYPES[group.kind],
            region=_label_region(group, page_size=page_size),
            wire_key=_label_wire_key(hash_mode, group),
            page_scope=_BAND_PAGE_SCOPES[group.kind],
            window_sub_pool=group.sub_pool if group.kind is PoolKind.SWA else None,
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
        key = f"{entry.wire_key}{_WITH_DRAFT}"
        if entry.wire_key != draft_entry.wire_key:
            # Mixed MLA/MHA pairs can fold V on just one side. Preserve which
            # side it was so swapping target and draft recipes cannot pair.
            target_mode, _, target_rows = entry.wire_key.rpartition(".")
            draft_mode, _, draft_rows = draft_entry.wire_key.rpartition(".")
            if (
                entry.wire_key not in _VALID_BASE_KEYS
                or target_mode != draft_mode
                or {target_rows, draft_rows} != {"k", "kv"}
            ):
                raise ValueError("kv-canary: target and draft label formats must match")
            key = f"{key}.{draft_rows}"
        if entry.page_scope != draft_entry.page_scope:
            raise ValueError("kv-canary: target and draft label page scopes must match")
        if entry.region.item_lens != draft_entry.region.item_lens:
            raise ValueError("kv-canary: target and draft label page sizes must match")
        merged[i] = msgspec.structs.replace(
            entry,
            region=_concat_regions(entry.region, draft_entry.region),
            wire_key=key,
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


def stamp_fake_transfer_handoff(
    *,
    req: Req,
    committed_prefix: int,
    first_output_id: int,
    storage: StaticKVStorage,
    target_canary: CanaryManager,
    draft_worker: BaseSpecWorker | None,
) -> None:
    """Stamp the same retained rows for the target and any EAGLE draft runners."""
    slots, retained_from = storage.prompt_rows(req)

    def stamp(manager: CanaryManager) -> None:
        manager.stamp_prompt_rows(
            input_ids=req.origin_input_ids,
            first_output_id=first_output_id,
            slots=slots,
            committed_prefix=committed_prefix,
            retained_from=retained_from,
        )

    stamp(target_canary)
    if draft_worker is not None:
        for runner in draft_worker.draft_model_runners():
            if runner.canary_manager is not None:
                stamp(runner.canary_manager)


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
