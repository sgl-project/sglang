"""Where a pipeline stage's rows go in a peer entry that holds every layer.

A unified sub-pool's entry is token-major (`mem_cache/layout/token_major.py`):
a PP stage's entry holds only the stage's layers, so it is shorter than the
entry of a peer that holds all of them, and each of its layer rows lands at
that layer's offset inside the peer's entry. The stage's rows of one part stay
contiguous on both sides, so a token copies one span per part.
"""

import dataclasses
from typing import Sequence, Tuple

import msgspec
import numpy as np
import numpy.typing as npt

from sglang.srt.mem_cache.kv.layout.base import SubPoolSpec
from sglang.srt.mem_cache.kv.layout.mha import MHASubPoolSpec
from sglang.srt.mem_cache.kv.layout.mla import MLASubPoolSpec
from sglang.srt.mem_cache.kv.layout.state import MambaSubPoolSpec


class StageEntrySpans(msgspec.Struct, frozen=True, kw_only=True):
    """How a stage's units copy into a peer's: each unit holds ``unit_tokens``
    entries, and each entry copies ``spans`` of (stage offset, peer offset,
    bytes)."""

    unit_tokens: int
    src_entry_bytes: int
    dst_entry_bytes: int
    spans: Tuple[Tuple[int, int, int], ...]

    @property
    def dst_unit_bytes(self) -> int:
        """The peer's unit stride: the item length a full-layer peer publishes."""
        return self.unit_tokens * self.dst_entry_bytes

    def ranges(
        self, src_units: Sequence[int], dst_units: Sequence[int]
    ) -> npt.NDArray[np.uint64]:
        """(src byte, dst byte, bytes) rows that copy ``src_units`` into
        ``dst_units``: one row per token per span."""
        src = np.asarray(src_units, dtype=np.uint64)
        dst = np.asarray(dst_units, dtype=np.uint64)
        if src.shape != dst.shape or src.ndim != 1:
            raise ValueError(
                f"unit pairs must be two equal 1-D lists; got {src.shape} and {dst.shape}"
            )
        offsets = np.arange(self.unit_tokens, dtype=np.uint64)
        src_tokens = (src[:, None] * np.uint64(self.unit_tokens) + offsets).ravel()
        dst_tokens = (dst[:, None] * np.uint64(self.unit_tokens) + offsets).ravel()
        spans = np.asarray(self.spans, dtype=np.uint64).reshape(-1, 3)
        out = np.empty((src_tokens.size, spans.shape[0], 3), dtype=np.uint64)
        out[..., 0] = (
            src_tokens[:, None] * np.uint64(self.src_entry_bytes) + spans[:, 0]
        )
        out[..., 1] = (
            dst_tokens[:, None] * np.uint64(self.dst_entry_bytes) + spans[:, 1]
        )
        out[..., 2] = spans[:, 2]
        return out.reshape(-1, 3)


class EntryLayers(msgspec.Struct, frozen=True, kw_only=True):
    """One transfer entry of a unified sub-pool: its spec, the model layer ids
    its entries hold in entry order, and the entries in one transfer unit."""

    spec: SubPoolSpec
    layer_ids: Tuple[int, ...]
    unit_tokens: int

    def spans_into(self, peer_layer_ids: Sequence[int]) -> StageEntrySpans:
        return stage_entry_spans(
            self.spec,
            stage_layer_ids=self.layer_ids,
            peer_layer_ids=peer_layer_ids,
            unit_tokens=self.unit_tokens,
        )


def stage_entry_spans(
    spec: SubPoolSpec,
    *,
    stage_layer_ids: Sequence[int],
    peer_layer_ids: Sequence[int],
    unit_tokens: int,
) -> StageEntrySpans:
    """The spans that copy ``spec``'s entries, which hold ``stage_layer_ids``,
    into a peer's entries of the same sub-pool holding ``peer_layer_ids``.
    Raises ValueError when the stage's layers are not one run of the peer's,
    or the entry carries rows no layer owns (a fused draft, a per-slot part)."""
    if spec.layer_num != len(stage_layer_ids) or not stage_layer_ids:
        raise ValueError(
            f"sub-pool {spec.name!r} holds {spec.layer_num} layers, "
            f"but the stage names {list(stage_layer_ids)}"
        )
    first = _first_peer_layer(stage_layer_ids, peer_layer_ids)
    if spec.draft_region is not None:
        raise ValueError(
            f"sub-pool {spec.name!r} carries fused draft rows, which no stage "
            "layer owns"
        )
    peer = dataclasses.replace(spec, layer_num=len(peer_layer_ids))
    if isinstance(spec, (MHASubPoolSpec, MLASubPoolSpec)):
        stride = (
            spec.layer_entry_bytes()
            if isinstance(spec, MHASubPoolSpec)
            else spec.row_bytes()
        )
        spans = ((0, first * stride, spec.layer_num * stride),)
    elif isinstance(spec, MambaSubPoolSpec):
        spans = _state_spans(spec, peer, first)
    else:
        raise ValueError(
            f"sub-pool {spec.name!r} ({type(spec).__name__}) has no per-layer "
            "entry layout to split across pipeline stages"
        )
    return StageEntrySpans(
        unit_tokens=unit_tokens,
        src_entry_bytes=spec.entry_bytes(),
        dst_entry_bytes=peer.entry_bytes(),
        spans=spans,
    )


def _first_peer_layer(
    stage_layer_ids: Sequence[int], peer_layer_ids: Sequence[int]
) -> int:
    stage, peer = list(stage_layer_ids), list(peer_layer_ids)
    first = peer.index(stage[0]) if stage[0] in peer else -1
    if first < 0 or peer[first : first + len(stage)] != stage:
        raise ValueError(
            f"stage layers {stage} are not one run of the peer's layers {peer}"
        )
    return first


def _state_spans(
    spec: MambaSubPoolSpec, peer: MambaSubPoolSpec, first: int
) -> Tuple[Tuple[int, int, int], ...]:
    src, dst = spec.entry_layout(), peer.entry_layout()
    spans = []
    for part in src.parts:
        if part.layer_ids != tuple(range(spec.layer_num)):
            # A per-slot part has no layers, and a part of its own layer set
            # (Qwen4-Exp's short conv) is placed by that set, not the sub-pool's.
            raise ValueError(
                f"state part {part.name!r} of sub-pool {spec.name!r} does not "
                "hold one row per layer of the sub-pool"
            )
        stride = src.layer_strides[part.name]
        if dst.layer_strides[part.name] != stride:
            raise ValueError(
                f"state part {part.name!r} of sub-pool {spec.name!r} changes its "
                "layer stride with the layer count"
            )
        spans.append(
            (
                src.offsets[part.name],
                dst.offsets[part.name] + first * stride,
                len(part.layer_ids) * stride,
            )
        )
    return tuple(spans)
