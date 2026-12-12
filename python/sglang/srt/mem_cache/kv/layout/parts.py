"""Typed entry parts with physical row alignment supplied by their consumers."""

import math
from typing import Mapping, Sequence, Tuple

import torch

from sglang.srt.mem_cache.kv.decl import TensorPartDecl
from sglang.srt.mem_cache.kv.layout.unit import TypeRows

# A row alignment that lets a kernel reach every row of a state arena through one
# pool view whose slot stride is this many bytes: int32 slot indices then cover
# arenas up to 2**31 granules (8 TiB).
ADDRESS_GRANULE_BYTES = 4096


class TensorEntryLayout:
    def __init__(
        self,
        parts: Sequence[TensorPartDecl],
        *,
        row_alignments: Mapping[str, int] | None = None,
        offset_alignments: Mapping[str, int] | None = None,
        pitch_multiple: int = 1,
    ):
        """``row_alignments`` (bytes) are physical: every row of the named part
        starts on that address boundary, so the backing's base must be aligned
        to them too. ``offset_alignments`` (bytes) only place rows that far
        apart from the backing storage's first byte, for consumers that address
        rows as offsets from it (see ``ADDRESS_GRANULE_BYTES``); like
        ``pitch_multiple``, which rounds only the entry pitch for consumers that
        divide it by a whole step, they put no requirement on the address."""
        self.parts = tuple(parts)
        if not parts or len({p.name for p in parts}) != len(parts):
            raise ValueError("an entry requires distinct named parts")
        row_alignments = {} if row_alignments is None else row_alignments
        offset_alignments = {} if offset_alignments is None else offset_alignments
        for alignments in (row_alignments, offset_alignments):
            if set(alignments) - {p.name for p in parts} or any(
                alignment <= 0 for alignment in alignments.values()
            ):
                raise ValueError("row alignments must be positive and name entry parts")
        if pitch_multiple <= 0:
            raise ValueError("the entry pitch multiple must be positive")
        self.pitch_multiple = pitch_multiple
        self.offsets = {}
        self.layer_strides = {}
        # What the backing's address must be aligned to.
        self.base_alignment = math.lcm(
            *(p.dtype.itemsize for p in parts), *row_alignments.values()
        )
        # What every offset and the entry pitch are aligned to.
        self.alignment = math.lcm(self.base_alignment, *offset_alignments.values())
        offset = 0
        for part in self.parts:
            alignment = math.lcm(
                part.dtype.itemsize,
                row_alignments.get(part.name, 1),
                offset_alignments.get(part.name, 1),
            )
            offset = -(-offset // alignment) * alignment
            self.offsets[part.name] = offset
            row_bytes = math.prod(part.shape) * part.dtype.itemsize
            layer_stride = -(-row_bytes // alignment) * alignment
            self.layer_strides[part.name] = layer_stride
            offset += (
                layer_stride * len(part.layer_ids) if part.layer_ids else row_bytes
            )
        pitch = math.lcm(self.alignment, pitch_multiple)
        self.entry_bytes = -(-offset // pitch) * pitch

    def unit_types(
        self, *, part: str, entry_bytes: int, offset: int = 0, owner: str = "target"
    ) -> Tuple[TypeRows, ...]:
        """Each tensor part's rows in slots of ``entry_bytes`` whose block
        starts at byte ``offset``: one row per layer, or one for a part without
        layers (`kv/layout/unit.py`)."""
        return tuple(
            TypeRows(
                part=part,
                family=p.name,
                layer_offsets=tuple(
                    offset + self.offsets[p.name] + i * self.layer_strides[p.name]
                    for i in range(max(1, len(p.layer_ids)))
                ),
                row_stride=entry_bytes,
                rows_per_page=1,
                row_shape=p.shape,
                dtype=p.dtype,
                owner=owner,
            )
            for p in self.parts
        )

    def views(
        self,
        raw: torch.Tensor,
        rows: int,
        *,
        entry_bytes: int | None = None,
        offset_bytes: int = 0,
    ):
        stride_bytes = self.entry_bytes if entry_bytes is None else entry_bytes
        end = offset_bytes + max(0, rows - 1) * stride_bytes + self.entry_bytes
        if stride_bytes < self.entry_bytes or end > raw.numel():
            raise ValueError("entry parts exceed their backing")
        if (
            stride_bytes % self.alignment
            or (raw.storage_offset() * raw.element_size() + offset_bytes)
            % self.alignment
            or (raw.data_ptr() + offset_bytes) % self.base_alignment
        ):
            raise ValueError("entry stride or base violates its row alignment")
        if stride_bytes % self.pitch_multiple:
            raise ValueError("entry stride is not a multiple of its pitch")
        views = {}
        for part in self.parts:
            itemsize = part.dtype.itemsize
            if stride_bytes % itemsize or offset_bytes % itemsize:
                raise ValueError(f"entry stride is not aligned for {part.name!r}")
            inner_strides = tuple(
                math.prod(part.shape[i + 1 :]) for i in range(len(part.shape))
            )
            strides = (stride_bytes // itemsize, *inner_strides)
            if part.layer_ids:
                strides = (self.layer_strides[part.name] // itemsize, *strides)
            typed = raw[: raw.numel() // itemsize * itemsize].view(part.dtype)
            views[part.name] = torch.as_strided(
                typed,
                size=part.tensor_shape(rows),
                stride=strides,
                storage_offset=typed.storage_offset()
                + (offset_bytes + self.offsets[part.name]) // itemsize,
            )
        return views
