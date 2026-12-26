"""The request layout: payload a running request owns beside its state slot and
the prefix tree never caches, one entry per request row."""

import math
from dataclasses import dataclass
from typing import ClassVar, Dict, Tuple

import torch

from sglang.srt.mem_cache.kv.decl import TensorPartDecl
from sglang.srt.mem_cache.kv.layout.base import SubPoolSpec
from sglang.srt.mem_cache.kv.layout.parts import TensorEntryLayout
from sglang.srt.mem_cache.layout.token_major import ENTRY_ALIGN_BYTES


@dataclass(frozen=True, kw_only=True)
class RequestSubPoolSpec(SubPoolSpec):
    """Per-row layout of the request sub-pool: every part over its layers."""

    _allowed_grow_directions: ClassVar[Tuple[str, ...]] = ("float",)
    # A row's new owner starts from the parts' reset values, all zero.
    zero_units_on_handout: ClassVar[bool] = True

    parts: Tuple[TensorPartDecl, ...] = ()
    # Bytes the entry pitch must be a whole multiple of (see TensorEntryLayout).
    pitch_multiple: int = 1
    # ``(part name, bytes)``: every row of the named parts starts on a multiple
    # of those bytes (see TensorEntryLayout).
    row_alignments: Tuple[Tuple[str, int], ...] = ()
    # ``(part name, bytes)``: every row of the named parts starts that many
    # bytes apart from the backing storage's first byte (see TensorEntryLayout).
    offset_alignments: Tuple[Tuple[str, int], ...] = ()

    def __post_init__(self):
        assert self.grow_direction in self._allowed_grow_directions, (
            f"{type(self).__name__}.grow_direction must be one of "
            f"{self._allowed_grow_directions}; got {self.grow_direction!r}"
        )
        assert self.layer_num >= 0 and self.draft_part is None, (
            "request sub-pools require non-negative layer counts and no draft part"
        )
        if not self.parts:
            raise ValueError("request sub-pool requires at least one part")
        nonzero = [p.name for p in self.parts if p.reset_value != 0]
        if nonzero:
            raise ValueError(
                f"request parts reset by zeroing their unit; {nonzero} reset to "
                "another value"
            )

    def entry_layout(self) -> TensorEntryLayout:
        return TensorEntryLayout(
            self.parts,
            row_alignments=dict(self.row_alignments),
            offset_alignments=dict(self.offset_alignments),
            pitch_multiple=self.pitch_multiple,
        )

    def entry_bytes(self) -> int:
        # Whole-unit copies and zeroing move int64 words.
        layout = self.entry_layout()
        pitch = math.lcm(ENTRY_ALIGN_BYTES, self.pitch_multiple, layout.alignment)
        return -(-layout.entry_bytes // pitch) * pitch

    def get_dtype(self) -> torch.dtype:
        return torch.uint8

    def part_views(self, arena) -> Dict[str, torch.Tensor]:
        """Each part as ``[layer, unit, *shape]`` (``[unit, *shape]`` without
        layers) over the band's whole extent; a unit's stride is the entry."""
        return self.entry_layout().views(
            arena.raw, arena.extent_entries(self.name), entry_bytes=self.entry_bytes()
        )
