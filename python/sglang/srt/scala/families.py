# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""State-family geometry: the only per-model input the SCALA engine needs.

A *state family* is a set of layers whose per-layer state has one byte layout,
one ownership rule (token pages or request slots), one writeback rule (append
rows or full mutable state), and its own pair of HBM arenas.  Qwen3 dense is
one family (paged K/V rows); Kimi-Linear is two (MLA paged KV rows, KDA
request-slot recurrent state).  Everything else in the engine is generic.
"""

from __future__ import annotations

import enum
from collections.abc import Sequence
from typing import Optional

import msgspec
import numpy as np
import torch


class Ownership(enum.Enum):
    TOKEN_PAGES = "token_pages"
    REQUEST_SLOTS = "request_slots"


class Writeback(enum.Enum):
    APPEND_ROWS = "append_rows"
    FULL_STATE = "full_state"


class TensorGeometry(msgspec.Struct, frozen=True, eq=False):
    """One state tensor of a family: canonical host rows and arena rows.

    ``host_base[o]`` is the byte address of row 0 of logical layer ordinal
    ``o`` in pinned Grace DRAM; ``arena_base[a]`` is row 0 of arena ``a`` in
    HBM.  Rows are ``row_bytes`` apart in both.
    """

    host_base: np.ndarray
    arena_base: np.ndarray
    row_bytes: int
    rows: int
    zero_base: int = 0  # shared pinned zero row [1, ...]
    # The tensors behind the addresses (per-job copy submission validates
    # descriptors against them).
    host_tensors: tuple = ()
    arena_tensors: tuple = ()
    zero_rows: Optional[torch.Tensor] = None
    device_id: int = -1

    @staticmethod
    def from_layers(
        *,
        host_layers: Sequence[torch.Tensor],
        arena_layers: Sequence[torch.Tensor],
        zero_rows: Optional[torch.Tensor] = None,
    ) -> TensorGeometry:
        """Describe per-logical-layer host rows and per-arena device rows.

        Every tensor is ``[rows, ...]`` and contiguous; hosts are pinned.
        ``zero_rows`` is one pinned, read-only row shared by fresh slots.
        """
        if not host_layers or not arena_layers:
            raise ValueError("SCALA state tensors need host layers and arenas")
        reference = host_layers[0]
        for tensor in (*host_layers, *arena_layers):
            if tensor.shape != reference.shape or tensor.dtype != reference.dtype:
                raise ValueError("SCALA host and arena row geometry must match")
            if not tensor.is_contiguous():
                raise ValueError("SCALA state tensors must be contiguous")
        for tensor in host_layers:
            if tensor.device.type != "cpu" or not tensor.is_pinned():
                raise ValueError("SCALA canonical host storage must be pinned")
        for tensor in arena_layers:
            if not tensor.is_cuda or tensor.device != arena_layers[0].device:
                raise ValueError("SCALA arenas must be on one CUDA device")
        rows = reference.shape[0]
        row_bytes = reference[0].numel() * reference.element_size()
        zero_base = 0
        if zero_rows is not None:
            if (
                zero_rows.device.type != "cpu"
                or not zero_rows.is_pinned()
                or not zero_rows.is_contiguous()
                or zero_rows.shape != (1, *reference.shape[1:])
                or zero_rows.dtype != reference.dtype
            ):
                raise ValueError(
                    "SCALA needs one pinned zero row matching the state geometry"
                )
            zero_base = zero_rows.data_ptr()
        return TensorGeometry(
            host_base=np.array([t.data_ptr() for t in host_layers], dtype=np.int64),
            arena_base=np.array([t.data_ptr() for t in arena_layers], dtype=np.int64),
            row_bytes=row_bytes,
            rows=rows,
            zero_base=zero_base,
            host_tensors=tuple(host_layers),
            arena_tensors=tuple(arena_layers),
            zero_rows=zero_rows,
            device_id=arena_layers[0].get_device(),
        )


class StateFamily(msgspec.Struct, frozen=True, eq=False):
    """Layer topology plus geometry of one state family.

    ``layer_ids`` are global layer ids in consumer (execution) order.  Layer
    ordinal ``o`` lives in arena ``o % arena_count``; its state word / transfer
    stream is slot ``slot_base + o % arena_count``.  FIFO order on each slot
    equals consumer order, so recycled 0/1 state values stay unambiguous.
    Layers kept resident in HBM are not family members: they own a native
    buffer and never enter the transfer machine (see the pools).
    """

    name: str
    layer_ids: tuple[int, ...]
    ownership: Ownership
    writeback: Writeback
    slot_base: int
    tensors: tuple[TensorGeometry, ...]
    page_size: int = 1
    arena_count: int = 2

    def __post_init__(self) -> None:
        if not self.layer_ids or len(set(self.layer_ids)) != len(self.layer_ids):
            raise ValueError(f"state family {self.name!r} needs unique layer ids")
        if not self.tensors:
            raise ValueError(f"state family {self.name!r} needs state tensors")
        if self.arena_count <= 0 or self.slot_base < 0 or self.page_size <= 0:
            raise ValueError(f"state family {self.name!r} geometry is invalid")
        layer_count = len(self.layer_ids)
        for tensor in self.tensors:
            if tensor.device_id != self.tensors[0].device_id:
                raise ValueError("SCALA family tensors must share a CUDA device")
            if tensor.host_base.shape != (layer_count,):
                raise ValueError(
                    f"state family {self.name!r} host layers do not match layer_ids"
                )
            if tensor.arena_base.shape != (self.arena_count,):
                raise ValueError(
                    f"state family {self.name!r} arenas do not match arena_count"
                )
        if self.ownership is Ownership.TOKEN_PAGES:
            if self.writeback is not Writeback.APPEND_ROWS:
                raise ValueError("token-page families write back append rows")
        elif self.writeback is not Writeback.FULL_STATE:
            raise ValueError("request-slot families write back full state")

    @property
    def layer_count(self) -> int:
        return len(self.layer_ids)

    @property
    def rows(self) -> int:
        return self.tensors[0].rows

    def arena_of_ordinal(self, ordinal: int) -> int:
        return ordinal % self.arena_count

    def slot_of_ordinal(self, ordinal: int) -> int:
        return self.slot_base + self.arena_of_ordinal(ordinal)

    @property
    def slots(self) -> tuple[int, ...]:
        return tuple(self.slot_base + arena for arena in range(self.arena_count))

    @property
    def arena_bytes(self) -> int:
        return sum(
            self.arena_count * tensor.rows * tensor.row_bytes for tensor in self.tensors
        )

    @property
    def canonical_bytes(self) -> int:
        return sum(
            self.layer_count * tensor.rows * tensor.row_bytes for tensor in self.tensors
        )


def check_families(families: tuple[StateFamily, ...]) -> tuple[int, ...]:
    """Validate disjoint layers and slots; return the consumer order."""
    names = [family.name for family in families]
    if len(set(names)) != len(names):
        raise ValueError("SCALA state family names must be unique")
    layers: list[int] = []
    slots: list[int] = []
    for family in families:
        layers.extend(family.layer_ids)
        slots.extend(family.slots)
    if len(set(layers)) != len(layers):
        raise ValueError("SCALA state families overlap in layers")
    if sorted(slots) != list(range(len(slots))):
        raise ValueError("SCALA state family slots must tile 0..N-1")
    return tuple(sorted(layers))
