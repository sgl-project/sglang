# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Arena allocation shared by every SCALA pool.

SCALA's allocation contract is independent of dtype, layout and quantization
recipe:

    allocate ``arena_count`` layers' worth instead of ``layer_num``;
    alias logical layers onto those arenas by parity;
    mirror each arena list to pinned host storage at full ``layer_num``.

Nothing there needs to know BF16 from FP8 from a packed 4-bit recipe -- the
transfers are byte copies and the geometry is read off the tensors the native
allocator already produced.  Pools therefore hook the *dispatcher*
(``_create_buffers``) rather than one of its leaves, so the normal and the
quantized allocation paths both flow through here and the quantization recipe
keeps ownership of its own packed-data, scale and workspace shapes.
"""

from __future__ import annotations

import torch

from sglang.srt.scala import state as scala_state
from sglang.srt.scala.canonical import CanonicalHostStorage


class ScalaArenaStorage:
    """Own physical buffers and the canonical mirrors of streamed layers."""

    def __init__(
        self,
        *,
        arena_count: int,
        arena_of_layer: tuple[int, ...],
        canonical_layers: int,
    ) -> None:
        self.arena_count = arena_count
        self.arena_of_layer = arena_of_layer
        self.canonical_layers = canonical_layers
        self.arenas: dict[str, list[torch.Tensor]] = {}
        self.canonical: dict[str, CanonicalHostStorage] = {}
        self.layout = None

    def bind(self, name: str, arenas: list[torch.Tensor]) -> list[torch.Tensor]:
        """Register physical arenas and return the pool's logical layer list."""
        if len(arenas) != self.arena_count:
            raise ValueError(
                f"SCALA expected {self.arena_count} arenas for {name!r}, "
                f"got {len(arenas)}"
            )
        first = arenas[0]
        for other in arenas[1:]:
            if other.shape != first.shape or other.dtype != first.dtype:
                raise ValueError(f"SCALA arenas for {name!r} must be uniformly shaped")
        self.arenas[name] = list(arenas)
        if self.canonical_layers:
            self.canonical[name] = CanonicalHostStorage.like(
                first,
                layer_count=self.canonical_layers,
                pin_memory=first.device.type == "cuda",
            )
        return [arenas[index] for index in self.arena_of_layer]

    def release(self) -> None:
        self.arenas.clear()
        self.canonical.clear()

    @property
    def device(self) -> torch.device:
        if not self.arenas:
            raise RuntimeError("SCALA arenas have not been bound yet")
        return next(iter(self.arenas.values()))[0].device

    def host_bytes(self) -> int:
        return sum(storage.nbytes for storage in self.canonical.values())

    def arena_bytes(self) -> int:
        return sum(
            tensor.nbytes for arenas in self.arenas.values() for tensor in arenas
        )

    def cpu_rows(self, indices) -> torch.Tensor:
        rows = indices.detach().to(device="cpu", dtype=torch.int64)
        layout = self.layout
        if layout is not None and layout.dcp_size > 1:
            rows = rows[rows % layout.dcp_size == layout.dcp_rank]
            rows = rows // layout.dcp_size
        return rows

    def get_cpu_copy(self, rows):
        """Back up canonical rows through SGLang's retraction interface."""
        scala_state.drain_canonical_writeback()
        return {
            name: storage.buffer[:, rows].clone()
            for name, storage in self.canonical.items()
        }

    def load_cpu_copy(self, canonical_copy, rows):
        """Restore retracted rows directly into canonical storage."""
        scala_state.drain_canonical_writeback()
        for name, values in canonical_copy.items():
            self.canonical[name].buffer.index_copy_(1, rows, values)
