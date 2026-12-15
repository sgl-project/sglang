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


class ScalaArenaAllocMixin:
    """Alias logical layers onto a small set of arenas and mirror them to host."""

    arena_count: int = 2
    scala_arenas: bool = True

    def _scala_arena_of_layer(self, layer: int) -> int:
        """Arena index of pool-local layer ``layer``; alternating by default."""
        return layer % self.arena_count

    def _scala_canonical_layer_count(self) -> int:
        """Logical layers with a canonical DRAM copy: all, unless a pool keeps
        some resident (those own their arena and are never staged)."""
        return self.layer_num

    @property
    def scala_device(self) -> torch.device:
        """Device of the arenas; the engine builds its state machine on it."""
        lists = getattr(self, "_scala_arena_lists", None)
        if not lists:
            raise RuntimeError("SCALA arenas have not been bound yet")
        return next(iter(lists.values()))[0].device

    def scala_buffer_names(self) -> tuple[str, ...]:
        """Bound buffer names, in the order the family lists its tensors.

        The family builder and the kernel-binding check must agree on this
        order, so both read it from here rather than assuming (K, V).
        """
        return tuple(self._scala_arena_lists)

    def scala_arena_lists(self) -> dict[str, list[torch.Tensor]]:
        """Per-buffer-name arena tensors, ``arena_count`` each."""
        return dict(self._scala_arena_lists)

    def scala_canonical(self) -> dict[str, CanonicalHostStorage]:
        """Per-buffer-name pinned host mirrors of the streamed layers."""
        return dict(self._scala_canonical)

    def scala_host_bytes(self) -> int:
        return sum(storage.nbytes for storage in self._scala_canonical.values())

    def scala_arena_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for arenas in self._scala_arena_lists.values()
            for tensor in arenas
        )

    def set_scala_paged_state_layout(self, layout) -> None:
        self._scala_paged_state_layout = layout

    def _scala_cpu_rows(self, indices) -> torch.Tensor:
        rows = indices.detach().to(device="cpu", dtype=torch.int64)
        layout = getattr(self, "_scala_paged_state_layout", None)
        if layout is not None and layout.dcp_size > 1:
            rows = rows[rows % layout.dcp_size == layout.dcp_rank]
            rows = rows // layout.dcp_size
        return rows

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        """Back up canonical rows through SGLang's retraction interface."""
        scala_state.drain_canonical_writeback()
        rows = self._scala_cpu_rows(indices)
        return {
            name: storage.buffer[:, rows].clone()
            for name, storage in self._scala_canonical.items()
        }

    def load_cpu_copy(
        self, canonical_copy, indices, mamba_indices=None, req_pool_index=None
    ):
        """Restore retracted rows directly into canonical storage."""
        scala_state.drain_canonical_writeback()
        rows = self._scala_cpu_rows(indices)
        for name, values in canonical_copy.items():
            self._scala_canonical[name].buffer.index_copy_(1, rows, values)

    def _scala_bind_arenas(self, names: tuple[str, ...]) -> None:
        """Alias ``names`` onto arenas and build their canonical mirrors.

        Each name must currently hold exactly ``arena_count`` per-layer tensors
        -- what the pool kept of the parent's allocation.  Afterwards
        it holds ``layer_num`` entries, where layers of the same parity
        deliberately share one address-stable tensor; SCALA serializes their use
        with the READY/CONSUMED state words and fixed-stream FIFO order.
        """
        self._scala_arena_lists: dict[str, list[torch.Tensor]] = {}
        self._scala_canonical: dict[str, CanonicalHostStorage] = {}
        pin_memory = torch.device(self.device).type == "cuda"

        for name in names:
            arenas = getattr(self, name, None)
            if arenas is None:
                # A recipe that does not produce this buffer (e.g. no scales on
                # the unquantized path) simply contributes no family tensor.
                continue
            if len(arenas) != self.arena_count:
                raise ValueError(
                    f"SCALA expected {self.arena_count} arenas for {name!r}, "
                    f"got {len(arenas)}"
                )
            first = arenas[0]
            for other in arenas[1:]:
                if other.shape != first.shape or other.dtype != first.dtype:
                    raise ValueError(
                        f"SCALA arenas for {name!r} must be uniformly shaped"
                    )
            self._scala_arena_lists[name] = list(arenas)
            setattr(
                self,
                name,
                [
                    arenas[self._scala_arena_of_layer(layer)]
                    for layer in range(self.layer_num)
                ],
            )
            canonical_layers = self._scala_canonical_layer_count()
            if canonical_layers:
                self._scala_canonical[name] = CanonicalHostStorage.like(
                    first, layer_count=canonical_layers, pin_memory=pin_memory
                )

    def _scala_release_arenas(self) -> None:
        self._scala_arena_lists = {}
        self._scala_canonical = {}
