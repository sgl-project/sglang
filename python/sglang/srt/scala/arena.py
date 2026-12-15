# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Arena transfer machine: N arena slots, N FIFO transfer streams, N state words.

Two consumer protocols share the same streams, arenas, descriptors and layer
ordering; the difference is forced by how each phase executes on the GPU:

* Decode replays one full CUDA graph per unit.  One native program per unit
  runs ``H2D -> write READY -> wait CONSUMED -> D2H`` per job on the slot's
  FIFO stream, and the graph carries the matching ``wait READY`` /
  ``write CONSUMED`` side branches.  The program is enqueued right before the
  graph launch (see ``ScalaEngine.launch_unit``).
* Prefill replays breakable-graph segments with eager attention breaks in
  between, so the host runs Python (and may JIT-load kernels) while the unit
  executes.  A stream memory-op wait parked anywhere on the device deadlocks
  such a lazy load, so prefill uses CUDA events instead: at each layer break
  the compute stream waits on the slot's READY event, and after the layer it
  records CONSUMED, which releases that slot's D2H and the next H2D on the
  same FIFO stream.  Every wait is issued after its record, so no event is
  ever ambiguous.

Recycled 0/1 state values stay unambiguous because each slot has one FIFO
producer and one FIFO consumer; the state words are untouched by prefill.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Callable, Optional

import numpy as np
import torch

from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    eager_on_graph,
    get_current_stream,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.scala.decode_state_machine import DecodeGraphStateMachine
from sglang.srt.scala.program import TransferProgram

StateOp = Callable[[torch.Tensor, int, int], None]


class LayerCopies:
    """One layer's H2D and D2H copy batches: descriptors plus their tensors.

    ``h2d_extra`` holds follow-up H2D batches issued right after the main one
    on the same stream: request slots seeded from a donor whose canonical rows
    already feed another slot in this unit (one native batch may not read the
    same source interval twice).
    """

    __slots__ = (
        "h2d",
        "h2d_sources",
        "h2d_destinations",
        "h2d_extra",
        "d2h",
        "d2h_sources",
        "d2h_destinations",
    )

    def __init__(
        self,
        *,
        h2d: np.ndarray,
        h2d_sources: Sequence[torch.Tensor],
        h2d_destinations: Sequence[torch.Tensor],
        d2h: np.ndarray,
        d2h_sources: Sequence[torch.Tensor],
        d2h_destinations: Sequence[torch.Tensor],
        h2d_extra: Sequence[
            tuple[np.ndarray, Sequence[torch.Tensor], Sequence[torch.Tensor]]
        ] = (),
    ) -> None:
        self.h2d = h2d
        self.h2d_sources = list(h2d_sources)
        self.h2d_destinations = list(h2d_destinations)
        self.h2d_extra = list(h2d_extra)
        self.d2h = d2h
        self.d2h_sources = list(d2h_sources)
        self.d2h_destinations = list(d2h_destinations)


class ArenaTransferMachine:
    def __init__(
        self,
        *,
        device: torch.device,
        slot_count: int,
        consumer_order: Sequence[int],
        slot_of_layer: dict[int, int],
        state_wait: StateOp,
        state_write: StateOp,
        enqueue_program: Callable[..., None],
        copy_batch: Callable[..., None],
    ) -> None:
        if slot_count <= 0:
            raise ValueError("SCALA arena machine needs at least one slot")
        self.device = device
        self.consumer_order = tuple(consumer_order)
        self.slot_of_layer = dict(slot_of_layer)
        if set(self.slot_of_layer) != set(self.consumer_order):
            raise ValueError("SCALA slot map must cover exactly the consumer order")
        self.arena_state = torch.zeros(slot_count, dtype=torch.uint32, device=device)
        self.transfer_streams = tuple(
            torch.cuda.Stream(device=device) for _ in range(slot_count)
        )
        self._stream_pointers = [stream.cuda_stream for stream in self.transfer_streams]
        self._enqueue_program = enqueue_program
        self._copy_batch = copy_batch
        self.graph_state = DecodeGraphStateMachine(
            state=self.arena_state,
            state_streams=tuple(
                torch.cuda.Stream(device=device) for _ in range(slot_count)
            ),
            consumer_order=self.consumer_order,
            consumer_state_slots=tuple(
                self.slot_of_layer[l] for l in self.consumer_order
            ),
            state_wait=state_wait,
            state_write=state_write,
        )
        # Prefill event pipeline: per slot, the layers that use it in order.
        self._slot_layers: dict[int, tuple[int, ...]] = {
            slot: tuple(l for l in self.consumer_order if self.slot_of_layer[l] == slot)
            for slot in range(slot_count)
        }
        self._ready = [torch.cuda.Event() for _ in range(slot_count)]
        self._consumed = [torch.cuda.Event() for _ in range(slot_count)]
        self._prefill: Optional[dict[int, LayerCopies]] = None
        self._next_consumer = 0
        self._pending: Optional[int] = None
        self._compute_stream_pointer: Optional[int] = None
        # Startup-only barrier: state words are CONSUMED before any program.
        torch.cuda.current_stream(device).synchronize()

    @property
    def slot_count(self) -> int:
        return self.arena_state.numel()

    def _check_compute_stream(self) -> None:
        pointer = torch.cuda.current_stream(self.device).cuda_stream
        if self._compute_stream_pointer is None:
            self._compute_stream_pointer = pointer
        elif pointer != self._compute_stream_pointer:
            raise RuntimeError("SCALA requires one serialized compute stream")

    # -- decode: one program per unit, consumers as graph side branches -------

    def enqueue(self, program: TransferProgram) -> None:
        """Submit one decode unit's jobs; must be followed by the graph launch."""
        self._check_compute_stream()
        self._enqueue_program(
            self.arena_state,
            program.h2d,
            program.h2d_offsets,
            program.d2h,
            program.d2h_offsets,
            program.state_slots,
            self._stream_pointers,
        )

    def capture_begin_consumer(self, layer_id: int) -> None:
        self.graph_state.begin_consumer(layer_id)

    def capture_end_consumer(self, layer_id: int) -> None:
        self.graph_state.end_consumer(layer_id)

    def finish_capture(self) -> None:
        if self.graph_state.main_stream_pointer is None:
            raise RuntimeError("SCALA decode graph captured no state consumers")
        self.graph_state.finish_capture()

    # -- prefill: event pipeline driven from the layer breaks ------------------

    def begin_prefill_unit(self, copies: dict[int, LayerCopies]) -> None:
        """Prime every slot with its first layer's H2D; the breaks do the rest."""
        if self._prefill is not None:
            raise RuntimeError("SCALA prefill units may not overlap")
        if set(copies) != set(self.consumer_order):
            raise RuntimeError("SCALA prefill unit must describe every layer")
        self._check_compute_stream()
        self._prefill = copies
        self._next_consumer = 0
        self._pending = None
        for slot, layers in self._slot_layers.items():
            if layers:
                self._submit_h2d(slot, layers[0])

    def end_prefill_unit(self) -> None:
        if self._prefill is None:
            return
        if self._pending is not None or self._next_consumer != len(self.consumer_order):
            self._prefill = None
            raise RuntimeError(
                "SCALA prefill unit ended before every layer was consumed"
            )
        self._prefill = None

    def _submit_copy(
        self, stream: torch.cuda.Stream, block: np.ndarray, sources, destinations
    ) -> None:
        if block.shape[1] == 0:
            return
        with torch.cuda.stream(stream):
            self._copy_batch(
                sources, destinations, torch.from_numpy(np.ascontiguousarray(block))
            )

    def _submit_h2d(self, slot: int, layer_id: int) -> None:
        copies = self._prefill[layer_id]
        stream = self.transfer_streams[slot]
        # FIFO after this slot's previous D2H (same stream): the arena is free.
        self._submit_copy(
            stream, copies.h2d, copies.h2d_sources, copies.h2d_destinations
        )
        for block, sources, destinations in copies.h2d_extra:
            self._submit_copy(stream, block, sources, destinations)
        self._ready[slot].record(stream)

    @eager_on_graph(True)
    def prefill_wait_ready(self, layer_id: int) -> None:
        """Graph break before a layer's KV write: no-op at capture/warmup, live at replay."""
        if self._prefill is None:
            if is_in_breakable_cuda_graph():
                return
            raise RuntimeError("SCALA prefill consumer has no active unit")
        if self._pending is not None:
            raise RuntimeError("SCALA state consumers may not overlap")
        expected = self.consumer_order[self._next_consumer]
        if layer_id != expected:
            raise RuntimeError(
                f"SCALA consumers run in order; expected {expected}, got {layer_id}"
            )
        get_current_stream(self.device).wait_event(
            self._ready[self.slot_of_layer[layer_id]]
        )
        self._pending = layer_id

    @eager_on_graph(True)
    def prefill_mark_consumed(self, layer_id: int) -> None:
        """Graph break after the layer: write back, then refill the slot for its next layer."""
        if self._prefill is None:
            if is_in_breakable_cuda_graph():
                return
            raise RuntimeError("SCALA prefill consumer has no active unit")
        if self._pending != layer_id:
            raise RuntimeError(
                "SCALA consumer completion does not match its READY wait"
            )
        slot = self.slot_of_layer[layer_id]
        stream = self.transfer_streams[slot]
        self._consumed[slot].record(get_current_stream(self.device))
        stream.wait_event(self._consumed[slot])
        copies = self._prefill[layer_id]
        self._submit_copy(
            stream, copies.d2h, copies.d2h_sources, copies.d2h_destinations
        )
        layers = self._slot_layers[slot]
        position = layers.index(layer_id)
        if position + 1 < len(layers):
            self._submit_h2d(slot, layers[position + 1])
        self._pending = None
        self._next_consumer += 1
