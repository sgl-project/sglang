# SPDX-License-Identifier: Apache-2.0
"""Publish TP row ranges as they become ready for a downstream operator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import torch

from sglang.kernels.ops.diffusion.common.partial_sum import PartialSum
from sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial import (
    TpPeerPartials,
)


class AsyncTpPlan(NamedTuple):
    """One-based early publication points. The final chunk is always published."""

    chunks: int
    publish_after: tuple[int, ...] = ()

    def producer_slices(self, rows: int) -> tuple[slice, ...]:
        if rows <= 0 or self.chunks <= 0:
            raise ValueError("TP rows and chunks must be positive")
        step = (rows + self.chunks - 1) // self.chunks
        chunks = tuple(slice(i, min(i + step, rows)) for i in range(0, rows, step))
        previous = 0
        for boundary in self.publish_after:
            if not previous < boundary < len(chunks):
                raise ValueError(
                    "TP publication points must increase before the final chunk"
                )
            previous = boundary
        return chunks


@dataclass
class PendingPartials:
    """A single-use view of one TP slot. Callbacks must enqueue all reads on
    the issuing stream and must not retain the views after returning.
    """

    state: AsyncTp
    parts: PartialSum
    tickets: tuple[tuple[int, int], ...]

    def _take_tickets(
        self, chunks: tuple[slice, ...] | None = None
    ) -> tuple[tuple[int, int], ...]:
        state = self.state
        if state.pending is not self or not self.tickets:
            raise RuntimeError("Stale or already consumed TP partials")
        if torch.cuda.current_stream() != state.compute_stream:
            raise RuntimeError("Consume TP partials on the producer's compute stream")
        if chunks is not None and tuple(r.stop for r in chunks) != tuple(
            end for end, _ in self.tickets
        ):
            raise ValueError("Input publication and output row boundaries differ")
        # Reject reentry. If a callback fails, the partially updated residual
        # cannot be replayed and the slot must stay unavailable until teardown.
        tickets, self.tickets = self.tickets, ()
        return tickets

    @property
    def can_chain(self) -> bool:
        # A TP2 pull still needs the peer's source buffer.
        return self.state.pushed

    def _wait_rows(self, rows: slice, ticket: int) -> PartialSum:
        state = self.state
        state.memops.wait(state.compute_stream, state.flag, ticket)
        return PartialSum(self.parts.mine[rows], self.parts.theirs[rows])

    def consume(self, callback: Callable[[slice, PartialSum], None]) -> None:
        start = 0
        for end, ticket in self._take_tickets():
            rows = slice(start, end)
            callback(rows, self._wait_rows(rows, ticket))
            start = end
        self.state.pending = None

    def consume_into(
        self,
        layer,
        like: torch.Tensor,
        *,
        plan: AsyncTpPlan,
        write_rows: Callable[[slice, PartialSum, torch.Tensor], None],
    ) -> PartialSum | PendingPartials:
        """Produce the next TP projection directly from each published range.

        All ranks must agree on the plan. Each input publication must match
        one output chunk, but output notifications may group multiple chunks.
        Write the entire destination slice on the original compute stream.
        """
        if (
            layer.tp_size != 2
            or not layer.reduce_results
            or layer.tp_group.device_group is not self.state.group
        ):
            raise ValueError("Chained projections require the same TP group")
        # Matching partials let next_slot alternate without resizing live buffers.
        mine = self.parts.mine
        if (
            like.numel() != mine.numel()
            or like.shape[-1] != mine.shape[-1]
            or like.dtype != mine.dtype
            or like.device != mine.device
        ):
            raise ValueError(
                "Chained TP partials must match in shape, dtype and device"
            )
        chunks = plan.producer_slices(len(mine))
        tickets = self._take_tickets(chunks)

        def fill(i, region, dst):
            # The first ticket means the peer has finished reading the old
            # contents of the alternate slot. Only then can we overwrite it.
            write_rows(region, self._wait_rows(region, tickets[i - 1][1]), dst)

        return self.state._publish(like, plan, chunks, fill)


class AsyncTp(TpPeerPartials):
    """A separate IPC instance: a slot can publish more than once per call."""

    def __init__(self):
        super().__init__()
        self.compute_stream = None
        self.pending: AsyncTpPlan | PendingPartials | None = None
        self.signal = 0

    def ready(self, tp_group) -> bool:
        if self.pending is not None:
            raise RuntimeError("Consume pending TP partials before another projection")
        return super().ready(tp_group)

    def submit(
        self,
        layer,
        hidden: torch.Tensor,
        like: torch.Tensor,
        *,
        plan: AsyncTpPlan,
        write_rows: Callable[[torch.Tensor, torch.Tensor], None],
    ) -> PartialSum | PendingPartials | None:
        """Stage a rank-agreed plan, or return None before acquiring a slot.

        Consume all rows on the issuing stream before the next submission.
        Whole results also alias the slot and follow this lifetime.
        """
        if (
            layer.tp_size != 2
            or not layer.reduce_results
            or like.numel() == 0
            or not self.ready(layer.tp_group)
        ):
            return None
        dim = like.shape[-1]
        total_rows = like.numel() // dim
        rows = hidden.reshape(-1, hidden.shape[-1])
        if len(rows) != total_rows:
            raise ValueError("TP input and output row counts differ")
        chunks = plan.producer_slices(total_rows)

        # Consumption enqueues reads but does not synchronize the device.
        # Carry their ordering across compute streams before reusing a slot.
        stream = torch.cuda.current_stream()
        if self.compute_stream is not None and stream != self.compute_stream:
            stream.wait_stream(self.compute_stream)
        self.compute_stream = stream

        def fill(_, region, dst):
            write_rows(rows[region], dst)

        return self._publish(like, plan, chunks, fill)

    def _publish(
        self,
        like: torch.Tensor,
        plan: AsyncTpPlan,
        chunks: tuple[slice, ...],
        fill: Callable[[int, slice, torch.Tensor], None],
    ) -> PartialSum | PendingPartials:
        stream = self.compute_stream
        dim = like.shape[-1]
        # Once slot acquisition starts, a peer may already be in a collective.
        # Leave the submission pending on error so the worker cannot retry it.
        self.pending = plan
        mine, theirs, peer_recv = super().next_slot(like.numel(), like.dtype)
        parts = PartialSum(mine.view(-1, dim), theirs.view(-1, dim))
        publish_stream = stream
        if peer_recv is not None:
            peer_recv = peer_recv.view(-1, dim)
            publish_stream = self.copy_stream

        tickets = []
        for chunk, region in enumerate(chunks, 1):
            output = parts.mine[region]
            fill(chunk, region, output)
            if peer_recv is not None:
                publish_stream.wait_event(stream.record_event())
                with torch.cuda.stream(publish_stream):
                    peer_recv[region].copy_(output, non_blocking=True)
            if chunk in plan.publish_after or chunk == len(chunks):
                self.signal += 1
                self.memops.write(publish_stream, self.peer_flag, self.signal)
                if plan.publish_after:
                    tickets.append((region.stop, self.signal))
        if tickets:
            self.pending = PendingPartials(self, parts, tuple(tickets))
            return self.pending
        self.memops.wait(stream, self.flag, self.signal)
        self.pending = None
        return parts


ASYNC_TP = AsyncTp()
