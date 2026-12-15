# SPDX-License-Identifier: Apache-2.0
"""Publish TP2 row ranges as they become ready for a downstream operator."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.distributed as dist

from sglang.kernels.ops.diffusion.common.partial_sum import PartialSum
from sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial import (
    TpPeerPartials,
)

logger = logging.getLogger(__name__)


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

    def consumer_slices(self, rows: int) -> tuple[slice, ...]:
        chunks = self.producer_slices(rows)
        ends = [0, *(chunks[i - 1].stop for i in self.publish_after), rows]
        return tuple(slice(start, end) for start, end in zip(ends, ends[1:]))


@dataclass
class PendingPartials:
    """A single-use view of one TP slot. Callbacks must enqueue all reads on
    the issuing stream and must not retain the views after returning.
    """

    state: AsyncTp
    parts: PartialSum
    tickets: tuple[tuple[int, int], ...]

    def consume(self, callback: Callable[[slice, PartialSum], None]) -> None:
        state = self.state
        if state.pending is not self or not self.tickets:
            raise RuntimeError("Stale or already consumed TP partials")
        stream = torch.cuda.current_stream()
        if stream != state.compute_stream:
            raise RuntimeError("Consume TP partials on the producer's compute stream")
        # Reject reentry. If a callback fails, the partially updated residual
        # cannot be replayed and the slot must stay unavailable until teardown.
        tickets, self.tickets = self.tickets, ()
        start = 0
        for end, ticket in tickets:
            state.memops.wait(stream, state.flag, ticket)
            rows = slice(start, end)
            callback(rows, PartialSum(self.parts.mine[rows], self.parts.theirs[rows]))
            start = end
        state.pending = None


class AsyncTp(TpPeerPartials):
    """A separate IPC instance: a slot can publish more than once per call."""

    def __init__(self):
        super().__init__()
        self.compute_stream = None
        self.pending: AsyncTpPlan | PendingPartials | None = None
        self.signal = 0
        self.projection_checks: dict[tuple, bool] = {}

    def ready(self, tp_group) -> bool:
        if self.pending is not None:
            raise RuntimeError("Consume pending TP partials before another projection")
        return super().ready(tp_group)

    def validate_projection(self, key: tuple, check: Callable[[], bool]) -> bool:
        """Both ranks must approve a new projection before either can publish."""
        if key not in self.projection_checks:
            try:
                eligible = check()
            except (RuntimeError, ValueError, ImportError, OSError) as error:
                logger.warning("TP projection validation failed: %s", error)
                eligible = False
            vote = torch.tensor([int(eligible)], dtype=torch.int32, device="cpu")
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.cpu_group)
            self.projection_checks[key] = bool(vote.item())
        return self.projection_checks[key]

    def submit(
        self,
        layer,
        hidden: torch.Tensor,
        like: torch.Tensor,
        *,
        plan: AsyncTpPlan,
        write_rows: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
    ) -> PartialSum | PendingPartials | None:
        """Stage a rank-agreed plan, or return None before acquiring a slot.

        The caller validates its projection for these slices on both ranks.
        Consume all rows on the issuing stream before the next submission.
        """
        if (
            layer.tp_size != 2
            or not layer.reduce_results
            or (write_rows is None and not layer.supports_partial_into(hidden))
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

        # Once slot acquisition starts, a peer may already be in a collective.
        # Leave the submission pending on error so the worker cannot retry it.
        self.pending = plan
        mine, theirs, peer_recv = super().next_slot(like.numel(), like.dtype)
        parts = PartialSum(mine.view(-1, dim), theirs.view(-1, dim))
        if write_rows is None:
            write_rows = layer.partial_into
        publish_stream = stream
        if peer_recv is not None:
            peer_recv = peer_recv.view(-1, dim)
            publish_stream = self.copy_stream

        tickets = []
        for chunk, region in enumerate(chunks, 1):
            output = parts.mine[region]
            write_rows(rows[region], output)
            if peer_recv is not None:
                publish_stream.wait_event(stream.record_event())
                with torch.cuda.stream(publish_stream):
                    peer_recv[region].copy_(output, non_blocking=True)
            if chunk in plan.publish_after or region.stop == total_rows:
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
