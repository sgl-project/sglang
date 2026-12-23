# SPDX-License-Identifier: Apache-2.0
"""Publish TP row ranges as they become ready for a downstream operator."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.pair_reduce import (
    pair_reduce,
    pair_reduce_scatter,
    push_shard_to_peers,
)
from sglang.kernels.ops.diffusion.common.partial_sum import PartialSum
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a import (
    _Unsupported,
    ipc_shareable_zeros,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
    _member_devices,
    _StreamMemOps,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial import (
    TpPeerPartials,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

logger = logging.getLogger(__name__)

_Ticket = int | torch.cuda.Event
_Output = PartialSum | torch.Tensor
_PEER_SIGNAL_TIMEOUT_S = 5.0


def _tp4_shard_ranks(devices: list[int]) -> tuple[int, ...]:
    """Assign the busiest links to local reductions and the next to exchanges."""
    from sglang.multimodal_gen.runtime.distributed.cuda_topology import (
        query_gpu_topology,
    )

    paths, peers = query_gpu_topology(devices)

    def link(i, j):
        path = paths[i][j]
        if not peers[i][j]:
            return 0
        if isinstance(path, int):
            return 4 + path  # Active NVLinks
        return {"PIX": 4, "PXB": 4, "PHB": 3, "NODE": 2, "SYS": 1}[path]

    # Each possible peer of rank 0 defines one disjoint pairing of all
    # four ranks. Compare the slower edge first, preserving ties in rank order.
    pairings = {
        1: sorted((link(0, 1), link(2, 3))),
        2: sorted((link(0, 2), link(1, 3))),
        3: sorted((link(0, 3), link(1, 2))),
    }
    local, remote, other = sorted(pairings, key=pairings.get, reverse=True)
    logger.info(
        "Async TP4 devices %s: reduce (0,%d) (%d,%d), exchange (0,%d) (%d,%d)",
        devices,
        local,
        remote,
        other,
        remote,
        local,
        other,
    )
    # Pair members own opposite halves. Exchange peers split each half.
    return 0, remote, local, other


class AsyncTpPlan(NamedTuple):
    """One-based early publication points. The final chunk is always published."""

    chunks: int
    publish_after: tuple[int, ...] = ()
    # TP4 only. Transform this rank's reduced rows on the return stream
    # before distributing a contiguous, same-shape byte tensor to all peers.
    transform_shard: Callable[[slice, torch.Tensor], torch.Tensor] | None = None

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

    def projection_slices(
        self, like: torch.Tensor, world_size: int
    ) -> tuple[slice, ...]:
        """Validate the destination before taking a slot or consuming input tickets."""
        chunks = self.producer_slices(like.numel() // like.shape[-1])
        if self.transform_shard is not None and (
            world_size != 4
            or like.element_size() != 2
            or any((r.stop - r.start) % 4 for r in chunks)
        ):
            raise ValueError(
                "A TP4 shard transform requires four equal groups of 16-bit rows per chunk"
            )
        return chunks


@dataclass
class PendingPartials:
    """A single-use view of one TP slot. Callbacks must enqueue all reads on
    the issuing stream and must not retain the views after returning.
    """

    state: AsyncTp
    mine: torch.Tensor
    tickets: tuple[tuple[int, _Ticket], ...]
    wait: Callable[[slice, _Ticket], _Output]
    can_chain: bool

    def _take_tickets(
        self, chunks: tuple[slice, ...] | None = None
    ) -> tuple[tuple[int, _Ticket], ...]:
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

    def consume(self, callback: Callable[[slice, _Output], None]) -> None:
        start = 0
        for end, ticket in self._take_tickets():
            rows = slice(start, end)
            callback(rows, self.wait(rows, ticket))
            start = end
        self.state.pending = None

    def consume_into(
        self,
        layer,
        like: torch.Tensor,
        *,
        plan: AsyncTpPlan,
        write_rows: Callable[[slice, _Output, torch.Tensor], None],
    ) -> _Output | PendingPartials:
        """Produce the next TP projection directly from each published range.

        All ranks must agree on the plan. Each input publication must match
        one output chunk, but output notifications may group multiple chunks.
        Write the entire destination slice on the original compute stream.
        """
        if (
            layer.tp_size != self.state.comm.world_size
            or not layer.reduce_results
            or layer.tp_group.device_group is not self.state.comm.group
        ):
            raise ValueError("Chained projections require the same TP group")
        # Matching partials let next_slot alternate without resizing live buffers.
        mine = self.mine
        if (
            like.numel() != mine.numel()
            or like.shape[-1] != mine.shape[-1]
            or like.dtype != mine.dtype
            or like.device != mine.device
        ):
            raise ValueError(
                "Chained TP partials must match in shape, dtype and device"
            )
        chunks = plan.projection_slices(like, layer.tp_size)
        tickets = self._take_tickets(chunks)

        def fill(i, region, dst):
            # The first ticket means the peer has finished reading the old
            # contents of the alternate slot. Only then can we overwrite it.
            write_rows(region, self.wait(region, tickets[i - 1][1]), dst)

        return self.state._publish(like, plan, chunks, fill)


class AsyncTp2(TpPeerPartials):
    """Each TP2 slot can publish several ranges with independent signals."""

    world_size = 2

    def __init__(self):
        super().__init__()
        self.signal = 0

    def prepare(self, like: torch.Tensor, plan: AsyncTpPlan, stream: torch.cuda.Stream):
        """Bind send and wait to this projection. Only publication points signal."""
        dim = like.shape[-1]
        mine, peer, peer_recv = self.next_slot(like.numel(), like.dtype)
        mine = mine.view(-1, dim)
        peer = peer.view(-1, dim)
        publish_stream = stream
        if peer_recv is not None:
            peer_recv = peer_recv.view(-1, dim)
            publish_stream = self.copy_stream

        def send(rows: slice, notify: bool) -> int | None:
            if peer_recv is not None:
                publish_stream.wait_event(stream.record_event())
                with torch.cuda.stream(publish_stream):
                    peer_recv[rows].copy_(mine[rows], non_blocking=True)
            if notify:
                self.signal += 1
                self.memops.write(publish_stream, self.peer_flag, self.signal)
                return self.signal
            return None

        # consume_into prepares the next slot before it finishes reading this one.
        def wait(rows: slice, ticket: int) -> PartialSum:
            self.memops.wait(stream, self.flag, ticket)
            return PartialSum(mine[rows], peer[rows])

        # Pull needs the peer's source buffer until the last read.
        return mine, send, wait, self.pushed


class AsyncTp4:
    """Reduce paired shards and return each band on a second stream."""

    world_size = 4

    def __init__(self):
        self.group = self.cpu_group = None
        self.inited = False
        self.copy_stream = self.fanout = None
        self.memops = self.flags = self.tx = self.rx = None
        self.buffers = {}
        self.calls = self.signal = 0

    def reset(self) -> None:
        self.__init__()

    def ready(self, tp_group) -> bool:
        if (
            not envs.SGLANG_DIFFUSION_TP_PEER_PARTIALS
            or torch.compiler.is_compiling()
            or not current_platform.is_cuda()
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        if self.group is not None:
            return self.inited

        try:
            self._init(tp_group)
            ok = True
        except Exception as exc:
            logger.warning("Async TP4 initialization failed: %s", exc)
            ok = False
        # A missing signal on any rank makes the whole group unusable.
        agreed = torch.tensor([int(ok)], dtype=torch.int32, device="cuda")
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=tp_group.device_group)
        if not agreed.item():
            self.reset()
            self.group = tp_group.device_group
            return False
        self.inited = True
        return True

    def _init(self, tp_group) -> None:
        self.group = tp_group.device_group
        self.cpu_group = tp_group.cpu_group
        self.rank = dist.get_rank(group=self.group)
        devices = _member_devices(self.group, torch.cuda.current_device())
        # Only the communication order changes. Keep model weights and IPC
        # handles indexed by the original TP rank.
        owners = [(0, 2, 1, 3)]
        if self.rank == 0:
            # Always broadcast a common order, even if NVML is unavailable.
            try:
                owners[0] = _tp4_shard_ranks(devices)
            except Exception as exc:
                logger.warning("Using rank order for Async TP4: %s", exc)
        dist.broadcast_object_list(owners, group=self.cpu_group, group_src=0)
        self.shard_ranks = owners[0]
        self.shard = self.shard_ranks.index(self.rank)
        self.local_peer = self.shard_ranks[self.shard ^ 2]
        self.remote_peer = self.shard_ranks[self.shard ^ 1]
        self._init_peer_access(devices)
        self.tx = [f[self.rank].data_ptr() for f in self.flags]
        self.rx = [f.data_ptr() for f in self.flags[self.rank]]
        self._probe_signals()

    def _all_peers_ready(self, local_ok: bool) -> bool:
        # A CUDA allocation may have failed on one of the ranks.
        ok = torch.tensor([int(local_ok)], device="cpu")
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=self.cpu_group)
        return bool(ok.item())

    def _init_peer_access(self, devices: list[int]) -> None:
        import ctypes

        dev = devices[self.rank]
        try:
            self.memops = _StreamMemOps()
            cudart = ctypes.CDLL("libcudart.so")
            for rank, peer in enumerate(devices):
                if rank == self.rank:
                    continue
                if not torch.cuda.can_device_access_peer(dev, peer):
                    raise _Unsupported(f"CUDA device {dev} cannot access peer {peer}")
                cudart.cudaDeviceEnablePeerAccess(peer, 0)
            # Worker bootstrap may have already enabled peer access.
            cudart.cudaGetLastError()
            self.copy_stream = torch.cuda.Stream(priority=-1)
            self.fanout = torch.cuda.Stream(priority=-1)
            # One cache line per writer. Finish zeroing before any peer writes.
            flags = ipc_shareable_zeros(4, 32, dtype=torch.int32)
            torch.cuda.current_stream().synchronize()
        except Exception as exc:
            logger.warning("Async TP4 peer setup failed on rank %d: %s", self.rank, exc)
            flags = None
        if not self._all_peers_ready(flags is not None):
            raise _Unsupported("a peer failed to initialize Async TP4 IPC")
        self.flags = self._share_buffer(flags)

    def _probe_signals(self) -> None:
        # Words 0..2 are live counters. Probe every writer using the spare
        # fourth word so the first real ticket still starts at one.
        stream = torch.cuda.current_stream()
        for rank, flags in enumerate(self.flags):
            if rank != self.rank:
                self.memops.write(stream, flags[self.rank, 3], 1)
        expected = [1] * 4
        expected[self.rank] = 0
        deadline = time.monotonic() + _PEER_SIGNAL_TIMEOUT_S
        while self.flags[self.rank][:, 3].tolist() != expected:
            if time.monotonic() >= deadline:
                raise _Unsupported("an Async TP4 peer write never arrived")
            time.sleep(0.001)

    def _share_buffer(self, shared: torch.Tensor) -> list[torch.Tensor]:
        """Map TP4 buffers in TP rank order, independent of the reduction tree."""
        from torch.multiprocessing.reductions import reduce_tensor

        # Each importer needs its own reference. Always exchange handles,
        # including missing ones, so peers can release successful exports.
        peers = [rank for rank in range(4) if rank != self.rank]
        outgoing = [None] * 4
        error = None
        for rank in peers:
            try:
                outgoing[rank] = reduce_tensor(shared)
            except Exception as exc:
                error = exc
        handles = [None] * 4
        dist.all_gather_object(handles, outgoing, group=self.cpu_group)
        buffers = [None] * 4
        buffers[self.rank] = shared
        dev = torch.cuda.current_device()
        for rank in peers:
            handle = handles[rank][self.rank]
            try:
                if handle is None:
                    raise _Unsupported(f"rank {rank} failed to export its TP4 buffer")
                rebuild, args = handle
                # rebuild_cuda_tensor takes storage_device at position 6.
                buffers[rank] = rebuild(*args[:6], dev, *args[7:])
            except Exception as exc:
                error = exc
        # No peer may start waiting on signals from a failed importer.
        if not self._all_peers_ready(error is None):
            if error is not None:
                raise error
            raise _Unsupported("a peer failed to map Async TP4 buffers")
        return buffers

    def _next_slot(self, like):
        # The second half holds pair sums. Different bands may be at
        # different stages of the reduction, with no shared scratch.
        n = 2 * like.numel()
        buffers = self.buffers.get(like.dtype)
        if buffers is not None and buffers[0].shape[1] < n:
            torch.cuda.synchronize()
            del self.buffers[like.dtype]
            buffers = None
            # Collect only after every rank has closed the old mappings.
            dist.barrier(group=self.group)
            torch.cuda.ipc_collect()
        if buffers is None:
            # Avoid exporting IPC references if another rank ran out of memory.
            error = None
            try:
                shared = ipc_shareable_zeros(2, n, dtype=like.dtype)
            except Exception as exc:
                error = exc
            if not self._all_peers_ready(error is None):
                if error is not None:
                    raise error
                raise _Unsupported("a peer failed to allocate Async TP4 buffers")
            buffers = self._share_buffer(shared)
            self.buffers[like.dtype] = buffers
        self.calls += 1
        return [x[self.calls & 1] for x in buffers]

    def prepare(self, like: torch.Tensor, plan: AsyncTpPlan, stream: torch.cuda.Stream):
        """Reduce every band, recording a completion event only at publication."""
        slot = self._next_slot(like)
        n = like.numel()
        mine = slot[self.rank][:n].view(-1, like.shape[-1])
        packed = None
        output = mine
        if plan.transform_shard is not None:
            # Only half the scratch holds sums. The rest is the byte output.
            packed = [s[n + n // 2 : 2 * n].view(torch.uint8) for s in slot]
            output = packed[self.rank].view_as(mine)

        def send(rows: slice, notify: bool) -> torch.cuda.Event | None:
            self._reduce_band(slot, mine, rows, packed, plan.transform_shard, stream)
            return self.fanout.record_event() if notify else None

        def wait(rows: slice, ticket: torch.cuda.Event) -> torch.Tensor:
            stream.wait_event(ticket)
            return output[rows]

        return mine, send, wait, True

    def _reduce_band(self, slot, mine, rows, packed, transform, stream):
        # Pair members own complementary halves. Each reads its partner's
        # partials and sends pair sums to the corresponding rank across pairs.
        rank = self.rank
        local, remote = self.local_peer, self.remote_peer
        width = mine.shape[1]
        offset = rows.start * width
        half = (rows.stop - rows.start) * width // 2
        first = offset + (self.shard // 2) * half
        x = slot[rank][first : first + half]
        y = slot[local][first : first + half]
        scratch = mine.numel() + (offset if packed is None else offset // 2)
        sums = slot[rank][scratch:]
        peer_sums = slot[remote][scratch:]

        push, fan = self.copy_stream, self.fanout
        write, wait = self.memops.write, self.memops.wait
        self.signal += 1
        ticket = self.signal
        push.wait_stream(stream)
        write(push, self.tx[local], ticket)
        if offset == 0:
            # The remote peer must release the old slot before we write.
            write(push, self.tx[remote] + 4, ticket)
            wait(push, self.rx[remote] + 4, ticket)
        wait(push, self.rx[local], ticket)
        with torch.cuda.stream(push):
            if packed is None:
                pair_reduce(x, y, sums, peer_sums[half:], half)
            else:
                # Only the nonlocal quarter crosses pairs.
                quarter = half // 2
                lo, hi = sums, peer_sums[quarter:]
                if self.shard % 2:
                    lo, hi = hi, lo
                pair_reduce_scatter(x, y, lo, hi, quarter)
        write(push, self.tx[remote], ticket)

        # The next push need not wait for this band's return traffic.
        fan.wait_stream(push)
        wait(fan, self.rx[remote], ticket)
        with torch.cuda.stream(fan):
            if packed is None:
                # Sum locally at full grid size. Let the copy engine return
                # the result while the push stream runs the next pair sum.
                torch.add(sums[:half], sums[half : 2 * half], out=x)
                y.copy_(x, non_blocking=True)
            else:
                self._gather_bytes(packed, sums, first, quarter, width, transform)
        write(fan, self.tx[local] + 4, ticket)
        wait(fan, self.rx[local] + 4, ticket)

    def _gather_bytes(self, packed, sums, first, quarter, width, transform):
        """Send the transformed quarter to both neighbors, then forward the
        other pair's quarter so that every rank gets all four ranges.
        """
        rank = self.rank
        local, remote = self.local_peer, self.remote_peer
        own = first + (self.shard % 2) * quarter
        other = first + (1 - self.shard % 2) * quarter
        reduced = (sums[:quarter] + sums[quarter : 2 * quarter]).view(-1, width)
        region = slice(own // width, (own + quarter) // width)
        data = transform(region, reduced)
        if (
            data.dtype != torch.uint8
            or data.shape != reduced.shape
            or not data.is_contiguous()
            or data.device != reduced.device
        ):
            raise ValueError(
                "TP4 transform must return contiguous bytes matching the shard"
            )
        push_shard_to_peers(
            data, packed[rank][own:], packed[remote][own:], packed[local][own:], quarter
        )
        self.memops.write(self.fanout, self.tx[remote] + 8, self.signal)
        self.memops.wait(self.fanout, self.rx[remote] + 8, self.signal)
        packed[local][other : other + quarter].copy_(
            packed[rank][other : other + quarter], non_blocking=True
        )


class AsyncTp:
    """Schedule row production, publication and consumption across projections."""

    def __init__(self):
        self.comm: AsyncTp2 | AsyncTp4 = AsyncTp2()
        self.compute_stream = None
        self.pending: AsyncTpPlan | PendingPartials | None = None

    @property
    def copy_stream(self) -> torch.cuda.Stream | None:
        return self.comm.copy_stream

    def reset(self) -> None:
        # The final consumer has joined both TP4 streams. Finish the reads
        # before releasing the old group's IPC mappings.
        if (
            self.comm.world_size == 4
            and self.compute_stream is not None
            and self.pending is None
        ):
            self.compute_stream.synchronize()
        self.comm.reset()
        self.compute_stream = None
        self.pending = None

    def ready(self, tp_group) -> bool:
        if self.pending is not None:
            raise RuntimeError("Consume pending TP partials before another projection")
        if tp_group.world_size not in (2, 4):
            return False
        if self.comm.group is not None and self.comm.group is not tp_group.device_group:
            self.reset()
        if self.comm.world_size != tp_group.world_size:
            self.comm = AsyncTp4() if tp_group.world_size == 4 else AsyncTp2()
        return self.comm.ready(tp_group)

    def submit(
        self,
        layer,
        hidden: torch.Tensor,
        like: torch.Tensor,
        *,
        plan: AsyncTpPlan,
        write_rows: Callable[[torch.Tensor, torch.Tensor], None],
    ) -> _Output | PendingPartials | None:
        """Stage a rank-agreed plan, or return None before acquiring a slot.

        Consume all rows on the issuing stream before the next submission.
        Whole results also alias the slot and follow this lifetime.
        """
        if (
            layer.tp_size != layer.tp_group.world_size
            or not layer.reduce_results
            or like.numel() == 0
            or (layer.tp_size == 4 and like.shape[-1] % 2 != 0)
            or not self.ready(layer.tp_group)
        ):
            return None
        rows = hidden.reshape(-1, hidden.shape[-1])
        if len(rows) != like.numel() // like.shape[-1]:
            raise ValueError("TP input and output row counts differ")
        chunks = plan.projection_slices(like, layer.tp_size)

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
    ) -> _Output | PendingPartials:
        # Once slot acquisition starts, a peer may already be in a collective.
        # Leave the submission pending on error so the worker cannot retry it.
        self.pending = plan
        mine, send, wait, can_chain = self.comm.prepare(like, plan, self.compute_stream)
        tickets = []
        for chunk, region in enumerate(chunks, 1):
            fill(chunk, region, mine[region])
            notify = chunk in plan.publish_after or chunk == len(chunks)
            ticket = send(region, notify)
            if ticket is not None:
                tickets.append((region.stop, ticket))

        if plan.publish_after:
            self.pending = PendingPartials(self, mine, tuple(tickets), wait, can_chain)
            return self.pending
        result = wait(slice(None), tickets[-1][1])
        self.pending = None
        return result


ASYNC_TP = AsyncTp()
