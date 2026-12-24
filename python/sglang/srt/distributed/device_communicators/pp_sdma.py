# SPDX-License-Identifier: Apache-2.0
"""SDMA proxy messages between adjacent ROCm pipeline stages."""

from __future__ import annotations

import ctypes
import logging
from collections import deque

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Separate cache lines per slot in uncached peer memory. READY and AUX_READY
# are written by the previous stage, CONSUMED by the following stage.
_READY = 0
_CONSUMED = 128
_AUX_READY = 256
_HEADER = 512
_U32 = (1 << 32) - 1


def _check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed with HIP status {status}")


class _Sample:
    """Local, ordered HIP events. Never wait on a sample in the hot path."""

    def __init__(self, direction, rank, ticket, slot, length, aux_bytes):
        self.info = (direction, rank, ticket, slot, length, aux_bytes)
        self.events = []

    def mark(self, name, stream):
        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        self.events.append((name, event))

    def report_if_ready(self):
        if not self.events[-1][1].query():
            return False
        intervals = " ".join(
            f"{name}_ms={start.elapsed_time(end):.3f}"
            for (_, start), (name, end) in zip(self.events, self.events[1:])
        )
        logger.info(
            "PP_SDMA_TIMING op=%s rank=%s ticket=%s slot=%s bytes=%s aux_bytes=%s %s",
            *self.info,
            intervals,
        )
        return True


class PipelineSDMA:
    """Use the existing SGLang HIP IPC bindings and uncached allocator."""

    @classmethod
    def create(cls, group, device):
        """Agree on availability before any rank starts sending proxy data."""
        size = dist.get_world_size(group)
        channel = handle = None
        try:
            with torch.cuda.device(device):
                channel = cls(group, device)
                handle = (
                    channel.handle,
                    channel.capacity,
                    channel.minimum,
                    channel.slots,
                    channel.split_ready,
                    channel.timing,
                )
        except Exception:
            logger.warning("Unable to allocate PP SDMA resources", exc_info=True)

        peers = [None] * size
        dist.all_gather_object(peers, handle, group=group)
        if any(h is None for h in peers) or len({h[1:] for h in peers}) != 1:
            logger.warning("PP SDMA setup or settings disagree, retaining RCCL")
            return None

        ready = torch.ones(1, dtype=torch.int32, device="cpu")
        try:
            with torch.cuda.device(device):
                for neighbor in (channel.rank - 1, channel.rank + 1):
                    if 0 <= neighbor < size:
                        channel._map(neighbor, peers[neighbor][0])
        except Exception:
            channel.hip.hipGetLastError()
            logger.warning("PP SDMA IPC mapping failed", exc_info=True)
            ready.zero_()
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group)
        if not ready.item():
            channel.close()
            logger.warning("PP SDMA unavailable between stages, retaining RCCL")
            return None
        logger.info(
            "PP SDMA enabled on rank %s with %s MiB per message, minimum %s MiB, "
            "slots=%s split_ready=%s timing=%s",
            channel.rank,
            channel.capacity >> 20,
            channel.minimum >> 20,
            channel.slots,
            channel.split_ready,
            channel.timing,
        )
        return channel

    def __init__(self, group, device):
        from . import custom_all_reduce_ops as ops
        from .xgmi_transfer_engine import _hip

        self.group = group
        self.device = device
        self.rank = dist.get_rank(group)
        self.capacity = envs.SGLANG_PP_SDMA_BUF_MB.get() << 20
        self.minimum = envs.SGLANG_PP_SDMA_MIN_MB.get() << 20
        self.slots = envs.SGLANG_PP_SDMA_SLOTS.get()
        self.split_ready = envs.SGLANG_PP_SDMA_SPLIT_READY.get()
        self.timing = envs.SGLANG_PP_SDMA_TIMING.get()
        self._pending = deque()
        if self.slots not in (1, 3):
            raise ValueError("PP SDMA supports either one or three slots")
        if not 0 < self.minimum <= self.capacity:
            raise ValueError("PP SDMA needs 0 < minimum <= buffer size")
        self.hip = _hip()
        ptr, word = ctypes.c_void_p, ctypes.c_uint32
        args = [ptr, ptr, word, ctypes.c_uint]
        self.hip.hipStreamWaitValue32.argtypes = [*args, word]
        self.hip.hipStreamWriteValue32.argtypes = args
        self.stream = torch.cuda.Stream(device=device)
        self.aux_stream = (
            torch.cuda.Stream(device=device) if self.rank and self.split_ready else None
        )
        # allocate_meta_buffer zeroes the words and completes the memset before
        # exporting the allocation. Stage zero only needs the acknowledgment.
        self.buffer = ops.allocate_meta_buffer(
            self.slots * (_HEADER + (self.capacity if self.rank else 0))
        )
        self.handle = bytes(ops.get_meta_buffer_ipc_handle(self.buffer))
        self.peers = {}
        # Keep unbounded message ordinals. A wrapped uint32 ticket modulo
        # three would select the wrong slot because 2**32 % 3 != 0.
        self.sent = self.received = 0

    def _drain_samples(self):
        while self._pending and self._pending[0].report_if_ready():
            self._pending.popleft()

    def _sample(self, direction, count, stream, length, aux_bytes):
        self._drain_samples()
        if count % 32 or len(self._pending) >= 8:
            return None
        sample = _Sample(
            direction,
            self.rank,
            (count + 1) & _U32,
            count % self.slots,
            length,
            aux_bytes,
        )
        sample.mark("start", stream)
        self._pending.append(sample)
        return sample

    def _map(self, rank, handle):
        from .xgmi_transfer_engine import _HIP_IPC_LAZY_PEER, _HipIpcMemHandle

        address = ctypes.c_void_p()
        _check(
            self.hip.hipIpcOpenMemHandle(
                ctypes.byref(address),
                _HipIpcMemHandle.from_buffer_copy(handle),
                _HIP_IPC_LAZY_PEER,
            ),
            "hipIpcOpenMemHandle",
        )
        self.peers[rank] = address.value

    def close(self):
        # All producers and consumers must retire their commands before any
        # process unmaps a peer or drops its own allocation.
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            for addr in self.peers.values():
                status = self.hip.hipIpcCloseMemHandle(addr)
                if status:
                    logger.warning("PP SDMA IPC close returned HIP status %s", status)
            self.peers.clear()
            dist.barrier(group=self.group)
            if self.timing:
                self._drain_samples()

    def _wait(self, queue, offset, ticket):
        # hipStreamWaitValueEq. At most one message per slot is outstanding,
        # including on wrap from UINT32_MAX to zero.
        _check(
            self.hip.hipStreamWaitValue32(
                queue, self.buffer.data_ptr() + offset, ticket, 1, _U32
            ),
            "hipStreamWaitValue32",
        )

    def _signal(self, queue, address, ticket):
        _check(
            self.hip.hipStreamWriteValue32(queue, address, ticket, 0),
            "hipStreamWriteValue32",
        )

    def _copy(self, queue, target, source, length):
        from .xgmi_transfer_engine import _HIP_MEMCPY_D2D

        _check(
            self.hip.hipMemcpyAsync(target, source, length, _HIP_MEMCPY_D2D, queue),
            "hipMemcpyAsync",
        )

    def send(self, dst, tensors, *, aux_ordinal=None):
        """Return offsets by tensor ordinal, a ticket, and a stream-waitable event."""
        if dst != self.rank + 1 or dst not in self.peers:
            return None
        offsets = {}
        length = 0
        for ordinal, tensor in enumerate(tensors):
            if (
                tensor.device != self.device
                or tensor.nbytes < self.minimum
                or not tensor.is_contiguous()
                or tensor.is_conj()
                or tensor.is_neg()
            ):
                continue
            offsets[ordinal] = length
            length += (tensor.nbytes + 255) & ~255
        if not offsets or length > self.capacity:
            return None

        split = self.split_ready and len(offsets) > 1 and aux_ordinal in offsets
        slot = self.sent % self.slots
        ticket = (self.sent + 1) & _U32
        previous = (ticket - self.slots) & _U32 if self.sent >= self.slots else 0
        header = slot * _HEADER
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        queue = self.stream.cuda_stream
        remote = self.peers[dst]
        payload = remote + self.slots * _HEADER + slot * self.capacity
        sample = None
        if self.timing:
            sample = self._sample(
                "send",
                self.sent,
                self.stream,
                sum(tensors[i].nbytes for i in offsets),
                tensors[aux_ordinal].nbytes if split else 0,
            )
        self._wait(queue, header + _CONSUMED, previous)
        if sample:
            sample.mark("slot_wait", self.stream)
        for ordinal, offset in offsets.items():
            if split and ordinal == aux_ordinal:
                continue
            tensor = tensors[ordinal]
            tensor.record_stream(self.stream)
            self._copy(queue, payload + offset, tensor.data_ptr(), tensor.nbytes)
        self._signal(queue, remote + header + _READY, ticket)
        if sample:
            sample.mark("main_ready", self.stream)
        if split:
            tensor = tensors[aux_ordinal]
            tensor.record_stream(self.stream)
            self._copy(
                queue, payload + offsets[aux_ordinal], tensor.data_ptr(), tensor.nbytes
            )
        if self.split_ready:
            # Advance this word on *every* use, even without auxiliary data.
            # Otherwise a stale ticket can spuriously match after uint32 wrap.
            self._signal(queue, remote + header + _AUX_READY, ticket)
            if sample:
                sample.mark("aux_ready", self.stream)
        done = self.stream.record_event()
        self.sent += 1
        if self.sent == 1:
            logger.info(
                "PP SDMA rank %s queued %s tensors (%s bytes) for rank %s",
                self.rank,
                len(offsets),
                length,
                dst,
            )
        return offsets, ticket, done

    def receive(self, src, entries, *, aux_index=None):
        """Return an event to wait on before reading split draft features."""
        ticket = (self.received + 1) & _U32
        if src != self.rank - 1 or src not in self.peers:
            raise RuntimeError(f"Unexpected PP SDMA sender {src}")
        if not entries or (aux_index is not None and not 0 <= aux_index < len(entries)):
            raise RuntimeError("Invalid PP SDMA entry list or auxiliary index")
        for tensor, seq, offset in entries:
            if (
                seq != ticket
                or tensor.device != self.device
                or offset < 0
                or offset + tensor.nbytes > self.capacity
            ):
                raise RuntimeError("Inconsistent PP SDMA message metadata")
        split = self.split_ready and len(entries) > 1 and aux_index is not None
        slot = self.received % self.slots
        header = slot * _HEADER
        payload = self.buffer.data_ptr() + self.slots * _HEADER + slot * self.capacity
        current = torch.cuda.current_stream(self.device)
        queue = current.cuda_stream
        sample = None
        if self.timing:
            sample = self._sample(
                "recv",
                self.received,
                current,
                sum(t.nbytes for t, _, _ in entries),
                entries[aux_index][0].nbytes if split else 0,
            )
        self._wait(queue, header + _READY, ticket)
        if sample:
            sample.mark("ready_wait", current)
        for index, (tensor, _, offset) in enumerate(entries):
            if split and index == aux_index:
                continue
            self._copy(queue, tensor.data_ptr(), payload + offset, tensor.nbytes)
        if sample:
            sample.mark("main_copy", current)
        if split:
            # Join only on the auxiliary stream. The scheduler can start
            # computing on the main tensors as soon as their reads finish.
            aux = self.aux_stream
            aux.wait_stream(current)
            queue = aux.cuda_stream
            self._wait(queue, header + _AUX_READY, ticket)
            if sample:
                sample.mark("aux_wait", aux)
            tensor, _, offset = entries[aux_index]
            tensor.record_stream(aux)
            self._copy(queue, tensor.data_ptr(), payload + offset, tensor.nbytes)
            if sample:
                sample.mark("aux_copy", aux)
        self._signal(queue, self.peers[src] + header + _CONSUMED, ticket)
        self.received += 1
        return self.aux_stream.record_event() if split else None
