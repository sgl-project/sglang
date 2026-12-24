# SPDX-License-Identifier: Apache-2.0
"""One in-flight SDMA proxy message per adjacent ROCm pipeline pair."""

from __future__ import annotations

import ctypes
import functools
import logging
import os

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Two independent cache lines in uncached peer memory. A producer publishes
# ticket N after copying the payload. Its consumer returns N after unpacking.
_READY = 0
_CONSUMED = 128
_HEADER = 256
_U32 = (1 << 32) - 1
# Smaller tensors take the ordinary send: the copy would not repay its handshake.
_MIN_BYTES = 16 << 20
_HIP_MEMCPY_D2D = 3
_HIP_IPC_LAZY_PEER = 1


class _HipIpcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


@functools.cache
def _hip():
    # Bind the ROCm runtime PyTorch already loaded, never a second copy.
    lib = ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)
    ptr, word = ctypes.c_void_p, ctypes.c_uint32
    lib.hipGetLastError.argtypes = []
    lib.hipIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ptr),
        _HipIpcMemHandle,
        ctypes.c_uint,
    ]
    lib.hipIpcCloseMemHandle.argtypes = [ptr]
    lib.hipMemcpyAsync.argtypes = [ptr, ptr, ctypes.c_size_t, ctypes.c_int, ptr]
    lib.hipStreamWaitValue32.argtypes = [ptr, ptr, word, ctypes.c_uint, word]
    lib.hipStreamWriteValue32.argtypes = [ptr, ptr, word, ctypes.c_uint]
    return lib


def _check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed with HIP status {status}")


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
                handle = (channel.handle, channel.capacity)
        except Exception:
            logger.warning("Unable to allocate PP SDMA resources", exc_info=True)

        peers = [None] * size
        dist.all_gather_object(peers, handle, group=group)
        if any(h is None for h in peers) or len({h[1] for h in peers}) != 1:
            logger.warning("PP SDMA setup or buffer sizes disagree, retaining RCCL")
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
            "PP SDMA enabled on rank %s with %s MiB per message, minimum %s MiB",
            channel.rank,
            channel.capacity >> 20,
            channel.minimum >> 20,
        )
        return channel

    def __init__(self, group, device):
        from . import custom_all_reduce_ops as ops

        self.group = group
        self.device = device
        self.rank = dist.get_rank(group)
        self.capacity = envs.SGLANG_PP_SDMA_BUF_MB.get() << 20
        self.minimum = _MIN_BYTES
        if not 0 < self.minimum <= self.capacity:
            raise ValueError("PP SDMA needs 0 < minimum <= buffer size")
        self.hip = _hip()
        self.stream = torch.cuda.Stream(device=device)
        # allocate_meta_buffer zeroes the words and completes the memset before
        # exporting the allocation. Stage zero only needs the acknowledgment.
        self.buffer = ops.allocate_meta_buffer(
            _HEADER + (self.capacity if self.rank else 0)
        )
        self.handle = bytes(ops.get_meta_buffer_ipc_handle(self.buffer))
        self.peers = {}
        self.sent = self.received = 0
        self.reserved = None

    def _map(self, rank, handle):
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

    def _wait(self, queue, offset, ticket):
        # hipStreamWaitValueEq. A single outstanding message prevents skipping
        # a ticket, including on wrap from UINT32_MAX to zero.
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
        _check(
            self.hip.hipMemcpyAsync(target, source, length, _HIP_MEMCPY_D2D, queue),
            "hipMemcpyAsync",
        )

    def reserve(self, dst, sizes):
        """Offsets and ticket of the next message, before its tensors exist.

        Its receiver can then queue the wait and the work that follows it. Nothing
        else may be sent before ``send_reserved``.
        """
        if dst != self.rank + 1 or dst not in self.peers:
            return None
        offsets, length = self._place(sizes)
        if not length or length > self.capacity:
            return None
        self.reserved = offsets
        return offsets, (self.sent + 1) & _U32

    def send_reserved(self, dst, tensors, ready):
        """Send the reserved message once ``ready``; return a stream-waitable event."""
        offsets, self.reserved = self.reserved, None
        self.stream.wait_event(ready)
        return self._push(dst, list(zip(tensors, offsets, strict=True)))

    def send(self, dst, tensors):
        """Return offsets by tensor ordinal, a ticket, and a stream-waitable event."""
        if self.reserved is not None:
            raise RuntimeError("A PP SDMA message is reserved and not sent")
        if dst != self.rank + 1 or dst not in self.peers:
            return None
        ordinals = [
            ordinal
            for ordinal, tensor in enumerate(tensors)
            if tensor.device == self.device
            and tensor.nbytes >= self.minimum
            and tensor.is_contiguous()
            and not tensor.is_conj()
            and not tensor.is_neg()
        ]
        offsets, length = self._place([tensors[i].nbytes for i in ordinals])
        if not offsets or length > self.capacity:
            return None

        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        done = self._push(dst, [(tensors[i], o) for i, o in zip(ordinals, offsets)])
        return dict(zip(ordinals, offsets)), self.sent, done

    @staticmethod
    def _place(sizes):
        """Aligned offsets for one message's tensors, and its length."""
        offsets, length = [], 0
        for size in sizes:
            offsets.append(length)
            length += (size + 255) & ~255
        return offsets, length

    def _push(self, dst, placed):
        queue = self.stream.cuda_stream
        remote = self.peers[dst]
        self._wait(queue, _CONSUMED, self.sent)
        for tensor, offset in placed:
            tensor.record_stream(self.stream)
            self._copy(
                queue, remote + _HEADER + offset, tensor.data_ptr(), tensor.nbytes
            )
        self.sent = (self.sent + 1) & _U32
        self._signal(queue, remote + _READY, self.sent)
        done = self.stream.record_event()
        if self.sent == 1:
            logger.info(
                "PP SDMA rank %s queued %s tensors for rank %s",
                self.rank,
                len(placed),
                dst,
            )
        return done

    def receive(self, src, entries):
        """Unpack one message on the scheduler's current communication stream."""
        ticket = (self.received + 1) & _U32
        if src != self.rank - 1 or src not in self.peers:
            raise RuntimeError(f"Unexpected PP SDMA sender {src}")
        for tensor, seq, offset in entries:
            if (
                seq != ticket
                or tensor.device != self.device
                or offset < 0
                or offset + tensor.nbytes > self.capacity
            ):
                raise RuntimeError("Inconsistent PP SDMA message metadata")
        queue = torch.cuda.current_stream(self.device).cuda_stream
        self._wait(queue, _READY, ticket)
        for tensor, _, offset in entries:
            self._copy(
                queue,
                tensor.data_ptr(),
                self.buffer.data_ptr() + _HEADER + offset,
                tensor.nbytes,
            )
        self._signal(queue, self.peers[src] + _CONSUMED, ticket)
        self.received = ticket
