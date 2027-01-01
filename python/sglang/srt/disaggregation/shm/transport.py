"""Copy packed local bytes to a registered host staging area (RFC #46455)."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace

import numpy as np
import torch

from sglang.srt.disaggregation.shm.ring import SLOT_BYTES, SLOTS, Ring
from sglang.srt.disaggregation.transport.base import (
    BufferKey,
    Handle,
    RemoteBuffers,
    Result,
    Status,
    Transport,
)


class Key(BufferKey):
    def __init__(self, index: int):
        self._index = index

    def __hash__(self):
        return hash(self._index)

    def __eq__(self, other):
        return isinstance(other, Key) and self._index == other._index


PACKED = Key(0)
STAGING = Key(1)


def byte_view(ptr: int, length: int, device: int) -> torch.Tensor:
    """Borrow a registration. The caller keeps it alive until deregistration."""
    if length <= 0 or ptr <= 0:
        raise ValueError("Invalid SHM buffer extent")
    if device == -1:
        return torch.frombuffer(
            (ctypes.c_ubyte * length).from_address(ptr), dtype=torch.uint8
        )
    interface = dict(shape=(length,), typestr="|u1", data=(ptr, False), version=3)
    view = torch.as_tensor(
        SimpleNamespace(__cuda_array_interface__=interface), device=f"cuda:{device}"
    )
    if view.data_ptr() != ptr:
        raise ValueError("Expected a local CUDA registration")
    return view


class Peer(RemoteBuffers):
    def __init__(self, ring: Ring):
        self.ring = ring


class ShmHandle(Handle):
    def __init__(self):
        self.result = Result(Status.PENDING)
        self.event = None


class ShmTransport(Transport):
    """The protocol owns the regions, staging credits and transfer stream."""

    def __init__(self, stream):
        self.stream = stream
        self.local = {}
        self.closed = False

    def register(self, key, ptr, length, device):
        if self.closed:
            raise RuntimeError("SHM transport is closed")
        self.local[key] = byte_view(ptr, length, device)

    def deregister(self, keys):
        for key in keys:
            self.local.pop(key, None)

    def write(
        self, remote: Peer, src: BufferKey, dst: BufferKey, ranges: np.ndarray
    ) -> ShmHandle:
        handle = ShmHandle()
        try:
            source = self.local[src]
            if (
                dst != STAGING
                or ranges.dtype != np.uint64
                or ranges.ndim != 2
                or ranges.shape[1] != 3
            ):
                raise ValueError(
                    "Expected a staging destination and uint64 (N, 3) ranges"
                )
            copies = []
            for row in ranges:
                start, offset, size = map(int, row)
                if start + size > source.numel() or offset + size > SLOTS * SLOT_BYTES:
                    raise ValueError("SHM write outside registered range")
                if size:
                    copies.append(
                        (remote.ring.view(offset, size), source.narrow(0, start, size))
                    )
            if source.is_cuda and copies:
                with torch.cuda.stream(self.stream):
                    for target, data in copies:
                        target.copy_(data, non_blocking=True)
                    handle.event = self.stream.record_event()
            else:
                for target, data in copies:
                    target.copy_(data)
                handle.result = Result(Status.DONE)
        except Exception as exc:
            handle.result = Result(Status.FAILED, reason=str(exc))
        return handle

    def status(self, handle):
        if handle.result.status is Status.PENDING:
            try:
                if handle.event.query():
                    handle.result = Result(Status.DONE)
            except RuntimeError as exc:
                handle.result = Result(Status.FAILED, reason=str(exc))
        return handle.result

    def close(self):
        self.local.clear()
        self.closed = True
