"""Decode owns the mapping. Writers borrow a slot until Decode consumes it."""

from __future__ import annotations

import ctypes
import fcntl
import mmap
import os
import re
import secrets
import stat
import struct
import time
from contextlib import contextmanager
from multiprocessing.util import Finalize
from pathlib import Path

import torch

# The first page contains only CPU metadata. A ticket identifies one use of
# one slot, even across reuse of a room or a late duplicate notification.
_ENTRY = struct.Struct("<16sBd")
_FREE, _WRITING, _READY, _READING = range(4)
SLOTS = 4
SLOT_BYTES = 16 << 20
_HEADER = mmap.PAGESIZE


def _bind_local(ptr: int, size: int, device: int) -> None:
    """Best effort before first touch. CUDA ordinals can be remapped."""
    try:
        props = torch.cuda.get_device_properties(device)
        pci = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        node = int(Path(f"/sys/bus/pci/devices/{pci}/numa_node").read_text())
        if 0 <= node < 64:
            mask = ctypes.c_ulong(1 << node)
            ctypes.CDLL("libnuma.so.1").mbind(
                ctypes.c_void_p(ptr),
                ctypes.c_size_t(size),
                2,
                ctypes.byref(mask),
                64,
                0,
            )
    except (AttributeError, OSError, ValueError):
        pass


class Ring:
    """One mapping per Decode rank, shared by all its Prefill writers.

    Each side has one worker per mapping. flock serializes only CPU ticket
    transitions across processes, never a CUDA operation or a network send.
    """

    def __init__(self, device: int | None, name: str | None = None):
        owner = name is None
        self.name = secrets.token_hex(16) if owner else name
        if not re.fullmatch("[a-f0-9]{32}", self.name):
            raise ValueError("Invalid SHM registration")
        path = Path("/dev/shm") / f"sglang-pd-{self.name}"
        size = _HEADER + SLOTS * SLOT_BYTES
        flags = os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC
        if owner:
            flags |= os.O_CREAT | os.O_EXCL
        self.fd = os.open(path, flags, 0o600)
        self._unlink = (
            Finalize(self, path.unlink, kwargs={"missing_ok": True}, exitpriority=10)
            if owner
            else None
        )
        self.mapping = None
        self.pinned = False
        try:
            if owner:
                # Establish the extent without allocating tmpfs pages yet.
                os.ftruncate(self.fd, size)
            info = os.fstat(self.fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
                or info.st_size != size
                or info.st_nlink != 1
            ):
                raise ValueError("Incompatible SHM segment")
            self.mapping = mmap.mmap(self.fd, size)
            self.ptr = (
                ctypes.addressof(ctypes.c_char.from_buffer(self.mapping)) + _HEADER
            )
            if owner:
                if device is not None:
                    _bind_local(self.ptr, SLOTS * SLOT_BYTES, device)
                # tmpfs allocates pages during fallocate. Set policy first,
                # then surface ENOSPC before touching or registering pages.
                os.posix_fallocate(self.fd, 0, size)
            if device is not None:
                torch.cuda.check_error(
                    torch.cuda.cudart().cudaHostRegister(
                        self.ptr, SLOTS * SLOT_BYTES, 1
                    )
                )
                self.pinned = True
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.fd is None:
            return
        if self._unlink:
            self._unlink()
        if self.pinned:
            torch.cuda.check_error(torch.cuda.cudart().cudaHostUnregister(self.ptr))
            self.pinned = False
        if self.mapping is not None:
            self.mapping.close()
        os.close(self.fd)
        self.fd = None

    def __del__(self):
        # Re-registration replaces a peer, but a queued transfer can still
        # hold the old mapping until its last reference goes away.
        if getattr(self, "fd", None) is not None:
            self.close()

    @contextmanager
    def _locked(self):
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)

    def acquire(self, timeout: float, cancelled) -> tuple[int, bytes]:
        deadline = time.monotonic() + timeout
        ticket = secrets.token_bytes(16)
        while not cancelled():
            now = time.monotonic()
            with self._locked():
                for slot in range(SLOTS):
                    offset = slot * _ENTRY.size
                    _, state, expiry = _ENTRY.unpack_from(self.mapping, offset)
                    # Only an unclaimed READY notification can expire. No
                    # producer DMA or consumer read can touch it in this state.
                    if state == _FREE or (state == _READY and now > expiry):
                        _ENTRY.pack_into(self.mapping, offset, ticket, _WRITING, 0)
                        return slot, ticket
            if now >= deadline:
                raise TimeoutError("SHM staging slots exhausted")
            time.sleep(0.001)
        raise InterruptedError("SHM transfer cancelled")

    def _transition(self, slot, ticket, before, after, expiry=0):
        if not 0 <= slot < SLOTS:
            raise ValueError("Invalid SHM slot")
        offset = slot * _ENTRY.size
        with self._locked():
            current, state, _ = _ENTRY.unpack_from(self.mapping, offset)
            if current != ticket or state != before:
                raise ValueError("Stale or duplicated SHM ticket")
            _ENTRY.pack_into(self.mapping, offset, ticket, after, expiry)

    def publish(self, slot, ticket, timeout):
        self._transition(slot, ticket, _WRITING, _READY, time.monotonic() + timeout)

    def cancel_unpublished(self, slot, ticket):
        self._transition(slot, ticket, _WRITING, _FREE)

    @contextmanager
    def consume(self, slot, ticket):
        self._transition(slot, ticket, _READY, _READING)
        yield
        # A failed stream sync leaves the slot quarantined.
        self._transition(slot, ticket, _READING, _FREE)

    def discard(self, slot, ticket):
        self._transition(slot, ticket, _READY, _FREE)

    def view(self, offset: int, length: int):
        if offset < 0 or length <= 0 or offset + length > SLOTS * SLOT_BYTES:
            raise ValueError("SHM range outside staging buffer")
        return torch.frombuffer(
            self.mapping, dtype=torch.uint8, offset=_HEADER + offset, count=length
        )
