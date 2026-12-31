# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A process's export epoch: the word a reader checks after its data reads, to know that no memory
it read was returned and reused in between.

The process owns one aligned 8-byte host word for its whole life: pinned, registered with every NIC agent it exports
through, and inside its exported host segment for copy-engine readers. Where that memory comes from is the owner's (an
adapter's or a host daemon's); this module sets, bumps and reads the word in native code (``_epoch.c``, built by
``native``), because the bump must complete its store before the release that follows it, which a Python assignment does
not.

``ExportIdentity()`` draws what a process announces once: ``source_process`` (16 random bytes, the physical process;
a participant's name or boot is not one) and the word's first value, random below 2^63 so that it never wraps.
"""

import ctypes
import os
import threading
from typing import Optional

from .native import built

__all__ = ["EpochWord", "ExportIdentity", "build_lib"]

_LOCK = threading.Lock()
_LIB = None


def build_lib():
    """The native helper (``_epoch.c``), built once per source version and loaded. Raises why not (no C compiler, an
    unwritable build directory without a build of this version, an architecture without a barrier)."""
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        # PyDLL: each call is a few atomic stores or loads, so it keeps the interpreter lock (a CDLL call gives it
        # up, and a busy thread can then hold the caller for a whole switch interval)
        lib = ctypes.PyDLL(built(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_epoch.c"), "atrium_epoch"))
        lib.atrium_epoch_bump.restype = ctypes.c_int
        lib.atrium_epoch_bump.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        lib.atrium_epoch_store.restype = None
        lib.atrium_epoch_store.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.atrium_hold_advance.restype = ctypes.c_uint64
        lib.atrium_hold_advance.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64]
        lib.atrium_epoch_read.restype = ctypes.c_uint64
        lib.atrium_epoch_read.argtypes = [ctypes.c_void_p]
        lib.atrium_gens_store.restype = None
        lib.atrium_gens_store.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        _LIB = lib
        return lib


class ExportIdentity:
    """What a process announces about its exports, drawn once: ``source_process`` and the word's first value."""

    __slots__ = ("source_process", "first")

    def __init__(self, source_process: Optional[bytes] = None, first: Optional[int] = None):
        self.source_process = bytes(source_process) if source_process is not None else os.urandom(16)
        self.first = int(first) if first is not None else int.from_bytes(os.urandom(8), "little") >> 1
        if len(self.source_process) != 16 or not 0 <= self.first < 1 << 63:
            raise ValueError("an export identity is 16 bytes and a first value below 2^63")


class EpochWord:
    """The process's export epoch word at ``address`` (8-byte aligned host memory the caller owns and keeps for the
    process's life). ``start(identity)`` sets its first value before anything exports it; ``bump()`` before every
    release a reader may not have finished with; ``value`` is what the process reports."""

    def __init__(self, address: int):
        if not address or address % 8:
            raise ValueError(f"the export epoch word needs an 8-byte aligned address, not {address:#x}")
        self.address = int(address)
        self._lib = build_lib()

    def start(self, identity: ExportIdentity) -> None:
        self._lib.atrium_epoch_store(self.address, identity.first)

    def bump(self) -> int:
        """Increment the word, the store completed; the new value. OverflowError at the end of its range (the process
        then retires its exports: it can no longer invalidate them)."""
        out = ctypes.c_uint64()
        if self._lib.atrium_epoch_bump(self.address, ctypes.byref(out)) != 0:
            raise OverflowError("the export epoch word is at its last value")
        return int(out.value)

    @property
    def value(self) -> int:
        return int(self._lib.atrium_epoch_read(self.address))
