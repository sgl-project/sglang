# Vendored from facebookexperimental/triton third_party/tlx/ops/kernels/collectives/_hip_ipc.py at 6f4f919e0 (MIT); see kernels/README.md.
"""HIP IPC allocation and mapping ownership shared by gfx950 collectives.

Layouts, handle exchange and collective synchronization belong to each operation. Callers must stop all peer
users before releasing mappings and allocations, including on a partially completed setup.
"""
from __future__ import annotations

import ctypes

import torch

_HIP_DEVICE_MALLOC_UNCACHED = 3
_HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 1


def _hip():
    with open("/proc/self/maps") as maps:
        path = next((line.split()[-1] for line in maps if "libamdhip64.so" in line), None)
    if path is None:
        raise RuntimeError("tlx.ops HIP IPC needs the HIP runtime loaded")
    return ctypes.CDLL(path)


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


def _check(status, what):
    if status != 0:
        raise RuntimeError(f"tlx.ops HIP IPC: {what} failed with HIP error {status}")


class HipIpcWorkspace:
    """Own raw HIP allocations and peer mappings, not tensors or process-group collectives."""

    def __init__(self, device, rank, hip=None):
        self.device = device
        self.rank = rank
        self._hip = _hip() if hip is None else hip
        self._owned, self._opened = [], []
        self._closed = False

    def _allocation_base(self, ptr):
        """(base, offset) of the HIP allocation holding ``ptr``: IPC handles name whole allocations."""
        base, size = ctypes.c_void_p(), ctypes.c_size_t()
        _check(self._hip.hipMemGetAddressRange(ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(ptr)),
               "hipMemGetAddressRange")
        return base.value, ptr - base.value

    def _uncached_alloc(self, nbytes):
        ptr = ctypes.c_void_p()
        _check(
            self._hip.hipExtMallocWithFlags(ctypes.byref(ptr), ctypes.c_size_t(nbytes),
                                            ctypes.c_uint(_HIP_DEVICE_MALLOC_UNCACHED)), "hipExtMallocWithFlags")
        self._owned.append(ptr.value)
        _check(self._hip.hipMemset(ptr, 0, ctypes.c_size_t(nbytes)), "hipMemset")
        return ptr.value

    def _uncached_local(self, nbytes):
        return torch.tensor([self._uncached_alloc(nbytes)], device=self.device, dtype=torch.int64)

    def _ipc_handle(self, ptr):
        handle = _IpcHandle()
        _check(self._hip.hipIpcGetMemHandle(ctypes.byref(handle), ctypes.c_void_p(ptr)), "hipIpcGetMemHandle")
        return bytes(handle)

    def _open_peers(self, ptr, handles, offsets=None):
        offsets = offsets or [0] * len(handles)
        ptrs = []
        for peer, raw in enumerate(handles):
            if peer == self.rank:
                ptrs.append(ptr + offsets[peer])
                continue
            mapped = ctypes.c_void_p()
            _check(
                self._hip.hipIpcOpenMemHandle(ctypes.byref(mapped), _IpcHandle.from_buffer_copy(raw),
                                              ctypes.c_uint(_HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)),
                "hipIpcOpenMemHandle")
            self._opened.append(mapped.value)
            ptrs.append(mapped.value + offsets[peer])
        return torch.tensor(ptrs, device=self.device, dtype=torch.int64)

    def _free(self):
        torch.cuda.synchronize(self.device)
        for ptr in self._opened:
            self._hip.hipIpcCloseMemHandle(ctypes.c_void_p(ptr))
        for ptr in self._owned:
            self._hip.hipFree(ctypes.c_void_p(ptr))
        self._opened, self._owned = [], []
        self._closed = True
