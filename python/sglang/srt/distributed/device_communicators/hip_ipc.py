# SPDX-License-Identifier: Apache-2.0
"""HIP IPC shared buffers: the ROCm counterpart of
``CustomAllreduce.create_shared_buffer``.

``CustomAllreduce.create_shared_buffer`` hands Python a list of peer device
pointers, which is what a Triton/Gluon collective needs in order to address
other ranks' memory directly. It is CUDA-only: it goes through
``CudaRTLibrary``, which loads ``libcudart``.

On ROCm the existing collectives keep their peer pointers inside C++
(``quick_all_reduce`` exchanges handles via ``ops.qr_{get,open}_handles``; the
HIP branch of ``custom_all_reduce`` opens them inside ``init_custom_ar``), so
there is no in-tree way for a Python-level kernel to obtain them. This module
fills that gap with the same API shape as the CUDA path.

Pointers are raw ``hipMalloc`` allocations, not torch tensors, so they are
stable for the process lifetime and are never moved by the caching allocator —
a requirement for CUDA-graph capture, where the peer pointer table is baked
into the captured launch.
"""

from __future__ import annotations

import ctypes
import logging
from functools import lru_cache
from typing import List, Optional

import torch.distributed as dist
from torch.distributed import ProcessGroup

logger = logging.getLogger(__name__)

# sizeof(hipIpcMemHandle_t); matches CUDA's cudaIpcMemHandle_t.
_HANDLE_BYTES = 64
# hipIpcMemLazyEnablePeerAccess
_LAZY_ENABLE_PEER_ACCESS = 1
# Sentinel written by hipMemGetAddressRange on builds where the query is broken.
_SIZE_T_MAX = (1 << 64) - 1


class HipIpcMemHandle(ctypes.Structure):
    # c_ubyte, not c_char: a c_char array is treated as a NUL-terminated string
    # by ctypes, so both reading and assigning would truncate the 64-byte handle
    # at its first zero byte.
    _fields_ = [("reserved", ctypes.c_ubyte * _HANDLE_BYTES)]


class HipRTLibrary:
    """Minimal ctypes binding for the HIP runtime calls we need."""

    _instance: Optional[HipRTLibrary] = None

    def __new__(cls) -> HipRTLibrary:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init_lib()
        return cls._instance

    def _init_lib(self) -> None:
        import torch  # noqa: F401  (maps torch's HIP runtime before we look)

        from sglang.srt.distributed.device_communicators.cuda_wrapper import (
            find_loaded_library,
        )

        # Bind to the HIP runtime torch already loaded. Loading one by name can
        # map a second copy (ROCm 10 torch wheels bundle their own), and a
        # second runtime does not know torch's allocations: it reports a bogus
        # address range for them and refuses to export them over IPC.
        self.lib = ctypes.CDLL(find_loaded_library("libamdhip64") or "libamdhip64.so")
        self.lib.hipMalloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
        ]
        self.lib.hipMalloc.restype = ctypes.c_int
        self.lib.hipFree.argtypes = [ctypes.c_void_p]
        self.lib.hipFree.restype = ctypes.c_int
        self.lib.hipMemset.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_size_t,
        ]
        self.lib.hipMemset.restype = ctypes.c_int
        self.lib.hipIpcGetMemHandle.argtypes = [
            ctypes.POINTER(HipIpcMemHandle),
            ctypes.c_void_p,
        ]
        self.lib.hipIpcGetMemHandle.restype = ctypes.c_int
        self.lib.hipIpcOpenMemHandle.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            HipIpcMemHandle,
            ctypes.c_uint,
        ]
        self.lib.hipIpcOpenMemHandle.restype = ctypes.c_int
        self.lib.hipIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
        self.lib.hipIpcCloseMemHandle.restype = ctypes.c_int
        self.lib.hipMemGetAddressRange.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
        ]
        self.lib.hipMemGetAddressRange.restype = ctypes.c_int

    @staticmethod
    def _check(status: int, op: str) -> None:
        if status != 0:
            raise RuntimeError(f"{op} failed with HIP status {status}")

    def malloc(self, size_in_bytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        self._check(self.lib.hipMalloc(ctypes.byref(ptr), size_in_bytes), "hipMalloc")
        return ptr

    def free(self, ptr: int) -> None:
        self._check(self.lib.hipFree(ctypes.c_void_p(ptr)), "hipFree")

    def memset(self, ptr: ctypes.c_void_p, value: int, size_in_bytes: int) -> None:
        self._check(self.lib.hipMemset(ptr, value, size_in_bytes), "hipMemset")

    def get_address_range(self, ptr: int) -> tuple[int, int]:
        """Segment base and size containing ``ptr``, validated.

        ``hipMemGetAddressRange`` can return success while writing nonsense
        (observed: base ``0x100``, size ``2**64-1``) when asked by a HIP runtime
        that does not own the pointer, e.g. a second runtime copy alongside the
        one torch loaded. Trusting the status code alone forwards that garbage
        to ``hipIpcGetMemHandle``, which then fails with an opaque
        ``hipErrorInvalidValue``. Validate the payload instead.
        """
        base = ctypes.c_void_p()
        size = ctypes.c_size_t()
        self._check(
            self.lib.hipMemGetAddressRange(
                ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(ptr)
            ),
            "hipMemGetAddressRange",
        )
        base_value = base.value or 0
        size_value = size.value
        if not 0 < base_value <= ptr or size_value in (0, _SIZE_T_MAX):
            raise RuntimeError(
                "hipMemGetAddressRange reported success but returned an "
                f"implausible range for 0x{ptr:x}: base=0x{base_value:x} "
                f"size={size_value}. This memory cannot be shared over HIP IPC."
            )
        if ptr - base_value >= size_value:
            raise RuntimeError(
                f"hipMemGetAddressRange range [0x{base_value:x}, +{size_value}) "
                f"does not contain 0x{ptr:x}"
            )
        return base_value, size_value

    def get_ipc_handle(self, ptr: ctypes.c_void_p) -> bytes:
        handle = HipIpcMemHandle()
        self._check(
            self.lib.hipIpcGetMemHandle(ctypes.byref(handle), ptr),
            "hipIpcGetMemHandle",
        )
        return ctypes.string_at(ctypes.addressof(handle), _HANDLE_BYTES)

    def open_ipc_handle(self, raw: bytes) -> int:
        if len(raw) != _HANDLE_BYTES:
            raise ValueError(
                f"IPC handle must be {_HANDLE_BYTES} bytes, got {len(raw)}"
            )
        handle = HipIpcMemHandle()
        ctypes.memmove(ctypes.addressof(handle), raw, _HANDLE_BYTES)
        opened = ctypes.c_void_p()
        self._check(
            self.lib.hipIpcOpenMemHandle(
                ctypes.byref(opened), handle, _LAZY_ENABLE_PEER_ACCESS
            ),
            "hipIpcOpenMemHandle",
        )
        if not opened.value:
            raise RuntimeError("hipIpcOpenMemHandle returned NULL")
        return opened.value

    def close_ipc_handle(self, ptr: int) -> None:
        self._check(
            self.lib.hipIpcCloseMemHandle(ctypes.c_void_p(ptr)),
            "hipIpcCloseMemHandle",
        )


class SharedSetupError(RuntimeError):
    """A collective IPC step failed on at least one rank.

    Raised by the same step on every rank of the group, so the ranks stay in
    step: either all of them complete a setup or all of them abandon it.
    """


def exchange(group: Optional[ProcessGroup], value, error, what: str) -> list:
    """Gather ``value`` from every rank, or fail on every rank together.

    A rank whose local work failed must still take part in the collective:
    skipping it would leave its peers blocked in the gather, or worse, running
    a path this rank has abandoned. So the failure travels in the payload.
    ``error`` is this rank's local exception (or message), ``None`` on success.
    If any rank reports one, every rank raises :class:`SharedSetupError` here.

    Returns the gathered values in global rank order.
    """
    world_size = dist.get_world_size(group=group)
    report = None if error is None else f"{type(error).__name__}: {error}"
    gathered: list = [None] * world_size
    dist.all_gather_object(gathered, (value, report), group=group)
    failed = {r: msg for r, (_, msg) in enumerate(gathered) if msg is not None}
    if failed:
        raise SharedSetupError(
            f"{what} failed on rank(s) {sorted(failed)}: "
            + "; ".join(f"rank {r}: {msg}" for r, msg in sorted(failed.items()))
        )
    return [v for v, _ in gathered]


def agree(group: Optional[ProcessGroup], error, what: str) -> None:
    """Collective check that a rank-local step succeeded on every rank."""
    exchange(group, None, error, what)


def create_shared_buffer(
    size_in_bytes: int,
    group: Optional[ProcessGroup] = None,
    zero_fill: bool = False,
) -> List[int]:
    """Allocate ``size_in_bytes`` on every rank and return all peer pointers.

    The returned list is in **global rank order**: entry ``i`` addresses rank
    ``i``'s allocation, and entry ``dist.get_rank(group)`` is this rank's own.
    Mirrors ``CustomAllreduce.create_shared_buffer``.

    ``zero_fill`` is required for synchronization words, whose protocols assume
    counters start at zero.
    """
    lib = HipRTLibrary()
    pointer = lib.malloc(size_in_bytes)
    if zero_fill:
        lib.memset(pointer, 0, size_in_bytes)

    handle = lib.get_ipc_handle(pointer)
    world_size = dist.get_world_size(group=group)
    rank = dist.get_rank(group=group)

    handles: List[Optional[bytes]] = [None] * world_size
    dist.all_gather_object(handles, handle, group=group)

    pointers: List[int] = []
    for i, h in enumerate(handles):
        pointers.append(pointer.value if i == rank else lib.open_ipc_handle(h))
    return pointers


def create_shared_tensor(
    shape,
    dtype,
    device,
    group: Optional[ProcessGroup] = None,
    zero_fill: bool = True,
):
    """Allocate a torch tensor and return ``(tensor, peer_pointers)``.

    Unlike :func:`create_shared_buffer`, the local allocation is an ordinary
    torch tensor, so callers can ``copy_()`` into it and pass it to kernels.
    Because torch's caching allocator hands out offsets inside larger segments,
    the IPC handle is taken on the *segment base* (via ``hipMemGetAddressRange``)
    and the intra-segment offset is exchanged alongside it; peers reopen the base
    and re-apply the offset.

    ``peer_pointers`` is in global rank order; entry ``rank`` aliases
    ``tensor.data_ptr()``.

    Collective, and all-or-nothing across the group: a failure on any rank,
    whether exporting its own tensor or mapping a peer's, raises
    :class:`SharedSetupError` on every rank with nothing left mapped.
    """
    import torch

    rank = dist.get_rank(group=group)
    tensor, data_ptr, local, error = None, 0, None, None
    try:
        lib = HipRTLibrary()
        # Always zero-initialised: the synchronisation rows require counters to
        # start at zero, and a zeroed staging buffer is harmless.
        tensor = torch.zeros(shape, dtype=dtype, device=device)
        data_ptr = tensor.data_ptr()
        base_value, _ = lib.get_address_range(data_ptr)
        local = (
            lib.get_ipc_handle(ctypes.c_void_p(base_value)),
            data_ptr - base_value,
        )
    except Exception as exc:  # noqa: BLE001 - reported to the group below
        error = exc
    payload = exchange(group, local, error, "exporting a shared tensor")

    pointers: List[int] = []
    opened_bases: List[int] = []
    error = None
    try:
        for i, (h, off) in enumerate(payload):
            if i == rank:
                pointers.append(data_ptr)
            else:
                peer_base = lib.open_ipc_handle(h)
                opened_bases.append(peer_base)
                pointers.append(peer_base + off)
    except Exception as exc:  # noqa: BLE001 - reported to the group below
        error = exc
    try:
        agree(group, error, "mapping the peers' shared tensor")
    except SharedSetupError:
        close_shared_tensor(opened_bases)
        raise
    # `opened_bases` must be handed to close_shared_tensor(); closing
    # base+offset is invalid, and the local side is owned by torch.
    return tensor, pointers, opened_bases


@lru_cache(maxsize=1)
def torch_memory_is_ipc_capable() -> bool:
    """Can a torch-allocated tensor be published over HIP IPC on this build?

    A safety net rather than a known limitation: it fails if the HIP runtime
    bound by :class:`HipRTLibrary` is not the one that owns torch's
    allocations, which is how a second runtime copy shows up (a bogus address
    range and a rejected IPC handle). The capability is probed, not inferred
    from a version number.

    Single-process and side-effect free; the result is cached per process.
    """
    import torch

    if not torch.cuda.is_available():
        return False
    try:
        probe = torch.zeros(1024, dtype=torch.uint8, device="cuda")
        lib = HipRTLibrary()
        base_value, _ = lib.get_address_range(probe.data_ptr())
        lib.get_ipc_handle(ctypes.c_void_p(base_value))
    except Exception as exc:  # noqa: BLE001 - any failure means "unsupported"
        logger.debug("HIP IPC on torch memory unavailable: %s", exc)
        return False
    return True


def register_peer_pointers(tensors, group: Optional[ProcessGroup] = None):
    """Publish existing tensors over IPC and return their peer pointers.

    Unlike :func:`create_shared_tensor`, the tensors already exist and are owned
    by someone else (here: activations captured inside a CUDA graph). One
    batched ``all_gather_object`` covers the whole list, so this costs a single
    collective no matter how many call sites were captured.

    Returns ``(rows, opened_bases)`` where ``rows[i]`` is the global-rank-ordered
    peer pointer list for ``tensors[i]``.

    Every rank must pass the same number of tensors in the same order, and
    every rank must call this, including one with nothing to publish: the
    count check below runs on the gathered lists, so a rank that skipped the
    call would leave its peers blocked instead of reporting the mismatch.

    Collective, and all-or-nothing like :func:`create_shared_tensor`: a count
    mismatch or a failure on any rank raises :class:`SharedSetupError` on every
    rank with nothing left mapped.
    """
    world_size = dist.get_world_size(group=group)
    rank = dist.get_rank(group=group)
    local, error = [], None
    try:
        lib = HipRTLibrary() if tensors else None
        for t in tensors:
            data_ptr = t.data_ptr()
            base_value, _ = lib.get_address_range(data_ptr)
            local.append(
                (
                    lib.get_ipc_handle(ctypes.c_void_p(base_value)),
                    data_ptr - base_value,
                )
            )
    except Exception as exc:  # noqa: BLE001 - reported to the group below
        error = exc
    gathered = exchange(group, local, error, "exporting captured activations")
    counts = [len(g) for g in gathered]
    if len(set(counts)) != 1:
        raise SharedSetupError(
            "ranks captured different numbers of collective sites: "
            f"{counts} (in rank order)"
        )
    if not counts[0]:
        return [], []

    rows, opened_bases = [], []
    error = None
    try:
        # Reopening the same segment handle repeatedly is wasteful and can
        # exhaust the mapping table, so cache per (rank, handle).
        cache = {}
        for i in range(len(local)):
            row = []
            for r in range(world_size):
                handle, offset = gathered[r][i]
                if r == rank:
                    row.append(tensors[i].data_ptr())
                    continue
                key = (r, handle)
                if key not in cache:
                    peer_base = lib.open_ipc_handle(handle)
                    cache[key] = peer_base
                    opened_bases.append(peer_base)
                row.append(cache[key] + offset)
            rows.append(row)
    except Exception as exc:  # noqa: BLE001 - reported to the group below
        error = exc
    try:
        agree(group, error, "mapping the peers' captured activations")
    except SharedSetupError:
        close_shared_tensor(opened_bases)
        raise
    return rows, opened_bases


def close_shared_tensor(opened_bases: List[int]) -> None:
    """Close peer mappings created by :func:`create_shared_tensor`."""
    lib = HipRTLibrary()
    for base in opened_bases:
        try:
            lib.close_ipc_handle(base)
        except RuntimeError as exc:  # teardown must not mask the real error
            logger.debug("hipIpcCloseMemHandle failed during teardown: %s", exc)


def free_shared_buffer(
    pointers: List[int], group: Optional[ProcessGroup] = None
) -> None:
    """Close peer mappings and free this rank's own allocation."""
    lib = HipRTLibrary()
    rank = dist.get_rank(group=group)
    for i, ptr in enumerate(pointers):
        if ptr and i != rank:
            try:
                lib.close_ipc_handle(ptr)
            except RuntimeError as exc:  # teardown must not mask the real error
                logger.debug("hipIpcCloseMemHandle failed during teardown: %s", exc)
    if pointers and pointers[rank]:
        lib.free(pointers[rank])
