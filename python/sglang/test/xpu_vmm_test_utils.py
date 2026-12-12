# SPDX-License-Identifier: Apache-2.0
"""Test-only helpers for srt/utils/xpu_vmm_utils.

What a VMM mapping is *for* is reached through torch once the weight-cache
transport wraps it, so the production module exposes only what ``vmm_fd`` needs:
create, export, import, reserve, map, tear down. Reading and writing a mapping,
naming a dma-buf, and querying page access are how a *test* proves the mapping
works, so they live here with the ``zeCommandList*`` bindings they need.

Reaches into ``xpu_vmm_utils`` privates (``_driver`` and the ABI structs) on
purpose: exposing them publicly would put them back in the surface this split
exists to keep small.
"""

from __future__ import annotations

import ctypes
import os
from typing import Optional, Tuple

import msgspec

from sglang.srt.utils.xpu_vmm_utils import (
    _SZ,
    _VP,
    PhysicalMemory,
    VirtualReservation,
    ZeVmmError,
    _driver,
    _PhysicalMemProperties,
    check,
    vmm_unsupported_reason,
)

ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC = 0x0E
ZE_STRUCTURE_TYPE_PHYSICAL_MEM_PROPERTIES = 0x00020040
ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS = 1

_UINT64_MAX = (1 << 64) - 1

_bound = False


class _CommandQueueDesc(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_int),
        ("pNext", _VP),
        ("ordinal", ctypes.c_uint32),
        ("index", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("mode", ctypes.c_int),
        ("priority", ctypes.c_int),
    ]


def _lib() -> ctypes.CDLL:
    """The driver library, with the bindings only these helpers need."""
    global _bound
    lib = _driver.lib
    if not _bound:
        lib.zeCommandListCreateImmediate.argtypes = [
            _VP,
            _VP,
            ctypes.POINTER(_CommandQueueDesc),
            ctypes.POINTER(_VP),
        ]
        lib.zeCommandListAppendMemoryCopy.argtypes = [
            _VP,
            _VP,
            _VP,
            _SZ,
            _VP,
            ctypes.c_uint32,
            ctypes.POINTER(_VP),
        ]
        lib.zeCommandListHostSynchronize.argtypes = [_VP, ctypes.c_uint64]
        lib.zeCommandListDestroy.argtypes = [_VP]
        lib.zeVirtualMemSetAccessAttribute.argtypes = [_VP, _VP, _SZ, ctypes.c_int]
        lib.zeVirtualMemGetAccessAttribute.argtypes = [
            _VP,
            _VP,
            _SZ,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(_SZ),
        ]
        _bound = True
    return lib


# ---------------------------------------------------------------- capability


def is_vmm_supported(*, device_index: int = 0) -> bool:
    """Whether this driver can create, map and dma-buf export physical memory."""
    return vmm_unsupported_reason(device_index=device_index) is None


# ------------------------------------------------------------ dma-buf identity


class DmaBufIdentity(msgspec.Struct, frozen=True):
    """The kernel's identity for a dma-buf, as seen through one fd.

    Equal in exporter and importer exactly when both hold the same buffer, which
    is what makes a zero-copy claim checkable rather than inferred from matching
    bytes. ``zePhysicalMemGetProperties`` cannot serve here: on Arc Pro B60 it
    reports ``id == 0`` for every allocation.
    """

    st_dev: int
    st_ino: int
    size: int


def dma_buf_identity(fd: int) -> DmaBufIdentity:
    if fd < 0:
        raise ValueError(f"fd must be non-negative, got {fd}")
    st = os.fstat(fd)
    return DmaBufIdentity(st_dev=st.st_dev, st_ino=st.st_ino, size=st.st_size)


def reported_size(physical: PhysicalMemory) -> int:
    """``size`` as the driver reports it, which should match ``physical.size``."""
    props = _PhysicalMemProperties(
        ZE_STRUCTURE_TYPE_PHYSICAL_MEM_PROPERTIES, None, 0, 0
    )
    check(
        "zePhysicalMemGetProperties",
        _lib().zePhysicalMemGetProperties(
            _driver.context, physical.handle, ctypes.byref(props)
        ),
    )
    return int(props.size)


# ------------------------------------------------------------ page access


def _span(reservation: VirtualReservation, offset: int, size: Optional[int]) -> int:
    if reservation.closed:
        raise ZeVmmError("virtual reservation is closed")
    span = reservation.size - offset if size is None else size
    page = reservation.page_size
    for name, value in (("offset", offset), ("size", span)):
        if value % page:
            raise ValueError(
                f"{name} {value} is not a multiple of the device page size {page}"
            )
    if offset < 0 or offset + span > reservation.size:
        raise ValueError(
            f"offset {offset} + size {span} exceeds the reservation size "
            f"{reservation.size}"
        )
    return span


def set_access(
    reservation: VirtualReservation,
    access: int,
    *,
    offset: int = 0,
    size: Optional[int] = None,
) -> None:
    span = _span(reservation, offset, size)
    check(
        "zeVirtualMemSetAccessAttribute",
        _lib().zeVirtualMemSetAccessAttribute(
            _driver.context, _VP(reservation.ptr + offset), _SZ(span), access
        ),
    )


def access_at(
    reservation: VirtualReservation,
    *,
    offset: int = 0,
    size: Optional[int] = None,
) -> Tuple[int, int]:
    """``(access, span)`` -- the attribute at ``offset`` and how far it holds."""
    span = _span(reservation, offset, size)
    access = ctypes.c_int(-1)
    out_size = _SZ(0)
    check(
        "zeVirtualMemGetAccessAttribute",
        _lib().zeVirtualMemGetAccessAttribute(
            _driver.context,
            _VP(reservation.ptr + offset),
            _SZ(span),
            ctypes.byref(access),
            ctypes.byref(out_size),
        ),
    )
    return int(access.value), int(out_size.value)


# -------------------------------------------------------- verification copies


def copy_to_device(ptr: int, data: bytes, *, device_index: int = 0) -> None:
    """Blocking host-to-device copy, for checking a mapping end to end."""
    _copy(ptr, bytearray(data), to_device=True, device_index=device_index)


def copy_from_device(ptr: int, size: int, *, device_index: int = 0) -> bytes:
    """Blocking device-to-host copy, for checking a mapping end to end."""
    buf = bytearray(size)
    _copy(ptr, buf, to_device=False, device_index=device_index)
    return bytes(buf)


def _copy(ptr: int, host: bytearray, *, to_device: bool, device_index: int) -> None:
    if ptr == 0:
        raise ValueError("ptr must be non-zero")
    if not host:
        raise ValueError("copy length must be positive")
    lib = _lib()
    desc = _CommandQueueDesc(
        ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        None,
        0,
        0,
        0,
        ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS,
        0,
    )
    cmdlist = _VP()
    check(
        "zeCommandListCreateImmediate",
        lib.zeCommandListCreateImmediate(
            _driver.context,
            _driver.device(device_index),
            ctypes.byref(desc),
            ctypes.byref(cmdlist),
        ),
    )
    try:
        staging = (ctypes.c_ubyte * len(host)).from_buffer_copy(bytes(host))
        source, target = (
            (ctypes.cast(staging, _VP), _VP(ptr))
            if to_device
            else (_VP(ptr), ctypes.cast(staging, _VP))
        )
        check(
            "zeCommandListAppendMemoryCopy",
            lib.zeCommandListAppendMemoryCopy(
                cmdlist, target, source, _SZ(len(host)), None, 0, None
            ),
        )
        check(
            "zeCommandListHostSynchronize",
            lib.zeCommandListHostSynchronize(cmdlist, ctypes.c_uint64(_UINT64_MAX)),
        )
        if not to_device:
            host[:] = bytes(bytearray(staging))
    finally:
        lib.zeCommandListDestroy(cmdlist)
