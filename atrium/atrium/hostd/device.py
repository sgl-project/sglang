# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A device arena: GPU memory of one GPU as one more arena of its node's host location (``--device-stage``).

A prefill server's pipeline stages hold the same token count each, so every GPU but the last stage's keeps HBM that
nothing uses for the whole run. A host daemon of its own per such GPU takes it, once the stage's KV pool exists (the
stage's pool file, platform/poolfile.py: before it, the engine would size a smaller pool), registers it with the NIC of
that GPU's rail as VRAM, and says hello as a host daemon of the node: the service carves it like the others and
relays its kind ("mem": "VRAM") and device to the readers and writers, which post their rows with them.

Its slots' generation table (read_at_pick) stays in host memory, a small buffer of its own registered as DRAM
(hello arena "gens_mem"): a generation WRITE into host memory, then the data WRITE, is the order the switch proved. The
arena is never lent (``--shared``) nor mapped by a rank of its node: it is reached over the NIC only.
"""

import ctypes
import mmap
import os
import time
from typing import Callable, Optional, Tuple

from atrium.platform import poolfile, topology
from atrium.platform.cudart import bind_device, cuda_rt, gpu_identity

from .arena import ArenaEmpty, EmptyArena

__all__ = ["DeviceArena", "MIN_ARENA", "gens_bytes", "open_device_arena"]

GiB = 1 << 30
#: a device arena smaller than this is not taken (the daemon joins empty)
MIN_ARENA = 4 * GiB
#: the smallest slot a device arena's generation table is sized for (8 bytes each; page bytes are unknown at hello)
MIN_SLOT = 64 << 10
_PAGE = 4096


def gens_bytes(nbytes: int) -> int:
    """Bytes of the host buffer that holds the generation table of any carving of ``nbytes`` in slots of at least
    ``MIN_SLOT`` bytes, whole pages."""
    return max(_PAGE, -(-(int(nbytes) // MIN_SLOT * 8) // _PAGE) * _PAGE)


def _ok(rt, err, what: str) -> None:
    if err != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"{what}: {err}")


def mem_info(device: int) -> Tuple[int, int]:
    """(free, total) bytes of CUDA ordinal ``device``, made current on the calling thread (its context made)."""
    rt = cuda_rt()
    bind_device(device)
    err, free, total = rt.cudaMemGetInfo()
    _ok(rt, err, "cudaMemGetInfo")
    return int(free), int(total)


class DeviceArena:
    """``nbytes`` (a multiple of 2 MiB) of GPU memory of CUDA ordinal ``device``, cudaMalloc'd and zeroed, and its
    generation table's host buffer (``gens_mem``: (address, bytes), zeroed). The attributes the daemon reads of a host
    arena, plus ``mem`` and ``device``."""

    align = 2 << 20
    mem = "VRAM"
    blob = None  # (no FABRIC export: reached over the NIC only)

    def __init__(self, nbytes: int, device: int, numa: int = -1):
        self.device, self.numa = int(device), int(numa)
        size = int(nbytes) // self.align * self.align
        if size <= 0:
            raise ArenaEmpty(f"device arena of {nbytes} bytes")
        self.requested_size = size
        self.stopped = ""
        self.size = self.populated = 0
        t0 = time.monotonic()
        rt = cuda_rt()
        bind_device(self.device)
        err, ptr = rt.cudaMalloc(size)
        _ok(rt, err, f"cudaMalloc({size}) on GPU {self.device}")
        self.base, self.size = int(ptr), size
        try:
            _ok(rt, rt.cudaMemset(ptr, 0, size)[0], "cudaMemset")
            _ok(rt, rt.cudaDeviceSynchronize()[0], "cudaDeviceSynchronize")
            self._gens = mmap.mmap(-1, gens_bytes(size), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            self._gens.write(b"\0" * len(self._gens))  # (touched: it is registered and read from the first READY)
        except Exception:
            self.close()
            raise
        self.gens_mem = (ctypes.addressof(ctypes.c_char.from_buffer(self._gens)), len(self._gens))
        self.populated = size
        self.populate_s = time.monotonic() - t0

    def close(self) -> None:
        if self.size:
            rt = cuda_rt()
            bind_device(self.device)
            rt.cudaFree(self.base)
            self.size = 0


def _ordinal(uuid: str) -> Optional[int]:
    """This process's CUDA ordinal of the GPU of UUID ``uuid`` (None: not visible here)."""
    rt = cuda_rt()
    err, n = rt.cudaGetDeviceCount()
    _ok(rt, err, "cudaGetDeviceCount")
    return next((d for d in range(int(n)) if gpu_identity(d, rt)[0] == uuid), None)


def _node_gpu(bus: str, ordinal: int) -> int:
    """The node's index of the GPU at PCI bus id ``bus`` (topology: PCI order), else ``ordinal``."""
    paths = [os.path.basename(p).lower() for p in topology.gpu_paths()]
    return paths.index(bus.lower()) if bus and bus.lower() in paths else int(ordinal)


def wait_pool(file: str, since: float, wait_s: float, poll_s: float = 0.5,
              clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
    """The stage's pool file written at or after ``since`` (the daemon's start), polled every ``poll_s`` for at most
    ``wait_s``; None when it did not come."""
    t_end = clock() + float(wait_s)
    while True:
        info = poolfile.read(file, since)
        if info is not None or clock() >= t_end:
            return info
        sleep(poll_s)


def open_device_arena(stage: int, host: str, numa: int, directory: str, since: float, wait_s: float,
                      gib: float, margin_gib: float, name: str, log, wait=wait_pool):
    """(arena, its GPU's index on the node or None): a ``DeviceArena`` on the GPU of prefill stage ``stage`` of this
    node, sized ``gib`` GiB (0: all its free memory) less what keeps ``margin_gib`` GiB free on it; an ``EmptyArena``
    (logged ``device arena: NONE: <why>``) when the stage's pool file did not come in ``wait_s``, its GPU is not
    visible here, or less than ``MIN_ARENA`` would be left."""
    log(f"{name}: device arena: waiting for the KV pool of stage {stage}")

    def none(why):
        log(f"{name}: device arena: NONE: {why}")
        return EmptyArena(numa, why), None

    if not directory:
        return none("no pool file directory (--pool-file-dir, ATRIUM_SGL_P_POOL_FILE_DIR)")
    file = poolfile.path(directory, host, stage)
    info = wait(file, since, wait_s)
    if info is None:
        return none(f"no pool file {file} newer than this daemon after {wait_s:g} s")
    try:
        d = _ordinal(str(info.get("gpu_uuid")))
        if d is None:
            return none(f"GPU {info.get('gpu_uuid')} of stage {stage} is not visible here")
        free, _ = mem_info(d)
        margin = int(float(margin_gib) * GiB)
        size = free - margin if float(gib) <= 0 else min(int(float(gib) * GiB), free - margin)
        if size < MIN_ARENA:
            return none(f"GPU {d} has {free / GiB:.1f} GiB free, margin {margin / GiB:.1f} GiB: less than "
                        f"{MIN_ARENA / GiB:.0f} GiB left")
        arena = DeviceArena(size, d, numa)
    except (ArenaEmpty, ImportError, RuntimeError) as exc:
        return none(repr(exc))
    log(f"{name}: device arena of {arena.size / GiB:.1f} GiB on GPU {d} (stage {stage}), free before "
        f"{free / GiB:.1f} GiB, after {mem_info(d)[0] / GiB:.1f} GiB")
    return arena, _node_gpu(str(info.get("pci_bus_id") or ""), d)
