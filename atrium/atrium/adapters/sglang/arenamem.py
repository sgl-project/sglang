# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host memory of a decode rank's own arena: NUMA placement (a thread's memory policy, a mapping's binding, where a
page landed), the CPUs of a NUMA node, anonymous memory touched on several threads, and the node's compaction
counters. CUDA's runtime is reached through ``cuda.bindings`` (``cuda_rt``); every thread of the adapter that reaches
CUDA makes its rank's device current as it starts (``bind_device``, ``device_thread``)."""

import ctypes
import errno
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional, Sequence

from atrium.platform.cudart import bind_device, cuda_rt

__all__ = ["alloc_plain", "arena_carve", "arena_group_slots", "bind_device", "cuda_rt", "device_thread", "mbind",
           "numa_cpus", "page_numa", "set_mempolicy_bind", "set_mempolicy_default"]

_AARCH64 = os.uname().machine != "x86_64"


def arena_group_slots(bufs, nbytes: int) -> dict:
    """Two layer groups: each group's slots of an arena of ``nbytes``, split in proportion to the groups' pool bytes
    (``bufs``: the mover's buffers, with ``lg``, ``page_bytes`` and ``num_pages``)."""
    size, pages = {}, {}
    for b in bufs:
        size[b.lg] = size.get(b.lg, 0) + b.page_bytes
        pages[b.lg] = min(pages.get(b.lg, b.num_pages), b.num_pages)
    total = sum(pages[lg] * size[lg] for lg in size)
    return {lg: int(nbytes) * pages[lg] // total for lg in sorted(size)}


def arena_carve(bufs, base: int, group_slots: dict) -> dict:
    """The reference carve of a grouped arena: groups in ascending lg, within a group the
    buffers in order, each buffer's region holding its group's slots, one after another from ``base``."""
    out, at = {}, int(base)
    for lg in sorted(group_slots):
        for b in bufs:
            if b.lg == lg:
                out[b.key] = (at, b.page_bytes, int(group_slots[lg]))
                at += int(group_slots[lg]) * b.page_bytes
    return out


def device_thread(target: Callable[[], object], device: Optional[int], name: str) -> threading.Thread:
    """A daemon thread named ``name`` that makes ``device`` current (``bind_device``), once, then runs ``target``."""
    def run():
        bind_device(device)
        target()

    return threading.Thread(target=run, name=name, daemon=True)


def set_mempolicy_bind(numa: int) -> bool:
    """Bind this thread's future allocations to one NUMA node (MPOL_BIND); returns whether it took."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        mask = ctypes.c_ulong(1 << int(numa))
        return libc.syscall(237 if _AARCH64 else 238, 2, ctypes.byref(mask), ctypes.c_ulong(64)) == 0
    except Exception:  # noqa: BLE001
        return False


def set_mempolicy_default() -> None:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall(237 if _AARCH64 else 238, 0, None, ctypes.c_ulong(0))
    except Exception:  # noqa: BLE001
        pass


def page_numa(addr: int) -> int:
    """NUMA node of the (touched) page at ``addr`` (get_mempolicy MPOL_F_NODE | MPOL_F_ADDR), -1 when unknown."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        node = ctypes.c_int(-1)
        r = libc.syscall(236 if _AARCH64 else 239, ctypes.byref(node), None, ctypes.c_ulong(0),
                         ctypes.c_void_p(int(addr)), ctypes.c_ulong(3))
        return int(node.value) if r == 0 else -1
    except Exception:  # noqa: BLE001
        return -1


def numa_cpus(numa: int) -> List[int]:
    """The CPUs of NUMA node ``numa`` this process may run on ([]: unknown, or none of them)."""
    try:
        cpus = set()
        with open(f"/sys/devices/system/node/node{int(numa)}/cpulist") as f:
            for part in f.read().strip().split(","):
                a, _, b = part.partition("-")
                cpus.update(range(int(a), int(b or a) + 1))
        return sorted(cpus & os.sched_getaffinity(0))
    except (OSError, ValueError):
        return []


def mbind(addr: int, nbytes: int, numa: int) -> bool:
    """MPOL_BIND for one mapping (every thread's faults in it follow)."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        mask = ctypes.c_ulong(1 << int(numa))
        return libc.syscall(235 if _AARCH64 else 237, ctypes.c_void_p(int(addr)), ctypes.c_ulong(int(nbytes)), 2,
                            ctypes.byref(mask), ctypes.c_ulong(64), 0) == 0
    except Exception:  # noqa: BLE001
        return False


def alloc_plain(sizes: Sequence[int], numa: Optional[int], thp: bool = False, threads: int = 16):
    """Anonymous host memory, one mapping per size, bound to ``numa`` and touched on several threads. Returns
    ([(address, mmap object)], {"bound", "populate"})."""
    import mmap

    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    mems, chunks, bound = [], [], numa is not None
    try:
        for size in sizes:
            m = mmap.mmap(-1, int(size), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            ptr = ctypes.addressof(ctypes.c_char.from_buffer(m))
            mems.append((ptr, m))
            if numa is not None:
                bound = mbind(ptr, size, numa) and bound
            if thp:
                libc.madvise(ptr, size, 14)  # MADV_HUGEPAGE
            chunks += [(ptr + o, min(1 << 30, size - o)) for o in range(0, int(size), 1 << 30)]
        how, failed = {"populate": "madvise"}, []

        def touch(c):
            if failed:  # a chunk failed: the rest take no more memory
                return
            if libc.madvise(c[0], c[1], 23) != 0:  # MADV_POPULATE_WRITE (5.14)
                err = ctypes.get_errno()
                if err != errno.EINVAL:
                    failed.append(err)
                    raise OSError(err, os.strerror(err))
                how["populate"] = "memset"
                ctypes.memset(c[0], 0, c[1])

        with ThreadPoolExecutor(max(1, int(threads))) as ex:
            list(ex.map(touch, chunks))
    except Exception:
        for _, m in mems:
            m.close()
        raise
    return mems, {"bound": bound, **how}
