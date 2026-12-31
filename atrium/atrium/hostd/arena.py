# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A host daemon's arena: its size (a rank's rules), its memory on one NUMA node, its NIC registration.

The memory is anonymous memory bound to the NUMA node, not a CUDA allocation: the daemon needs no GPU and makes no
CUDA context on the generation node's GPUs; the ranks reach the arena over the NIC, a rank of its own node too (a
generation node's host is never read through its GPUs' fabric), so it needs no FABRIC export either. With
TRTLLM_ATRIUM_HOSTD_SHARED=1 it is a memfd instead, which the GPU processes of its node map read-only and read over C2C
(shared.py).
"""

import ctypes
import errno
import os
import platform
import time
from typing import Callable, List, Optional, Tuple

from atrium.platform import cgroup

GiB = 1 << 30

_PROT_RW = 0x3
_MAP_PRIVATE, _MAP_ANONYMOUS, _MAP_NORESERVE = 0x02, 0x20, 0x4000
_MADV_HUGEPAGE, _MADV_POPULATE_WRITE = 14, 23
_MPOL_BIND = 2


def parse_cpulist(text: str) -> List[int]:
    """CPUs of a sysfs cpulist ("0-71,144-215")."""
    out: List[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def numa_cpus(numa: int) -> List[int]:
    with open(f"/sys/devices/system/node/node{int(numa)}/cpulist") as f:
        return parse_cpulist(f.read())


def numa_rails(numa: int, sys_root: str = "/sys") -> List[int]:
    """The NIC rails next to NUMA node ``numa`` (atrium.platform.topology ``Rails.on_numa``): those whose RDMA device
    sysfs places on that NUMA node; without that information the GB300 tray's layout (NUMA node n: rails 2n and
    2n + 1, next to its GPUs)."""
    from atrium.platform import topology

    return topology.rails(sys_root=sys_root).on_numa(numa)


def drop_cache_first() -> bool:
    """TRTLLM_ATRIUM_HOSTD_DROP_CACHE: the daemon's reclaim retries harder, as a rank's does (``size_arena``). Off by
    default."""
    return os.environ.get("TRTLLM_ATRIUM_HOSTD_DROP_CACHE", "0").strip() == "1"


def size_arena(numa: int, worker: bool, less: int = 0,
               unboost_paths: Optional[List[str]] = None) -> Tuple[int, int, dict]:
    """(arena bytes, reserve bytes, what was measured and done), by a rank's rules (``connector._create_backend``) for
    the one arena of NUMA node ``numa``: TRTLLM_ATRIUM_HOST_GIB if set; else the page cache the arena needs is pushed
    out first (TRTLLM_ATRIUM_RECLAIM, default on; ``hostmem.reclaim_need``: the arena at its largest above the reserve
    that bounds its allocation, the start-up's files dropped first, nothing touched when that much is free; what the
    node takes later is reclaimed when the populate meets its floor, ``HostArena``), the kernel's watermark boost
    waited out, and the arena is the NUMA node's free memory less the reserve (``host_reserve``; ``worker``: the node
    runs only GPU workers), at most TRTLLM_ATRIUM_HOST_MAX_GIB. The reserve also bounds the allocation (``HostArena``'s
    floor).
    ``less``: bytes off the asked reserve for the arena's size (the watermark boost the start-up then clears,
    unboost.py); the reserve returned is the full one, which bounds the allocation until the boost is gone (the lower
    one: ``low_reserve``).
    ``unboost_paths`` (TRTLLM_ATRIUM_HOST_UNBOOST=1: the files the clear reads): a node kswapd gave up on is made
    reclaimable before the reclaim (``platform/hostmem.revive``).

    The page cache dropped first is that of the files a start-up leaves behind (``hostmem.cache_candidates``:
    TRTLLM_ATRIUM_DROP_CACHE_PATHS, the drafter, the compile caches): the generation workers of a node with daemons
    load the model without atrium, so nothing else drops its pages. TRTLLM_ATRIUM_HOSTD_DROP_CACHE=1 (default off;
    ``drop_cache_first``): a reclaim that stops with no progress and TRTLLM_ATRIUM_RECLAIM_RETRY_GIB or more of file
    pages left is retried once harder, as a rank's (``hostmem.reclaim_numa_all``)."""
    from atrium.platform.hostmem import (arena_gib, host_reserve, numa_free_bytes, reclaim_need, reclaim_numa,
                                         reclaim_numa_all, reclaim_on, reclaim_want, revive, wait_boost)

    explicit = os.environ.get("TRTLLM_ATRIUM_HOST_GIB", "").strip()
    out: dict = {"numa": int(numa)}
    reserve, asked = host_reserve(numa, worker)
    if reclaim_on():
        need = reclaim_need(1, reserve)
        revived = revive(numa, unboost_paths) if unboost_paths is not None else None
        if drop_cache_first():
            out["reclaim"] = reclaim_numa_all(numa, need)  # (the daemon logs the dict, the retry's included)
        else:
            out["reclaim"] = reclaim_numa(numa, reclaim_want(numa), need=need)
        if revived is not None:
            out["reclaim"]["revived"] = revived
    out["boost_left_gib"] = round(wait_boost(numa) / GiB, 1)
    free = numa_free_bytes(numa)
    low = host_reserve(numa, worker, less=less)[0] if less else reserve
    gib = arena_gib(free, 1, reserve_gib=low / GiB)
    if not explicit:
        gib = cgroup.cap_arena(gib, out)  # (TRTLLM_ATRIUM_CGROUP_MARGIN_GIB: under the cgroup limit)
    out.update(numa_free_gib=round(free / GiB, 1), reserve_gib=round(reserve / GiB, 1), reserve_asked=asked,
               node="worker" if worker else "infra", planned_gib=round(gib, 1))
    if less:
        out["low_reserve"] = int(low)
    return int(gib * GiB), int(reserve), out


class ArenaEmpty(ValueError, RuntimeError):
    """The NUMA node has no room for an arena: sized to less than a huge page, or nothing could be populated above its
    floor. (A ValueError and a RuntimeError, as these two cases raised before.)"""


class EmptyArena:
    """A host daemon's arena when its NUMA node had no room (``--allow-empty``): no memory, no NIC registration. The
    daemon says hello with 0 bytes; the directory counts it as a member that came, without capacity."""

    blob = None

    def __init__(self, numa: int, why: str = ""):
        self.numa, self.base, self.size, self.populated = int(numa), 0, 0, 0
        self.stopped, self.populate_s = why, 0.0

    def close(self) -> None:
        pass


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.syscall.restype = ctypes.c_long
    return libc


class HostArena:
    """``nbytes`` of anonymous memory bound to NUMA node ``numa``, transparent huge pages asked for, populated up front
    in ``chunk`` steps (the NIC registration pins all of it anyway). Populating stops before the NUMA node would keep
    less than ``floor`` bytes free (its GPU processes may have grown since the arena was sized; a bound allocation past
    the node's memory would invite the out-of-memory killer): the arena is then what was populated, the rest unmapped.
    Before it stops there, the node's page cache is reclaimed for the floor and the rest of the arena
    (``hostmem.reclaim_at_floor``, kept in ``reclaimed``; what the node took after the arena was sized: page tables,
    page cache, the other NUMA node's spill), and populating goes on if that made room. ``keep_tail``: the rest stays
    mapped (unpopulated) for a later ``populate`` down to a lower floor (once the node's watermark boost is cleared,
    unboost.py), then ``trim``. ``free_fn(numa)``: the NUMA node's free bytes (default: its meminfo's MemFree, and
    the reclaim at the floor; a given one: no reclaim)."""

    #: the arena's size is a multiple of this
    align = 2 << 20

    def __init__(self, nbytes: int, numa: int, floor: int = 0, chunk: int = GiB,
                 free_fn: Optional[Callable[[int], int]] = None, keep_tail: bool = False):
        self._reclaim = None
        if free_fn is None:
            from atrium.platform.hostmem import numa_free_bytes as free_fn
            from atrium.platform.hostmem import reclaim_at_floor as reclaim
            self._reclaim = reclaim
        self.reclaimed: list = []
        self.numa = int(numa)
        self.chunk = int(chunk)
        self.blob = None  # (no FABRIC export: reached over the NIC only)
        self._free_fn = free_fn
        self._libc = _libc()
        size = int(nbytes) // self.align * self.align
        if size <= 0:
            raise ArenaEmpty(f"host arena of {nbytes} bytes")
        self.requested_size = size  # trim() may reduce size to the populated prefix.
        t0 = time.monotonic()
        self.base, self.size = self._map(size), size
        self.populated = 0
        self.stopped = ""
        try:
            self._bind()
            self._advise()
            self.populate(floor)
            if not keep_tail:
                self.trim()
        except Exception:
            self.close()
            raise
        self.populate_s = time.monotonic() - t0

    def _map(self, size: int) -> int:
        """The address of ``size`` bytes of anonymous private memory (not populated yet)."""
        addr = self._libc.mmap(None, size, _PROT_RW, _MAP_PRIVATE | _MAP_ANONYMOUS | _MAP_NORESERVE, -1, 0)
        if addr is None or addr == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), f"mmap of {size} bytes failed")
        return int(addr)

    def _advise(self) -> None:
        """Transparent huge pages asked for (refused where THP is off: no matter)."""
        self._libc.madvise(ctypes.c_void_p(self.base), self.size, _MADV_HUGEPAGE)

    def populate(self, floor: int, upto: Optional[int] = None) -> None:
        """Populate on from where it stopped, until the arena is full (``upto``: its first that many bytes are) or
        the NUMA node would keep less than ``floor`` bytes free."""
        libc = self._libc
        end = self.size if upto is None else min(self.size, int(upto))
        while self.populated < end:
            n = min(self.chunk, end - self.populated)
            left = int(self._free_fn(self.numa))
            if left - n < int(floor) and self._reclaim is not None:
                done = self._reclaim(self.numa, int(floor) + self.size - self.populated)
                if done is not None:  # (once per meeting: a reclaim that made no room for a chunk ends the populate)
                    self.reclaimed.append(done)
                    left = int(self._free_fn(self.numa))
            if left - n < int(floor):
                self.stopped = f"NUMA {self.numa} free {left / GiB:.1f} GiB, floor {int(floor) / GiB:.1f} GiB"
                return
            if libc.madvise(ctypes.c_void_p(self.base + self.populated), n, _MADV_POPULATE_WRITE) != 0:
                err = ctypes.get_errno()
                if err != errno.EINVAL:
                    self.stopped = f"populating failed: {os.strerror(err)}"
                    return
                ctypes.memset(self.base + self.populated, 0, n)  # (a kernel without MADV_POPULATE_WRITE: touch it)
            self.populated += n
        self.stopped = ""

    def trim(self) -> None:
        """Unmap what was not populated: the arena is what was."""
        if self.populated < self.size:
            self._unmap(self.base + self.populated, self.size - self.populated)
            self.size = self.populated
        if self.size <= 0:
            raise ArenaEmpty(f"host arena: nothing populated ({self.stopped})")

    def _bind(self) -> None:
        nr = {"aarch64": 235, "x86_64": 237}.get(platform.machine())
        if nr is None:
            raise RuntimeError(f"mbind: unknown syscall number on {platform.machine()}")
        mask = (ctypes.c_ulong * 16)()
        mask[self.numa // 64] = 1 << (self.numa % 64)
        if self._libc.syscall(nr, ctypes.c_void_p(self.base), ctypes.c_size_t(self.size), _MPOL_BIND, mask, 1024,
                              0) != 0:
            raise OSError(ctypes.get_errno(), f"mbind to NUMA node {self.numa} failed")

    def _unmap(self, addr: int, n: int) -> None:
        if self._libc.munmap(ctypes.c_void_p(addr), n) != 0:
            raise OSError(ctypes.get_errno(), "munmap failed")

    def close(self) -> None:
        if self.size:
            self._unmap(self.base, self.size)
            self.size = 0


#: what NIXL's UCX backend says when it refuses UCX transports without CUDA memory support on a machine with NVIDIA
#: GPUs ("Invalid UCX_TLS=... for NIXL UCX backend: NVIDIA GPU(s) are present, but this setting does not enable CUDA
#: memory support. Add cuda_copy ..."): some NIXL builds check it, others do not
CUDA_TLS_REFUSAL = "does not enable CUDA memory support"


def register(arena, rails: List[int], name: str, nixl=None, tls: Optional[str] = None, log=print,
             unique_names: bool = False, kind: str = "DRAM", device: int = 0, host_rows=()) -> list:
    """One NIXL agent per rail, without a progress thread, each registering the whole arena in pieces of at most 2 GiB
    (a peer cuts its rows at them: the agents' ``dram_bounds``). [(rail, NicAgent)]. An agent that NIXL refuses
    because its transports lack CUDA memory support on a machine with GPUs is made once more with ``cuda_copy`` added
    to them (``log`` says so); any other failure raises as before. A device arena: ``kind`` VRAM on ``device``, and
    ``host_rows`` (its generation table's buffer) registered as DRAM beside it."""
    from atrium.mover.nic import REG_MAX, NicAgent, rail_device

    rows = [(arena.base + o, min(REG_MAX, arena.size - o)) for o in range(0, arena.size, REG_MAX)]
    out = []
    suffix = f"-{os.urandom(12).hex()}" if unique_names else ""
    for r in rails:
        def make(transports):
            agent = NicAgent(f"atrium-hostd-{name}-rail{r}-{os.getpid()}{suffix}", rail_device(r), nixl=nixl,
                             prog_thread=False, tls=transports)
            agent.register(rows, kind, device)
            if host_rows:
                agent.register(host_rows, "DRAM")
            return agent

        try:
            agent = make(tls)
        except Exception as e:  # noqa: BLE001 - one refusal is retried, every other failure raises
            if CUDA_TLS_REFUSAL not in str(e) or not tls or "cuda_copy" in tls.split(","):
                raise
            retry = f"{tls},cuda_copy"
            log(f"{name}: rail {r}: NIXL refused UCX_TLS={tls} beside GPUs ({e}); registering again with {retry}")
            agent = make(retry)
        out.append((int(r), agent))
    return out
