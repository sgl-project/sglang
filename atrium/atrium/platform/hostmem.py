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
"""The NUMA node's host memory, read and prepared for a host arena: what is free and the kernel's watermarks
(``numa_free_bytes``, ``numa_meminfo``, ``numa_watermarks``, ``wait_boost``), the page-cache reclaim that turns as
much cache into free memory as the arenas need, before they are sized and again when a populate meets its floor
(``reclaim_need``, ``reclaim_numa``, ``reclaim_want``, ``reclaim_at_floor``, ``reclaimable``, ``reclaim_reach``,
``drop_until``, ``drop_page_cache``, ``cached_bytes``), the reserve a node keeps below its arenas and an arena's size
(``host_reserve``, ``arena_gib``, ``max_arena_gib``), a node a previous job left unreclaimable made
reclaimable first (``revive``, with unboost.py), and whether the node runs more than GPU workers (``node_infra``),
which sets the reserve it keeps.

These are the node's facts and operations. The order in which a deployment's processes use them (turns over a TP or
node group, who reclaims, who clears the boost) belongs to whoever owns those processes: an engine adapter's start-up
or the host daemon (``hostd/arena.size_arena``). Imports nothing from
atrium or an engine.
"""

import os
import socket
import threading
import time
from typing import Callable, Dict, Optional

import numpy as np

from atrium.platform import cgroup

GiB = 1 << 30
#: free memory a reclaim that runs for a need frees above it (``reclaim_numa``), cheap once its touch is at the
#: watermarks: the arena's page tables (0.2 % of it with 4 KiB pages: 0.8 GiB at 400 GiB). A node with the need free is
#: not touched for it (the touch would first take it down to the watermarks); a populate reclaims at its floor.
NEED_MARGIN = 4 << 30


def numa_free_bytes(numa: int) -> int:
    """Free memory of one NUMA node (``MemFree``; page cache is not counted: a pinned NUMA-local arena needs pages
    that are free on that node, and the driver does not reclaim cache for it)."""
    with open(f"/sys/devices/system/node/node{int(numa)}/meminfo") as f:
        for line in f:
            if "MemFree:" in line:
                return int(line.split()[-2]) * 1024
    return 0


def numa_meminfo(numa: int) -> Dict[str, int]:
    """/sys/devices/system/node/nodeN/meminfo in bytes (MemFree, FilePages, Shmem, AnonPages, ...)."""
    out: Dict[str, int] = {}
    try:
        with open(f"/sys/devices/system/node/node{int(numa)}/meminfo") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 4 and parts[-1] == "kB":
                    out[parts[2].rstrip(":")] = int(parts[3]) * 1024
    except OSError:  # (gone while the container is torn down: the stats line must not stop the pump)
        pass
    return out


def numa_watermarks(numa: int) -> Dict[str, int]:
    """The kernel's free-memory watermarks of a NUMA node (bytes; min / low / high summed over its zones, and the
    zones' watermark boost, which min / low / high include)."""
    out = {"min": 0, "low": 0, "high": 0, "boost": 0}
    page = os.sysconf("SC_PAGE_SIZE")
    node = None
    try:
        with open("/proc/zoneinfo") as f:
            for line in f:
                if line.startswith("Node "):
                    node = int(line.split()[1].rstrip(","))
                    continue
                parts = line.split()
                if node == int(numa) and len(parts) == 2 and parts[0] in out:
                    out[parts[0]] += int(parts[1]) * page
    except (OSError, ValueError):
        pass
    return out


def wait_boost(numa: int, timeout_s: float = 10.0) -> float:
    """Wait until the NUMA node's watermark boost is gone (kswapd clears it after a fragmenting allocation, e.g. the
    previous arena; with watermark_boost_factor 15000 it lifts the high watermark from ~12 to ~31 GiB on these nodes,
    and a pinned allocation fails below the boosted low watermark). Returns the boost left (bytes)."""
    t0 = time.monotonic()
    while True:
        b = numa_watermarks(numa)["boost"]
        if b <= 0 or time.monotonic() - t0 >= timeout_s:
            return b
        time.sleep(0.2)


def reclaim_numa(numa: int, want: int, chunk: int = 1 << 30, cap_s: float = 180.0,
                 need: Optional[int] = None) -> Dict[str, float]:
    """Turn page cache on NUMA node ``numa`` into free memory: touch up to ``want`` bytes of anonymous memory bound
    to that node, then give it back. The pinned arena allocation (cuMemCreate HOST_NUMA) does not make the kernel
    reclaim cache; these faults do, once the node's free memory reaches its watermarks (kswapd below ``low``, direct
    reclaim below ``min``; on these nodes min_free_kbytes is 16.5 GiB). It stops when touching no longer turns file
    pages into free ones (2 s near the watermarks without 1 GiB of file pages going), when the node would keep less
    than 8 GiB of free + file memory, or near ``min`` with less than 4 chunks of file pages left (the OOM killer is
    never invited). ``need`` (bytes the node is to have free, ``reclaim_need``; None: no bound, down to the
    watermarks): short of it and ``NEED_MARGIN``, the start-up's files' page cache is dropped first (``drop_until``,
    no touch: a touch frees cache only from the watermarks); a node that then has the need free is not touched
    (``skipped``); otherwise the touch stops once the free memory and the touch together cover the need and the
    margin ("need met"), so the reclaim frees what is short, and the node keeps the rest of its page cache. Returns
    what it did."""
    import ctypes
    import mmap
    import platform

    t0 = time.monotonic()
    sys_mbind = {"aarch64": 235, "x86_64": 237}.get(platform.machine())
    wm = numa_watermarks(numa)
    judge = wm["high"] + (2 << 30)
    free0 = numa_free_bytes(numa)
    out = {"touched_gib": 0.0, "free_before_gib": free0 / GiB, "wm_high_gib": wm["high"] / GiB}
    if need is not None:
        if free0 < need + NEED_MARGIN:
            out["dropped_gib"] = drop_until(numa, need)
            free0 = numa_free_bytes(numa)
        out.update(need_gib=round(need / GiB, 1), skipped=free0 >= need)
    want = int(want) // chunk * chunk  # (whole chunks: less than one is nothing to touch, never a zero-length map)
    if sys_mbind is None or want <= 0 or out.get("skipped"):
        return out
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    buf = mmap.mmap(-1, want, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    holder = ctypes.c_char.from_buffer(buf)
    try:
        addr = ctypes.addressof(holder)
        mask = (ctypes.c_ulong * 16)()
        mask[numa // 64] = 1 << (numa % 64)
        mpol_bind = 2
        if libc.syscall(sys_mbind, ctypes.c_void_p(addr), ctypes.c_size_t(want), mpol_bind, mask, 1024, 0) != 0:
            out["error"] = f"mbind errno {ctypes.get_errno()}"
            return out
        madv_populate_write = 23
        done = 0
        win_t, win_file = None, None  # progress window while near the watermarks
        while done < want and time.monotonic() - t0 < cap_s:
            m = numa_meminfo(numa)
            free, file = m.get("MemFree", 0), m.get("FilePages", 0) - m.get("Shmem", 0)
            if need is not None and free + done >= need + NEED_MARGIN:  # (what is free once the touch is given back)
                out["stopped"] = "need met"
                break
            if free + file - chunk < (8 << 30):
                out["stopped"] = "nothing left"
                break
            # near the watermarks the kernel turns file pages into free ones (kswapd below low, synchronously below
            # min): go on while it does; 2 s of touching there without 1 GiB of file pages going = unreclaimable
            if free < judge:
                now = time.monotonic()
                if win_t is None:
                    win_t, win_file = now, file
                elif now - win_t >= 2.0:
                    if win_file - file < (1 << 30):
                        out["stopped"] = "no reclaim progress"
                        break
                    win_t, win_file = now, file
                if free < wm["min"] + chunk and file < 4 * chunk:
                    out["stopped"] = "free floor"
                    break
                if free < wm["low"] - chunk:
                    # kswapd is reclaiming (below low): let it bring free memory back instead of touching on toward
                    # min, where every allocation on the node stalls in direct reclaim (touching on there got two ctx
                    # nodes' workers OOM-killed with 220-380 GB of page cache to push out)
                    out["paused"] = out.get("paused", 0) + 1
                    time.sleep(0.02)
                    continue
            else:
                win_t = None
            if libc.madvise(ctypes.c_void_p(addr + done), chunk, madv_populate_write) != 0:
                # older kernels: touch every page
                view = memoryview(buf)[done:done + chunk]
                view[::4096] = b"\x01" * len(range(0, chunk, 4096))
            done += chunk
        out["touched_gib"] = done / GiB
        m = numa_meminfo(numa)
        out["file_left_gib"] = (m.get("FilePages", 0) - m.get("Shmem", 0)) / GiB
    finally:
        del holder
        buf.close()
    out["free_after_gib"] = numa_free_bytes(numa) / GiB
    out["s"] = round(time.monotonic() - t0, 1)
    return out


def drop_page_cache(paths, cap_s: float = 30.0) -> int:
    """Evict the page cache of every file under ``paths`` (posix_fadvise DONTNEED: clean pages, any user). The model's
    weights stay cached on one NUMA node after loading and take that node's free memory. Returns bytes of the files."""
    t0 = time.monotonic()
    total = 0
    for root in paths:
        for d, _, files in os.walk(root):
            for name in files:
                if time.monotonic() - t0 > cap_s:
                    return total
                try:
                    fd = os.open(os.path.join(d, name), os.O_RDONLY)
                except OSError:
                    continue
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    total += os.fstat(fd).st_size
                except OSError:
                    pass
                finally:
                    os.close(fd)
    return total


def drop_until(numa: int, need: Optional[int], paths: Optional[list] = None) -> float:
    """The page cache of the files a start-up leaves behind (``cache_candidates``, or ``paths``) dropped one path after
    another until NUMA node ``numa`` has ``need`` bytes and ``NEED_MARGIN`` free (None: every path). GiB of the files
    dropped."""
    total = 0
    for p in cache_candidates() if paths is None else paths:
        if need is not None and numa_free_bytes(numa) >= need + NEED_MARGIN:
            break
        total += drop_page_cache([p])
    return round(total / GiB, 1)


#: NUMA meminfo fields that say why page cache stayed (logged when a reclaim makes no progress)
CACHE_FIELDS = ("MemFree", "FilePages", "Active(file)", "Inactive(file)", "Dirty", "Writeback", "Mapped", "Shmem",
                "Unevictable", "Mlocked", "AnonPages", "SReclaimable", "SUnreclaim")


def cached_bytes(paths, cap_s: float = 20.0) -> Dict[str, int]:
    """Bytes of page cache resident for the files under each of ``paths`` (mincore over a private mapping of each
    file: nothing is read, nothing is faulted in). {path: bytes}; a path that does not exist is left out; scanning
    stops after ``cap_s`` (what was counted so far is kept)."""
    import ctypes
    import mmap

    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    page = os.sysconf("SC_PAGE_SIZE")
    t0 = time.monotonic()
    out: Dict[str, int] = {}
    for root in paths:
        if not os.path.exists(root):
            continue
        files = [root] if os.path.isfile(root) else (os.path.join(d, n) for d, _, ns in os.walk(root) for n in ns)
        total = 0
        for f in files:
            if time.monotonic() - t0 > cap_s:
                break
            try:
                if not os.path.isfile(f) or os.path.getsize(f) <= 0:
                    continue
                with open(f, "rb") as fh:
                    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_COPY)
            except (OSError, ValueError):
                continue
            try:
                n = (len(mm) + page - 1) // page
                vec = np.zeros(n, dtype=np.uint8)
                head = ctypes.c_char.from_buffer(mm)
                try:
                    if libc.mincore(ctypes.addressof(head), len(mm), vec.ctypes.data) == 0:
                        total += int(np.count_nonzero(vec & 1)) * page
                finally:
                    del head
            finally:
                mm.close()
        out[root] = total
    return out


def numa_reserve_gib(value: str, numa: int) -> float:
    """GiB NUMA node ``numa`` keeps for the system, from a TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB(_WORKER) value: one
    number for every NUMA node ("24"), or one per NUMA node in index order ("40,48": NUMA 0 keeps 40 GiB, NUMA 1 48;
    a NUMA node past the end of the list takes the last one). A GPU worker's memory that grows at run time lands on
    its own NUMA node, so the nodes need not keep the same."""
    vals = [float(x) for x in str(value).split(",") if x.strip()]
    if not vals:
        raise ValueError(f"NUMA reserve {value!r}: no value")
    return vals[min(max(int(numa), 0), len(vals) - 1)]


def arena_gib(numa_free: Optional[int] = None, ranks_on_numa: int = 1, reserve_gib: Optional[float] = None,
              numa: int = 0) -> float:
    """This process's host arena: TRTLLM_ATRIUM_HOST_GIB, else its share of its NUMA node's free memory:
    (``numa_free`` - reserve) / ``ranks_on_numa``, at most TRTLLM_ATRIUM_HOST_MAX_GIB (400). The reserve:
    ``reserve_gib``, else NUMA node ``numa``'s TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB (24, ``numa_reserve_gib``)."""
    explicit = os.environ.get("TRTLLM_ATRIUM_HOST_GIB", "").strip()
    if explicit:
        return float(explicit)
    reserve = (numa_reserve_gib(os.environ.get("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB", "24"), numa)
               if reserve_gib is None else reserve_gib)
    if numa_free is None:
        return 0.0
    return max(0.0, min(max_arena_gib(), (numa_free / GiB - reserve) / max(1, ranks_on_numa)))


def max_arena_gib() -> float:
    """The largest automatic arena: TRTLLM_ATRIUM_HOST_MAX_GIB (400)."""
    return float(os.environ.get("TRTLLM_ATRIUM_HOST_MAX_GIB", "400"))


def reclaim_need(arenas: Optional[int], reserve: int, numa: Optional[int] = None) -> Optional[int]:
    """Bytes a NUMA node is to have free before ``arenas`` automatic arenas are made on it: each at its largest
    (``max_arena_gib``), above the ``reserve`` (bytes, ``host_reserve``) the node keeps below them. The page-cache
    reclaim's target (``reclaim_numa``): the arenas take no more, so cache beyond it is left in place. None (no
    bound: the reclaim goes down to the watermarks, as before the need) when ``arenas`` is None (arenas that take all
    that is free) or a memory cgroup limit is in force (``cgroup.room``: cache
    charged to the job counts against the arenas' room there, which the node's free memory does not show); with
    ``numa``, also when NUMA node ``numa`` cannot reach it (``reclaim_reach``: the arenas take all it can free)."""
    if arenas is None or cgroup.room() is not None:
        return None
    need = int(arenas * max_arena_gib() * GiB) + int(reserve)
    return None if numa is not None and need > reclaim_reach(numa) else need


def reclaim_on() -> bool:
    """Whether the start-up reclaims page cache for an arena: TRTLLM_ATRIUM_RECLAIM (default on), and the arena's size
    automatic (no TRTLLM_ATRIUM_HOST_GIB)."""
    return (os.environ.get("TRTLLM_ATRIUM_RECLAIM", "1") != "0"
            and not os.environ.get("TRTLLM_ATRIUM_HOST_GIB", "").strip())


def reclaim_at_floor(numa: int, need: int) -> Optional[dict]:
    """A host arena's populate met its floor (``hostd/arena.HostArena``): the node took memory after the arena was
    sized (page tables, page cache of the model or other files, the other NUMA node's spill). With the reclaim on and
    a chunk or more of reclaimable page cache on the node, page cache is reclaimed now for ``need`` bytes free (the
    floor and what is left to populate; ``reclaim_numa``: the start-up's files dropped first, then touched for what is
    still short) and the dict says what it did; else None."""
    if not reclaim_on() or reclaimable(numa_meminfo(numa)) < GiB:
        return None
    return reclaim_numa(numa, reclaim_want(numa), need=need)


def reclaimable(m: Dict[str, int]) -> int:
    """Page cache the reclaim can turn into free memory, from a NUMA node's meminfo ``m``: file pages less shared
    memory (no swap to put it in) and mapped ones. A mapped shared page counts in both Shmem and Mapped, and the
    overlap is not reported: it is taken whole, so a --shared host daemon's memfd arena (in both) counts once."""
    return m.get("FilePages", 0) - max(m.get("Shmem", 0), m.get("Mapped", 0))


def reclaim_reach(numa: int) -> int:
    """The most NUMA node ``numa`` can have free after a reclaim: its free memory and its reclaimable page cache."""
    m = numa_meminfo(numa)
    return m.get("MemFree", 0) + reclaimable(m)


def host_reserve(numa: int, worker: bool = False, less: int = 0) -> tuple:
    """What NUMA node ``numa`` keeps for its processes and the kernel below a host arena: (bytes, where the asked value
    came from). Asked: TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB for that NUMA node (default 24, ``numa_reserve_gib``), on a
    ``worker`` node (one that runs only GPU workers) TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER when set (measured: +480
    GiB of arenas at 5 ctx + 4 gen). At least the kernel's unboosted high watermark + 2 GiB and min watermark + 16 GiB:
    the node's processes still take memory after the arena is sized (CUDA graphs, transfer buffers: free memory per
    NUMA node fell by up to 10 GiB after sizing, measured over many runs) above the min watermark (~8 GiB); with 16
    GiB, runs lost a server to the kernel's out-of-memory killer. ``less``: bytes off the asked value (the watermark
    boost a cleared node no longer holds as min, unboost.py), never below those two floors."""
    var = "TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB"
    base = os.environ.get(var, "24")
    if worker and os.environ.get(var + "_WORKER", "").strip():
        var += "_WORKER"
        base = os.environ[var]
    # one value, or one per NUMA node: what a node's processes grow by at run time lands on their own NUMA node, so
    # a node whose processes grow more can keep more without the other keeping it too
    asked = numa_reserve_gib(base, numa)
    wm = numa_watermarks(numa)
    reserve = max(asked * GiB - int(less), wm["high"] - wm["boost"] + (2 << 30), wm["min"] - wm["boost"] + (16 << 30))
    return int(reserve), f"{var}={base} -> NUMA {numa}: {asked:g} GiB"


def reclaim_want(numa: int) -> int:
    m = numa_meminfo(numa)
    wm = numa_watermarks(numa)
    # TRTLLM_ATRIUM_RECLAIM_FLOOR: "high" (default) stops at the high watermark; "min" pushes the cache out down to the
    # min watermark: +10-15 GiB per NUMA node, but every allocation on the node meets direct reclaim meanwhile, and a
    # gen node was killed for out of memory during start-up with it
    floor = wm["min"] if os.environ.get("TRTLLM_ATRIUM_RECLAIM_FLOOR", "high") == "min" else wm["high"]
    want = m.get("MemFree", 0) + reclaimable(m) - (floor - wm["boost"]) - (2 << 30)
    return cgroup.cap_want(int(max(0, want)))  # (TRTLLM_ATRIUM_CGROUP_MARGIN_GIB: under the cgroup limit)


def revive(numa: int, paths: list) -> Optional[dict]:
    """TRTLLM_ATRIUM_HOST_UNBOOST=1, before the page cache of NUMA node ``numa`` is pushed out: a node kswapd gave up
    on (zoneinfo ``node_unreclaimable`` 1, left by a previous job's arenas) ignores the wakeups that reclaim relies on,
    and the cache the start-up put there stays (unboost.py). The clear's direct reclaim makes it reclaimable first;
    with no arena made yet its touch goes from far above the watermarks (200-300 GiB at ~11 GiB/s), so its time limit
    is the reclaim's (180 s). What the clear did, or None when the node is reclaimable."""
    from . import unboost as U

    if not U.zone_state(numa)["unreclaimable"]:
        return None
    out = U.clear(numa, paths, cap_s=180.0)
    drop_page_cache(paths)  # (the page cache the clear read)
    return out


def reclaim_numa_all(numa: int, need: Optional[int], warn: Optional[Callable[[str], None]] = None) -> dict:
    """Page cache on the NUMA node (less mapped and shmem pages) becomes free memory until the node has ``need``
    bytes free (``reclaim_need``; the start-up's files dropped first, none touched when that is enough; None: no
    bound): anonymous memory bound to the node is touched, at most down to the kernel's (unboosted) high watermark +
    2 GiB (the min one with TRTLLM_ATRIUM_RECLAIM_FLOOR=min, see ``reclaim_want``), and given back (one process per
    node: a share per process only pushes when the processes arrive at the same time). When it stops with "no
    reclaim progress" and
    TRTLLM_ATRIUM_RECLAIM_RETRY_GIB (48) or more of file pages left: ``reclaim_harder``, for the same need (the last
    process's reclaim, under a boosted watermark, routinely stops with 16-26 GiB of inactive file pages, and a retry
    there gained nothing in ~10 s; the losses to fix were 119-239 GiB). ``warn``: where the retry's line goes (None:
    nowhere; the caller logs the returned dict)."""
    out = reclaim_numa(numa, reclaim_want(numa), need=need)
    left = out.get("file_left_gib", 0.0)
    if out.get("stopped") == "no reclaim progress" and left >= float(
            os.environ.get("TRTLLM_ATRIUM_RECLAIM_RETRY_GIB", "48")):
        out["retry"] = reclaim_harder(numa, left, need, warn)
    return out


def cache_candidates() -> list:
    """Files whose page cache a start-up leaves behind: TRTLLM_ATRIUM_DROP_CACHE_PATHS (the model), the drafter
    (TRTLLM_ATRIUM_CACHE_SCAN_PATHS, default /dflash2), the compile / kernel caches and /root/.cache."""
    paths = [p for p in os.environ.get("TRTLLM_ATRIUM_DROP_CACHE_PATHS", "").split(":") if p]
    paths += [p for p in os.environ.get("TRTLLM_ATRIUM_CACHE_SCAN_PATHS", "/dflash2").split(":") if p]
    paths += [os.environ[k] for k in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR",
                                      "XDG_CACHE_HOME", "HF_HOME") if os.environ.get(k)]
    paths.append("/root/.cache")
    return [p for i, p in enumerate(paths) if p not in paths[:i] and os.path.exists(p)]


def sync_bounded(timeout_s: float):
    """sync(2) in a daemon thread, waited for at most ``timeout_s``: seconds it took, or "timeout"."""
    t0 = time.monotonic()
    th = threading.Thread(target=os.sync, name="atrium-sync", daemon=True)
    th.start()
    th.join(timeout_s)
    return "timeout" if th.is_alive() else round(time.monotonic() - t0, 1)


def try_drop_caches() -> str:
    """Drop the node's clean page cache (vm.drop_caches = 1; the nodes are allocated exclusively). "ok" or why not."""
    if os.environ.get("TRTLLM_ATRIUM_RECLAIM_DROP_CACHES", "1") == "0":
        return "off"
    try:
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("1\n")
        return "ok"
    except OSError as exc:
        return f"errno {exc.errno}"


def reclaim_harder(numa: int, left_gib: float, need: Optional[int],
                   warn: Optional[Callable[[str], None]] = None) -> dict:
    """A reclaim left ``left_gib`` of file pages that touching could not push out (seen: 168-239 GiB on one NUMA node
    of two gen nodes, arenas of 110 / 178 GiB instead of ~340; a node arrived with 133 GiB cached and 31 GB dirty from
    a previous job). Says what holds the cache (the NUMA node's meminfo split, the resident bytes of the candidate
    files), writes dirty pages back (sync, at most TRTLLM_ATRIUM_RECLAIM_SYNC_S = 60 s; dirty pages cannot be
    dropped or reclaimed before), drops the candidates' cache and, if the node is still short of ``need``, its clean
    cache (``drop_until``: as much as the need asks; None: all of it), and reclaims once more for the same need."""
    m = numa_meminfo(numa)
    r = {"meminfo_gib": {k: round(m[k] / GiB, 1) for k in CACHE_FIELDS if k in m}}
    cands = cache_candidates()
    r["cached_gib"] = {p: round(b / GiB, 1) for p, b in cached_bytes(cands).items()}
    if m.get("Dirty", 0) + m.get("Writeback", 0) >= GiB:
        r["sync_s"] = sync_bounded(float(os.environ.get("TRTLLM_ATRIUM_RECLAIM_SYNC_S", "60")))
    r["dropped_gib"] = drop_until(numa, need, cands)
    short = need is None or numa_free_bytes(numa) < need
    r["drop_caches"] = try_drop_caches() if short else "need met"
    r["again"] = reclaim_numa(numa, reclaim_want(numa), need=need)
    if warn is not None:
        warn(f"[atrium] NUMA {numa}: the page-cache reclaim made no progress with {left_gib:.1f} GiB of file pages "
             f"left; retried: {r}")
    return r


def local_ips() -> set:
    """This node's IPv4 addresses (the kernel's LOCAL routes; no subprocess)."""
    ips = set()
    try:
        ips.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    try:
        with open("/proc/net/fib_trie") as f:
            prev = None
            for line in f:
                t = line.strip()
                if t.startswith("|--"):
                    prev = t.split()[1]
                elif t.startswith("/32 host LOCAL") and prev:
                    ips.add(prev)
    except OSError:
        pass
    ips.discard("127.0.0.1")
    return ips


def ips_of(name: str) -> set:
    try:
        return set(socket.gethostbyname_ex(name)[2])
    except OSError:
        return {name}


def service_host() -> str:
    svc = os.environ.get("TRTLLM_ATRIUM_SERVICE", "")
    svc = svc[5:] if svc.startswith("file:") else svc  # (as client.resolve_service reads it)
    try:
        if svc and not svc.startswith("tcp://") and os.path.exists(svc):
            svc = (open(svc).read().split() or [""])[0]  # (the address; a token may follow)
    except OSError:
        return ""
    return svc.replace("tcp://", "").rsplit(":", 1)[0] if svc else ""


def node_infra(host: str, role: str, infos) -> str:
    """Why this node runs more than GPU workers, "" when it runs only them: the job's batch host (the srun launch node,
    the orchestrator), the frontend head (HEAD_NODE_IP), atrium's directory (the service address), or the benchmark
    client: on gen, TRTLLM_ATRIUM_CLIENT_NODE names its node: ``last_gen`` (default) the node of the group's highest
    rank, ``first_gen`` the node of its lowest (a launcher that runs the frontend and the client beside the gen
    server's first ranks, where HEAD_NODE_IP names another node), ``none`` no gen node. A worker's lean reserve on the
    client's node got it OOM-killed while the client was not counted; on the first gen node, it ran the node's NUMA
    nodes down to the kernel's min watermark late in an hour, and the ranks' paged-out code stalled the server."""
    ips = local_ips()
    for why, var in (("batch host", "SLURM_LAUNCH_NODE_IPADDR"), ("frontend head", "HEAD_NODE_IP")):
        v = os.environ.get(var, "").strip()
        if v and ips_of(v) & ips:
            return why
    svc = service_host()
    if svc and ips_of(svc) & ips:
        return "directory"
    client = os.environ.get("TRTLLM_ATRIUM_CLIENT_NODE", "last_gen").strip()
    if client not in ("last_gen", "first_gen", "none"):
        raise ValueError(f"TRTLLM_ATRIUM_CLIENT_NODE={client!r}: last_gen, first_gen or none")
    if role == "gen" and client != "none" and infos:
        pick = max if client == "last_gen" else min
        if pick(infos, key=lambda x: x[2])[0] == host:
            return f"client ({client.replace('_', ' ')} node)"
    return ""
