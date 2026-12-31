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
"""Clearing the watermark boost a host arena leaves on its NUMA node (``TRTLLM_ATRIUM_HOST_UNBOOST=1``).

What happens without it (GB300, kernel 6.8, 64 KiB pages, so a pageblock is 512 MiB): a host arena allocated with
cuMemCreate (pinned, unmovable) falls back across migratetypes many times. Every fallback raises the NUMA node's
watermark boost by a pageblock and wakes kswapd, whose boosted passes reclaim nothing: 16 passes in a row scanned 0
pages. The node is then unreclaimable (zoneinfo ``node_unreclaimable`` 1), kswapd ignores every later wakeup, and the
boost stays at its maximum, ``watermark_boost_factor`` x the high watermark (18.6 GiB per NUMA node), for the whole
run. The kernel holds that much more as its min watermark, which the arena's reserve has to leave free.

The boost goes as soon as one reclaim on the node succeeds. ``clear`` makes that happen from a process, without
touching any kernel setting:
1. it puts clean page cache on the node (a thread bound to the node reads files);
2. it takes the node's free memory just below its boosted min watermark with anonymous memory bound to the node, in
   steps. Direct reclaim then reclaims that cache, which makes the node reclaimable again. One more step wakes kswapd,
   which now answers, and its pass drops the boost;
3. it gives everything back.
It stops at the first sign of success, at a floor 2 GiB below the boosted min watermark (always above the unboosted
min), or at a time limit. It skips the node when no page cache could be made: direct reclaim would have nothing to
take.

A cuMemCreate allocation makes the node unreclaimable again, so the arena is allocated first and cleared after
(connector ``_create_backend``); an arena of anonymous memory (the host daemon's) does not boost.

The state outlives the job that caused it: freeing memory does not end it, only a successful reclaim on the node
does. A node a previous job left unreclaimable usually recovers during the start-up, when both NUMA nodes fill and
an allocation reclaims directly. When only one fills, the kernel takes the page cache from the other node instead
and nothing reclaims on the first. Its cache then stays (clean file pages, 150-400 GiB seen): the page-cache reclaim
before the arenas touches memory only down to the watermarks and relies on kswapd. So with the switch on, a node
still unreclaimable when that reclaim starts is cleared first (``hostmem.revive``).
"""

import ctypes
import os
import platform
import threading
import time
from typing import Callable, Dict, List, Optional

GiB = 1 << 30
#: below this a boost is noise
BOOST_EPS = 64 << 20
_MPOL_BIND = 2
_MADV_NOHUGEPAGE, _MADV_POPULATE_WRITE = 15, 23
_SYSCALLS = {"aarch64": {"mbind": 235, "set_mempolicy": 237}, "x86_64": {"mbind": 237, "set_mempolicy": 238}}

__all__ = ["at_end", "clear", "enabled", "grows", "host_lock", "host_lock_path", "late", "late_clear", "late_room",
           "late_times", "max_boost", "memory_nodes", "rechecks", "settle_s", "zone_state"]


def enabled(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    return (environ.get("TRTLLM_ATRIUM_HOST_UNBOOST", "0") or "0").strip() == "1"


def grows(environ=None) -> bool:
    """Whether the start-up grows the last arena of a NUMA node by the boost it cleared
    (TRTLLM_ATRIUM_HOST_UNBOOST_GROW, default 1). 0: the boost is cleared (the node made reclaimable) and the arena
    keeps the full reserve. Measured, the growth step itself brings the boost back: on most NUMA nodes it was at its
    maximum again, the node unreclaimable, within seconds of the larger arena or of the second clear (which runs about
    3 GiB above the boosted floor), before the NIC agents opened. The kernel's floor rose with it (8.3 -> 26.9 GiB) and
    an allocation bound to the node was OOM-killed. Without the growth it came back on 4 of about 140 NUMA nodes over
    six runs (a few GiB of driver memory no process maps, or a large page-cache read, made the node unreclaimable),
    held by the full reserve and the nodes' page cache."""
    environ = os.environ if environ is None else environ
    return (environ.get("TRTLLM_ATRIUM_HOST_UNBOOST_GROW", "1") or "1").strip() != "0"


def at_end(environ=None) -> bool:
    """Whether the clear waits until every arena of the node exists (TRTLLM_ATRIUM_HOST_UNBOOST_AT_END, default 0).

    Measured with the default: the last process of a NUMA node cleared its node right after its own arena; the
    other NUMA node's last arena, allocated in the same turn, then brought the first node's boost back within seconds
    (16 boosted kswapd passes, the node unreclaimable), and without the growth nothing cleared it again for the rest of
    the run. With 1, the clear runs once the turn loop is over, one NUMA node of a host after another, and again
    (``settle_s`` later, ``rechecks`` times at most) while a clear of the round pressed its node: a press can bring the
    other NUMA node's boost back. Without the growth (``_GROW=0``) that is the only clear; with it, the growth's own
    clears stay where they are and these follow them."""
    environ = os.environ if environ is None else environ
    return (environ.get("TRTLLM_ATRIUM_HOST_UNBOOST_AT_END", "0") or "0").strip() == "1"


def settle_s(environ=None) -> float:
    """The wait between the clear at the end of the sizing and its re-check (TRTLLM_ATRIUM_HOST_UNBOOST_SETTLE_S,
    default 5 s): long enough for the other NUMA node's clear and the arenas' last allocations to have happened."""
    environ = os.environ if environ is None else environ
    return max(0.0, float(environ.get("TRTLLM_ATRIUM_HOST_UNBOOST_SETTLE_S", "5") or 5))


def rechecks(environ=None) -> int:
    """The rounds of clearing after the first at the end of the sizing (TRTLLM_ATRIUM_HOST_UNBOOST_RECHECKS, default
    2): each runs only while a clear of the round before pressed its node."""
    environ = os.environ if environ is None else environ
    return max(0, int(environ.get("TRTLLM_ATRIUM_HOST_UNBOOST_RECHECKS", "2") or 2))


def zone_state(numa: int, path: str = "/proc/zoneinfo") -> Dict[str, int]:
    """NUMA node ``numa`` from /proc/zoneinfo: free pages and min / low / high / boost (bytes, its zones summed; min /
    low / high include the boost), and ``unreclaimable`` (1: kswapd gave up on the node and ignores its wakeups)."""
    page = os.sysconf("SC_PAGE_SIZE")
    out = {"free": 0, "min": 0, "low": 0, "high": 0, "boost": 0, "unreclaimable": 0}
    node = None
    with open(path) as f:
        for line in f:
            p = line.split()
            if line.startswith("Node "):
                node = int(p[1].rstrip(","))
                continue
            if node != int(numa) or not p:
                continue
            if p[0] == "pages" and len(p) >= 3 and p[1] == "free":
                out["free"] += int(p[2]) * page
            elif p[0] in ("min", "low", "high", "boost") and len(p) == 2:
                out[p[0]] += int(p[1]) * page
            elif p[0] == "node_unreclaimable:":
                out["unreclaimable"] = max(out["unreclaimable"], int(p[1]))
    return out


def max_boost(numa: int, state: Optional[Dict[str, int]] = None,
              factor_path: str = "/proc/sys/vm/watermark_boost_factor") -> int:
    """The largest boost the kernel puts on NUMA node ``numa``: watermark_boost_factor / 10000 x its unboosted high
    watermark (bytes; 0 when the factor cannot be read)."""
    try:
        with open(factor_path) as f:
            factor = int(f.read().strip())
    except (OSError, ValueError):
        return 0
    s = state if state is not None else zone_state(numa)
    return int((s["high"] - s["boost"]) * factor // 10000)


def _gib(s: Dict[str, int]) -> Dict[str, float]:
    return {k: (round(v / GiB, 2) if k != "unreclaimable" else int(v)) for k, v in s.items()}


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.syscall.restype = ctypes.c_long
    return libc


def _mask(numa: int):
    mask = (ctypes.c_ulong * 16)()
    mask[numa // 64] = 1 << (numa % 64)
    return mask


def files_under(paths: List[str]) -> List[str]:
    out = []
    for root in paths:
        if os.path.isfile(root):
            out.append(root)
            continue
        for d, _, names in sorted(os.walk(root)):
            out += [os.path.join(d, n) for n in sorted(names)]
    return out


def make_cache(numa: int, paths: List[str], nbytes: int, cap_s: float = 30.0) -> int:
    """Read up to ``nbytes`` of the files under ``paths`` from a thread bound to NUMA node ``numa`` (set_mempolicy
    MPOL_BIND: a thread's own policy), each file's cached pages dropped first (posix_fadvise DONTNEED), so the page
    cache lands on that node. Returns the bytes read (0 when the thread could not bind)."""
    done = {"n": 0}

    def run():
        libc = _libc()
        nr = _SYSCALLS[platform.machine()]["set_mempolicy"]
        if libc.syscall(nr, _MPOL_BIND, _mask(numa), 1024) != 0:
            return
        t0 = time.monotonic()
        for path in files_under(paths):
            if done["n"] >= nbytes or time.monotonic() - t0 > cap_s:
                break
            try:
                fd = os.open(path, os.O_RDONLY)
            except OSError:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                while done["n"] < nbytes and time.monotonic() - t0 <= cap_s:
                    b = os.read(fd, 16 << 20)
                    if not b:
                        break
                    done["n"] += len(b)
            except OSError:
                pass
            finally:
                os.close(fd)

    th = threading.Thread(target=run, name="atrium-unboost-cache", daemon=True)
    th.start()
    th.join(cap_s + 5.0)
    return done["n"]


class _Touch:
    """Anonymous memory bound to NUMA node ``numa`` (``size`` bytes of address space), populated step by step;
    ``close`` gives it all back."""

    def __init__(self, numa: int, size: int):
        self.libc = libc = _libc()
        self.size = int(size)
        self.done = 0
        addr = libc.mmap(None, self.size, 0x3, 0x02 | 0x20 | 0x4000, -1, 0)  # rw, private | anonymous | noreserve
        if addr is None or addr == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "mmap")
        self.addr = int(addr)
        try:
            nr = _SYSCALLS[platform.machine()]["mbind"]
            if libc.syscall(nr, ctypes.c_void_p(self.addr), ctypes.c_size_t(self.size), _MPOL_BIND, _mask(numa),
                            1024, 0) != 0:
                raise OSError(ctypes.get_errno(), "mbind")
            libc.madvise(ctypes.c_void_p(self.addr), self.size, _MADV_NOHUGEPAGE)
        except Exception:
            self.close()
            raise

    def step(self, n: int) -> bool:
        n = min(int(n), self.size - self.done)
        if n <= 0:
            return False
        if self.libc.madvise(ctypes.c_void_p(self.addr + self.done), n, _MADV_POPULATE_WRITE) != 0:
            return False
        self.done += n
        return True

    def close(self) -> None:
        if self.addr:
            self.libc.munmap(ctypes.c_void_p(self.addr), self.size)
            self.addr = 0


def clear(numa: int, paths: List[str], cache_bytes: int = 8 * GiB, step: int = 256 << 20,
          below_min: int = 2 * GiB, cap_s: float = 60.0, settle_s: float = 10.0,
          state: Callable[[int], Dict[str, int]] = zone_state, cache: Callable = make_cache,
          touch: Callable = _Touch, now: Callable[[], float] = time.monotonic,
          sleep: Callable[[float], None] = time.sleep) -> dict:
    """Clear NUMA node ``numa``'s watermark boost (module docstring). Returns what it found and did: ``result``
    ("nothing to do", "cleared", "skipped: ...", "not cleared: ..."), the node ``before`` and ``after`` (GiB),
    ``cache_gib`` read, ``touched_gib``, ``s``. Idempotent: a reclaimable node without a boost is left alone."""
    t0 = now()
    s0 = state(numa)
    out = {"numa": int(numa), "before": _gib(s0)}

    def done(result, s1=None):
        out.update(result=result, after=_gib(s1 if s1 is not None else state(numa)), s=round(now() - t0, 1))
        return out

    def clean(s):
        return s["boost"] < BOOST_EPS and not s["unreclaimable"]

    if clean(s0):
        return done("nothing to do", s0)
    if not paths:
        return done("skipped: no files to make page cache from")
    out["cache_gib"] = round(cache(numa, paths, cache_bytes) / GiB, 2)
    if out["cache_gib"] < 1.0:
        return done("skipped: no page cache could be made on the node")
    floor = s0["min"] - below_min  # (the boosted min: direct reclaim starts below it; >= the unboosted min - 2 GiB)
    t = None
    why = "time limit"
    try:
        s = state(numa)
        # address space only (MAP_NORESERVE): what bounds the touch is the floor, checked at every step. The room
        # down to the floor plus half again: memory freed elsewhere meanwhile (10 GiB during a 213 GiB touch) once
        # ended a touch sized to the room before free memory reached the min watermark
        room = max(0, s["free"] - floor)
        t = touch(numa, room + max(16 * GiB, room // 2))
        while now() - t0 < cap_s:
            s = state(numa)
            # done once the node is reclaimable: kswapd takes a boost on its next pass (an unreclaimable node may
            # have none: a boost goes with kswapd's last pass, the failures stay)
            if not s["unreclaimable"] and (s0["unreclaimable"] or s["boost"] < BOOST_EPS):
                why = None
                # one more step: below the low watermark it wakes kswapd, which now answers and drops the boost in
                # that pass (a direct reclaim at the touch's last page left no allocation after it, and the boost
                # stayed with kswapd asleep)
                if s["free"] - step >= floor:
                    t.step(step)
                break
            if s["free"] - step < floor:
                why = f"floor ({floor / GiB:.1f} GiB free)"
                break
            if not t.step(step):
                why = "allocation stopped"
                break
    finally:
        if t is not None:
            out["touched_gib"] = round(t.done / GiB, 2)
            t.close()
    end = now() + settle_s
    s1 = state(numa)
    while not clean(s1) and now() < end:  # (kswapd's next pass drops the boost)
        sleep(0.2)
        s1 = state(numa)
    if clean(s1):
        return done("cleared", s1)
    return done(f"not cleared: {why or 'kswapd kept the boost'}", s1)


# ------------------------------------------------------------------ the clear after the start-up (UNBOOST_LATE)
def late(environ=None) -> bool:
    """Whether the last process of each NUMA node clears its node again after the start-up
    (TRTLLM_ATRIUM_HOST_UNBOOST_LATE, default 0; needs TRTLLM_ATRIUM_HOST_UNBOOST=1).

    Measured with the growth off, the boost came back after the sizing's clears on a few NUMA nodes and stayed for the
    whole run, since nothing clears it after the start-up:
    - 50-80 s after the sizing, with no page-cache growth: the drivers' own memory kept growing after the arenas (no
      process maps it), some of it fell back across migratetypes, and the boosted kswapd passes that followed added
      up to 16;
    - 90-110 s after the sizing on the node that also runs the benchmark client: about 60 GiB of page cache in 20 s,
      just before the client's step started there.
    ``late_clear`` checks each node once, ``late_times()[0]`` after the worker is up (by then both are over), and once
    more ``late_times()[1]`` later; it clears only a node that is boosted or unreclaimable, one NUMA node of a host at
    a time, and never when another NUMA node of the host is short of room for what a press pushes onto it."""
    environ = os.environ if environ is None else environ
    return (environ.get("TRTLLM_ATRIUM_HOST_UNBOOST_LATE", "0") or "0").strip() == "1"


def late_times(environ=None):
    """(first, recheck) seconds (TRTLLM_ATRIUM_HOST_UNBOOST_LATE_S, default "120,300"): the first check that long
    after the worker is up, the re-check that long after the first; a re-check of 0 is none."""
    environ = os.environ if environ is None else environ
    raw = (environ.get("TRTLLM_ATRIUM_HOST_UNBOOST_LATE_S", "120,300") or "120,300").split(",")
    vals = [max(0.0, float(x)) for x in raw if x.strip()] + [0.0, 0.0]
    return vals[0], vals[1]


def late_room(environ=None) -> int:
    """The room, free memory above zoneinfo's min, every other NUMA node of the host must have for a press
    (TRTLLM_ATRIUM_HOST_UNBOOST_LATE_ROOM_GIB, default 16 GiB, bytes): a press can push allocations onto it."""
    environ = os.environ if environ is None else environ
    return int(float(environ.get("TRTLLM_ATRIUM_HOST_UNBOOST_LATE_ROOM_GIB", "16") or 16) * GiB)


def memory_nodes(root: str = "/sys/devices/system/node") -> List[int]:
    """The NUMA nodes of this host that have memory."""
    out = []
    try:
        names = os.listdir(root)
    except OSError:
        return out
    for n in sorted(names):
        if not (n.startswith("node") and n[4:].isdigit()):
            continue
        try:
            with open(os.path.join(root, n, "meminfo")) as f:
                total = next((int(line.split()[3]) for line in f if "MemTotal:" in line), 0)
        except (OSError, ValueError, IndexError):
            continue
        if total > 0:
            out.append(int(n[4:]))
    return out


def host_lock_path(environ=None) -> str:
    """What the host's processes lock around a press, so that one NUMA node of a host is pressed at a time
    (TRTLLM_ATRIUM_HOST_UNBOOST_LOCK): a file path (flock), or by default ``@atrium-unboost-<Slurm job>``, an abstract
    Unix socket name that one process at a time can bind. The socket lives in the network namespace the job's steps
    share, needs no file (logind's RemoveIPC empties /dev/shm when a session on the node ends), and goes with its
    process."""
    environ = os.environ if environ is None else environ
    p = (environ.get("TRTLLM_ATRIUM_HOST_UNBOOST_LOCK", "") or "").strip()
    return p or f"@atrium-unboost-{environ.get('SLURM_JOB_ID', 'local')}"


class host_lock:
    """An exclusive host-wide lock for the length of a ``with`` block: ``@name`` binds the abstract Unix socket
    ``name`` (retrying every ``poll_s`` while another process holds it), a path takes a flock on that file. If the
    lock cannot be had at all (no such file system, no sockets), the block runs without it."""

    def __init__(self, spec: str, poll_s: float = 0.05):
        self.spec, self.poll_s = spec, poll_s
        self.fd, self.sock = None, None

    def __enter__(self):
        if self.spec.startswith("@"):
            import socket

            name = "\0" + self.spec[1:]
            while True:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    s.bind(name)
                    self.sock = s
                    return self
                except OSError as exc:
                    s.close()
                    if getattr(exc, "errno", None) != 98:  # (EADDRINUSE: held; anything else: no lock to be had)
                        return self
                time.sleep(self.poll_s)
        import fcntl

        try:
            self.fd = os.open(self.spec, os.O_CREAT | os.O_RDWR, 0o666)
            fcntl.flock(self.fd, fcntl.LOCK_EX)
        except OSError:
            if self.fd is not None:
                os.close(self.fd)
            self.fd = None
        return self

    def __exit__(self, *exc):
        if self.sock is not None:
            self.sock.close()
            self.sock = None
        if self.fd is not None:
            import fcntl

            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None
        return False


def late_clear(numa: int, paths: List[str], others: List[int], times=(120.0, 300.0), room: int = 16 * GiB,
               state: Callable[[int], Dict[str, int]] = zone_state, do_clear: Callable = None,
               lock: Callable = None, after: Callable = None, log: Callable = None,
               sleep: Callable[[float], None] = time.sleep) -> List[dict]:
    """TRTLLM_ATRIUM_HOST_UNBOOST_LATE=1 (``late``): check NUMA node ``numa`` ``times[0]`` s from now and once more
    ``times[1]`` s after that (0: no re-check). A node with no boost and reclaimable is left alone ("nothing to do",
    no press). Otherwise, if every NUMA node in ``others`` has at least ``room`` bytes free above zoneinfo's min, the
    node is cleared (``clear``) under ``lock()`` (one NUMA node of a host at a time), and ``after()`` runs (dropping
    the page cache the clear read); if not, it is skipped. Grows nothing. Returns each check's record, with ``"when"``
    ("late", "late re-check"); ``log`` gets each as it is made."""
    do_clear = clear if do_clear is None else do_clear
    out = []
    for k, wait in enumerate(times[:2]):
        if k and wait <= 0:
            break
        sleep(wait)
        s = state(numa)
        if s["boost"] < BOOST_EPS and not s["unreclaimable"]:
            rec = {"numa": int(numa), "before": _gib(s), "result": "nothing to do"}
        else:
            short = []
            for o in others:
                so = state(o)
                if so["free"] - so["min"] < room:
                    short.append((int(o), round((so["free"] - so["min"]) / GiB, 1)))
            if short:
                rec = {"numa": int(numa), "before": _gib(s),
                       "result": f"skipped: NUMA node {short[0][0]} has {short[0][1]} GiB above its floor "
                                 f"(< {room / GiB:.0f})"}
            else:
                cm = lock() if lock is not None else None
                if cm is not None:
                    cm.__enter__()
                try:
                    rec = dict(do_clear(numa, paths))
                    if after is not None:
                        after()
                finally:
                    if cm is not None:
                        cm.__exit__(None, None, None)
        rec["when"] = "late" if k == 0 else "late re-check"
        out.append(rec)
        if log is not None:
            log(rec)
    return out
