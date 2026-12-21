#!/usr/bin/env python3
"""NVLink L3 v2 pool service (``nixl_dram_l3.py``):

Built on the stage-2 NVLink fabric-exported pool service + Wave 4A-Evict ``two_class`` eviction policy, adding:
  1. Fast control plane: ``msgspec.msgpack`` binary RPC framing (auto-negotiated via ``hello`` with seamless
     JSON fallback so v1 and v2 clients/servers interoperate cleanly).
  2. Compact 16-byte keys (``--compact-keys``): stores 16-byte ``blake2b(digest_size=16)`` digests in ``SlabIndex``
     (atomic GC-untracked ``bytes``; ~3x smaller index key footprint & ~5x smaller msgpack wire keys).
  3. Lookup-lease reuse (``pin_on_lookup`` via ``exists(..., pin=True)``): pins existing slots during the read
     existence probe so ``batch_get_into`` skips the redundant ``lookup`` RPC round-trip.
  4. Eviction-gated prefix-head refresh (``--touch-prefix``, ``--touch-gate evict|pressure|always``):
     refreshes upstream prefix-head timestamps/tier on downstream tail hits ONLY on stores actively evicting
     (0% overhead when under-capacity), layered cleanly on ``two_class`` (``--demote-on-promote`` OFF by default).

Stdlib + pyzmq (+ optional msgspec for binary framing); nixl only for the nixl transport.
"""

import argparse
import collections
import concurrent.futures
import ctypes
import gc
import json
import mmap
import os
import platform
import queue
import re
import signal
import socket
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from hashlib import blake2b as _blake2b

try:
    import msgspec as _msgspec

    if not (
        hasattr(_msgspec, "msgpack")
        and hasattr(_msgspec.msgpack, "Encoder")
        and hasattr(_msgspec.msgpack, "Decoder")
    ):
        _msgspec = None
except Exception:
    _msgspec = None

PROTO = 1
COMPACT_KEY_BYTES = 16
SHM_PREFIX = "nixl_dram_l3."
L4_PREFIX = "l3b-l4."
# alloc/lookup codes, shared with the client (nixl_dram_client.py)
EXISTS, BUSY, NO_SPACE, TOO_BIG = -1, -2, -3, -4
GIB, MIB = 1 << 30, 1 << 20

SYSFS_NODE = "/sys/devices/system/node"
SYSFS_IB = "/sys/class/infiniband"
RDMA_LINKS = (
    "InfiniBand",
    "Ethernet",
)  # IB or RoCE, never both in one list; InfiniBand wins a tie (pick_layer)
BITS = 1024
NR = {
    "aarch64": {"mbind": 235, "get_mempolicy": 236, "set_mempolicy": 237},
    "x86_64": {"mbind": 237, "set_mempolicy": 238, "get_mempolicy": 239},
}
MPOL_MODES = {
    0: "default",
    1: "preferred",
    2: "bind",
    3: "interleave",
    4: "local",
    5: "preferred_many",
    6: "weighted_interleave",
}
MPOL_BIND, MPOL_MF_STRICT, MPOL_MF_MOVE = 2, 1, 2
PROT_RW, MAP_SHARED, MAP_PRIVATE, MAP_ANONYMOUS, MAP_NORESERVE = (
    3,
    0x01,
    0x02,
    0x20,
    0x4000,
)
MADV_DONTNEED, MADV_HUGEPAGE = 4, 14

libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.syscall.restype = ctypes.c_long


def say(msg):
    print(msg, flush=True)


def compact_key(key) -> bytes:
    """Canonical 16-byte blake2b digest for an L3 object key (passes through 16-byte bytes untouched).

    Intentionally uncached on the server: msgpack clients send 16-byte bytes directly on the wire so
    this only runs for JSON-fallback clients, and avoiding an LRU prevents retaining string keys in RAM.
    """
    if type(key) is bytes:
        if len(key) == COMPACT_KEY_BYTES:
            return key
        return _blake2b(key, digest_size=COMPACT_KEY_BYTES).digest()
    return _blake2b(str(key).encode("utf-8"), digest_size=COMPACT_KEY_BYTES).digest()


# --------------------------------------------------------------------------------------------- NUMA and memory


def meminfo(sysfs=SYSFS_NODE):
    """{node: {field: kB}} for every NUMA node with memory (GPU-memory nodes report MemTotal 0)."""
    nodes = {}
    for d in sorted(os.listdir(sysfs)):
        if not re.fullmatch(r"node\d+", d):
            continue
        m = {}
        with open(os.path.join(sysfs, d, "meminfo")) as f:
            for line in f:
                hit = re.match(r"Node \d+ (\S+):\s+(\d+)", line)
                if hit:
                    m[hit.group(1)] = int(hit.group(2))
        if m.get("MemTotal", 0) > 0:
            nodes[int(d[4:])] = m
    return nodes


def available_kb(m):
    """What a node can still hand out: free pages, clean file LRU and reclaimable slab (the NUMA guard's measure)."""
    cache = (
        m.get("Active(file)", 0)
        + m.get("Inactive(file)", 0)
        - m.get("Dirty", 0)
        - m.get("Writeback", 0)
    )
    # stage 2: KReclaimable instead of SReclaimable. The driver keeps the pages of a released cuMemCreate pool in a
    # kernel-reclaimable cache (not MemFree, not SReclaimable) and hands them to the next cuMemCreate; without this a
    # service restarted after an nvlink pool of its size fails its own preflight and teardown checks.
    return (
        m.get("MemFree", 0)
        + max(cache, 0)
        + max(m.get("KReclaimable", 0), m.get("SReclaimable", 0))
    )


def _nodemask(node):
    mask = (ctypes.c_ulong * (BITS // 64))()
    mask[node // 64] |= 1 << (node % 64)
    return mask


def get_mempolicy():
    mode, mask = ctypes.c_int(0), (ctypes.c_ulong * (BITS // 64))()
    if libc.syscall(
        ctypes.c_long(NR[platform.machine()]["get_mempolicy"]),
        ctypes.byref(mode),
        mask,
        ctypes.c_ulong(BITS + 1),
        None,
        ctypes.c_ulong(0),
    ):
        raise OSError(ctypes.get_errno(), "get_mempolicy")
    return MPOL_MODES.get(mode.value, str(mode.value)), [
        i for i in range(BITS) if mask[i // 64] >> (i % 64) & 1
    ]


def bind_to(node, sysfs=SYSFS_NODE):
    """MPOL_BIND this process to node (srun --mem-bind should already have) and its CPUs to the node's; returns the
    policy read back."""
    if libc.syscall(
        ctypes.c_long(NR[platform.machine()]["set_mempolicy"]),
        ctypes.c_int(MPOL_BIND),
        _nodemask(node),
        ctypes.c_ulong(BITS + 1),
    ):
        raise OSError(ctypes.get_errno(), "set_mempolicy")
    cpus = set()
    try:
        for part in open(f"{sysfs}/node{node}/cpulist").read().strip().split(","):
            if part:
                lo, _, hi = part.partition("-")
                cpus.update(range(int(lo), int(hi or lo) + 1))
        if cpus & os.sched_getaffinity(0):
            os.sched_setaffinity(0, cpus & os.sched_getaffinity(0))
    except OSError:
        pass  # CPU affinity is advisory; the memory policy is what holds the pool on its node
    return get_mempolicy()


def mbind(addr, length, node):
    if libc.syscall(
        ctypes.c_long(NR[platform.machine()]["mbind"]),
        ctypes.c_void_p(addr),
        ctypes.c_ulong(length),
        ctypes.c_int(MPOL_BIND),
        _nodemask(node),
        ctypes.c_ulong(BITS + 1),
        ctypes.c_uint(MPOL_MF_STRICT | MPOL_MF_MOVE),
    ):
        raise OSError(ctypes.get_errno(), "mbind")


def placement(base, length, numa_maps="/proc/self/numa_maps"):
    """{node: resident bytes} of the mappings that start inside [base, base + length)."""
    out = {}
    with open(numa_maps) as f:
        for row in f:
            start = int(row.split(" ", 1)[0], 16)
            if not base <= start < base + length:
                continue
            kb = re.search(r"kernelpagesize_kB=(\d+)", row)
            kb = int(kb.group(1)) if kb else os.sysconf("SC_PAGE_SIZE") // 1024
            for n, c in re.findall(r"\bN(\d+)=(\d+)", row):
                out[int(n)] = out.get(int(n), 0) + int(c) * kb * 1024
    return out


def _parallel_chunks(base, length, chunk, threads, fn, stop=None):
    """fn(addr, n) over [base, base + length) in chunk-sized pieces on `threads` threads (ctypes calls drop the GIL)."""
    pieces = [(base + off, min(chunk, length - off)) for off in range(0, length, chunk)]

    def run(piece):
        if stop is not None and stop.is_set():
            return
        fn(*piece)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        list(ex.map(run, pieces))


class Pool:
    """One NUMA-bound, prefaulted DRAM region: anonymous memory, or a /dev/shm file for the shm test transport."""

    def __init__(self, nbytes, node, threads, shm_path=None, hugepage=True, stop=None):
        self.nbytes, self.node, self.threads, self.shm_path, self.fd = (
            nbytes,
            node,
            threads,
            shm_path,
            -1,
        )
        if shm_path:
            self.fd = os.open(shm_path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            os.ftruncate(self.fd, nbytes)
            addr = libc.mmap(None, nbytes, PROT_RW, MAP_SHARED, self.fd, 0)
        else:
            addr = libc.mmap(
                None,
                nbytes,
                PROT_RW,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                -1,
                0,
            )
        if addr in (None, ctypes.c_void_p(-1).value):
            err = ctypes.get_errno()
            self._close_file(unlink=True)
            raise OSError(err, f"mmap of {nbytes} bytes")
        self.base = addr
        try:
            if hugepage and not shm_path:
                libc.madvise(
                    ctypes.c_void_p(addr), nbytes, MADV_HUGEPAGE
                )  # best effort: THP off is not an error
            mbind(addr, nbytes, node)
            t0 = time.monotonic()
            _parallel_chunks(
                addr, nbytes, GIB, threads, lambda a, n: ctypes.memset(a, 0, n), stop
            )
            self.prefault_s = time.monotonic() - t0
        except BaseException:
            self.free()
            self._close_file(unlink=True)
            raise

    def _close_file(self, unlink):
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
        if unlink and self.shm_path and os.path.exists(self.shm_path):
            os.unlink(self.shm_path)

    def free(self):
        """Give the pages back (in parallel: MADV_DONTNEED drops them under the read lock), then unmap; returns s."""
        if self.base is None:
            return 0.0
        t0 = time.monotonic()
        if not self.shm_path:
            _parallel_chunks(
                self.base,
                self.nbytes,
                GIB,
                self.threads,
                lambda a, n: libc.madvise(ctypes.c_void_p(a), n, MADV_DONTNEED),
            )
        if libc.munmap(ctypes.c_void_p(self.base), self.nbytes):
            raise OSError(ctypes.get_errno(), "munmap")
        self.base = None
        self._close_file(
            unlink=False
        )  # a shm pool's pages go once its name is removed too (remove_own_shm)
        return time.monotonic() - t0


# --------------------------------------------------------------------------------------------- index

_gc_untrack = ctypes.pythonapi.PyObject_GC_UnTrack
_gc_untrack.argtypes, _gc_untrack.restype = [ctypes.py_object], None
UNTRACK_ENTRIES = False  # --gc-untrack-entries: entries hold only atomic fields (no cycles), so gen 2 need not walk them
FREEZE_CONTAINERS = False  # --gc-freeze-containers: gc.freeze() when the index's long-lived containers are created


# two_class eviction tiers (atomic ints so _Entry stays cycle-free under --gc-untrack-entries)
TIER_NONE = -1
TIER_SECONDARY = 0  # served == 1 under --demote-on-promote (promoted to L2; survives in free space, evicted first)
TIER_ONESHOT = 1  # served == 0 (newly committed, not yet read back)
TIER_WARM = 2  # served >= 1 (without --demote-on-promote) or served >= 2 / refreshed prefix head


class _Entry:
    __slots__ = (
        "key",
        "slot_size",
        "slab",
        "slot",
        "size",
        "committed",
        "pins",
        "token",
        "last",
        "crc",
        "promoted",
        "served",
        "tier",
    )

    def __init__(self, key, slot_size, slab, slot, size, token, now):
        self.key, self.slot_size, self.slab, self.slot, self.size = (
            key,
            slot_size,
            slab,
            slot,
            size,
        )
        self.committed, self.pins, self.token, self.last = False, 0, token, now
        self.crc, self.promoted, self.served, self.tier = (
            None,
            False,
            0,
            TIER_NONE,
        )  # CRC32 from writer's commit
        if UNTRACK_ENTRIES:
            _gc_untrack(self)


class _Class:
    __slots__ = ("partial", "lru", "tiers", "slab_lru", "slab_tiers", "slabs")

    def __init__(self):
        self.partial = OrderedDict()  # slabs of this class with a free slot
        self.lru = (
            OrderedDict()
        )  # committed keys, least recently used first (evict_policy == "lru")
        # two_class: per-tier LRU queues (0=secondary, 1=oneshot, 2=warm), each in strict e.last order
        self.tiers = (OrderedDict(), OrderedDict(), OrderedDict())
        # two_class: per-class slab orderings for O(#classes) cross-class slab takeover
        self.slab_lru = (
            OrderedDict()
        )  # assigned slabs of this class, strict slab_last order
        self.slab_tiers = (
            OrderedDict(),
            OrderedDict(),
            OrderedDict(),
        )  # 0=empty/secondary, 1=oneshot, 2=warm
        self.slabs = 0


class SlabIndex:
    """key -> slot in a pool of equal slabs; each slab serves one slot size. Not thread-safe: the service is one loop.

    Eviction under ``evict_policy="two_class"`` uses O(1)-amortized 3-tier per-class queues (Tier 0 secondary, Tier 1
    oneshot, Tier 2 warm) with idle-TTL expiration (``idle_ttl_s``), oneshot aging (``oneshot_ttl_s``), optional
    secondary-on-promote demotion (``demote_on_promote``, OFF by default), and eviction-gated prefix-head refresh
    (``touch_prefix``, ``touch_gate="evict"``).

    Keys may be ``str`` or 16-byte ``bytes`` (under ``--compact-keys``); both are atomic and untracked by cyclic GC.
    Reserved (being written) and pinned (being read) objects are never evicted, nor is a slab holding one.
    """

    def __init__(
        self,
        base,
        pool_bytes,
        slab_bytes,
        align=4096,
        clock=time.monotonic,
        evict_policy="lru",
        idle_ttl_s=330.0,
        oneshot_ttl_s=45.0,
        demote_on_promote=False,
        max_ghosts=None,
        touch_prefix=False,
        touch_gate="evict",
    ):
        if slab_bytes <= 0 or slab_bytes % align or pool_bytes < slab_bytes:
            raise ValueError(
                f"slab {slab_bytes} B must be a positive multiple of align {align} and fit the pool"
            )
        if evict_policy not in ("lru", "two_class"):
            raise ValueError(
                f"unknown evict_policy {evict_policy!r} (expected 'lru' or 'two_class')"
            )
        if idle_ttl_s < 0.0 or oneshot_ttl_s < 0.0:
            raise ValueError(
                f"idle_ttl_s ({idle_ttl_s}) and oneshot_ttl_s ({oneshot_ttl_s}) must be >= 0"
            )
        if touch_gate not in ("evict", "pressure", "always"):
            raise ValueError(
                f"unknown touch_gate {touch_gate!r} (expected 'evict', 'pressure', or 'always')"
            )
        self.base, self.slab_bytes, self.align, self.clock = (
            base,
            slab_bytes,
            align,
            clock,
        )
        self.evict_policy = evict_policy
        self._two_class = evict_policy == "two_class"
        self.idle_ttl_s = float(idle_ttl_s)
        self.oneshot_ttl_s = float(oneshot_ttl_s)
        self.demote_on_promote = bool(demote_on_promote)
        self.touch_prefix_enabled = bool(touch_prefix)
        self.touch_gate = touch_gate
        self.nslabs = pool_bytes // slab_bytes
        self.pool_bytes = self.nslabs * slab_bytes
        self._last_evict_t = -1.0
        self.max_ghosts = (
            int(max_ghosts)
            if max_ghosts is not None
            else min(1 << 19, max(65536, self.nslabs * 64))
        )
        self.ghosts = (
            OrderedDict()
        )  # keys evicted from TIER_SECONDARY (bounded O(1) LRU)
        self.slab_size = [0] * self.nslabs  # slot size the slab serves, 0 if unassigned
        self.slab_free = [None] * self.nslabs  # free slot numbers
        self.slab_keys = [None] * self.nslabs  # slot -> key
        self.slab_busy = [0] * self.nslabs  # entries reserved or pinned
        self.slab_last = [
            0.0
        ] * self.nslabs  # last write commit or read lookup in the slab
        self.slab_oneshot = [
            0
        ] * self.nslabs  # committed TIER_ONESHOT count in slab (two_class)
        self.slab_warm = [
            0
        ] * self.nslabs  # committed TIER_WARM count in slab (two_class)
        self.slab_tier = [
            0
        ] * self.nslabs  # highest live tier in slab: 0, 1, or 2 (two_class)
        self.slab_lru = OrderedDict()  # assigned slabs, least recently used first
        self.unassigned = list(range(self.nslabs - 1, -1, -1))
        self.classes = {}
        self.entries = {}
        self.used = 0  # bytes of the slots held by entries
        self.write_tokens = {}  # token -> (deadline, [key])
        self.last_crcs = []  # per key of the last lookup/exists_and_pin: the CRC its writer committed, or None
        self.read_tokens = {}  # token -> (deadline, [key])
        self.stats = dict(
            puts=0,
            put_bytes=0,
            exists_hits=0,
            exists_pinned=0,
            busy=0,
            no_space=0,
            too_big=0,
            lookups=0,
            hits=0,
            misses=0,
            evicted=0,
            evicted_expired=0,
            evicted_secondary=0,
            evicted_oneshot=0,
            evicted_warm=0,
            demoted_secondary=0,
            promoted_warm=0,
            slab_moves=0,
            aborted=0,
            expired_writes=0,
            expired_pins=0,
            touch_prefix_calls=0,
            touch_prefix_hits=0,
            touch_prefix_skipped=0,
        )

    # -- eviction gate for prefix-head refresh
    def is_evicting(self) -> bool:
        """True iff prefix-head refresh should execute on this store (0% overhead when under-capacity)."""
        if not self.touch_prefix_enabled:
            return False
        if self.touch_gate == "always":
            return True
        if self.touch_gate == "pressure":
            return (self.used > 0 and self.stats["evicted"] > 0) or self.used >= int(
                self.pool_bytes * 0.85
            )
        # touch_gate == "evict": strictly gated on active eviction (resets when pool drains/clears)
        if self.stats["evicted"] == 0 or self.used == 0:
            return False
        if self.used >= int(self.pool_bytes * 0.90):
            return True
        return (
            self._last_evict_t >= 0.0
            and (self.clock() - self._last_evict_t) <= self.idle_ttl_s
        )

    # -- slots
    def addr(self, e):
        return self.base + e.slab * self.slab_bytes + e.slot * e.slot_size

    def _assign(self, slab, slot_size, now):
        c = self.classes.get(slot_size)
        if c is None:
            c = self.classes[slot_size] = _Class()
            if FREEZE_CONTAINERS:  # a new class's lru / partial / tier dicts join the frozen (never scanned) set
                gc.freeze()
        n = self.slab_bytes // slot_size
        self.slab_size[slab], self.slab_free[slab], self.slab_keys[slab] = (
            slot_size,
            list(range(n - 1, -1, -1)),
            {},
        )
        self.slab_last[slab] = now
        self.slab_oneshot[slab] = 0
        self.slab_warm[slab] = 0
        self.slab_tier[slab] = 0
        self.slab_lru[slab] = None
        if self._two_class:
            c.slab_lru[slab] = None
            c.slab_tiers[0][slab] = None
        c.partial[slab] = None
        c.slabs += 1

    def _pop_slot(self, c):
        slab = next(iter(c.partial))
        slot = self.slab_free[slab].pop()
        if not self.slab_free[slab]:
            del c.partial[slab]
        return slab, slot

    def _set_slab_tier(self, slab, c):
        new_st = (
            2 if self.slab_warm[slab] > 0 else (1 if self.slab_oneshot[slab] > 0 else 0)
        )
        old_st = self.slab_tier[slab]
        if new_st != old_st:
            c.slab_tiers[old_st].pop(slab, None)
            c.slab_tiers[new_st][slab] = None
            self.slab_tier[slab] = new_st

    def _touch(self, e, now):
        e.last = now
        slab = e.slab
        self.slab_last[slab] = now
        self.slab_lru.move_to_end(slab)
        if self._two_class:
            c = self.classes[e.slot_size]
            c.slab_lru.move_to_end(slab)
            c.slab_tiers[self.slab_tier[slab]].move_to_end(slab)

    def _index_commit(self, e, now):
        c = self.classes[e.slot_size]
        if self._two_class:
            if self.demote_on_promote and self.ghosts and e.key in self.ghosts:
                del self.ghosts[e.key]
                e.served = max(e.served, 1)
                e.tier = TIER_WARM
                c.tiers[TIER_WARM][e.key] = None
                self.slab_warm[e.slab] += 1
                self.stats["promoted_warm"] += 1
            else:
                e.tier = TIER_ONESHOT
                c.tiers[TIER_ONESHOT][e.key] = None
                self.slab_oneshot[e.slab] += 1
            self._set_slab_tier(e.slab, c)
        else:
            c.lru[e.key] = None
        self._touch(e, now)

    def _set_entry_tier(self, e, new_tier, c):
        old_tier = e.tier
        if new_tier == old_tier:
            c.tiers[old_tier].move_to_end(e.key)
            return
        c.tiers[old_tier].pop(e.key, None)
        c.tiers[new_tier][e.key] = None
        e.tier = new_tier
        slab = e.slab
        if old_tier == TIER_ONESHOT:
            self.slab_oneshot[slab] -= 1
        elif old_tier == TIER_WARM:
            self.slab_warm[slab] -= 1
        if new_tier == TIER_ONESHOT:
            self.slab_oneshot[slab] += 1
        elif new_tier == TIER_WARM:
            self.slab_warm[slab] += 1
        self._set_slab_tier(slab, c)

    def _drop(self, e, evicted, reason=None, now=None):
        del self.entries[e.key]
        self.used -= e.slot_size
        c = self.classes[e.slot_size]
        old_tier = e.tier
        if e.committed:
            if self._two_class:
                c.tiers[old_tier].pop(e.key, None)
                e.tier = TIER_NONE
                if old_tier == TIER_ONESHOT:
                    self.slab_oneshot[e.slab] -= 1
                elif old_tier == TIER_WARM:
                    self.slab_warm[e.slab] -= 1
                self._set_slab_tier(e.slab, c)
            else:
                c.lru.pop(e.key, None)
        self.slab_keys[e.slab].pop(e.slot, None)
        self.slab_free[e.slab].append(e.slot)
        c.partial[e.slab] = None
        if evicted:
            t = self.clock() if now is None else now
            self._last_evict_t = t
            self.stats["evicted"] += 1
            if self._two_class and e.committed:
                if reason is None:
                    if t - e.last > self.idle_ttl_s:
                        reason = "evicted_expired"
                    elif old_tier == TIER_SECONDARY:
                        reason = "evicted_secondary"
                    elif old_tier == TIER_ONESHOT:
                        reason = "evicted_oneshot"
                    else:
                        reason = "evicted_warm"
                self.stats[reason] += 1
                if (
                    self.demote_on_promote
                    and old_tier == TIER_SECONDARY
                    and reason != "evicted_expired"
                    and self.max_ghosts > 0
                ):
                    self.ghosts[e.key] = None
                    if len(self.ghosts) > self.max_ghosts:
                        self.ghosts.popitem(last=False)

    def _busy(self, e, delta):
        self.slab_busy[e.slab] += delta

    def _coldest_slab(self, slot_size, older_than):
        """The least recently used slab of another class that no one is writing or reading, last used before
        older_than, or None. slab_lru is in slab_last order, so the scan stops at the first newer slab."""
        for s in self.slab_lru:
            if self.slab_last[s] >= older_than:
                return None
            if self.slab_size[s] != slot_size and self.slab_busy[s] == 0:
                return s
        return None

    def _peek_unpinned(self, od, cutoff=None):
        """Oldest unpinned entry in `od` (strict e.last order), optionally requiring e.last < cutoff."""
        entries = self.entries
        for key in od:
            e = entries[key]
            if cutoff is not None and e.last >= cutoff:
                return None
            if e.pins == 0:
                return e
        return None

    def _pick_class_victim(self, c, now):
        """O(1)-amortized 3-tier victim selection for class `c` under two_class.
        Returns (rank, entry, reason) or (None, None, None) if all entries in `c` are pinned.
        Ranks: 0=expired, 1=secondary, 2=aged_oneshot, 3=fresh_oneshot, 4=warm."""
        tiers = c.tiers
        exp_cutoff = now - self.idle_ttl_s
        # 1. Expired entries (now - e.last > idle_ttl_s) at the LRU head of Tier 2 / Tier 1 / Tier 0
        best_exp = None
        for t in (TIER_WARM, TIER_ONESHOT, TIER_SECONDARY):
            od = tiers[t]
            if od:
                cand = self._peek_unpinned(od, exp_cutoff)
                if cand is not None and (best_exp is None or cand.last < best_exp.last):
                    best_exp = cand
        if best_exp is not None:
            return 0, best_exp, "evicted_expired"
        # 2. Tier 0 (secondary): promoted once into L2, lives only in free space
        if tiers[TIER_SECONDARY]:
            cand = self._peek_unpinned(tiers[TIER_SECONDARY])
            if cand is not None:
                return 1, cand, "evicted_secondary"
        # 3. Tier 1 (oneshot) aged past oneshot_ttl_s
        if tiers[TIER_ONESHOT]:
            cand = self._peek_unpinned(tiers[TIER_ONESHOT], now - self.oneshot_ttl_s)
            if cand is not None:
                return 2, cand, "evicted_oneshot"
            # 4a. Fallback: oldest fresh Tier 1 (oneshot)
            cand = self._peek_unpinned(tiers[TIER_ONESHOT])
            if cand is not None:
                return 3, cand, "evicted_oneshot"
        # 4b. Fallback: oldest live Tier 2 (warm)
        if tiers[TIER_WARM]:
            cand = self._peek_unpinned(tiers[TIER_WARM])
            if cand is not None:
                return 4, cand, "evicted_warm"
        return None, None, None

    def _coldest_slab_two_class(self, slot_size, now, max_rank, older_than):
        """Tier-aware cross-class slab takeover: finds an unbusy slab of another class with strictly lower
        (rank, slab_last) than (max_rank, older_than). Never steals a live warm slab while expired/secondary/oneshot
        victims exist. O(#classes) amortized."""
        classes = self.classes
        if not classes or (len(classes) == 1 and slot_size in classes):
            return None
        slab_busy = self.slab_busy
        slab_last = self.slab_last
        exp_cutoff = now - self.idle_ttl_s
        os_cutoff = now - self.oneshot_ttl_s
        best_rank, best_last, best_s = max_rank, older_than, None

        for other_sz, oc in classes.items():
            if other_sz == slot_size or oc.slabs == 0:
                continue
            # Rank 0: expired slab (oc.slab_lru is in strict slab_last order)
            for s in oc.slab_lru:
                sl = slab_last[s]
                if sl >= exp_cutoff:
                    break
                if slab_busy[s] == 0:
                    if 0 < best_rank or (best_rank == 0 and sl < best_last):
                        best_rank, best_last, best_s = 0, sl, s
                    break
            if best_rank == 0:
                continue
            # Rank 1: empty or pure-secondary slab (slab_warm == 0 and slab_oneshot == 0)
            if best_rank >= 1:
                for s in oc.slab_tiers[0]:
                    if slab_busy[s] == 0:
                        sl = slab_last[s]
                        if 1 < best_rank or (best_rank == 1 and sl < best_last):
                            best_rank, best_last, best_s = 1, sl, s
                        break
            if best_rank <= 1:
                continue
            # Rank 2 / 3: non-warm oneshot slab (slab_warm == 0 and slab_oneshot > 0)
            if best_rank >= 2:
                for s in oc.slab_tiers[1]:
                    if slab_busy[s] == 0:
                        sl = slab_last[s]
                        r = 2 if sl < os_cutoff else 3
                        if r < best_rank or (r == best_rank and sl < best_last):
                            best_rank, best_last, best_s = r, sl, s
                        break
            if best_rank <= 3:
                continue
            # Rank 4: warm slab (only when max_rank >= 4)
            if best_rank >= 4:
                for s in oc.slab_lru:
                    sl = slab_last[s]
                    if best_rank == 4 and sl >= best_last:
                        break
                    if slab_busy[s] == 0:
                        best_rank, best_last, best_s = 4, sl, s
                        break
        return best_s

    def _move_slab(self, slab, slot_size, now):
        old = self.classes[self.slab_size[slab]]
        for key in list(self.slab_keys[slab].values()):
            self._drop(self.entries[key], evicted=True, now=now)
        old.partial.pop(slab, None)
        old.slabs -= 1
        if self._two_class:
            old.slab_lru.pop(slab, None)
            old.slab_tiers[self.slab_tier[slab]].pop(slab, None)
            self.slab_oneshot[slab] = 0
            self.slab_warm[slab] = 0
            self.slab_tier[slab] = 0
        del self.slab_lru[slab]
        self.slab_size[slab] = 0
        self.stats["slab_moves"] += 1
        self._assign(slab, slot_size, now)

    def _take_slot(self, slot_size, now):
        c = self.classes.get(slot_size)
        if c is not None and c.partial:
            return self._pop_slot(c)
        if self.unassigned:
            self._assign(self.unassigned.pop(), slot_size, now)
            return self._pop_slot(self.classes[slot_size])
        if self._two_class:
            if c is not None:
                v_rank, victim, v_reason = self._pick_class_victim(c, now)
            else:
                v_rank, victim, v_reason = None, None, None
            max_rank = 5 if victim is None else v_rank
            older_than = float("inf") if victim is None else victim.last
            cold = self._coldest_slab_two_class(slot_size, now, max_rank, older_than)
            if cold is not None:
                self._move_slab(cold, slot_size, now)
                return self._pop_slot(self.classes[slot_size])
            if victim is not None:
                self._drop(victim, evicted=True, reason=v_reason, now=now)
                return self._pop_slot(c)
            return None
        victim = None  # this class's least recently used object that no one is reading
        for key in c.lru if c is not None else ():
            if self.entries[key].pins == 0:
                victim = self.entries[key]
                break
        cold = self._coldest_slab(
            slot_size, float("inf") if victim is None else victim.last
        )
        if cold is not None:
            self._move_slab(cold, slot_size, now)
            return self._pop_slot(self.classes[slot_size])
        if victim is not None:
            self._drop(victim, evicted=True, now=now)
            return self._pop_slot(c)
        return None

    # -- operations
    def exists(self, keys, for_write=False):
        out = []
        entries = self.entries
        for k in keys:
            e = entries.get(k)
            out.append(1 if e is not None and e.committed else 0)
        return out

    def exists_and_pin(self, keys, token, lease_s):
        """Atomic exists + pin-on-lookup: returns (present, addrs, sizes) and pins committed hits under ``token``
        so a subsequent ``batch_get_into`` skips the redundant ``lookup`` RPC round-trip."""
        addrs, sizes = self.lookup(keys, token, lease_s)
        present = [1 if a >= 0 else 0 for a in addrs]
        self.stats["exists_pinned"] += sum(present)
        return present, addrs, sizes

    def touch_prefix(self, keys, promote_warm=True):
        """Refresh timestamps and tier ordering for upstream prefix-head pages on tail hits.
        Gated by ``is_evicting()`` so under-capacity stores incur 0% overhead."""
        if not self.touch_prefix_enabled or not keys:
            return 0
        if not self.is_evicting():
            self.stats["touch_prefix_skipped"] += len(keys)
            return 0
        now = self.clock()
        entries = self.entries
        classes = self.classes
        two_class = self._two_class
        touched = 0
        for key in keys:
            e = entries.get(key)
            if e is None or not e.committed:
                continue
            c = classes[e.slot_size]
            if two_class:
                if promote_warm and e.tier != TIER_WARM:
                    self._set_entry_tier(e, TIER_WARM, c)
                    self.stats["promoted_warm"] += 1
                else:
                    c.tiers[e.tier].move_to_end(key)
            else:
                c.lru.move_to_end(key)
            self._touch(e, now)
            touched += 1
        self.stats["touch_prefix_calls"] += 1
        self.stats["touch_prefix_hits"] += touched
        return touched

    def alloc(self, keys, sizes, token, lease_s):
        """A reserved slot address per key, or EXISTS / BUSY (being written) / TOO_BIG / NO_SPACE."""
        now, out, reserved = self.clock(), [], []
        for key, size in zip(keys, sizes):
            e = self.entries.get(key)
            if e is not None:
                if e.committed and self._two_class and e.tier == TIER_SECONDARY:
                    # L2 is spilling back a page that survived in L3 free space: flip to warm (zero bytes moved)
                    self._set_entry_tier(e, TIER_WARM, self.classes[e.slot_size])
                    self._touch(e, now)
                    self.stats["promoted_warm"] += 1
                out.append(EXISTS if e.committed else BUSY)
                self.stats["exists_hits" if e.committed else "busy"] += 1
                continue
            if size <= 0 or size > self.slab_bytes:
                out.append(TOO_BIG)
                self.stats["too_big"] += 1
                continue
            slot_size = -(-size // self.align) * self.align
            loc = self._take_slot(slot_size, now)
            if loc is None:
                out.append(NO_SPACE)
                self.stats["no_space"] += 1
                continue
            e = _Entry(key, slot_size, loc[0], loc[1], size, token, now)
            self.entries[key] = e
            self.used += slot_size
            self.slab_keys[e.slab][e.slot] = key
            self._busy(e, 1)
            reserved.append(key)
            out.append(self.addr(e))
        if reserved:
            self.write_tokens[token] = (now + lease_s, reserved)
        return out

    def commit(self, token, keys, oks, crcs=None):
        """Publish each written key whose write succeeded, free the rest; returns one bool per key. crcs (the
        client's verify mode) are kept with the objects and returned by lookup."""
        rec = self.write_tokens.pop(token, None)
        now, done = self.clock(), []
        mine = set(rec[1]) if rec else set()
        crcs = crcs or [None] * len(keys)
        for key, ok, crc in zip(keys, oks, crcs):
            e = self.entries.get(key)
            if e is None or e.committed or e.token != token or key not in mine:
                done.append(False)
                continue
            mine.discard(key)
            self._busy(e, -1)
            if ok:
                e.committed, e.token, e.crc = True, None, crc
                self._index_commit(e, now)
                self.stats["puts"] += 1
                self.stats["put_bytes"] += e.size
                done.append(True)
            else:
                self._drop(e, evicted=False)
                self.stats["aborted"] += 1
                done.append(False)
        for key in mine:  # reserved under this token but not named in the commit
            e = self.entries.get(key)
            if e is not None and not e.committed and e.token == token:
                self._busy(e, -1)
                self._drop(e, evicted=False)
                self.stats["aborted"] += 1
        return done

    def lookup(self, keys, token, lease_s):
        """(addresses, sizes) of the committed keys, pinned until release(token); -1 for the others."""
        now, addrs, sizes, pinned = self.clock(), [], [], []
        self.last_crcs = []
        self.stats["lookups"] += len(keys)
        for key in keys:
            e = self.entries.get(key)
            if e is None or not e.committed:
                addrs.append(-1)
                sizes.append(0)
                self.last_crcs.append(None)
                self.stats["misses"] += 1
                continue
            e.served += 1
            self.last_crcs.append(e.crc)
            if e.pins == 0:
                self._busy(e, 1)
            e.pins += 1
            c = self.classes[e.slot_size]
            if self._two_class:
                if self.demote_on_promote:
                    if e.served == 1:
                        self._set_entry_tier(e, TIER_SECONDARY, c)
                        self.stats["demoted_secondary"] += 1
                    else:
                        if e.tier != TIER_WARM:
                            self.stats["promoted_warm"] += 1
                        self._set_entry_tier(e, TIER_WARM, c)
                else:
                    if e.tier != TIER_WARM:
                        self.stats["promoted_warm"] += 1
                    self._set_entry_tier(e, TIER_WARM, c)
            else:
                c.lru.move_to_end(key)
            self._touch(e, now)
            pinned.append(key)
            addrs.append(self.addr(e))
            sizes.append(e.size)
            self.stats["hits"] += 1
        if pinned:
            old = self.read_tokens.get(token)
            self.read_tokens[token] = (now + lease_s, (old[1] if old else []) + pinned)
        return addrs, sizes

    def _unpin(self, keys):
        n = 0
        for key in keys:
            e = self.entries.get(key)
            if e is not None and e.pins > 0:
                e.pins -= 1
                if e.pins == 0:
                    self._busy(e, -1)
                n += 1
        return n

    def release(self, token):
        rec = self.read_tokens.pop(token, None)
        return self._unpin(rec[1]) if rec else 0

    def expire(self, now=None):
        """Free reservations and drop pins whose lease ran out; returns (writes freed, pins dropped)."""
        now = self.clock() if now is None else now
        freed = dropped = 0
        for token in [t for t, (d, _) in self.write_tokens.items() if d <= now]:
            for key in self.write_tokens.pop(token)[1]:
                e = self.entries.get(key)
                if e is not None and not e.committed and e.token == token:
                    self._busy(e, -1)
                    self._drop(e, evicted=False)
                    freed += 1
        for token in [t for t, (d, _) in self.read_tokens.items() if d <= now]:
            dropped += self._unpin(self.read_tokens.pop(token)[1])
        self.stats["expired_writes"] += freed
        self.stats["expired_pins"] += dropped
        return freed, dropped

    def clear(self):
        n = 0
        for e in [e for e in self.entries.values() if e.committed and e.pins == 0]:
            self._drop(e, evicted=False)
            n += 1
        self.ghosts.clear()
        self._last_evict_t = -1.0
        return n

    def used_bytes(self):
        return self.used

    def check(self):
        """Internal consistency (tests): every entry in its slab, free lists and keys disjoint, busy counts right."""
        busy = [0] * self.nslabs
        oneshot = [0] * self.nslabs
        warm = [0] * self.nslabs
        for key, e in self.entries.items():
            assert self.slab_size[e.slab] == e.slot_size, key
            assert self.slab_keys[e.slab].get(e.slot) == key, key
            assert e.slot not in self.slab_free[e.slab], key
            c = self.classes[e.slot_size]
            if self._two_class:
                assert not c.lru, key
                if e.committed:
                    assert e.tier in (TIER_SECONDARY, TIER_ONESHOT, TIER_WARM), (
                        key,
                        e.tier,
                    )
                    for t in (TIER_SECONDARY, TIER_ONESHOT, TIER_WARM):
                        assert (key in c.tiers[t]) == (e.tier == t), (key, e.tier, t)
                    if e.tier == TIER_ONESHOT:
                        oneshot[e.slab] += 1
                    elif e.tier == TIER_WARM:
                        warm[e.slab] += 1
                else:
                    assert e.tier == TIER_NONE, (key, e.tier)
                    for t in (TIER_SECONDARY, TIER_ONESHOT, TIER_WARM):
                        assert key not in c.tiers[t], (key, t)
            else:
                assert (key in c.lru) == e.committed, key
            busy[e.slab] += (not e.committed) or e.pins > 0
        assert busy == self.slab_busy, (busy, self.slab_busy)
        assert self.used == sum(e.slot_size for e in self.entries.values())
        lasts = [self.slab_last[s] for s in self.slab_lru]
        assert lasts == sorted(lasts), "slab_lru out of slab_last order"
        assigned = [s for s in range(self.nslabs) if self.slab_size[s]]
        assert sorted(self.slab_lru) == assigned
        for s in assigned:
            n = self.slab_bytes // self.slab_size[s]
            assert len(self.slab_keys[s]) + len(self.slab_free[s]) == n, s
            assert (s in self.classes[self.slab_size[s]].partial) == bool(
                self.slab_free[s]
            ), s
        if self._two_class:
            assert oneshot == self.slab_oneshot, (oneshot, self.slab_oneshot)
            assert warm == self.slab_warm, (warm, self.slab_warm)
            for sz, c in self.classes.items():
                for t in (TIER_SECONDARY, TIER_ONESHOT, TIER_WARM):
                    tlasts = [self.entries[k].last for k in c.tiers[t]]
                    assert tlasts == sorted(tlasts), (sz, t, "tier out of e.last order")
                clasts = [self.slab_last[s] for s in c.slab_lru]
                assert clasts == sorted(clasts), (
                    sz,
                    "class slab_lru out of slab_last order",
                )
                c_slabs = [s for s in assigned if self.slab_size[s] == sz]
                assert sorted(c.slab_lru) == c_slabs, sz
                assert sum(len(st) for st in c.slab_tiers) == len(c_slabs), sz
                for s in c_slabs:
                    exp_st = 2 if warm[s] > 0 else (1 if oneshot[s] > 0 else 0)
                    assert self.slab_tier[s] == exp_st, (s, self.slab_tier[s], exp_st)
                    for st in (0, 1, 2):
                        assert (s in c.slab_tiers[st]) == (exp_st == st), (
                            s,
                            st,
                            exp_st,
                        )
            st = self.stats
            assert st["evicted"] == (
                st["evicted_expired"]
                + st["evicted_secondary"]
                + st["evicted_oneshot"]
                + st["evicted_warm"]
            ), st
        assert (
            sum(c.slabs for c in self.classes.values()) + len(self.unassigned)
            == self.nslabs
        )


# --------------------------------------------------------------------------------------------- L4 (NVMe)


class GcClock:
    """Times every cyclic-GC pass (gc.callbacks) for the per-minute L3B_GC line: a gen-2 pass walks every tracked object
    while holding the GIL, so it freezes the whole service."""

    def __init__(self):
        self.t0, self.n2, self.max2, self.sum2, self.max01 = 0.0, 0, 0.0, 0.0, 0.0
        gc.callbacks.append(self.cb)

    def cb(self, phase, info):
        if phase == "start":
            self.t0 = time.monotonic()
            return
        ms = (time.monotonic() - self.t0) * 1e3
        if info["generation"] == 2:
            self.n2, self.max2, self.sum2 = (
                self.n2 + 1,
                max(self.max2, ms),
                self.sum2 + ms,
            )
        else:
            self.max01 = max(self.max01, ms)

    def line(self):
        out = (
            f"L3B_GC gen2={self.n2} gen2_max_ms={self.max2:.1f} gen2_sum_ms={self.sum2:.0f} "
            f"gen01_max_ms={self.max01:.1f} counts={gc.get_count()} frozen={gc.get_freeze_count()}"
        )
        self.n2, self.max2, self.sum2, self.max01 = 0, 0.0, 0.0, 0.0
        return out


def _prespawn(pool, n):
    """Start all n workers of a ThreadPoolExecutor now (each submit while all are busy adds one)."""
    gate = threading.Barrier(n + 1)
    fs = [pool.submit(gate.wait) for _ in range(n)]
    gate.wait()
    for f in fs:
        f.result()


def _buf(addr, n):
    return memoryview((ctypes.c_char * n).from_address(addr)).cast("B")


class L4File:
    """One preallocated file; a SlabIndex over its byte range (base 0) places objects at file offsets."""

    def __init__(
        self,
        path,
        nbytes,
        slab_bytes,
        align,
        threads,
        direct,
        stage_bytes=4 * GIB,
        cell_bytes=256 * 1024,
        write_threads=64,
        prespawn=True,
    ):
        self.path, self.nbytes, self.direct, self.fd, self.stage = (
            path,
            nbytes,
            direct,
            -1,
            None,
        )
        self.io = self.wio = self.sio = None
        self.fd = os.open(
            path,
            os.O_RDWR | os.O_CREAT | os.O_EXCL | (os.O_DIRECT if direct else 0),
            0o600,
        )
        try:
            t0 = time.monotonic()
            os.posix_fallocate(self.fd, 0, nbytes)
            self.fallocate_s = time.monotonic() - t0
            self.cell_bytes = cell_bytes
            self.stage = mmap.mmap(
                -1, max(cell_bytes, stage_bytes // cell_bytes * cell_bytes)
            )
            self.stage_base = ctypes.addressof(ctypes.c_char.from_buffer(self.stage))
            t0 = (
                time.monotonic()
            )  # prefault: first-touch page faults must not land inside a flush
            _parallel_chunks(
                self.stage_base,
                len(self.stage),
                GIB,
                max(1, threads),
                lambda a, n: ctypes.memset(a, 0, n),
            )
            self.stage_prefault_s = time.monotonic() - t0
            self.free_cells = list(range(len(self.stage) // cell_bytes - 1, -1, -1))
        except BaseException:
            self.close()
            raise
        self.index = SlabIndex(0, nbytes, slab_bytes, align)
        self.io = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, threads))
        self.wio = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, write_threads)
        )
        self.sio = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, threads))
        self.cio = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, threads))
        self.done = queue.SimpleQueue()
        if prespawn:
            for pool, k in (
                (self.io, threads),
                (self.wio, write_threads),
                (self.sio, threads),
                (self.cio, threads),
            ):
                _prespawn(pool, max(1, k))

    def _rw(self, fn, addr, off, n):
        try:
            return fn(self.fd, [_buf(addr, n)], off) == n
        except OSError as e:
            say(f"L3B_L4 io error {e!r}")
            return False

    def cell_addr(self, cell):
        return self.stage_base + cell * self.cell_bytes

    def write_sync(self, addr, off, n):
        return self._rw(os.pwritev, addr, off, n)

    def submit(self, kind, key, addr, off, n):
        fn = os.pwritev if kind == "w" else os.preadv

        def run():
            t0 = time.monotonic()
            ok = self._rw(fn, addr, off, n)
            self.done.put((kind, key, ok, time.monotonic() - t0))

        (self.wio if kind == "w" else self.io).submit(run)

    def copy_many(self, jobs):
        """jobs: (dst, src, n); parallel memmove on the copy threads; returns when all are done."""
        list(self.cio.map(lambda j: ctypes.memmove(j[0], j[1], j[2]), jobs))

    def submit_writes(self, jobs, per_task=16):
        def run(batch):
            out = []
            for key, addr, off, n in batch:
                t0 = time.monotonic()
                out.append(
                    (key, self._rw(os.pwritev, addr, off, n), time.monotonic() - t0)
                )
            self.done.put(("wb", out, 0.0, 0.0))

        for i in range(0, len(jobs), per_task):
            self.wio.submit(run, jobs[i : i + per_task])

    def close(self):
        for name in ("io", "wio", "sio", "cio"):
            pool = getattr(self, name, None)
            if pool is not None:
                pool.shutdown(wait=True)
                setattr(self, name, None)
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
        try:
            os.unlink(self.path)
        except OSError:
            pass
        self.stage_base = None


def remove_stale_l4(l4_dir, host, numa, pid):
    """Remove this host's and NUMA node's L4 files left by earlier instances (never another node's or our own)."""
    mine, removed = f"{L4_PREFIX}{host}.numa{numa}.", []
    for name in os.listdir(l4_dir):
        if name.startswith(mine) and name != f"{mine}{pid}":
            try:
                os.unlink(os.path.join(l4_dir, name))
                removed.append(name)
            except OSError as e:
                say(f"L3B_L4 could not remove stale {l4_dir}/{name}: {e}")
    return removed


class _L4Index(SlabIndex):
    """The L4 file's index; tells its owner when it evicts an object (to forget a pool duplicate's copy)."""

    def __init__(self, *a, on_evict=None, **kw):
        super().__init__(*a, **kw)
        self.on_evict = on_evict

    def _drop(self, e, evicted, reason=None, now=None):
        if evicted and e.committed and self.on_evict:
            self.on_evict(e.key, e.size)
        super()._drop(e, evicted, reason=reason, now=now)


class TieredIndex(SlabIndex):
    """SlabIndex with an L4File behind it."""

    def __init__(
        self,
        base,
        pool_bytes,
        slab_bytes,
        l4,
        align=4096,
        clock=time.monotonic,
        max_inflight_bytes=1 * GIB,
        max_promote_burst_bytes=256 * MIB,
        evict_policy="lru",
        idle_ttl_s=330.0,
        oneshot_ttl_s=45.0,
        demote_on_promote=False,
        touch_prefix=False,
        touch_gate="evict",
    ):
        super().__init__(
            base,
            pool_bytes,
            slab_bytes,
            align,
            clock,
            evict_policy=evict_policy,
            idle_ttl_s=idle_ttl_s,
            oneshot_ttl_s=oneshot_ttl_s,
            demote_on_promote=demote_on_promote,
            touch_prefix=touch_prefix,
            touch_gate=touch_gate,
        )
        self.l4, self.max_inflight_bytes, self.max_promote_burst_bytes = (
            l4,
            max_inflight_bytes,
            max_promote_burst_bytes,
        )
        l4.index = _L4Index(0, l4.nbytes, slab_bytes, align, on_evict=self._l4_evicted)
        self._spill = []
        self._spill_keys = set()
        self.spilling = {}
        self.promoting = {}
        self.dup = {}
        self.dup_bytes = self.dup_peak_bytes = 0
        self.inflight_bytes = 0
        self.stats.update(
            l4_spills=0,
            l4_spill_bytes=0,
            l4_spill_drops=0,
            l4_spill_fail=0,
            l4_spill_sync=0,
            l4_write_s=0.0,
            l4_promote_start=0,
            l4_promote_by_exists=0,
            l4_promote_by_lookup=0,
            l4_promotes=0,
            l4_promote_bytes=0,
            l4_promote_fail=0,
            l4_promote_no_slot=0,
            l4_promote_throttled=0,
            l4_promote_late=0,
            l4_read_s=0.0,
            l4_respills=0,
            l4_promote_unused=0,
            l4_promote_served=0,
            l4_alloc_exists=0,
            evicted_never_promoted=0,
            exists_for_write_keys=0,
            l4_spill_late=0,
        )
        self.flush_ms = collections.deque(maxlen=8192)
        self.write_ms = collections.deque(maxlen=8192)
        self.flush_t0, self.loop_tid = None, None

    def _dup_del(self, key):
        size = self.dup.pop(key, None)
        if size is not None:
            self.dup_bytes -= size

    def _l4_evicted(self, key, size):
        self._dup_del(key)

    def _drop(self, e, evicted, reason=None, now=None):
        if evicted and e.committed:
            self.stats["evicted_never_promoted"] += not e.promoted
            if e.key in self.dup and self._in_l4(e.key):
                self.stats["l4_promote_unused"] += 1
            else:
                self._spill.append((e.key, self.addr(e), e.size, e.crc))
                self._spill_keys.add(e.key)
                self.stats["l4_respills"] += e.promoted
        self._dup_del(e.key)
        super()._drop(e, evicted, reason=reason, now=now)

    def _in_l4(self, key):
        e = self.l4.index.entries.get(key)
        return e is not None and e.committed

    def flush(self):
        if not self._spill:
            return
        t_flush = self.flush_t0 = time.monotonic()
        self.loop_tid = threading.get_ident()
        l4q = self.l4
        qs = tuple(x._work_queue.qsize() for x in (l4q.wio, l4q.io, l4q.cio))
        items, self._spill, self._spill_keys = self._spill, [], set()
        ix, l4, inline, staged = self.l4.index, self.l4, [], []
        for key, addr, size, crc in items:
            ktag = key.hex() if isinstance(key, bytes) else key
            tok = f"__l4w__{ktag}"
            off = ix.alloc([key], [size], tok, 3600.0)[0]
            if off < 0:
                self.stats["l4_spill_drops"] += 1
                continue
            n = ix.entries[key].slot_size
            if l4.free_cells and n <= l4.cell_bytes:
                cell = l4.free_cells.pop()
                staged.append((key, l4.cell_addr(cell), addr, off, n))
                self.spilling[key] = (cell, tok, crc, n)
            else:
                inline.append((key, tok, crc, addr, off, n))
        t_a = t_c = time.monotonic()
        if staged:
            l4.copy_many([(c, a, n) for _, c, a, _, n in staged])
            t_c = time.monotonic()
            for k, c, _, off, n in staged:
                l4.submit("w", k, c, off, n)
        t_s = time.monotonic()
        if inline:
            t0 = time.monotonic()
            oks = list(l4.sio.map(lambda j: l4.write_sync(j[3], j[4], j[5]), inline))
            self.stats["l4_write_s"] += time.monotonic() - t0
            for (key, tok, crc, _, _, n), ok in zip(inline, oks):
                ix.commit(tok, [key], [ok], [crc])
                self.stats["l4_spill_sync"] += 1
                self.stats["l4_spills" if ok else "l4_spill_fail"] += 1
                self.stats["l4_spill_bytes"] += n if ok else 0
        t_e = time.monotonic()
        self.flush_t0 = None
        ms = 1000.0 * (t_e - t_flush)
        self.flush_ms.append(ms)
        if ms > 20.0:
            say(
                f"L3B_STALL t={time.time():.3f} ms={ms:.1f} kind={'inline' if inline else 'flush'} n={len(items)} "
                f"staged={len(staged)} alloc_ms={1e3 * (t_a - t_flush):.1f} copy_ms={1e3 * (t_c - t_a):.1f} "
                f"submit_ms={1e3 * (t_s - t_c):.1f} inline_ms={1e3 * (t_e - t_s):.1f} q_wio={qs[0]} q_io={qs[1]} q_cio={qs[2]}"
            )

    def stall_watch(self, stop, thresh_ms, trigger):
        seen, lag_max, n, next_rep = None, 0.0, 0, time.monotonic() + 60
        while not stop.is_set():
            t0 = time.monotonic()
            time.sleep(0.02)
            now = time.monotonic()
            lag_max, n = max(lag_max, now - t0 - 0.02), n + 1
            f0 = self.flush_t0
            if f0 is not None and f0 != seen and (now - f0) * 1e3 > thresh_ms:
                seen = f0
                fr = sys._current_frames().get(self.loop_tid)
                st = (
                    " < ".join(
                        f"{os.path.basename(x.filename)}:{x.lineno}:{x.name}"
                        for x in reversed(traceback.extract_stack(fr)[-8:])
                    )
                    if fr
                    else "?"
                )
                say(
                    f"L3B_INFLUSH t={time.time():.3f} in_ms={(now - f0) * 1e3:.0f} lag_ms={(now - t0 - 0.02) * 1e3:.1f} stack {st}"
                )
                if trigger:
                    with open(trigger, "a") as fh:
                        fh.write(f"{time.time():.3f} {os.getpid()}\n")
            if now >= next_rep:
                say(f"L3B_GILLAG max_ms={lag_max * 1e3:.1f} ticks={n}")
                lag_max, n, next_rep = 0.0, 0, now + 60

    def _start_promotes(self, keys, why):
        now, ix, started, burst = self.clock(), self.l4.index, [], 0
        for key in dict.fromkeys(keys):
            if key in self.entries or key in self.promoting or not self._in_l4(key):
                continue
            le = ix.entries[key]
            if (
                self.inflight_bytes + le.slot_size > self.max_inflight_bytes
                or burst + le.slot_size > self.max_promote_burst_bytes
            ):
                self.stats["l4_promote_throttled"] += 1
                continue
            loc = self._take_slot(le.slot_size, now)
            if loc is None:
                self.stats["l4_promote_no_slot"] += 1
                continue
            e = _Entry(key, le.slot_size, loc[0], loc[1], le.size, "__l4r__", now)
            self.entries[key] = e
            self.used += e.slot_size
            self.slab_keys[e.slab][e.slot] = key
            self._busy(e, 1)
            if le.pins == 0:
                ix._busy(le, 1)
            le.pins += 1
            self.promoting[key] = (e, le)
            self.inflight_bytes += le.slot_size
            burst += le.slot_size
            started.append(key)
        self.flush()
        for key in started:
            e, le = self.promoting[key]
            self.l4.submit("r", key, self.addr(e), ix.addr(le), le.slot_size)
        self.stats["l4_promote_start"] += len(started)
        self.stats[f"l4_promote_by_{why}"] += len(started)

    def poll(self):
        n, ix, now = 0, self.l4.index, self.clock()
        while True:
            try:
                kind, key, ok, secs = self.l4.done.get_nowait()
            except queue.Empty:
                return n
            n += 1
            if kind in ("w", "wb"):
                for wkey, wok, wsecs in key if kind == "wb" else [(key, ok, secs)]:
                    cell, tok, crc, nb = self.spilling.pop(wkey)
                    self.l4.free_cells.append(cell)
                    ix.commit(tok, [wkey], [wok], [crc])
                    self.stats["l4_write_s"] += wsecs
                    self.write_ms.append(1000.0 * wsecs)
                    self.stats["l4_spills" if wok else "l4_spill_fail"] += 1
                    self.stats["l4_spill_bytes"] += nb if wok else 0
                continue
            e, le = self.promoting.pop(key)
            self.inflight_bytes -= le.slot_size
            self.stats["l4_read_s"] += secs
            le.pins -= 1
            if le.pins == 0:
                ix._busy(le, -1)
            self._busy(e, -1)
            if ok:
                e.committed, e.token, e.crc, e.promoted = True, None, le.crc, True
                self._index_commit(e, now)
                self.dup[key] = e.size
                self.dup_bytes += e.size
                self.dup_peak_bytes = max(self.dup_peak_bytes, self.dup_bytes)
                self.stats["l4_promotes"] += 1
                self.stats["l4_promote_bytes"] += e.size
            else:
                ix._drop(le, evicted=False)
                self._drop(e, evicted=False)
                self.stats["l4_promote_fail"] += 1

    def exists(self, keys, for_write=False):
        self.poll()
        out = [
            p or int(self._in_l4(k) or k in self.promoting or k in self.spilling)
            for k, p in zip(keys, super().exists(keys))
        ]
        if for_write:
            self.stats["exists_for_write_keys"] += len(keys)
        else:
            self._start_promotes(
                [k for k, p in zip(keys, out) if p and k not in self.entries], "exists"
            )
        return out

    def exists_and_pin(self, keys, token, lease_s):
        self.poll()
        addrs, sizes = super().lookup(keys, token, lease_s)
        ix = self.l4.index
        present = []
        to_promote = []
        for k, a in zip(keys, addrs):
            if a >= 0:
                present.append(1)
                if k in self.dup:
                    le = ix.entries.get(k)
                    if le is not None and le.committed and le.pins == 0:
                        ix._drop(le, evicted=False)
                    self._dup_del(k)
                    self.stats["l4_promote_served"] += 1
            elif self._in_l4(k) or k in self.promoting or k in self.spilling:
                present.append(1)
                if k not in self.entries:
                    to_promote.append(k)
            else:
                present.append(0)
        if to_promote:
            self._start_promotes(to_promote, "exists")
        self.stats["exists_pinned"] += sum(1 for a in addrs if a >= 0)
        return present, addrs, sizes

    def alloc(self, keys, sizes, token, lease_s):
        self.poll()
        out, todo = [], []
        for i, k in enumerate(keys):
            if (
                self._in_l4(k)
                or k in self._spill_keys
                or k in self.promoting
                or k in self.spilling
            ):
                out.append(EXISTS)
                self.stats["exists_hits"] += 1
                self.stats["l4_alloc_exists"] += 1
            else:
                out.append(None)
                todo.append(i)
        got = (
            super().alloc(
                [keys[i] for i in todo], [sizes[i] for i in todo], token, lease_s
            )
            if todo
            else []
        )
        for i, a in zip(todo, got):
            out[i] = a
        self.flush()
        return out

    def lookup(self, keys, token, lease_s):
        self.poll()
        self.stats["l4_promote_late"] += sum(k in self.promoting for k in keys)
        self.stats["l4_spill_late"] += sum(k in self.spilling for k in keys)
        self._start_promotes(keys, "lookup")
        addrs, sizes = super().lookup(keys, token, lease_s)
        ix = self.l4.index
        for k, a in zip(keys, addrs):
            if a >= 0 and k in self.dup:
                le = ix.entries.get(k)
                if le is not None and le.committed and le.pins == 0:
                    ix._drop(le, evicted=False)
                self._dup_del(k)
                self.stats["l4_promote_served"] += 1
        return addrs, sizes

    def expire(self, now=None):
        self.poll()
        self.l4.index.expire(now)
        return super().expire(now)

    def clear(self):
        self.poll()
        n = super().clear()
        return n + self.l4.index.clear()

    def check(self):
        super().check()
        self.l4.index.check()
        both = set(self.entries) & set(self.l4.index.entries)
        assert both <= set(self.promoting) | set(self.dup), (
            "an object is in the pool and L4 outside a promote / dup"
        )
        assert set(self.dup) <= set(self.entries), "a dup that is not in the pool"
        assert self.dup_bytes == sum(self.dup.values())
        assert not (set(self.spilling) & set(self.entries)), (
            "a spilling object is also in the pool"
        )
        assert (
            len(self.l4.free_cells) + len(self.spilling)
            == len(self.l4.stage) // self.l4.cell_bytes
        )


# --------------------------------------------------------------------------------------------- export (data plane)


class NixlExport:
    """The pool registered with a NIXL agent's UCX backend; clients load this agent's metadata to READ/WRITE it."""

    kind = "nixl"

    def __init__(self, name, pool, chunk_bytes, devices, num_workers, engine_config):
        from nixl._api import nixl_agent, nixl_agent_config

        t0 = time.monotonic()
        self.agent = nixl_agent(
            name,
            nixl_agent_config(
                enable_prog_thread=True, enable_listen_thread=False, backends=[]
            ),
        )
        params = {"num_workers": str(num_workers)}
        if devices:
            params["device_list"] = ", ".join(devices)
        if engine_config:
            params["engine_config"] = engine_config
        self.agent.create_backend("UCX", params)
        self.params = params
        descs = [
            (pool.base + off, min(chunk_bytes, pool.nbytes - off), 0, "")
            for off in range(0, pool.nbytes, chunk_bytes)
        ]
        self.reg = self.agent.register_memory(descs, "DRAM")
        self.chunks = len(descs)
        self.metadata = self.agent.get_agent_metadata()
        self.name = name
        self.reg_s = time.monotonic() - t0

    def hello(self):
        return {"agent_name": self.name}, self.metadata

    def close(self):
        if self.reg is not None:
            self.agent.deregister_memory(self.reg)
            self.reg = None
        self.agent = None


class ShmExport:
    """Same-host test transport: the client maps the pool's /dev/shm file and copies with memmove."""

    kind = "shm"

    def __init__(self, pool):
        self.pool, self.chunks, self.reg_s, self.params = pool, 1, 0.0, {}

    def hello(self):
        return {"shm_path": self.pool.shm_path}, b""

    def close(self):
        pass


class NvlPool:
    """Fabric-exported pinned host memory on one NUMA node (nvlink transport). The service holds no mapping of it
    unless --nvl-host-map: slot addresses are then offsets from a made-up base."""

    FAKE_BASE = 1 << 44

    def __init__(self, nbytes, node, chunk_bytes, host_map=False):
        try:
            from . import nvlink_vmm
        except ImportError:
            import nvlink_vmm

        self.vmm, self.nbytes, self.node, self.shm_path = nvlink_vmm, nbytes, node, None
        before = meminfo()
        self.owner = nvlink_vmm.OwnerPool(nbytes, node, chunk_bytes)
        self.prefault_s = self.owner.create_s
        after = meminfo()
        self.where = {
            n: max(0, before[n]["MemFree"] - after[n]["MemFree"]) * 1024
            for n in before
            if n in after
        }
        self.base = self.owner.map_host() if host_map else self.FAKE_BASE
        self.host_mapped = host_map

    def free(self):
        return self.owner.free()


class NvlExport:
    """NVLink transport: clients import the pool's fabric handles and copy with cudaMemcpyBatchAsync."""

    kind = "nvlink"

    def __init__(self, pool, numa, route_context):
        self.pool, self.chunks, self.reg_s, self.params = (
            pool,
            len(pool.owner.chunks),
            0.0,
            {},
        )
        self.route_gpu = pool.vmm.route_gpu(numa)
        self.ctx = None
        if route_context == "hold" and self.route_gpu is not None:
            self.ctx = pool.vmm.RouteContext(self.route_gpu)

    def hello(self):
        o = self.pool.owner
        return (
            {
                "nvl_chunks": [[off, n] for off, n in o.chunks],
                "nvl_granularity": o.granularity,
                "nvl_numa": o.numa,
                "nvl_route_gpu": self.route_gpu,
                "nvl_route_context": self.ctx is not None,
            },
            b"".join(o.fabric),
        )

    def close(self):
        if self.ctx is not None:
            self.ctx.release()
            self.ctx = None


def hold_until_memory(args, need_kb, stop):
    """nvlink restart: answer every request with 'pool not ready' while clients drop mappings of the previous pool."""
    import zmq

    ctx = zmq.Context()
    sock = ctx.socket(zmq.ROUTER)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(f"tcp://{args.bind}:{args.port}")
    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    t0, answered, avail = time.monotonic(), 0, 0
    reply = json.dumps(
        {
            "ok": 0,
            "error": "pool not ready: the service waits for the previous pool's memory",
        }
    ).encode()
    try:
        while not stop.is_set() and time.monotonic() - t0 < args.nvl_wait_memory_s:
            if poller.poll(200):
                frames = sock.recv_multipart()
                sock.send_multipart([frames[0], b"", reply])
                answered += 1
            avail = available_kb(meminfo(args.sysfs)[args.numa])
            if avail >= need_kb:
                break
    finally:
        sock.close(0)
        ctx.term()
    say(
        f"L3B_NVL_WAIT {'ok' if avail >= need_kb else 'FAIL'} numa {args.numa} waited_s {time.monotonic() - t0:.1f} "
        f"requests_refused {answered} avail_kb {avail} need_kb {need_kb}"
    )


# --------------------------------------------------------------------------------------------- service


class Service:
    def __init__(self, args, index, export, pool, host, ip, stop):
        import zmq

        self.zmq, self.args, self.index, self.export, self.pool = (
            zmq,
            args,
            index,
            export,
            pool,
        )
        self.host, self.ip, self.stop = host, ip, stop
        self.compact_keys = bool(getattr(args, "compact_keys", False))
        self.rpc_codec = getattr(args, "rpc_codec", "auto")
        if _msgspec is not None and self.rpc_codec != "json":
            self._mp_enc = _msgspec.msgpack.Encoder()
            self._mp_dec = _msgspec.msgpack.Decoder()
        else:
            self._mp_enc = self._mp_dec = None
        self._codec_msgpack_reqs = 0
        self._codec_json_reqs = 0
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.ROUTER)
        self.sock.setsockopt(zmq.LINGER, 0)
        if args.port:
            self.sock.bind(f"tcp://{args.bind}:{args.port}")
            self.port = args.port
        else:
            self.port = self.sock.bind_to_random_port(f"tcp://{args.bind}")
        self.service_id = f"{host}.numa{args.numa}.p{self.port}"
        self.epoch = uuid.uuid4().hex[
            :16
        ]  # this process's pool; a restarted service answers with another one
        self.clients = set()
        self.registry_file = None

    def _norm_keys(self, keys):
        if not self.compact_keys:
            return keys
        return [
            k if (type(k) is bytes and len(k) == COMPACT_KEY_BYTES) else compact_key(k)
            for k in keys
        ]

    def publish(self):
        if not self.args.registry_dir:
            return
        os.makedirs(self.args.registry_dir, exist_ok=True)
        rec = {
            "proto": PROTO,
            "service": self.service_id,
            "host": self.host,
            "ip": self.ip,
            "port": self.port,
            "endpoint": f"{self.ip}:{self.port}",
            "numa": self.args.numa,
            "pid": os.getpid(),
            "pool_bytes": self.pool.nbytes,
            "transport": self.export.kind,
        }
        path = os.path.join(self.args.registry_dir, f"{self.service_id}.json")
        tmp = os.path.join(
            self.args.registry_dir, f".{self.service_id}.{os.getpid()}.tmp"
        )
        with open(tmp, "w") as f:
            json.dump(rec, f)
        os.replace(tmp, path)
        self.registry_file = path

    def unpublish(self):
        path, self.registry_file = self.registry_file, None
        if not path:
            return
        try:
            if json.load(open(path)).get("pid") == os.getpid():
                os.unlink(path)
        except (OSError, ValueError):
            pass

    def handle(self, req, payload):
        op, ix = req.get("op"), self.index
        if op == "exists":
            keys = self._norm_keys(req["keys"])
            for_write = bool(req.get("for_write"))
            if req.get("pin") and not for_write:
                present, addrs, sizes = ix.exists_and_pin(
                    keys, req["token"], float(req["lease_s"])
                )
                if req.get("touch_keys") and any(a >= 0 for a in addrs):
                    ix.touch_prefix(self._norm_keys(req["touch_keys"]))
                crcs = (
                    {"crcs": ix.last_crcs}
                    if any(c is not None for c in ix.last_crcs)
                    else {}
                )
                return {
                    "ok": 1,
                    "present": present,
                    "addrs": addrs,
                    "sizes": sizes,
                    **crcs,
                }, None
            return {"ok": 1, "present": ix.exists(keys, for_write)}, None
        if op == "alloc":
            keys = self._norm_keys(req["keys"])
            return {
                "ok": 1,
                "addrs": ix.alloc(
                    keys, req["sizes"], req["token"], float(req["lease_s"])
                ),
            }, None
        if op == "commit":
            keys = self._norm_keys(req["keys"])
            return {
                "ok": 1,
                "done": ix.commit(req["token"], keys, req["ok"], req.get("crcs")),
            }, None
        if op == "lookup":
            keys = self._norm_keys(req["keys"])
            addrs, sizes = ix.lookup(keys, req["token"], float(req["lease_s"]))
            if req.get("touch_keys") and any(a >= 0 for a in addrs):
                ix.touch_prefix(self._norm_keys(req["touch_keys"]))
            crcs = (
                {"crcs": ix.last_crcs}
                if any(c is not None for c in ix.last_crcs)
                else {}
            )
            return {"ok": 1, "addrs": addrs, "sizes": sizes, **crcs}, None
        if op == "release":
            released = ix.release(req["token"])
            touch_keys = req.get("touch_keys")
            if touch_keys:
                touched = ix.touch_prefix(self._norm_keys(touch_keys))
                return {"ok": 1, "released": released, "touched": touched}, None
            return {"ok": 1, "released": released}, None
        if op == "touch_prefix":
            keys = self._norm_keys(req["keys"])
            return {"ok": 1, "touched": ix.touch_prefix(keys)}, None
        if op == "hello":
            if req.get("proto") != PROTO:
                return {
                    "ok": 0,
                    "error": f"protocol {req.get('proto')} != service protocol {PROTO}",
                }, None
            self.clients.add(req.get("client", "?"))
            extra, md = self.export.hello()
            client_codecs = req.get("codecs") or ["json"]
            use_mp = (self._mp_enc is not None) and ("msgpack" in client_codecs)
            features = ["pin_on_lookup"]
            if use_mp:
                features.append("msgpack")
            if self.compact_keys:
                features.append("compact_keys")
            if ix.touch_prefix_enabled:
                features.append("touch_prefix")
            return {
                "ok": 1,
                "proto": PROTO,
                "service": self.service_id,
                "host": self.host,
                "numa": self.args.numa,
                "pid": os.getpid(),
                "transport": self.export.kind,
                "pool_base": self.pool.base,
                "pool_bytes": self.pool.nbytes,
                "slab_bytes": ix.slab_bytes,
                "align": ix.align,
                "codec": "msgpack" if use_mp else "json",
                "compact_keys": self.compact_keys,
                "key_hash_bytes": COMPACT_KEY_BYTES if self.compact_keys else 0,
                "touch_prefix": ix.touch_prefix_enabled,
                "touch_gate": ix.touch_gate,
                "evicting": 1 if ix.is_evicting() else 0,
                "features": features,
                **extra,
            }, md
        if op == "clear":
            return {"ok": 1, "removed": ix.clear()}, None
        if op == "stats":
            return {"ok": 1, **self.stats()}, None
        return {"ok": 0, "error": f"unknown op {op!r}"}, None

    def stats(self):
        ix = self.index
        l4 = {}
        if isinstance(ix, TieredIndex):
            f = sorted(ix.flush_ms)
            q = (
                (lambda x: round(f[min(len(f) - 1, int(x * len(f)))], 2))
                if f
                else (lambda x: 0)
            )
            l4 = {
                "l4_entries": len(ix.l4.index.entries),
                "l4_used_bytes": ix.l4.index.used_bytes(),
                "l4_bytes": ix.l4.nbytes,
                "l4_evicted": ix.l4.index.stats["evicted"],
                "l4_inflight_bytes": ix.inflight_bytes,
                "l4_flush_ms_p50": q(0.5),
                "l4_flush_ms_p99": q(0.99),
                "l4_flush_ms_max": round(f[-1], 2) if f else 0,
                "l4_dup_bytes": ix.dup_bytes,
                "l4_dup_peak_bytes": ix.dup_peak_bytes,
                "l4_spilling": len(ix.spilling),
                "l4_free_cells": len(ix.l4.free_cells),
            }
            w = sorted(ix.write_ms)
            l4["l4_write_ms_p99"] = (
                round(w[min(len(w) - 1, int(0.99 * len(w)))], 2) if w else 0
            )
        return {
            "t": round(time.time(), 1),
            "entries": len(ix.entries),
            "used_bytes": ix.used_bytes(),
            "pool_bytes": self.pool.nbytes,
            "classes": len(ix.classes),
            "free_slabs": len(ix.unassigned),
            "clients": len(self.clients),
            "compact_keys": int(self.compact_keys),
            "evicting": int(ix.is_evicting()),
            "codec_msgpack_reqs": self._codec_msgpack_reqs,
            "codec_json_reqs": self._codec_json_reqs,
            **ix.stats,
            **l4,
        }

    def _decode_frame(self, raw: bytes):
        """Decode one request frame: JSON if starting with '{', else msgspec.msgpack. Returns (req, is_json)."""
        if raw and raw[0] == 0x7B:  # '{'
            self._codec_json_reqs += 1
            return json.loads(raw), True
        if self._mp_dec is None:
            raise RuntimeError(
                "msgpack frame received but server has msgspec disabled/unavailable"
            )
        self._codec_msgpack_reqs += 1
        return self._mp_dec.decode(raw), False

    def _encode_frame(self, reply: dict, is_json: bool) -> bytes:
        if is_json or self._mp_enc is None:
            return json.dumps(reply).encode()
        return self._mp_enc.encode(reply)

    def serve(self):
        zmq = self.zmq
        poller = zmq.Poller()
        poller.register(self.sock, zmq.POLLIN)
        next_expire = next_stats = next_gc = next_freeze = time.monotonic()
        tiered = isinstance(self.index, TieredIndex)
        gcc, freeze_s = GcClock(), self.args.gc_freeze_s
        freeze_once = (
            time.monotonic() + self.args.gc_freeze_once_s
            if self.args.gc_freeze_once_s > 0
            else None
        )
        while not self.stop.is_set():
            if tiered:
                self.index.poll()
            if poller.poll(2 if tiered and self.index.promoting else 200):
                frames = self.sock.recv_multipart()
                ident, body = (
                    frames[0],
                    frames[2:],
                )  # REQ envelope: identity, empty delimiter, header[, payload]
                is_json = True
                try:
                    req, is_json = self._decode_frame(body[0])
                    reply, data = self.handle(req, body[1] if len(body) > 1 else None)
                except Exception as e:  # a bad request must not take the pool down; the client sees the error
                    say(f"L3B_ERROR request failed: {e!r}")
                    reply, data = {"ok": 0, "error": repr(e)}, None
                if reply.get("ok"):
                    reply["epoch"] = self.epoch
                    if self.index.touch_prefix_enabled:
                        reply["ev"] = 1 if self.index.is_evicting() else 0
                out = [ident, b"", self._encode_frame(reply, is_json)]
                if data is not None:
                    out.append(data)
                self.sock.send_multipart(out)
            now = time.monotonic()
            if now >= next_expire:
                if self.args.stop_file and os.path.exists(self.args.stop_file):
                    say(
                        f"L3B_SIGNAL stop file {self.args.stop_file}: stopping, then teardown"
                    )
                    self.stop.set()
                freed, dropped = self.index.expire()
                if freed or dropped:
                    say(
                        f"L3B_WARN lease expired: {freed} reserved slot(s) freed, {dropped} read pin(s) dropped"
                    )
                next_expire = now + 1.0
            if freeze_once is not None and now >= freeze_once:
                gc.freeze()
                say(f"L3B_GC_FREEZE_ONCE frozen={gc.get_freeze_count()}")
                freeze_once = None
            if freeze_s > 0 and now >= next_freeze:
                gc.freeze()
                next_freeze = now + freeze_s
            if now >= next_gc:
                say(gcc.line())
                next_gc = now + 60.0
            if self.args.stats_interval_s > 0 and now >= next_stats:
                s = self.stats()
                say("L3B_STATS " + " ".join(f"{k}={v}" for k, v in s.items()))
                next_stats = now + self.args.stats_interval_s

    def close(self):
        self.unpublish()
        self.sock.close(0)
        self.ctx.term()


# --------------------------------------------------------------------------------------------- teardown


def shm_files(shm_dir):
    """{name: (inode, mtime)} of the regular files we own in shm_dir."""
    out, uid = {}, os.getuid()
    try:
        for name in os.listdir(shm_dir):
            try:
                st = os.lstat(os.path.join(shm_dir, name))
            except OSError:
                continue
            if st.st_uid == uid and (st.st_mode & 0o170000) == 0o100000:
                out[name] = (st.st_ino, st.st_mtime)
    except OSError:
        pass
    return out


def remove_own_shm(shm_dir, before, pid):
    """Remove the files this service created (SHM_PREFIX..., ending in .<pid>); report, never remove, any other new
    file of ours (another process of the same user may own it)."""
    removed, others = [], []
    for name, ident in shm_files(shm_dir).items():
        if name.startswith(SHM_PREFIX) and name.endswith(f".{pid}"):
            try:
                os.unlink(os.path.join(shm_dir, name))
                removed.append(name)
            except OSError as e:
                say(f"L3B_TEARDOWN FAIL could not remove {shm_dir}/{name}: {e}")
        elif before.get(name) != ident:
            others.append(name)
    say(
        f"L3B_SHM removed {len(removed)} own file(s) {removed}; left {len(others)} other new file(s) of this user "
        f"{others[:8]}"
    )
    return removed


def teardown_check(
    host,
    baseline,
    pct,
    timeout_s,
    sysfs=SYSFS_NODE,
    interval_s=1.0,
    clock=time.monotonic,
    sleep=time.sleep,
):
    """Poll until every baseline NUMA node's available memory is >= pct % of its start value (or the deadline);
    print one L3B_TEARDOWN line per node; 0 if all are back, else 1."""
    deadline = clock() + timeout_s
    while True:
        now = meminfo(sysfs)
        low = [
            n
            for n, b in baseline.items()
            if n in now and available_kb(now[n]) < pct / 100.0 * b
        ]
        if not low or clock() >= deadline:
            break
        sleep(interval_s)
    for n in sorted(baseline):
        a = available_kb(now[n]) if n in now else 0
        say(
            f"L3B_TEARDOWN {'FAIL' if n in low else 'ok'} host {host} numa {n} avail_kb {a} base_kb {baseline[n]}"
        )
    return 1 if low else 0


# --------------------------------------------------------------------------------------------- main


def node_ip():
    ip = socket.gethostbyname(socket.gethostname())
    if ip.startswith("127."):
        import subprocess

        ip = next(
            (
                a
                for a in subprocess.run(
                    ["hostname", "-I"], capture_output=True, text=True
                ).stdout.split()
                if not a.startswith("127.")
            ),
            ip,
        )
    return ip


def port1(d, ib_sysfs=SYSFS_IB):
    """(link layer, state, NUMA node) of an RDMA device's port 1."""
    p = f"{ib_sysfs}/{d}"
    link, state = (
        open(f"{p}/ports/1/link_layer").read().strip(),
        open(f"{p}/ports/1/state").read().strip(),
    )
    try:
        numa = open(f"{p}/device/numa_node").read().strip()
    except OSError:
        numa = "?"
    return link, state, numa


def usable(link, state):
    """An ACTIVE (sysfs "4: ACTIVE", not "5: ACTIVE_DEFER") InfiniBand or RoCE port."""
    return link in RDMA_LINKS and state.split(":", 1)[-1].strip() == "ACTIVE"


def discover_devices(ib_sysfs=SYSFS_IB):
    """(every RDMA device as 'name link state numaN', [(name, link)] of the ACTIVE IB/RoCE ones), in name order."""
    names = sorted(
        os.listdir(ib_sysfs) if os.path.isdir(ib_sysfs) else [],
        key=lambda d: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", d)],
    )
    seen, active = [], []
    for d in names:
        try:
            link, state, numa = port1(d, ib_sysfs)
        except OSError as e:
            seen.append(f"{d} {e.strerror}")
            continue
        seen.append(f"{d} {link} {state} numa{numa}")
        if usable(link, state):
            active.append((d, link))
    return seen, active


def pick_layer(active, want="auto"):
    """The one link layer to use: want, else the one most ACTIVE ports have (InfiniBand on a tie); None if none."""
    if want != "auto":
        return want
    counts = [sum(link == l for _, link in active) for l in RDMA_LINKS]
    return RDMA_LINKS[counts.index(max(counts))] if active else None


def check_devices(devices, ib_sysfs=SYSFS_IB, link_layer="auto"):
    bad, links = [], {}
    for d in devices:
        try:
            link, state, _ = port1(d, ib_sysfs)
        except OSError as e:
            bad.append(f"{d}: {e.strerror}")
            continue
        links[d] = link
        if not usable(link, state):
            bad.append(f"{d}: {link} {state}")
    if len(set(links.values()) | ({link_layer} if link_layer != "auto" else set())) > 1:
        bad.append(
            f"not one link layer{'' if link_layer == 'auto' else ' (--link-layer ' + link_layer + ')'}: "
            + ", ".join(f"{d} {l}" for d, l in links.items())
        )
    return bad


def select_devices(
    spec, link_layer="auto", expect=0, ib_sysfs=SYSFS_IB, skip_check=False
):
    seen, active = discover_devices(ib_sysfs)
    names = [d.strip() for d in spec.split(",") if d.strip()]
    if names == ["auto"]:
        layer = pick_layer(active, link_layer)
        devices = [d for d, link in active if link == layer]
        bad = (
            []
            if devices
            else [f"auto found no ACTIVE {layer or 'InfiniBand or RoCE'} port"]
        )
    else:
        devices, bad = (
            names,
            []
            if skip_check or not names
            else check_devices(names, ib_sysfs, link_layer),
        )
    if names and not bad and len(devices) < expect:
        bad.append(
            f"{len(devices)} port(s) {','.join(devices)}, --expect-ports {expect}"
        )
    return devices, seen, bad


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--numa",
        type=int,
        required=True,
        help="NUMA node that holds the pool (MPOL_BIND)",
    )
    p.add_argument("--segment-gib", type=int, required=True, help="pool size, GiB")
    p.add_argument(
        "--segment-mib", type=int, default=0, help="pool size in MiB instead (tests)"
    )
    p.add_argument(
        "--port", type=int, default=18800, help="ZMQ control port; 0: any free port"
    )
    p.add_argument("--bind", default="*", help="ZMQ bind address")
    p.add_argument(
        "--advertise-host",
        default="",
        help="address clients reach this service at (default: node IP)",
    )
    p.add_argument(
        "--registry-dir",
        default="",
        help="shared directory the prefill side discovers services in",
    )
    p.add_argument("--transport", choices=("nixl", "shm", "nvlink"), default="nixl")
    p.add_argument(
        "--nvl-chunk-gib",
        type=int,
        default=32,
        help="nvlink: the pool is created as cuMemCreate allocations of this size (a multiple of the slab)",
    )
    p.add_argument(
        "--nvl-route-context",
        choices=("none", "hold"),
        default="none",
        help="nvlink: hold a CUDA context on the first GPU of the pool's NUMA node (0.57 GiB of its memory)",
    )
    p.add_argument(
        "--nvl-host-map",
        action="store_true",
        help="nvlink: also map the pool for this process's CPU",
    )
    p.add_argument(
        "--nvl-wait-memory-s",
        type=float,
        default=0.0,
        help="nvlink restart: answer 'pool not ready' while waiting for previous pool memory",
    )
    p.add_argument("--ucx-devices", default="mlx5_0,mlx5_1,mlx5_2,mlx5_5")
    p.add_argument("--link-layer", choices=("auto",) + RDMA_LINKS, default="auto")
    p.add_argument("--expect-ports", type=int, default=0)
    p.add_argument("--ib-sysfs", default=SYSFS_IB)
    p.add_argument("--skip-device-check", action="store_true")
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--engine-config", default="")
    p.add_argument("--slab-mib", type=int, default=64)
    p.add_argument("--align", type=int, default=4096)
    p.add_argument("--reg-chunk-gib", type=int, default=32)
    p.add_argument("--prefault-threads", type=int, default=16)
    p.add_argument("--headroom-pct", type=float, default=25.0)
    p.add_argument("--min-placement-pct", type=float, default=98.0)
    p.add_argument("--no-hugepage", action="store_true")
    p.add_argument("--teardown-pct", type=float, default=95.0)
    p.add_argument("--teardown-timeout-s", type=float, default=20.0)
    p.add_argument("--stats-interval-s", type=float, default=60.0)
    p.add_argument("--stop-file", default="")
    p.add_argument("--l4-dir", default="")
    p.add_argument("--l4-gib", type=int, default=0)
    p.add_argument("--l4-mib", type=int, default=0)
    p.add_argument("--l4-threads", type=int, default=16)
    p.add_argument("--l4-max-inflight-gib", type=float, default=1.0)
    p.add_argument("--gc-freeze-containers", action="store_true")
    p.add_argument("--gc-freeze-once-s", type=float, default=0.0)
    p.add_argument("--gc-threshold2", type=int, default=0)
    p.add_argument("--gc-untrack-entries", action="store_true")
    p.add_argument("--gc-freeze-s", type=float, default=0.0)
    p.add_argument("--l4-no-prespawn", action="store_true")
    p.add_argument("--l4-promote-burst-mib", type=int, default=256)
    p.add_argument("--l4-write-threads", type=int, default=64)
    p.add_argument("--l4-stage-mib", type=int, default=4096)
    p.add_argument("--l4-stage-cell-kib", type=int, default=1024)
    p.add_argument("--l4-no-direct", action="store_true")
    p.add_argument(
        "--evict-policy",
        choices=("lru", "two_class"),
        default="lru",
        help="eviction policy: lru (stock) or two_class (idle-TTL + 3-tier secondary/oneshot/warm)",
    )
    p.add_argument(
        "--idle-ttl-s",
        type=float,
        default=330.0,
        help="two_class: idle seconds after which entries are treated as dead/expired (default: 330.0)",
    )
    p.add_argument(
        "--oneshot-ttl-s",
        type=float,
        default=45.0,
        help="two_class: idle seconds after which never-served oneshots go ahead of fresh ones (default: 45.0)",
    )
    p.add_argument(
        "--demote-on-promote",
        action="store_true",
        help="two_class: demote entries to Tier 0 (secondary) on first read (OFF by default per 247336)",
    )
    p.add_argument(
        "--compact-keys",
        action="store_true",
        help="store 16-byte blake2b(digest_size=16) binary keys in the index and wire protocol",
    )
    p.add_argument(
        "--rpc-codec",
        choices=("auto", "msgpack", "json"),
        default="auto",
        help="control-plane codec: auto (negotiate msgspec.msgpack with JSON fallback), msgpack, or json",
    )
    p.add_argument(
        "--touch-prefix",
        action="store_true",
        help="refresh upstream prefix-head pages on downstream tail hits",
    )
    p.add_argument(
        "--touch-gate",
        choices=("evict", "pressure", "always"),
        default="evict",
        help="gate for --touch-prefix: evict (only when store is actively evicting; 0%% overhead under capacity), pressure (>=85%% full), or always",
    )
    p.add_argument("--sysfs", default=SYSFS_NODE)
    p.add_argument("--shm-dir", default="/dev/shm")
    return p.parse_args(argv)


def main(argv=None):
    global UNTRACK_ENTRIES, FREEZE_CONTAINERS
    args = parse_args(argv)
    UNTRACK_ENTRIES, FREEZE_CONTAINERS = (
        args.gc_untrack_entries,
        args.gc_freeze_containers,
    )
    if args.gc_threshold2:
        g0, g1, _ = gc.get_threshold()
        gc.set_threshold(g0, g1, args.gc_threshold2)
    host, pid = socket.gethostname(), os.getpid()
    stop = threading.Event()

    def on_signal(signum, _frame):
        if not stop.is_set():
            say(f"L3B_SIGNAL {signal.Signals(signum).name}: stopping, then teardown")
        stop.set()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    nbytes = args.segment_mib * MIB if args.segment_mib else args.segment_gib * GIB
    say(
        f"L3B_SERVICE pid {pid} host {host} numa {args.numa} port {args.port} segment_bytes {nbytes} "
        f"transport {args.transport}"
    )
    shm_before = shm_files(args.shm_dir)
    baseline = {n: available_kb(m) for n, m in meminfo(args.sysfs).items()}
    for n in sorted(baseline):
        say(f"L3B_BASELINE host {host} numa {n} avail_kb {baseline[n]}")

    try:
        mode, nodes = bind_to(args.numa, args.sysfs)
    except OSError as e:
        say(f"L3B_BIND FAIL numa {args.numa}: {e}")
        return 3
    say(
        f"L3B_BIND policy {mode} nodes {nodes} {open('/proc/self/status').read().split('Mems_allowed_list:')[1].split()[0]}"
    )
    if (mode, nodes) != ("bind", [args.numa]):
        say(f"L3B_BIND FAIL numa {args.numa}: memory policy is {mode} {nodes}")
        return 3
    m = meminfo(args.sysfs).get(args.numa)
    if m is None:
        say(f"L3B_PREFLIGHT FAIL numa {args.numa} has no memory")
        return 1
    need_kb = nbytes // 1024 + int(m["MemTotal"] * args.headroom_pct / 100)
    if (
        available_kb(m) < need_kb
        and args.transport == "nvlink"
        and args.nvl_wait_memory_s > 0
        and args.port
    ):
        hold_until_memory(args, need_kb, stop)
        m = meminfo(args.sysfs).get(args.numa)
    if available_kb(m) < need_kb:
        say(
            f"L3B_PREFLIGHT FAIL numa {args.numa} avail_kb {available_kb(m)} need_kb {need_kb}"
        )
        return 1
    devices = []
    if args.transport == "nixl":
        devices, seen, bad = select_devices(
            args.ucx_devices,
            args.link_layer,
            args.expect_ports,
            args.ib_sysfs,
            args.skip_device_check,
        )
        say(
            f"L3B_NICS host {host} seen {'; '.join(seen) or 'none'} | {args.ucx_devices} link {args.link_layer} "
            f"expect {args.expect_ports} -> {','.join(devices) or 'UCX picks'}"
        )
        if bad:
            say(
                f"L3B_PREFLIGHT FAIL devices: {'; '.join(bad)} | ports: {'; '.join(seen) or 'none'}"
            )
            return 1
    say(
        f"L3B_PREFLIGHT ok numa {args.numa} avail_kb {available_kb(m)} need_kb {need_kb} devices "
        f"{(devices or 'any') if args.transport == 'nixl' else f'none ({args.transport} transport)'}"
    )

    slab = args.slab_mib * MIB
    chunk = (
        args.nvl_chunk_gib if args.transport == "nvlink" else args.reg_chunk_gib
    ) * GIB
    if args.transport == "nvlink" and args.l4_dir and not args.nvl_host_map:
        say(
            "L3B_ERROR the L4 tier reads the pool with the CPU: --transport nvlink needs --nvl-host-map for it"
        )
        return 1
    if chunk % slab or nbytes % slab:
        say(
            f"L3B_ERROR the pool ({nbytes} B) and registration chunk ({chunk} B) must be multiples of the slab ({slab} B)"
        )
        return 1
    pool = export = service = l4 = None
    rc = 0
    l4_bytes = args.l4_mib * MIB if args.l4_mib else args.l4_gib * GIB
    if args.l4_dir and (l4_bytes < slab or l4_bytes % slab):
        say(
            f"L3B_ERROR the L4 size ({l4_bytes} B) must be a positive multiple of the slab ({slab} B)"
        )
        return 1
    try:
        shm_path = (
            os.path.join(args.shm_dir, f"{SHM_PREFIX}{host}.numa{args.numa}.{pid}")
            if args.transport == "shm"
            else None
        )
        if args.transport == "nvlink":
            pool = NvlPool(nbytes, args.numa, chunk, args.nvl_host_map)
            where = pool.where
        else:
            pool = Pool(
                nbytes,
                args.numa,
                args.prefault_threads,
                shm_path,
                not args.no_hugepage,
                stop,
            )
            where = placement(pool.base, nbytes)
        on = where.get(args.numa, 0)
        pct = 100.0 * on / max(1, sum(where.values()))
        if args.transport == "nvlink":
            pct = min(100.0, 100.0 * on / nbytes)
        say(
            f"L3B_POOL host {host} numa {args.numa} bytes {nbytes} base 0x{pool.base:x} prefault_s {pool.prefault_s:.1f} "
            f"resident_gib {sum(where.values()) / GIB:.1f} on_node_pct {pct:.1f} by_node "
            + ",".join(f"N{n}={b / GIB:.1f}GiB" for n, b in sorted(where.items()))
        )
        if stop.is_set():
            raise SystemExit(0)
        if args.transport != "nvlink" and (
            pct < args.min_placement_pct or sum(where.values()) < 0.9 * nbytes
        ):
            say(
                f"L3B_PLACEMENT FAIL numa {args.numa}: {pct:.1f}% of the resident pool on its node "
                f"(need {args.min_placement_pct}%), resident {sum(where.values())} of {nbytes} B"
            )
            raise SystemExit(3)
        if args.transport == "nixl":
            export = NixlExport(
                f"nixl-dram-l3-{host}-numa{args.numa}-{pid}",
                pool,
                chunk,
                devices,
                args.num_workers,
                args.engine_config,
            )
            say(
                f"L3B_NIXL agent {export.name} backend UCX params {export.params} registered_chunks {export.chunks} "
                f"reg_s {export.reg_s:.1f} metadata_bytes {len(export.metadata)}"
            )
        elif args.transport == "nvlink":
            export = NvlExport(pool, args.numa, args.nvl_route_context)
            say(
                f"L3B_NVL host {host} numa {args.numa} chunks {export.chunks} chunk_gib {args.nvl_chunk_gib} "
                f"granularity {pool.owner.granularity} create_s {pool.owner.create_s:.2f} host_map {pool.host_mapped} "
                f"route_gpu {export.route_gpu} route_context {'held by this service' if export.ctx else 'not held'} "
                f"gpus_by_numa {pool.vmm.gpus_by_numa()}"
            )
        else:
            export = ShmExport(pool)
        if (
            args.evict_policy == "two_class"
            and os.environ.get("L3B_ALLOW_TWO_CLASS", "0") != "1"
        ):
            say(
                f"L3B_EVICT_OVERRIDE host {host} numa {args.numa} requested two_class -> lru "
                "(248411 TIER_WARM starvation fix; set L3B_ALLOW_TWO_CLASS=1 to force)"
            )
            args.evict_policy = "lru"
        if args.l4_dir:
            os.makedirs(args.l4_dir, exist_ok=True)
            stale = remove_stale_l4(args.l4_dir, host, args.numa, pid)
            l4 = L4File(
                os.path.join(args.l4_dir, f"{L4_PREFIX}{host}.numa{args.numa}.{pid}"),
                l4_bytes,
                slab,
                args.align,
                args.l4_threads,
                not args.l4_no_direct,
                args.l4_stage_mib * MIB,
                args.l4_stage_cell_kib * 1024,
                args.l4_write_threads,
                not args.l4_no_prespawn,
            )
            say(
                f"L3B_L4 host {host} numa {args.numa} file {l4.path} bytes {l4_bytes} direct {l4.direct} "
                f"threads {args.l4_threads} fallocate_s {l4.fallocate_s:.1f} removed_stale {stale}"
            )
            index = TieredIndex(
                pool.base,
                nbytes,
                slab,
                l4,
                args.align,
                max_inflight_bytes=int(args.l4_max_inflight_gib * GIB),
                max_promote_burst_bytes=args.l4_promote_burst_mib * MIB,
                evict_policy=args.evict_policy,
                idle_ttl_s=args.idle_ttl_s,
                oneshot_ttl_s=args.oneshot_ttl_s,
                demote_on_promote=args.demote_on_promote,
                touch_prefix=args.touch_prefix,
                touch_gate=args.touch_gate,
            )
        else:
            index = SlabIndex(
                pool.base,
                nbytes,
                slab,
                args.align,
                evict_policy=args.evict_policy,
                idle_ttl_s=args.idle_ttl_s,
                oneshot_ttl_s=args.oneshot_ttl_s,
                demote_on_promote=args.demote_on_promote,
                touch_prefix=args.touch_prefix,
                touch_gate=args.touch_gate,
            )
        ip = args.advertise_host or node_ip()
        if FREEZE_CONTAINERS:  # the index's dicts exist now and live for the whole run
            gc.freeze()
        service = Service(args, index, export, pool, host, ip, stop)
        service.publish()
        watch_ms = float(os.environ.get("L3B_STALL_WATCH_MS", "0"))
        if watch_ms > 0 and isinstance(index, TieredIndex):
            threading.Thread(
                target=index.stall_watch,
                args=(stop, watch_ms, os.environ.get("L3B_STALL_TRIGGER", "")),
                daemon=True,
                name="l3b-stall-watch",
            ).start()
        say(
            f"L3B_EVICT host {host} numa {args.numa} policy {args.evict_policy} idle_ttl_s {args.idle_ttl_s} "
            f"oneshot_ttl_s {args.oneshot_ttl_s} demote_on_promote {int(args.demote_on_promote)} "
            f"touch_prefix {int(args.touch_prefix)} touch_gate {args.touch_gate} "
            f"compact_keys {int(args.compact_keys)} rpc_codec {('msgpack' if service._mp_enc else 'json')}"
        )
        say(
            f"L3B_READY host {host} numa {args.numa} endpoint {ip}:{service.port} pool_gib {nbytes / GIB:.2f} "
            f"slab_mib {args.slab_mib} slabs {index.nslabs} transport {export.kind} pid {pid}"
        )
        service.serve()
    except SystemExit as e:
        rc = int(e.code or 0)
    except BaseException as e:  # noqa: BLE001 -- report, then always release the pool
        say(f"L3B_ERROR {e!r}\n{traceback.format_exc()}")
        rc = 1
    finally:
        t0 = time.monotonic()
        steps = []
        for what, fn in (
            ("service", service and service.close),
            ("export", export and export.close),
            ("l4", l4 and l4.close),
            ("pool", pool and pool.free),
        ):
            if fn:
                try:
                    r = fn()
                    steps.append(
                        f"{what} ok" + (f" {r:.1f}s" if isinstance(r, float) else "")
                    )
                except Exception as e:
                    steps.append(f"{what} FAIL {e!r}")
                    say(f"L3B_TEARDOWN FAIL {what}: {e!r}")
                    rc = rc or 1
        remove_own_shm(args.shm_dir, shm_before, pid)
        say(
            f"L3B_RELEASE host {host} numa {args.numa} {'; '.join(steps) or 'nothing held'} "
            f"in {time.monotonic() - t0:.1f}s"
        )
        left = max(1.0, args.teardown_timeout_s - (time.monotonic() - t0))
        trc = teardown_check(host, baseline, args.teardown_pct, left, args.sysfs)
        say(f"L3B_EXIT host {host} numa {args.numa} rc {rc or trc}")
    return rc or trc


if __name__ == "__main__":
    sys.exit(main())
