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
"""Host slots: the service's allocators of host-arena slots.

Host arenas are passive memory: the directory service hands out their slots when it orders a move to a host and takes
them back when the core drops a host copy. One ``ExtentAllocator`` per arena and lifecycle (a split arena), or one
``ChunkAllocator`` whose chunks the lifecycles share (a unified arena); ``Arena`` holds either.
"""

import bisect
from typing import Dict, List, Optional

import numpy as np

from atrium.service import protocol as P

__all__ = ["Arena", "ChunkAllocator", "ExtentAllocator", "ascending_slots", "lost_blocks", "sorted_unique"]


def sorted_unique(a) -> np.ndarray:
    """np.unique of an int64 array by one sort (numpy's plain np.unique takes a hash path, several times slower on
    the release path's arrays)."""
    s = np.sort(np.asarray(a, np.int64))
    return s[np.concatenate(([True], s[1:] != s[:-1]))] if s.size > 1 else s


def lost_blocks(lost, pages: int):
    """``Directory.drop_location``'s ``lost`` for a GPU whose pages ``lost`` (a set of page ids) are gone: per block of
    a copy there, whether its page is one of them (False for a copy with none of them). A copy under 64 blocks asks the
    set (one isdisjoint); a longer one, a table over the page ids, one lookup per block. The table is built only when
    the lost ids lie below the GPU's ``pages``: its size is the GPU's, never an id's."""
    top = max(lost)
    on = None
    if top < pages:
        on = np.zeros(top + 2, bool)  # (its last entry, False: -1, a page not known yet, and every id above top)
        on[np.fromiter(lost, np.int64, len(lost))] = True

    def hit(x):
        if not hasattr(x, "main") or x.slots is None:
            return False
        s = x.slots.a if isinstance(x.slots, P.SlotList) else np.asarray(x.slots, np.int64)
        if on is None or s.size < 64:
            v = s.tolist()
            return False if lost.isdisjoint(v) else [b in lost for b in v]
        m = on[np.minimum(s, top + 1)]
        return m.tolist() if m.any() else False

    return hit


def ascending_slots(p, arena) -> bool:
    """Whether the host arena participant ``p`` declares (its hello "arena") hands out its slots ascending: ``p``
    declares CAP_ASCENDING_SLOTS and the arena is not mirrored (a mirrored arena's descending slots ascend in place)."""
    return bool(arena and p.declares(P.CAP_ASCENDING_SLOTS) and not arena.get("mirror"))


def room_order(ars, lg: int):
    """The sort key that puts the host arenas ``ars`` with the most room for layer group ``lg`` first: their free
    slots; with a device arena among them (hello arena "mem" VRAM), their free fraction, as equal free counts would leave
    a small arena beside large ones half empty for good."""
    if any((a.owner.arena or {}).get("mem") == "VRAM" for a in ars):
        return lambda a: -a.alloc[lg].free / max(1, a.num_slots.get(lg, 0))
    return lambda a: -a.alloc[lg].free


class ExtentAllocator:
    """Free slots of one arena's lifecycle space as sorted, disjoint [start, end) extents. Hands out slots in
    descending order inside each extent (KVCM v2 hands out GPU slots descending, so runs merge on both sides), or
    ascending (``ascending``: an engine that hands out its pages ascending, protocol CAP_ASCENDING_SLOTS).

    The extents are kept twice: by start (``starts`` / ``ends``: a release merges each of its runs with its neighbours
    by one bisection) and by size, then start (``_by_size``, one int per extent: best fit is one bisection). An alloc
    or a release costs O(log extents) per extent it touches plus the slots it hands out or takes back."""

    def __init__(self, num_slots: int, ascending: bool = False):
        self.num_slots = int(num_slots)
        self.starts: List[int] = [0] if num_slots else []
        self.ends: List[int] = [int(num_slots)] if num_slots else []
        self._by_size: List[int] = [_size_key(0, self.num_slots)] if num_slots else []
        self.free = int(num_slots)
        self.ascending = bool(ascending)

    def alloc(self, n: int) -> Optional[np.ndarray]:
        n = int(n)
        if n <= 0:
            return np.empty(0, np.int64)
        if n > self.free:
            return None
        bs = self._by_size
        i = bisect.bisect_left(bs, _size_key(0, n))
        if i < len(bs):  # best fit: the smallest extent that holds n (of equal ones, the lowest)
            take = [(bs[i] & P.ARENA_MASK, n)]
        else:  # none holds n: the largest extents first (of equal ones, the lowest first), the last one in part
            take, need, j = [], n, len(bs)
            while need:
                size = bs[j - 1] >> P.ARENA_SHIFT
                lo = bisect.bisect_left(bs, _size_key(0, size), 0, j)
                for key in bs[lo:j]:
                    k = min(need, size)
                    take.append((key & P.ARENA_MASK, k))
                    need -= k
                    if not need:
                        break
                j = lo
        out = []
        for s, k in take:
            x = bisect.bisect_left(self.starts, s)
            e = self.ends[x]
            out.append(np.arange(s, s + k, dtype=np.int64) if self.ascending
                       else np.arange(e - 1, e - 1 - k, -1, dtype=np.int64))
            self._unsize(s, e)
            if k == e - s:
                del self.starts[x], self.ends[x]
            elif self.ascending:
                self.starts[x] = s + k
                bisect.insort(bs, _size_key(s + k, e - s - k))
            else:
                self.ends[x] = e - k
                bisect.insort(bs, _size_key(s, e - s - k))
        self.free -= n
        return out[0] if len(out) == 1 else np.concatenate(out)

    def release(self, slots) -> None:
        """Takes the slots back: each run of consecutive slots merges with its neighbours. The runs are read in the
        slots' own order, as they were handed out (O(slots), no sort); a slot given more than once is freed once."""
        s = np.asarray(slots, np.int64)
        if not s.size:
            return
        lo, hi = _runs(s)
        if lo is None:
            s = sorted_unique(s)
            brk = np.flatnonzero(s[1:] != s[:-1] + 1)
            lo, hi = s[np.concatenate(([0], brk + 1))].tolist(), (s[np.append(brk, s.size - 1)] + 1).tolist()
        if lo[0] < 0 or hi[-1] > self.num_slots:
            raise ValueError(f"slot out of range: {lo[0]}..{hi[-1] - 1} of {self.num_slots}")
        n = 0
        for a, b in zip(lo, hi):
            self._insert(a, b)
            n += b - a
        self.free += n

    def _unsize(self, a: int, b: int) -> None:
        bs = self._by_size
        del bs[bisect.bisect_left(bs, _size_key(a, b - a))]

    def _insert(self, a: int, b: int) -> None:
        i = bisect.bisect_left(self.starts, a)
        if i > 0 and self.ends[i - 1] > a:
            raise ValueError(f"double free of slots [{a}, {b})")
        if i < len(self.starts) and self.starts[i] < b:
            raise ValueError(f"double free of slots [{a}, {b})")
        lo, hi = a, b
        if i > 0 and self.ends[i - 1] == a:
            lo = self.starts[i - 1]
            self._unsize(lo, a)
            if i < len(self.starts) and self.starts[i] == b:
                hi = self.ends[i]
                self._unsize(b, hi)
                self.ends[i - 1] = hi
                del self.starts[i], self.ends[i]
            else:
                self.ends[i - 1] = b
        elif i < len(self.starts) and self.starts[i] == b:
            hi = self.ends[i]
            self._unsize(b, hi)
            self.starts[i] = a
        else:
            self.starts.insert(i, a)
            self.ends.insert(i, b)
        bisect.insort(self._by_size, _size_key(lo, hi - lo))


def _runs(s: np.ndarray):
    """The runs of consecutive slots in ``s`` (each maximal stretch of steps of +1, or of -1, is one) as ascending,
    disjoint [lo, hi) lists, runs that touch merged: the sorted slots' runs. (None, None) when a slot repeats."""
    d = np.diff(s)
    cut = np.flatnonzero((d != 1) & (d != -1)).tolist()  # (where one stretch ends and the next begins)
    i0, i1 = [0] + [c + 1 for c in cut], cut + [s.size - 1]
    runs = []
    for i, j, x, y in zip(i0, i1, s[i0].tolist(), s[i1].tolist()):
        if abs(y - x) != j - i:  # (a step back inside the stretch: a slot repeats)
            return None, None
        runs.append((min(x, y), max(x, y) + 1))
    runs.sort()
    lo, hi = [runs[0][0]], [runs[0][1]]
    for a, b in runs[1:]:
        if a < hi[-1]:
            return None, None
        if a == hi[-1]:
            hi[-1] = b
        else:
            lo.append(a)
            hi.append(b)
    return lo, hi


def _size_key(start: int, size: int) -> int:
    """An extent's place in ExtentAllocator._by_size: by size, then start (a slot id fits in P.ARENA_SHIFT bits)."""
    return (size << P.ARENA_SHIFT) | start


class ChunkAllocator:
    """The slots of a unified host arena: ``n_chunks`` chunks; a chunk holds ``per_chunk[lg]`` blocks of one layer
    group at a time (group lg's slot s is in chunk s // per_chunk[lg]) and goes back to the free chunks, which every
    group shares, when its last block is released.

    Placement: whole chunks for the whole-chunk part of a request (free chunks as extents, descending, so a long run's
    slots stay consecutive and its copies merge), the rest from the group's partly used chunks (fullest first), then a
    new chunk. Free slots in partly used chunks serve only their group: ``partial_free`` (fragmentation).
    ``ascending``: chunks and the slots in them go out ascending instead (ExtentAllocator)."""

    def __init__(self, n_chunks: int, per_chunk: Dict[int, int], ascending: bool = False):
        self.n_chunks = int(n_chunks)
        self.per = {int(lg): int(k) for lg, k in per_chunk.items()}
        self.ascending = bool(ascending)
        self.chunks = ExtentAllocator(self.n_chunks, self.ascending)  # free chunks
        self.owner = np.full(self.n_chunks, -1, np.int64)
        self.used = np.zeros(self.n_chunks, np.int64)  # live blocks per chunk
        #: per group: partly used chunk -> its free slots (in handing-out order), and chunks by their number of free slots
        self.part: Dict[int, Dict[int, list]] = {lg: {} for lg in self.per}
        self.by_free: Dict[int, List[set]] = {lg: [set() for _ in range(k + 1)] for lg, k in self.per.items()}
        self.partial_free = {lg: 0 for lg in self.per}
        self.views = {lg: _GroupSlots(self, lg) for lg in self.per}

    def free(self, lg: int) -> int:
        return self.chunks.free * self.per[lg] + self.partial_free[lg]

    def _slots(self, c: int, per: int) -> np.ndarray:
        """Chunk ``c``'s slots of a group of ``per`` blocks a chunk, in handing-out order."""
        return np.arange(c * per, c * per + per, dtype=np.int64) if self.ascending else \
            np.arange(c * per + per - 1, c * per - 1, -1, dtype=np.int64)

    def _set_part(self, lg, c, free_slots):
        old = self.part[lg].get(c)
        if old is not None:
            self.by_free[lg][len(old)].discard(c)
            self.partial_free[lg] -= len(old)
        if free_slots:
            self.part[lg][c] = free_slots
            self.by_free[lg][len(free_slots)].add(c)
            self.partial_free[lg] += len(free_slots)
        else:
            self.part[lg].pop(c, None)

    def alloc(self, lg: int, n: int) -> Optional[np.ndarray]:
        n, per = int(n), self.per[lg]
        if n <= 0:
            return np.empty(0, np.int64)
        if n > self.free(lg):
            return None
        out = []
        whole = min(n // per, self.chunks.free)
        if whole:
            for c in self.chunks.alloc(whole).tolist():
                self.owner[c], self.used[c] = lg, per
                out.append(self._slots(c, per))
        left = n - whole * per
        while left:
            k = next((k for k in range(1, per) if self.by_free[lg][k]), 0)
            if k:
                c = min(self.by_free[lg][k])  # (the lowest of the fullest: deterministic)
                fs = self.part[lg][c]
                take, rest = fs[:left], fs[left:]
            else:
                (c,) = self.chunks.alloc(1).tolist()
                self.owner[c], self.used[c] = lg, 0
                fs = self._slots(c, per).tolist()
                take, rest = fs[:left], fs[left:]
            self._set_part(lg, c, rest)
            self.used[c] += len(take)
            out.append(np.asarray(take, np.int64))
            left -= len(take)
        return np.concatenate(out)

    def release(self, lg: int, slots) -> None:
        """Vectorized over chunks (a long run releases whole chunks: one array pass, no per-chunk Python; a
        per-chunk loop cost 2.5 ms per claim in the service); only partly used chunks go one by one."""
        per = self.per[lg]
        s = np.sort(np.asarray(slots, np.int64))
        if not s.size:
            return
        if s[0] < 0 or s[-1] >= self.n_chunks * per:
            raise ValueError(f"slot out of range: {s[0]}..{s[-1]} of {self.n_chunks * per}")
        ch = s // per
        cs, first, cnt = np.unique(ch, return_index=True, return_counts=True)
        bad = (self.owner[cs] != lg) | (cnt > self.used[cs])
        if (np.diff(s) == 0).any() or bad.any():
            c = int(cs[np.argmax(bad)]) if bad.any() else int(ch[np.flatnonzero(np.diff(s) == 0)[0]])
            raise ValueError(f"double free of chunk {c} slots {s[ch == c][:4].tolist()} "
                             f"(owner {self.owner[c]}, group {lg})")
        whole = (cnt == per) & (self.used[cs] == per)  # every block of a full chunk: no partial state to update
        rest = []
        for i in np.flatnonzero(~whole).tolist():  # checked before anything changes
            c = int(cs[i])
            mine = s[first[i]: first[i] + cnt[i]][::-1].tolist()
            fs = self.part[lg].get(c, [])
            if set(mine) & set(fs):
                raise ValueError(f"double free of chunk {c} slots {mine[:4]} (owner {self.owner[c]}, group {lg})")
            rest.append((c, mine, fs))
        if whole.any():
            w = cs[whole]
            self.used[w] = 0
            self.owner[w] = -1
            self.chunks.release(w)
        for c, mine, fs in rest:
            self.used[c] -= len(mine)
            if self.used[c] == 0:
                self._set_part(lg, c, [])
                self.owner[c] = -1
                self.chunks.release([c])
            else:
                self._set_part(lg, c, sorted(fs + mine, reverse=not self.ascending))

    def stats(self, page_bytes: Dict[int, int]) -> dict:
        """Fragmentation: per group, the free bytes in its partly used chunks and how many such chunks there are."""
        return {lg: (self.partial_free[lg] * int(page_bytes[lg]), len(self.part[lg])) for lg in self.per}


class _GroupSlots:
    """One group's view of a ChunkAllocator, shaped like an ExtentAllocator (alloc / release / free / num_slots)."""

    def __init__(self, ca: ChunkAllocator, lg: int):
        self.ca, self.lg = ca, lg
        self.num_slots = ca.n_chunks * ca.per[lg]

    @property
    def free(self) -> int:
        return self.ca.free(self.lg)

    def alloc(self, n: int) -> Optional[np.ndarray]:
        return self.ca.alloc(self.lg, n)

    def release(self, slots) -> None:
        self.ca.release(self.lg, slots)


class Arena:
    __slots__ = ("idx", "owner", "node", "size", "blob", "num_slots", "alloc", "base", "chunks", "unified", "regions", "mirror",
                 "ascending")

    def __init__(self, idx, owner, node, size, blob, num_slots, base=0, unified=None, page_bytes=None, ascending=False):
        self.idx, self.owner, self.node, self.size, self.blob = idx, owner, node, int(size), blob
        self.base = int(base or 0)
        self.mirror = False
        self.ascending = bool(ascending)  # its slots go out ascending (protocol CAP_ASCENDING_SLOTS), kept by reset
        self.regions = None  # an arena addressed by KV buffer: {key: [address, bytes per page, slots]} (else None)
        self.reset(num_slots, unified, page_bytes)

    def reset(self, num_slots, unified=None, page_bytes=None):
        """Slots all free: per group (a split arena), or one ChunkAllocator (``unified``: {"chunk": bytes})."""
        self.num_slots = {int(k): int(v) for k, v in num_slots.items()}
        self.chunks = None
        self.unified = dict(unified) if unified else None
        if unified:
            c = int(unified["chunk"])
            per = {lg: c // int(page_bytes[lg]) for lg in self.num_slots}
            n = min(self.num_slots[lg] // per[lg] for lg in per)
            self.chunks = ChunkAllocator(n, per, self.ascending)
            self.alloc = self.chunks.views
        else:
            self.alloc = {lg: ExtentAllocator(n, self.ascending) for lg, n in self.num_slots.items()}

    def cap_bytes(self, page_bytes) -> int:
        """Bytes of a unified arena's chunks."""
        lg = next(iter(self.chunks.per))
        return self.chunks.n_chunks * self.chunks.per[lg] * int(page_bytes[lg])
