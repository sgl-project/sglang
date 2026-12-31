# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The prefill-HBM tier's parked pages as runs (``ptier.py``): a run is a range of slot ids [s0, s0 + n) in pages
``pages[0..n)``, landed, read or dropped together. The runs keep the tier's LRU order, each one dropping from its end
(the directory cuts a chain at its first lost block), and split where a read or a drop ends inside one; every
operation costs per run it touches, never per page. Id ranges travel as (k, 2) arrays of (first id, count)."""

import bisect

import numpy as np

_NONE = np.zeros(0, np.int64)


class Run:
    __slots__ = ("s0", "n", "pages", "t", "c", "dead", "prev", "next")

    def __init__(self, s0, n, pages, t, c=0, dead=False):
        self.s0, self.n, self.pages, self.t, self.c, self.dead = s0, n, pages, t, c, dead
        self.prev = self.next = None


def segments(ids) -> np.ndarray:
    """``ids`` (in order) as their maximal ascending ranges, in order."""
    ids = np.asarray(ids, np.int64)
    if not ids.size:
        return np.zeros((0, 2), np.int64)
    lo = np.r_[0, np.flatnonzero(np.diff(ids) != 1) + 1]
    return np.stack([ids[lo], np.diff(np.r_[lo, ids.size])], axis=1)


def expand(ranges, desc=False) -> np.ndarray:
    """The ids of ``ranges`` in order, each range ascending or from its end (``desc``)."""
    r = np.asarray(ranges, np.int64).reshape(-1, 2)
    n = r[:, 1]
    off = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
    return np.repeat(r[:, 0] + n - 1, n) - off if desc else np.repeat(r[:, 0], n) + off


def inside(ids, ranges) -> bool:
    """Every id lies in one of ``ranges`` (disjoint)."""
    r = ranges[np.argsort(ranges[:, 0])]
    i = np.maximum(np.searchsorted(r[:, 0], ids, side="right") - 1, 0)
    return bool(((r[i, 0] <= ids) & (ids < r[i, 0] + r[i, 1])).all())


class Parked:
    """One stage's parked runs: the LRU list (its head drops first) of the runs not doomed, and the doomed ones (dropped
    while a read holds them: their pages go when its last read ends); every run indexed by its first id. ``c`` counts
    the reads of a run's ids."""

    def __init__(self, read_once=None):
        self.read_once = read_once  # (stats only) physical page flags, reset on every landing
        self.head = Run(-1, 0, _NONE, 0.0)  # (the list's sentinel: head.next drops first, head.prev is the newest)
        self.head.prev = self.head.next = self.head
        self.starts, self.at, self.dead = [], {}, {}
        self.n = self.nread = self.ndead = 0  # pages parked (doomed not), read (doomed too), doomed

    def __len__(self) -> int:
        return self.n

    def runs(self):
        r = self.head.next
        while r is not self.head:
            r, q = r.next, r
            yield q

    # ---- the list and the index ----
    def _link(self, r, q=None) -> None:
        """r before q (none: at the newest end)."""
        q = q or self.head
        p = q.prev
        r.prev, r.next, p.next, q.prev = p, q, r, r

    def _unlink(self, r) -> None:
        r.prev.next, r.next.prev = r.next, r.prev

    def _add(self, r) -> None:
        bisect.insort(self.starts, r.s0)
        self.at[r.s0] = r

    def _remove(self, r) -> None:
        del self.starts[bisect.bisect_left(self.starts, r.s0)], self.at[r.s0]

    def _split(self, x) -> None:
        """A run boundary at id x: its upper part keeps the run's place (it drops first). Never inside a doomed run: a
        read's ends were split when it marked them, and drops and evictions end inside parked runs."""
        i = bisect.bisect_right(self.starts, x) - 1
        r = self.at[self.starts[i]] if i >= 0 else None
        if r is None or not r.s0 < x < r.s0 + r.n:
            return
        assert not r.dead, f"split inside doomed run {r.s0}+{r.n} at {x}"
        k = x - r.s0
        u = Run(x, r.n - k, r.pages[k:], r.t, r.c)
        r.n, r.pages = k, r.pages[:k]
        self._add(u)
        self._link(u, r)

    def _pieces(self, a, n) -> list:
        """The runs holding ids of [a, a + n), split at its ends, ascending."""
        self._split(a)
        self._split(a + n)
        i, out = bisect.bisect_left(self.starts, a), []
        while i < len(self.starts) and self.starts[i] < a + n:
            out.append(self.at[self.starts[i]])
            i += 1
        return out

    # ---- operations ----
    def land(self, s0, pages, now) -> None:
        if self.read_once is not None:
            self.read_once[pages] = False
        r = Run(s0, len(pages), pages, now)
        self._add(r)
        self._link(r)
        self.n += r.n

    def lru(self, k) -> np.ndarray:
        """The next k ids to drop that no read holds, as ranges in drop order (each the end of a run)."""
        out, r = [], self.head.next
        while k > 0 and r is not self.head:
            if not r.c:
                m = min(r.n, k)
                out.append((r.s0 + r.n - m, m))
                k -= m
            r = r.next
        return np.array(out, np.int64).reshape(-1, 2)

    def held_in(self, ranges) -> np.ndarray:
        """The parked (not doomed) parts of ``ranges``, in order."""
        out = []
        for a, n in ranges.tolist():
            i = max(0, bisect.bisect_right(self.starts, a) - 1)
            while i < len(self.starts) and self.starts[i] < a + n:
                r = self.at[self.starts[i]]
                lo, hi = max(a, r.s0), min(a + n, r.s0 + r.n)
                if lo < hi and not r.dead:
                    if out and sum(out[-1]) == lo:
                        out[-1][1] += hi - lo
                    else:
                        out.append([lo, hi - lo])
                i += 1
        return np.array(out, np.int64).reshape(-1, 2)

    def free(self, ranges, desc=False):
        """Drop the parked ids of ``ranges``; a run a read holds is doomed. Returns the pages freed (in the ranges'
        order, each from its end if ``desc``: then a range is one run's end, as ``lru`` and ``free_all`` give) and the
        (count, since) of the runs they were."""
        pages, spans = [], []
        for a, n in ranges.tolist():
            ps = self._pieces(a, n)
            assert not desc or len(ps) <= 1, f"range {a}+{n} freed from its end spans {len(ps)} runs"
            for r in ps:
                if r.dead:
                    continue
                self._unlink(r)
                self.n -= r.n
                if r.c:
                    r.dead, self.dead[r.s0] = True, r
                    self.ndead += r.n
                    continue
                self._remove(r)
                pages.append(r.pages[::-1] if desc else r.pages)
                spans.append((r.n, r.t))
        return (np.concatenate(pages) if pages else _NONE), spans

    def free_all(self) -> np.ndarray:
        """Drop every parked id (a degraded server): the pages freed."""
        return self.free(np.array([(r.s0, r.n) for r in self.runs()], np.int64).reshape(-1, 2), desc=True)[0]

    def mark(self, ranges, now) -> None:
        """A read of these ids (all held): they are newest, last one first."""
        for a, n in ranges[::-1].tolist():
            for r in self._pieces(a, n)[::-1]:
                self.nread += 0 if r.c else r.n
                r.c += 1
                if not r.dead:
                    self._unlink(r)
                    self._link(r)
                    r.t = now

    def unmark(self, ranges, now) -> np.ndarray:
        """A read of these ids ended: an id no read holds any more is newest, last one first, or freed if doomed.
        Returns the pages freed."""
        pages = []
        for a, n in ranges[::-1].tolist():
            for r in self._pieces(a, n)[::-1]:
                r.c -= 1
                if r.c:
                    continue
                self.nread -= r.n
                if r.dead:
                    del self.dead[r.s0]
                    self._remove(r)
                    self.ndead -= r.n
                    pages.append(r.pages[::-1])
                else:
                    self._unlink(r)
                    self._link(r)
                    r.t = now
        return np.concatenate(pages) if pages else _NONE

    def lead(self, a, n) -> int:
        """How many ids from a on (at most n) are parked."""
        i, x = bisect.bisect_right(self.starts, a) - 1, a
        while x < a + n and 0 <= i < len(self.starts):
            r = self.at[self.starts[i]]
            if r.dead or not r.s0 <= x < r.s0 + r.n:
                break
            x, i = r.s0 + r.n, i + 1
        return min(x, a + n) - a

    def pages_of(self, ids) -> np.ndarray:
        """The pages of held ids (parked or doomed), in order."""
        out = []
        for a, n in segments(ids).tolist():
            i, x = bisect.bisect_right(self.starts, a) - 1, a
            while x < a + n:
                r = self.at[self.starts[i]] if 0 <= i < len(self.starts) else None
                if r is None or not r.s0 <= x < r.s0 + r.n:
                    raise KeyError(x)
                out.append(r.pages[x - r.s0: min(a + n, r.s0 + r.n) - r.s0])
                x, i = r.s0 + r.n, i + 1
        return np.concatenate(out) if out else _NONE

    def clear(self):
        """Everything goes: the ids held (parked from the LRU head, then doomed) and their pages, in that order."""
        rs = [*self.runs(), *self.dead.values()]
        ids = [np.arange(r.s0 + r.n - 1, r.s0 - 1, -1) if not r.dead else np.arange(r.s0, r.s0 + r.n) for r in rs]
        pages = [r.pages if r.dead else r.pages[::-1] for r in rs]
        self.__init__(self.read_once)
        return (np.concatenate(ids) if rs else _NONE), (np.concatenate(pages) if rs else _NONE)

    # ---- views (tests, debugging: per page) ----
    def order(self) -> list:
        """(id, page, since) of every parked id, LRU head first."""
        return [(r.s0 + j, int(r.pages[j]), r.t) for r in self.runs() for j in range(r.n - 1, -1, -1)]

    def reading(self) -> dict:
        return {r.s0 + j: r.c for r in self.at.values() if r.c for j in range(r.n)}

    def doomed(self) -> dict:
        return {r.s0 + j: int(r.pages[j]) for r in self.dead.values() for j in range(r.n)}
