# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The chain tier's entries and their rank index (tierchain.py), for LRU's order key, with evict_hint's or without.

An entry marks itself in the index when an input of its rank changes; a pass re-ranks only the marked entries, in
the order a full ranking pass visits them, and the ranked pages are read off a lazy heap only as far as a decision
needs, so a decision costs O(k log E) instead of a ranking of every entry. Under evict_hint the time is an input as
well, but only through comparisons of an entry's age with three fixed ages: the index keeps the time each entry's
next comparison turns, and a pass re-ranks the entries whose time came as well (``RankIndex.expire``). Under
evict_value the order key also reads a table cell, by the entry's length band and its age's bin: the next bin edge is
one more such time, and a rebuild of the table marks the entries of each cell whose level it moved
(``RankIndex.retable``).
"""
from __future__ import annotations

import bisect
import copy
import heapq
import math

from .evictvalue import EDGES, band
from .tierstate import TierRun


class PolicySnap:
    """An entry's policy snapshot: the run features its rank reads and its lineage, copied, never a link back into
    the ordinary tree. A rank reads the end, not the keys: only the oracle policy reads keys (``keys``)."""
    __slots__ = ("rid", "pos0", "end", "keys", "parent", "children", "last_use", "long_idle", "cold", "cls", "mt",
                 "turns", "single", "ses")

    def __init__(self, run, end, keys):
        self.rid, self.pos0, self.end, self.last_use = run.rid, run.pos0, end, run.last_use
        self.long_idle, self.cold, self.cls, self.mt = run.long_idle, run.cold, run.cls, run.mt
        self.turns, self.single = run.turns, run.single
        self.children = bool(run.children)  # (read only as "has a branch")
        self.keys = tuple(run.keys[:end - run.pos0]) if keys else None
        self.parent = None if run.parent is None else PolicySnap(run.parent, run.parent.end, False)
        self.ses = {}  # (evict_session) the sessions whose last prompt needs its blocks: evictsession.py


def snapshot(run, end=None, keys=None):
    """A policy snapshot of run (or of another snapshot) ending at end (default: run's end, at most), with its keys
    when ``keys`` (default: when it has them)."""
    end = run.end if end is None else min(end, run.end)
    return PolicySnap(run, end, run.keys is not None if keys is None else keys)


def priority_view(directory, now):
    """A constant-size view for pricing one detached unit, without copying victim-scan or training state."""
    view = copy.copy(directory)
    view.now = now
    if directory.pr is not None:
        view.pr = copy.copy(directory.pr)
    return view


_LAST_USE = next(c.__dict__["last_use"] for c in TierRun.__mro__ if "last_use" in c.__dict__)


class ChainRun(TierRun):
    """A detached range with its native policy context: a victim on its way into P HBM, or a landed entry.

    While it is a tier entry, ``ix`` is its directory's rank index: a change to an input of its rank (its last use)
    or to its advertised rank marks it there (``RankIndex``)."""
    __slots__ = ("policy", "policy_root", "_advertised", "completed_at", "rank_memo", "ix", "seq", "ranked", "item",
                 "due", "cell", "second")

    def __init__(self, a, keys, now, rid, policy):
        self.ix = None
        super().__init__(a, keys, None, now, rid)
        self.policy = policy
        self.policy_root = policy[0]
        while self.policy_root.parent is not None and self.policy_root.parent.pos0 > 0:
            self.policy_root = self.policy_root.parent
        self.advertised = None
        self.completed_at = None  # all-member service completion
        self.rank_memo = None  # (inputs, rank) of the last _chain_priority under a time-invariant order key
        self.seq = self.ranked = self.item = None  # (rank index) insertion order; the rank it holds, its heap item
        self.due = None  # (rank index, evict_hint) (time its class may change next, its item in RankIndex.due)
        self.cell = None  # (rank index, evict_value) (its band, its age bin) when last ranked: RankIndex.cells
        self.second = False  # (tier_second_first) its blocks have a main copy outside the tier

    def __setstate__(self, state):  # (a copy restores the fields as they were, marking nothing)
        for name, value in state[1].items():
            _LAST_USE.__set__(self, value) if name == "last_use" else setattr(self, name, value)

    @property
    def last_use(self):
        return _LAST_USE.__get__(self)

    @last_use.setter
    def last_use(self, value):
        _LAST_USE.__set__(self, value)
        if self.ix is not None:
            self.ix.touched(self)

    @property
    def advertised(self):
        return self._advertised

    @advertised.setter
    def advertised(self, value):
        self._advertised = value
        if self.ix is not None and self.ix.ranks:
            self.ix.unadvertised.add(self)


class RankIndex(dict):
    """The tier entries (entry -> None) plus a lazily kept min-heap of their ranks, for LRU's order key
    (``TierChain._chain_indexed``).

    A rank changes only through its inputs: the entry's last use (and its policy snapshot's, which the entries
    sharing that snapshot read; under evict_hint also the snapshot's single and long_idle, which only a lookup sets,
    with a last use), and under evict_hint the time. The setter marks the entry ``dirty``;
    ``TierChain._chain_sync`` re-ranks the marked entries in insertion order, exactly as a full ranking pass would,
    and pushes each changed rank. A heap item names its entry by number (``at``: the live item of each entry only), so
    an item whose rank is no longer the entry's is skipped when read, and holds no removed entry. ``ranks`` False (an
    order key time changes: nothing reads the ranks here): no heap is kept.
    ``hint``: evict_hint's (X, start, dead age). A rank then also reads the time, only through ``class_change``'s
    comparisons of the entry's age: ``due`` is a heap of the time each entry's next one turns, and ``synced`` the time
    of the last pass. ``value``: evict_value's table (EvictValue._ev). A rank then also reads the table's cell of the
    entry's band and age bin: the next bin edge joins its due time, and ``cells`` lists the entries by the cell they
    were last ranked in, for ``retable``."""

    def __init__(self, ranks=True, hint=None, value=None):
        super().__init__()
        self.heap, self.dirty, self.unadvertised, self.family, self.n = [], set(), set(), {}, 0
        self.ranks, self.at, self.waste, self.off = ranks, {}, 0, set()
        self.hint, self.due, self.due_at, self.synced = hint, [], {}, None
        self.value, self.cells = value, {}

    def __reduce_ex__(self, protocol):  # (a copy restores entries and index as they were, marking nothing)
        return RankIndex, (), (list(dict.items(self)), dict(vars(self)))

    def __setstate__(self, state):
        dict.update(self, state[0])
        vars(self).update(state[1])

    def __setitem__(self, r, value):
        if r not in self:
            self.n += 1
            r.ix, r.seq, r.ranked = self, self.n, None
            if self.ranks:
                self.family.setdefault(r.policy[0], set()).add(r)
                self.dirty.add(r)
                self.unadvertised.add(r)
        elif r in self.off:  # (an unranked entry got a P page again: ranked at the next pass)
            self.off.discard(r)
            self.dirty.add(r)
        dict.__setitem__(self, r, value)

    def unrank(self, r):
        """Entry r has no P page left (its kept host copy is its main): it stays an entry, unranked (``off``), and its
        heap item goes, so no read of the ranked pages walks it. Setting it again ranks it again (``__setitem__``)."""
        if self.ranks and r in self:
            self.off.add(r)
            if r.ranked is not None:
                del self.at[r.item]
                r.ranked = r.item = None
                self.compact()

    def pop(self, r, *default):
        if r not in self:
            return dict.pop(self, r, *default)
        r.ix = None
        value = dict.pop(self, r)
        self.off.discard(r)
        if self.ranks:
            family = self.family[r.policy[0]]
            family.discard(r)
            if not family:  # (the key is the policy snapshot, with its keys and ancestry: keep none of it)
                del self.family[r.policy[0]]  # (its session links stay, both ways: only a session's prompt or its
                # forgetting changes them, so an entry put back is re-ranked with its sessions again: evictsession.py)
            self.dirty.discard(r)
            self.unadvertised.discard(r)
            if r.ranked is not None:
                del self.at[r.item]  # (its heap items now name no entry: it is freed with its last other holder)
            if r.due is not None:
                del self.due_at[r.due[1]]
                r.due = None
            if r.cell is not None:
                self._file(r, None)
            self.compact()
        return value

    def _file(self, r, cell):
        """(value) r was ranked in `cell` (None: it left the index)."""
        if r.cell is not None:
            members = self.cells[r.cell]
            members.discard(r)
            if not members:
                del self.cells[r.cell]
        if cell is not None:
            self.cells.setdefault(cell, set()).add(r)
        r.cell = cell

    def retable(self, changed):
        """(value) The table was rebuilt: mark the entries of each cell whose level ``changed(band, bin)`` moved."""
        for cell, members in self.cells.items():
            if changed(*cell):
                self.dirty.update(members)

    def compact(self, now=False):
        """Drop the heap's stale items once they outnumber the entries (amortized O(1) per push or removal), or
        ``now``: once reads walked past more stale items than there are entries (amortized O(1) per item read)."""
        if now or len(self.heap) > 2 * len(self):
            heap = [(r.ranked, r.rid, n) for n, r in self.at.items()]
            heapq.heapify(heap)  # (O(E), not E pushes)
            self.heap, self.waste = heap, 0

    def touched(self, r):
        """A last use moved: this entry's rank, and through a shared policy snapshot its family's, may change."""
        if self.ranks:
            self.dirty.update(self.family.get(r.policy[0], (r,)))

    def push(self, r, rank):
        if r.ranked is not None:
            del self.at[r.item]
        self.n += 1
        heapq.heappush(self.heap, (rank, r.rid, self.n))
        self.at[self.n] = r
        r.ranked, r.item = rank, self.n

    def expire(self, now):
        """(hint) Mark the entries whose rank may differ at now from the one they hold: those whose next class change
        came, or all of them when the time went back (a change before the last pass is not listed)."""
        if self.synced is not None and now < self.synced:
            self.dirty.update(self)
        self.synced = now
        due, at = self.due, self.due_at
        while due and due[0][0] <= now:
            r = at.pop(heapq.heappop(due)[1], None)
            if r is not None:
                r.due = None
                self.dirty.add(r)

    def schedule(self, r, now):
        """(hint) File the time r's class may change next after now, as ranked at now (none: no comparison turns);
        (value) and its cell, with its next age-bin edge."""
        if r.due is not None:
            del self.due_at[r.due[1]]
            r.due = None
        snap = r.policy[0]
        t = class_change(snap, now, *self.hint)
        if self.value is not None:
            k = self.value.bin(now - snap.last_use)
            self._file(r, (band(snap.end), k))
            if k + 1 < self.value.nbins:
                edge = _turn(snap.last_use, EDGES[k + 1], False)
                t = edge if t is None else min(t, edge)
        if t is not None:
            self.n += 1
            r.due = t, self.n
            self.due_at[self.n] = r
            heapq.heappush(self.due, r.due)
            if len(self.due) > 2 * len(self.due_at):  # (stale items: dropped once they outnumber the live ones)
                self.due = [q.due for q in self.due_at.values()]
                heapq.heapify(self.due)

    def ordered(self):
        """The live entries in rank order, by rank group: [(rank, [entry, ...])], read off the heap without popping
        a live item. The lowest-ranked entries are the ones replaced and re-ranked most: their stale items gather at
        the top, where every read would walk them. A stale top item is popped for good; one below a live item is
        counted, and the heap is rebuilt before a read once the count passes the entries."""
        if self.waste > len(self.at):
            self.compact(now=True)
        h, at = self.heap, self.at
        while h and h[0][2] not in at:
            heapq.heappop(h)
        cand, group, grank = [(h[0], 0)] if h else [], [], None
        while cand:
            item, i = heapq.heappop(cand)
            for j in (2 * i + 1, 2 * i + 2):
                if j < len(h):
                    heapq.heappush(cand, (h[j], j))
            rank, _, n = item
            if (r := at.get(n)) is None:
                self.waste += 1
                continue
            if group and rank != grank:
                yield grank, group
                group = []
            grank = rank
            group.append(r)
        if group:
            yield grank, group


def _turn(last, age, strict):
    """The first time t at which the age t - last, as the float the rank computes, is > age (strict) or >= age."""
    passed = (lambda t: t - last > age) if strict else (lambda t: t - last >= age)  # (t - last: monotone in t)
    t = last + age
    if t == math.inf:
        return None
    if passed(t):  # (rounding may turn it a few steps earlier or later)
        while passed(s := math.nextafter(t, -math.inf)):
            t = s
    else:
        while not passed(t):
            t = math.nextafter(t, math.inf)
    return t


def class_change(snap, now, X, start, dead, single=None):
    """The first time after now at which a comparison evict_hint's key (EvictHint._hint_key, _kept) makes of the
    snapshot's age (now - last use) turns: age > dead; age > X for a one-request chain (`single`, default snap.single);
    start <= age and age < dead for a chain held back (long_idle). None: each has turned. The rank reads nothing else
    of the time."""
    last = snap.last_use
    age = now - last
    times = [] if age > dead else [_turn(last, dead, True)]
    if (snap.single if single is None else single) and not age > X:
        times.append(_turn(last, X, True))
    if snap.long_idle:
        if not start <= age:
            times.append(_turn(last, start, False))
        if age < dead:
            times.append(_turn(last, dead, False))
    return min((t for t in times if t is not None), default=None)


def page_key(row):
    rank, st, r, c, _ = row
    return rank, st.loc.id, -1 if r is None else r.rid, -1 if c is None else c.a


def chain_sync(self, now=None):
    """(TierChain._chain_sync) Re-rank the marked entries in insertion order, as a full ranking pass would
    (_chain_completed): a rank reads its policy snapshot's last use, which an entry ranked earlier in the same pass
    may have raised. A raise reaches the family's later entries in this pass and its earlier ones at the next.
    Under evict_hint the ranks are those at ``now`` (default: the directory's), through one priority view."""
    ix, view = self._tier_entries, None
    if self._es is not None:
        self._es_sync(self.now if now is None else now)
    if ix.hint is not None:
        now = self.now if now is None else now
        ix.expire(now)
    if not ix.dirty:
        return
    queued, ix.dirty = ix.dirty, set()
    todo = [(r.seq, r) for r in queued]
    heapq.heapify(todo)
    if ix.hint is not None:
        view = priority_view(self, now)
    while todo:
        seq, r = heapq.heappop(todo)
        snap = r.policy[0]
        before = snap.last_use
        if view is None:
            rank = self._chain_priority(r, self.now)
        else:
            rank = self._chain_priority(r, now, view=view)
            ix.schedule(r, now)
        if snap.last_use != before:
            for q in ix.family[snap]:
                if q.seq < seq:
                    ix.dirty.add(q)
                elif q not in queued:
                    queued.add(q)
                    heapq.heappush(todo, (q.seq, q))
        if rank != r.ranked and r not in ix.off:  # (an unranked entry: no P page of it to rank)
            ix.push(r, rank)
            ix.unadvertised.add(r)
    ix.compact()


def chain_ranked(self):
    """(TierChain._chain_ranked) The completed pages in page_key order, as _chain_completed lists them, read off the
    rank index only as far as the caller iterates (ranks as of the last _chain_sync)."""
    for rank, group in self._tier_entries.ordered():
        rows = [(rank, c.loc, r, c, c.b - c.a) for r in group for c in r.ext
                if c.main and c.loc.tier and not c.loc.lost and not self._chain_held(c)]
        rows.sort(key=page_key)
        yield from rows
