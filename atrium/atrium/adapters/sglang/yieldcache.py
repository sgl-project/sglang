# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""d_yield (``ATRIUM_D_YIELD``): SGLang's allocator takes at-rest pages back from the decode keeper the moment it
lacks pages, instead of the rank asking the directory for room (the deficit).

The allocator holds this cache (``attach_external_cache``) and calls ``reclaimable_tokens``, ``unreclaimable_tokens``
and ``reclaim`` on the scheduler thread, outside the keeper's safe point. Every structure here belongs to that thread.

Every page the keeper holds at rest is reclaimable, and so is a dropped page it keeps until an own demotion's read of
it ends (``Keeper._write_kept``): ``reclaimable_tokens`` is their count, O(1). SGLang's free + reclaimable therefore
changes only when SGLang allocates or frees: a drop moves pages from one to the other, one for one, and no message of
the service can take a page out of the count. Reads are protected by post-read checks, not pins: a reclaim moves each
touched hold's generation before the free (a read that overlaps fails its check and its request recomputes), and a
demotion that reads a page a reclaim took reports failed, never done (``taken``: per page, the reclaim that took it
last; ``SglRank._move_done``), so its torn copy is never published.

A reclaim takes the holds in the order of their top page's (class, key, hold id). The class is 4 x in flight + 2 x
reader + lone: every page no request reads (0: it has another copy, the reclaim is a flip; 1: a lone page, or one no
hint names) before any page a request reads (2, 3: a queued request's ADVICE or an open plan names it), and those
before any page a read in flight moves (6, 7: an open lease's or a gen-landing grant's), so it takes a page a request
is about to read only when no other page is left: an order, never a lock. With ``ATRIUM_D_YIELD_ADMIT_WAIT`` an
admission's reclaim (``admission=True``: a request not yet running, which may wait) stops at the first page a read in
flight moves and never takes a dropped page an own demotion reads, and ``reclaimable_tokens(admission=True)`` counts
the held pages no read in flight moves (O(1): ``fl``, kept as units, holds and drops change); decode growth takes
everything, in the same order. Without it a class in flight orders as the read it also is (6, 7 as 2, 3) and an
admission's reclaim is any reclaim. Then the oldest last use first, and
on a tie the newest hold (a turn that ends stamps its whole path at once: a dependant goes before its head). Within a
hold it takes from the top, so what stays is a contiguous prefix (a drop's holes below are passed over); the hold's
slot moves with that prefix as its kept count. The service counts a reader on its whole path, so a hold whose top page
is read is read all the way down. All taken pages go back in one allocator call; the pool thread reports them lost
(GEN_DONE without "req"; "holds": each hold that keeps pages, its slot, the generation the service labelled and the new
one, so the service relabels what stays) and pings. Until the answer the pages are tombstoned: a drop or a move the
service ordered before it read the report skips them.

The service's hints (ORDERS "yield_offer") set that order and nothing else: a unit names pages, a class (0 to 3, 6,
7; any other value: 1) and a key (its last use). They describe the bytes: a page a unit names that no tombstone marks keeps
its unit (``uix``: per page, the unit's index here, int32) while a running request has it and once its hold takes it;
a held page's class and key are its unit's, kept once per unit. A unit gone, a page it no longer names, or a page that
leaves the keeper reverts to class 1, key +inf. A wrong, stale or reordered hint changes which pages go first, never
how many.

A new class or last use of a unit (a reader's start or end, a later use) touches no page: O(1), plus a heap entry for
each hold whose top page it names when the pair falls. A hold's live heap entry is a lower bound of its top page's
pair, so a rise waits for the pop, which re-keys the entry and pops again.

With ``ATRIUM_D_YIELD_READ_END`` (and admit_wait) an own landing's read of this rank's own pool (genland.py) is in
flight from its post to its end without a hint: a per-page count (``lrd``: two landings may read one page; ``fl``
holds a page once, whichever puts it in flight) set and cleared at the safe point (YieldItem "read" / "unread", queued by
the pool thread), which the service leaves out of the class it sends (core yield_grant_read ``own``); a read of a page
orders it in flight too. Every other read's end the service offers at once.

It is engaged only while the service took d_yield (READY "d_yield": the service validates export epochs, or counts
this rank's reads; either way every read of a held page is granted under its hold). A READY without it stops every
reclaim of a held page at once (no read there may check the hold a reclaim moves); the dropped pages kept for
demotions it gated stay reclaimable until their reads end."""
import time
from heapq import heapify, heappop, heappush, heapreplace

import numpy as np

__all__ = ["YieldCache", "YieldItem", "engage"]

INF = float("inf")
_NONE = np.zeros(0, np.int64)


class YieldItem:
    """An entry of the rank's order queue for this cache (``Keeper.apply`` hands it over): op "offer", "tomb" (a
    barrier's answer), "move" (a demotion to let start), "engage" (a READY's answer), "read" / "unread" (an own
    landing's read of these pages starts / ends: read_end)."""
    __slots__ = ("kind", "op", "arg")

    def __init__(self, op: str, arg):
        self.kind, self.op, self.arg = "yield", op, arg


class YieldCache:
    def __init__(self, rank, page_size: int, clock=time.perf_counter, admit_wait=False, read_end=False):
        self.rank, self.ps, self.clock = rank, int(page_size), clock
        self.admit_wait = bool(admit_wait)  # (ATRIUM_D_YIELD_ADMIT_WAIT: an admission takes no page a read moves)
        self.read_end = bool(read_end and admit_wait)  # (ATRIUM_D_YIELD_READ_END: own landings' reads counted here)
        self._cmask = 7 if admit_wait else 3  # (off: a class in flight orders as the read it also is)
        self.fl = 0  # held pages in flight: a unit in flight names them, or an own landing reads them (admit_wait)
        self._nfl = 0  # units in flight
        self._nlr = 0  # pages an own landing reads (read_end: lrd > 0)
        self.k = None
        self.engaged = False  # (the service took d_yield: READY "d_yield")
        self.draining = False  # (let go with pages kept for gated demotions' reads: only those stay reclaimable)
        self.units = {}  # uid -> [class, key, the pages it names, its index in uix]
        self.ytop = {}  # hold id -> the index of the unit its top page names (none: absent)
        self.heap = []  # (class, key, -hold id, n) of each hold's top page; a hold's live entry is its ``yent``
        self._n = 0
        self.seq = 0  # reclaims so far (``taken``'s clock; a demotion let start keeps the value it saw)
        self._v = None  # (the offer count the service sent last: "v")
        self.tpages = {}  # barrier id -> its tombstoned pages
        self._bid = 0

    def bind(self, keeper) -> None:
        n = len(keeper.owner)
        self.k = keeper
        self.uix = np.full(n, -1, np.int32)  # per page: the index of the unit that names it, held or not (-1: none)
        self.u_cls, self.u_key, self.u_id = np.ones(64, np.int8), np.full(64, INF), np.zeros(64, np.int64)  # per index
        self.u_tops = {}  # unit index -> the holds whose top page it names (only while there is one)
        self._ufree, self._un = [], 0
        self.tomb = np.zeros(n, np.int64)  # barrier id of a page taken back, until its answer
        self.taken = np.zeros(n, np.int64)  # the reclaim that took the page last (never cleared)
        self.lrd = np.zeros(n, np.int32) if self.read_end else None  # per page: own landings reading it now
        self.x = keeper.stats.extra

    def _add(self, name: str, v) -> None:
        self.x[name] = self.x.get(name, 0) + v

    # ---- the allocator's interface (scheduler thread)
    @property
    def rc(self) -> int:
        """Reclaimable pages: every held page (engaged), and every dropped one kept for an own demotion's read."""
        return (self.k.stats.held_pages if self.engaged else 0) + self.k._write_kept_pages

    def reclaimable_tokens(self, admission: bool = False) -> int:
        """``admission`` (a request not yet running, which may wait): with admit_wait, only the held pages no read in
        flight moves, O(1); a dropped page an own demotion reads is in flight too."""
        if admission and self.admit_wait:
            return (self.k.stats.held_pages - self.fl) * self.ps if self.engaged else 0
        return self.rc * self.ps if self.engaged or self.draining else 0

    def unreclaimable_tokens(self) -> int:
        return (self.k.outside_tokens() if self.k is not None else 0) - self.reclaimable_tokens()

    def reclaim(self, num_tokens: int, admission: bool = False) -> int:
        """Free ``num_tokens`` (whole pages) now, up to every reclaimable page; the tokens freed. ``admission`` with
        admit_wait: up to what ``reclaimable_tokens(admission=True)`` counts, the heap's order stopping at the first
        page a read in flight moves (the request waits for the rest)."""
        adm = admission and self.admit_wait
        if adm:
            self._add("yield_admit_reclaims", 1)
        if num_tokens <= 0 or not (self.engaged or self.draining):
            if adm and num_tokens > 0:
                self._add("yield_admit_short", 1)
            return 0
        t0 = self.clock()
        k = self.k
        need = min(-(-int(num_tokens) // self.ps), self.rc if not adm else k.stats.held_pages - self.fl)
        heap, holds, own = self.heap if self.engaged else (), k.holds, k.owner
        parts, moved, got = [], [], 0
        while got < need and heap:
            e = heap[0]
            h = holds.get(-e[2])
            if h is None or h.yent is not e:  # (left behind by a later key, or its hold went)
                heappop(heap)
                continue
            c, key = self._pair_at(h.pages[h.top - 1])
            if c != e[0] or key != e[1]:  # (its top page's pair rose since: the entry is re-keyed here)
                self._n += 1
                h.yent = (c, key, e[2], self._n)
                heapreplace(heap, h.yent)
                continue
            if adm and c & 4:  # (every page left is one a read in flight moves, or under one: the request waits)
                break
            seg, a = self._cut(h, min(need - got, h.n))
            k._invalidate(h, len(seg), a)  # (its generation moves before any page is free; kept: the prefix [0, a))
            own[seg] = -1
            k._shrink(h, len(seg))
            parts.append(seg)
            got += len(seg)
            if not h.n:
                self._unseat(h.hid)
                continue
            if h.slot is not None and len(h.slot) == 3:  # (a move no report named yet: the service labelled [2])
                moved.append([int(h.slot[0]), int(h.slot[2]), int(h.slot[1])])
                h.slot = h.slot[:2]
            h.top = a
            self._retop(h)
        held = got
        if got < need and not adm:  # (then dropped pages an own demotion still reads: nothing of the directory's)
            parts.append(self._take_kept(need - got))
            got = need
        if adm and got * self.ps < num_tokens:
            self._add("yield_admit_short", 1)
        self._add("yield_reclaims", 1)
        self._add("yield_asked_tok", int(num_tokens))
        if got:
            pages = parts[0] if len(parts) == 1 else np.concatenate(parts)
            self.seq += 1
            self.taken[pages] = self.seq  # (before the free: a demotion reading one reports failed)
            if held:
                hp = pages[:held]
                i = self.uix[hp]
                c = np.where(i >= 0, self.u_cls[i], 1)
                c0 = int(np.count_nonzero((c & 1) == 0))
                self._add("yield_copy_pages", c0)
                self._add("yield_lone_pages", held - c0)
                self._add("yield_reader_pages", int(np.count_nonzero(c >= 2)))
                self._add("yield_unhinted_pages", int(np.count_nonzero(i < 0)))
                if self._nfl or self._nlr:
                    self.fl -= int(np.count_nonzero(self._infl(hp, i=i)))
                self._unhint(hp)
                self._bid += 1
                self.tomb[hp] = self._bid
                self.tpages[self._bid] = hp
                k.stats.held_pages -= held
                k.stats.holds = len(holds)
            if k.zeros is not None:
                k.zeros.note(pages, "yield")
            k.pool.free(pages)
            if held:
                self.rank._inq.append(("yield_lost", hp, self._bid, moved))
                if k.moved:  # (move_all: the keeper named these moves; after the lost pages, so the drop goes first)
                    self.rank.holds_moved(k.moved)
                    k.moved = []
        self._add("yield_freed_tok", got * self.ps)
        dt = (self.clock() - t0) * 1e6
        self._add("yield_us_sum", dt)
        self.x["yield_us_max"] = max(self.x.get("yield_us_max", 0.0), dt)
        return got * self.ps

    def _cut(self, h, t: int):
        """Up to the ``t`` highest pages hold ``h`` still holds below its top, as far down as they share the top page's
        own (class, key): at least that page, whatever its heap entry says; and the position of the lowest of them."""
        own, hp, hid, top = self.k.owner, h.pages, h.hid, h.top
        a, n = top - t, 0
        while True:  # (a window of what is still missing; a drop's holes widen it)
            n += int(np.count_nonzero(own[hp[a:a + t - n]] == hid))
            if n == t:
                break
            a -= t - n
        seg = hp[a:top]
        full = top - a == t
        if not full:
            seg = seg[own[seg] == hid]
        i = self.uix[seg]
        other = i != i[-1]
        r = self.lrd[seg] > 0 if self._nlr else None  # (pages an own landing reads: in flight)
        if r is not None:
            other |= r != r[-1]
        if other.any():  # (pages of other units: those keyed otherwise stop it)
            c, key = self._pairs(i)
            if r is not None:
                c = np.where(r, c | 4, c)
            other = (c != c[-1]) | (key != key[-1])
        if other.any():  # (a page below keyed otherwise: the heap orders it again)
            j = int(np.flatnonzero(other)[-1]) + 1
            seg = seg[j:]
            a += j if full else int(np.flatnonzero(own[hp[a:top]] == hid)[j])
        return seg, a

    def _take_kept(self, t: int) -> np.ndarray:
        """``t`` dropped pages the keeper keeps for own demotions' reads, the latest first."""
        k, out, n = self.k, [], t
        while n:
            pages, inv = k._write_kept[-1]
            if len(pages) <= n:
                k._write_kept.pop()
                out.append(pages)
                n -= len(pages)
            else:
                k._write_kept[-1] = (pages[:-n], inv)
                out.append(pages[-n:])
                n = 0
        k._write_kept_pages -= t
        self.x["retained_write_pages"] = k._write_kept_pages
        self._add("yield_write_kept_pages", t)
        if self.draining and not k._write_kept_pages:
            self.drained()
        return out[0] if len(out) == 1 else np.concatenate(out)

    # ---- the order: one heap entry per hold, keyed by its top page
    def _push(self, h, c, key) -> None:
        self._n += 1
        e = h.yent = (c, key, -h.hid, self._n)  # (a tie: the newest hold, a dependant's, before its head's)
        heap = self.heap
        heappush(heap, e)
        if len(heap) > 2 * len(self.k.holds) + 64:  # (entries a later key or a gone hold left behind)
            holds = self.k.holds
            heap[:] = [x for x in heap if (g := holds.get(-x[2])) is not None and g.yent is x]
            heapify(heap)

    def _retop(self, h) -> None:
        """Hold ``h`` (it holds pages): its top down to its highest held page, then seated (``_seat``)."""
        own, hp, hid, t = self.k.owner, h.pages, h.hid, h.top
        while own[hp[t - 1]] != hid:
            t -= 1
        h.top = t
        self._seat(h)

    def _seat(self, h) -> None:
        """Hold ``h``'s top page: the unit it names lists the hold (``u_tops``), and the hold gets a new entry only
        when the page's pair is below its live entry's (a rise waits for the pop)."""
        hid, i = h.hid, int(self.uix[h.pages[h.top - 1]])
        j = self.ytop.get(hid, -1)
        if i != j:
            if j >= 0:
                self._untop(hid, j)
            if i >= 0:
                self.u_tops.setdefault(i, set()).add(hid)
                self.ytop[hid] = i
            else:
                del self.ytop[hid]
        c, key = self._pair_at(h.pages[h.top - 1])
        e = h.yent
        if e is None or c < e[0] or (c == e[0] and key < e[1]):
            self._push(h, c, key)

    def _unseat(self, hid) -> None:
        """Hold ``hid`` went: no unit lists it."""
        j = self.ytop.pop(hid, -1)
        if j >= 0:
            self._untop(hid, j)

    def _untop(self, hid, j) -> None:
        t = self.u_tops[j]
        t.discard(hid)
        if not t:
            del self.u_tops[j]

    def _pair(self, i):
        """Unit index ``i``'s (class, key); -1 (no unit): 1, +inf."""
        return (int(self.u_cls[i]), float(self.u_key[i])) if i >= 0 else (1, INF)

    def _pairs(self, i):
        """The (class, key) arrays of unit indices ``i`` (-1: 1, +inf)."""
        m = i >= 0
        return np.where(m, self.u_cls[i], 1), np.where(m, self.u_key[i], INF)

    def _pair_at(self, p):
        """Page ``p``'s (class, key): its unit's, in flight too while an own landing reads it (read_end)."""
        c, key = self._pair(int(self.uix[p]))
        return (c | 4, key) if self._nlr and self.lrd[p] else (c, key)

    def _infl(self, pages, own=True, i=None):
        """Which of ``pages`` (their unit indices ``i``) are in flight: named by a unit in flight, or (``own``) read by
        an own landing; ``own`` False: by their unit alone, no own landing reading them."""
        i = self.uix[pages] if i is None else i
        m = (i >= 0) & (self.u_cls[i] & 4 != 0)
        if self._nlr:
            r = self.lrd[pages] > 0
            m = m | r if own else m & ~r
        return m

    def _fl_held(self, pages, own=True) -> int:
        """How many of ``pages`` are held and in flight (``_infl``)."""
        return int(np.count_nonzero(self._infl(pages, own) & (self.k.owner[pages] >= 0)))

    def _nread(self, pages) -> int:
        """How many of ``pages`` no own landing reads: a unit's class alone puts those in flight or out."""
        return len(pages) - int(np.count_nonzero(self.lrd[pages])) if self._nlr else len(pages)

    def _lread(self, pages, d: int) -> None:
        """read_end: an own landing's read of ``pages`` (distinct) starts (d 1) or ends (-1). A held page it is the
        first or the last to read joins or leaves ``fl`` unless a unit in flight names it; an end lets its hold's
        entry fall (``_rekey``)."""
        lr = self.lrd
        if d < 0:
            lr[pages] -= 1
            edge = pages[lr[pages] == 0]
        else:
            edge = pages[lr[pages] == 0]
            lr[pages] += 1
            self._add("yield_own_reads", 1)
        self._nlr += d * len(edge)
        held = edge[self.k.owner[edge] >= 0]
        if len(held):
            i = self.uix[held]
            self.fl += d * (len(held) - int(np.count_nonzero((i >= 0) & (self.u_cls[i] & 4 != 0))))
            if d < 0:
                self._rekey(held)

    def hints(self, pages):
        """(class, key, unit id) of ``pages`` as held pages, from the units that name them (none: 1, +inf, -1)."""
        i = self.uix[pages]
        return (*self._pairs(i), np.where(i >= 0, self.u_id[i], -1))

    def _rekey(self, pages) -> None:
        for hid in self._holds_of(pages):
            self._retop(self.k.holds[hid])

    def _holds_of(self, pages):
        o = self.k.owner[pages]
        if not len(o):
            return ()
        if o[0] == o[-1] and (o == o[0]).all():  # (the usual: pages of one hold)
            return (int(o[0]),) if o[0] >= 0 else ()
        o = np.unique(o)
        return o[o >= 0].tolist()

    def _unhint(self, pages) -> None:
        self.uix[pages] = -1

    def _unit(self, uid):
        """A new unit: [class, key, pages, its index] (indices reused; the per-unit arrays grow by doubling)."""
        if self._ufree:
            i = self._ufree.pop()
        else:
            i = self._un
            self._un += 1
            if i == len(self.u_id):
                self.u_cls, self.u_key, self.u_id = (np.concatenate([a, a]) for a in (self.u_cls, self.u_key,
                                                                                      self.u_id))
        self.u_cls[i], self.u_key[i], self.u_id[i] = 1, INF, uid
        u = self.units[uid] = [1, INF, _NONE, i]
        return u

    # ---- keeper hooks (scheduler thread)
    def on_hold(self, h) -> None:
        """A finished request's pages enter a hold: those a unit named while the request ran keep it (O(1))."""
        h.top = len(h.pages)
        if h.n:
            self._seat(h)
            if self._nfl or self._nlr:
                self.fl += self._fl_held(h.pages)

    def on_free(self, pages: np.ndarray, own=None, gone=()) -> None:
        """Held pages left their holds (a drop; ``own``: the holds they were in, ``gone``: whole holds dropped): their
        hints go, and each hold that keeps pages takes its top down past them."""
        if self._nfl or self._nlr:
            self.fl -= int(np.count_nonzero(self._infl(pages)))
        self._unhint(pages)
        if own is not None:
            holds = self.k.holds
            for hid in self._holds_of_ids(own):
                h = holds.get(hid)
                if h is not None:
                    self._retop(h)
                else:
                    self._unseat(hid)
        for hid in gone:
            self._unseat(hid)

    @staticmethod
    def _holds_of_ids(own):
        if own[0] == own[-1] and (own == own[0]).all():
            return (int(own[0]),)
        return np.unique(own).tolist()

    def reset(self, later=()) -> None:
        """Every held page goes back (release_all): no hint, no tombstone (the service starts afresh). A demotion still
        reading keeps its clock (``taken``), an own landing its count (``lrd``). ``later``: the holds that stay."""
        self._unhint(slice(None))
        self.tomb[:] = 0
        self.units, self.heap, self.tpages, self.ytop, self.u_tops = {}, [], {}, {}, {}
        self._ufree, self._un = [], 0
        self.fl = self._nfl = 0
        for h in later:
            h.top, h.yent = len(h.pages), None
            self._retop(h)

    def apply(self, it: YieldItem) -> None:
        if it.op == "offer":
            if self.engaged:
                self._install(*it.arg)
            else:
                self._add("yield_offers_ignored", 1)
        elif it.op == "tomb":
            pages = self.tpages.pop(it.arg, None)
            if pages is not None:
                self.tomb[pages[self.tomb[pages] == it.arg]] = 0
        elif it.op == "move":
            self._gate(*it.arg)
        elif it.op in ("read", "unread"):
            self._lread(it.arg, 1 if it.op == "read" else -1)
        else:  # "engage"
            self._engage(bool(it.arg))

    def _engage(self, on: bool) -> None:
        """The service took d_yield (on) or not. Off stops every reclaim of a held page now (none is held: only at a
        READY after a service restart, whose release of everything this rank applied first). The dropped pages kept
        for demotions it gated stay reclaimable until their reads end, so SGLang's budget never falls with no
        allocation; then (``drained``) the pool thread may start demotions itself again."""
        if on:
            self.engaged, self.draining = True, False
        elif self.engaged:
            self.engaged = False
            self.draining = True
            if not self.k._write_kept_pages:
                self.drained()

    def drained(self) -> None:
        """Let go: no page it gated a demotion of is kept any more (the keeper's safe point, or a reclaim took the
        last)."""
        self.draining = False
        self.rank._inq.append(("yield_off",))

    def _install(self, drop, ids, cls, lens, slots, reset=False, places=None, v=None) -> None:
        if v is not None:
            if not reset and self._v is not None and v != self._v + 1:
                self._add("yield_offer_gaps", 1)  # (an offer lost between the service and here: never expected)
            self._v = v
        units, touched, m = self.units, [], self._cmask
        for uid in (list(units) if reset else drop):  # (reset: the service's first offer since this rank's READY)
            u = units.pop(uid, None)
            if u is not None:
                touched.append(self._unset(u))
                self._ufree.append(u[3])
                if u[0] & 4:
                    self._nfl -= 1
                    self.fl -= self._nread(touched[-1])
        if len(lens):
            own = self.k.owner
            for uid, c, pages in zip(ids, cls, np.split(slots, np.cumsum(lens)[:-1])):
                u = units.get(uid)
                if u is None:
                    u = self._unit(uid)
                else:
                    touched.append(self._unset(u))
                    if u[0] & 4:
                        self.fl -= self._nread(touched[-1])
                c = _cls(c) & m
                if (c ^ u[0]) & 4:
                    self._nfl += 1 if c & 4 else -1
                u[0] = self.u_cls[u[3]] = c
                pages = pages[self.tomb[pages] == 0]  # (held, or a running request's: its hold takes the hint)
                if self._nfl:  # (held pages another unit in flight named)
                    self.fl -= self._fl_held(pages, own=False)
                self.uix[pages] = u[3]
                u[2] = pages
                touched.append(pages[own[pages] >= 0])
                if c & 4:
                    self.fl += self._nread(touched[-1])
        if places is not None:  # (the units whose class or last use is new or changed)
            for uid, c, at in zip(*places):
                self._flip(units.get(uid) or self._unit(uid), _cls(c) & m, at if at == at else INF)
        if touched:  # (after the flips: a hold seated here sees its unit's pair as it is now)
            self._rekey(np.concatenate(touched))
        self._add("yield_offers", 1)

    def _unset(self, u) -> np.ndarray:
        """Unit ``u`` names its pages no more: they lose it; the held ones are returned (their holds re-seat)."""
        pages = u[2]
        mine = pages[self.uix[pages] == u[3]]
        self.uix[mine] = -1
        return mine[self.k.owner[mine] >= 0]

    def _flip(self, u, c: int, key: float) -> None:
        """Unit ``u``'s class and last use (a reader's start or end, a later use): no page is touched. A fall gives
        each hold whose top page it names a new entry, if below its live one; a rise waits for the pop (``reclaim``)."""
        i = u[3]
        fell = c < u[0] or (c == u[0] and key < u[1])
        if (c ^ u[0]) & 4:  # (a read in flight starts or ends: its held pages leave or join an admission's budget)
            p = u[2]
            m = (self.k.owner[p] >= 0) & (self.uix[p] == i)
            n = int(np.count_nonzero(m & (self.lrd[p] == 0) if self._nlr else m))
            self._nfl += 1 if c & 4 else -1
            self.fl += n if c & 4 else -n
        u[0], u[1] = self.u_cls[i], self.u_key[i] = c, key
        if fell:
            holds = self.k.holds
            for hid in self.u_tops.get(i, ()):
                h = holds[hid]
                if c < h.yent[0] or (c == h.yent[0] and key < h.yent[1]):
                    self._push(h, c, key)

    def _gate(self, mv, src) -> None:
        """A demotion of this rank's pages starts (on the pool thread) once its pages are held with no tombstone (an
        order sent before the service read a report may name pages SGLang has again); it keeps the reclaim count, so a
        later reclaim of any of its pages makes it report failed."""
        if (self.k.owner[src] < 0).any() or (self.tomb[src] != 0).any():
            self._add("yield_moves_refused", 1)
            self.rank._inq.append(("move_refused", mv))
            return
        self._add("yield_moves_gated", 1)
        self.rank._inq.append(("move_go", mv, src, self.seq))

    # ---- views
    def view(self) -> dict:
        v = {"yield_engaged": int(self.engaged), "yield_reclaimable_pages": self.rc if self.k else 0,
             "yield_units": len(self.units), "yield_inflight_pages": self.fl}
        if self.read_end:
            v["yield_own_read_pages"] = self._nlr
        return v

    def check(self) -> None:
        k, named = self.k, self.uix >= 0
        assert not (named & (self.tomb != 0)).any(), "a hint on a page taken back"
        assert set(np.unique(self.uix[named]).tolist()) <= {u[3] for u in self.units.values()}, "a page of no unit"
        for uid, (c, key, pages, i) in self.units.items():
            assert (self.u_cls[i], self.u_key[i], self.u_id[i]) == (c, key, uid), f"unit {uid}: its index"
        assert self._nfl == sum(1 for u in self.units.values() if u[0] & 4), "units in flight"
        assert self.fl == self._fl_held(np.flatnonzero(k.owner >= 0)), "held pages in flight"
        assert self.lrd is None or self._nlr == int(np.count_nonzero(self.lrd)), "pages own landings read"
        live, tops = {id(e) for e in self.heap}, {}
        for hid, h in k.holds.items():
            assert not (k.owner[h.pages[h.top:]] == hid).any(), f"hold {hid}: a page held above its top"
            p = h.pages[h.top - 1]
            assert k.owner[p] == hid, f"hold {hid}: its top page is not held"
            i, e = int(self.uix[p]), h.yent
            assert id(e) in live and e[2] == -hid and e[:2] <= self._pair_at(p), f"hold {hid}: its entry is above its top"
            if i >= 0:
                tops.setdefault(i, set()).add(hid)
        assert self.u_tops == tops, "a unit's holds by their top page"
        assert self.ytop == {hid: i for i, t in tops.items() for hid in t}, "a hold's unit by its top page"
        for bid, pages in self.tpages.items():
            t = self.tomb[pages]  # (its own or a later barrier's mark; cleared by the answer of either)
            assert ((t == 0) | (t >= bid)).all(), f"barrier {bid}: its tombstones"


def _cls(c) -> int:
    """A hint's class: 4 x in flight + 2 x reader + lone as sent (0 to 3, 6, 7); a value the rank does not know is 1
    (lone, no reader)."""
    return int(c) if 0 <= c <= 3 or c in (6, 7) else 1


def engage(alloc, rank, page_size: int, log, admit_wait=False, read_end=False) -> "YieldCache | None":
    """The allocator takes the cache (``attach_external_cache`` answers True: SGLang's
    ``SGLANG_ENABLE_DISAGG_DECODE_YIELD`` is on), or the switch stays off (logged)."""
    if rank.epoch is None:
        log("ATRIUM_D_YIELD needs export epochs (a reclaim moves its holds' generations): off")
        return None
    if read_end and not admit_wait:
        log("ATRIUM_D_YIELD_READ_END needs ATRIUM_D_YIELD_ADMIT_WAIT (only an admission waits for a read): off")
    y = YieldCache(rank, page_size, admit_wait=admit_wait, read_end=read_end)
    attach = getattr(alloc, "attach_external_cache", None)
    if attach is None or not attach(y):
        log("ATRIUM_D_YIELD: the allocator takes no external cache (this SGLang lacks it, or "
            "SGLANG_ENABLE_DISAGG_DECODE_YIELD is off): off")
        return None
    return y
