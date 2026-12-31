"""One host pool (PolicyConfig.one_pool, on the host pool: hostpool.py, poolorder.py): all host memory is one pool.

1. Reach: a gen GPU demotes to every host location (``_op_reach``), its own host first by path cost; a host demotes to
   no other host. So the hosts form one pool, and every gen's reach set is all of it: a write takes empty slots while
   any host has some, and the pool's drops (its lazy buffer, a write's room) go in one order over every host.
2. A writer's own scans (its demotions and its own drops: ``_runs_at``, ``_run_cands``) read an index of its runs per
   scan (at rest, leased only, a tail there) in last-use order, so a run that comes late with an older last use is read
   first; a run the scans know they cannot take there (eligible.py) is parked out of the index on the way, and a scan
   never stops at a skip limit: it finds a unit whenever one can be taken there.
3. The pool's heaps park a run (or a snapshot) whose unit a drop found busy (pinned, leased, moving): its entries stay
   out of them until the run is marked as changed, instead of being read again at every drop step.
4. one_pool_lru: one least-recently-used order over a writer's units at rest and the pool. It acts at a write that
   makes the pool drop: one that finds no room, or leaves the writer's reach set where its lazy buffer drops
   (HostPool._pool_low: below the low watermark with victims not landed counted used, and with the P tier also below
   the high one with them counted as room). Such a write goes only while the pool's next unit there is a backup (a
   secondary class) or a unique unit no older than the writer's first unit; else that first unit goes, at the writer
   (``_op_here``), with the P tier's chain eviction into the lowest-value place in P HBM from there
   (TierEvict._op_drop), as the pool's unit would have. The lazy buffer keeps its watermarks: it drops in the pool's
   order alone.
A parked run comes back when it is marked (eligible.py: every change of its copies, snapshots, children or keys marks
it), so no call walks it again until then. A touch pushes O(1) entries (one per index holding the run).
"""
from __future__ import annotations

import heapq

from .config import GEN, GPU, HOST
from .eligible import LEASED, LOCAL, TAIL

#: demotion target names that reach host memory (a host demotes to no other host)
HOST_TARGETS = ("host", "host_same_node", "host_nogpu", "host_ctx")


class Lazy:
    """A writer's scan index for one bit: a lazy min-heap of its runs by ``key`` (run -> its last use, ties in the order
    of the uses; None once it left). ``cur``: each run in it -> the stamp of its valid entry; ``valid``: whether a run
    belongs in it; ``parked``: runs taken out while busy (``park``), back when marked; ``at``: (location, bit)."""
    __slots__ = ("heap", "cur", "seq", "valid", "key", "parked", "at")

    def __init__(self, valid, key, at=None):
        self.heap, self.cur, self.seq, self.valid, self.key, self.parked, self.at = [], {}, 0, valid, key, set(), at

    def push(self, run, live=None):
        """Run's entry at its current key (the older one is stale). A heap past twice its live entries, or `cur`
        past `live` runs, is rebuilt from the entries `valid` keeps."""
        self.seq += 1
        self.cur[run] = self.seq
        self.parked.discard(run)
        heapq.heappush(self.heap, (self.key(run), self.seq, run))
        if len(self.heap) > 2 * len(self.cur) + 64 or (live is not None and len(self.cur) > 2 * live + 64):
            self.cur = {r: s for r, s in self.cur.items() if self.valid(r)}
            self.heap = [e for e in self.heap if self.cur.get(e[2]) == e[1]]
            heapq.heapify(self.heap)

    def discard(self, run):
        self.cur.pop(run, None)

    def park(self, run, where):
        """Run is busy here: out of the heap until it is marked (``where``: run -> the heaps it is parked in)."""
        self.cur.pop(run, None)
        self.parked.add(run)
        where.setdefault(run, []).append(self)

    def wake(self, run):
        self.parked.discard(run)
        if run not in self.cur and self.valid(run):
            self.push(run)

    def top(self):
        """The run of the valid top entry, None when there is none. Entries of runs `valid` refuses leave; a run whose
        key changed without a push is pushed again at it."""
        while self.heap:
            k, s, run = self.heap[0]
            if self.cur.get(run) != s:
                heapq.heappop(self.heap)
            elif not self.valid(run):
                heapq.heappop(self.heap)
                del self.cur[run]
            elif k != self.key(run):
                heapq.heappop(self.heap)
                self.push(run)
            else:
                return run
        return None

    def ordered(self):
        """The valid entries' runs in key order, read through a heap of the heap's indices (nothing popped; a run
        whose key changed without a push comes at its new one)."""
        cur, h, key = self.cur, self.heap, self.key
        aux = [(h[0][:2], 0, None)] if h else []
        while aux:
            k, i, r = heapq.heappop(aux)
            if r is None:
                for c in (2 * i + 1, 2 * i + 2):
                    if c < len(h):
                        heapq.heappush(aux, (h[c][:2], c, None))
                k, s, r = h[i]
                if cur.get(r) != s:
                    continue
                p = key(r)
                if k != p:
                    if p is not None:  # (none: the run left the directory)
                        heapq.heappush(aux, ((p, s), -1, r))
                    continue
            yield r


class Scan:
    """A writer's runs that its scan for one bit (eligible.py) may take there, oldest last use first: its index read
    in order; a run the scans know they cannot take there (not marked, the bit known and not set) is parked on the
    way."""
    __slots__ = ("d", "st", "bit", "ix")

    def __init__(self, d, st, bit, ix):
        self.d, self.st, self.bit, self.ix = d, st, bit, ix

    def __len__(self):
        return len(self.ix.cur)

    def __iter__(self):
        d, st, bit, ix = self.d, self.st, self.bit, self.ix
        at, unk, dirty, runs, park = d._eat[st], d._eunk[st], d._edirty, st.runs, d._op_park
        for r in ix.ordered():
            if r not in runs:
                continue  # (left st: its entry goes at the next rebuild)
            if r not in dirty and not (at.get(r, 0) | unk.get(r, 0)) & bit:
                ix.park(r, park)
                continue
            yield r


class Marks(set):
    """The directory's marked runs (eligible.py) under one_pool: marking a run also wakes it where it is parked.
    (``wake`` an attribute, not a slot: a set's copy keeps its ``__dict__`` only.)"""

    def add(self, run):
        set.add(self, run)
        self.wake(run)


class OnePool:
    """A mixin of ``Directory``: the one host pool (module doc)."""

    def _init_one_pool(self):
        """After the targets and the scans' marks are built (before the host pool): the writers, their indexes, the
        parked runs. ``_op`` None: the switch is off."""
        self._op = self._pool_park = None
        self._op_lru = self.pc.one_pool and self.pc.one_pool_lru  # (rule 4; idle without one_pool)
        if not self.pc.one_pool:
            return
        if not self.pc.host_pool or self.pc.kind != "lru":
            raise ValueError("one_pool needs host_pool (its drop order) and the lru policy (one order by last use)")
        writers = [s for s in self.states if s.loc.kind == GPU and s.loc.role == GEN and self._targets[s]]
        self._op_writers = frozenset(writers)
        bits = (LOCAL, TAIL) + ((LEASED,) if self.pc.move_leased else ())
        self._op_ix = {(w, b): Lazy(w.runs.__contains__, self._op_key, (w, b)) for w in writers for b in bits}  # rule 2
        self._op_ixs = {w: [self._op_ix[w, b] for b in bits] for w in writers}
        self._op_park = {}  # run -> the scan indexes it is parked in
        self._pool_park, self._pool_busy, self._pool_nparked = {}, set(), {}  # rule 3 (poolorder.py)
        self._edirty = self._cmark = Marks(self._edirty)  # (_cmark, every change's mark, was bound to the old set)
        self._edirty.wake = self._op_wake
        self._touch = self._op_touch  # (an instance attribute: the class's keeps no test; yields.py keeps it watched)
        self._op = True

    def _op_reach(self, st, tl):
        """Target names of st under one_pool: a gen GPU reaches every host; a host reaches no other host."""
        if not self.pc.one_pool:
            return tl
        if st.loc.kind == HOST:
            return tuple(x for x in tl if x not in HOST_TARGETS)
        return tl + ("host",) if st.loc.kind == GPU and st.loc.role == GEN else tl

    # ------------------------------------------------------------------ a writer's scan indexes (rule 2)
    def _op_enter(self, run, st):
        """Run's first main copy at st (Directory._main_delta)."""
        for ix in self._op_ixs.get(st, ()):
            if run not in ix.cur:
                ix.push(run, len(st.runs))

    def _op_key(self, run):
        """Run's key in the writers' indexes: its last use, ties by its position in the runs' LRU list (the order of the
        uses; a copy of the directory hooks its lists first: poolorder.py), None once it left the directory."""
        self._order_hooked()
        p = self.lru_runs.pos.get(run)
        return None if p is None else (run.last_use, p)

    def _op_touch(self, run):
        """One pool's `_touch` (bound over Directory's): its body, then the run's entries at its new key (a parked
        run's when it is marked)."""
        run.last_use = self.now
        self.lru_runs.move_to_end(run)
        for st in run.locs:
            st.runs.move_to_end(run)
            for ix in self._op_ixs.get(st, ()):
                if run in ix.cur:
                    ix.push(run, len(st.runs))

    def _op_wake(self, run):
        """Run was marked as changed: back into each scan index and pool heap it is parked in."""
        for ix in self._op_park.pop(run, ()):
            ix.wake(run)
        es = self._pool_park.pop(run, None)
        if es:
            for h, hk, e in es:
                heaps = self._pool_heaps.get(h)
                self._pool_nparked[h] -= 1
                if heaps is not None:
                    heapq.heappush(heaps.setdefault(hk, []), e)
                    h.pool.epoch += 1

    def _op_scan(self, st, bit):
        """A writer's scan index for `bit`, None elsewhere or with the switch off."""
        ix = self._op_ix.get((st, bit)) if self._op is not None else None
        return None if ix is None else Scan(self, st, bit, ix)

    # ------------------------------------------------------------------ one LRU order: a writer and the pool (rule 4)
    def _op_set(self, st):
        """The pool and st's reach set in it (Reach), None without one."""
        hs = frozenset(t for t in self._targets[st] if t.pool is not None)
        pool = next(iter(hs)).pool if hs else None
        x = next((x for x in pool.sets if x.set == hs), None) if pool is not None else None
        return (pool, x) if x is not None else None

    def _op_here(self, st, u, t, keep):
        """one_pool_lru: st's first unit, to go instead of writing u into pool host t (None: no target has room), when
        the write makes the pool drop (it leaves st's reach set where the lazy buffer drops, as _pool_low reads it),
        the pool's next unit there is a unique one and st's first is no younger in the drop order; else None (u is
        written, or the pool makes room for it)."""
        if t is not None and t.pool is None:
            return None
        got = self._op_set(st)
        if got is None:
            return None
        pool, x = got
        need = self._pool_need(t if t is not None else x.hosts[0], u)
        high = self._pool_shorts(x.hosts, pool.high) if self._pool_held else None
        short = {p for p, v in self._pool_shorts(x.hosts, pool.low, True).items() if t is None or v + need.get(
            p, 0.0) > 0 and (high is None or high[p] + need.get(p, 0.0) > 0)}
        if not short:
            return None
        self._pool_cutting = True
        try:
            nxt = self._pool_next(x.set, short)
        finally:
            self._pool_cutting = False
            self._pool_unaside()
        if nxt is None or nxt[3] != "main":
            return None
        g = self._room_here_first(st, keep)
        key = self._order_key()
        if g is None or key(g) > key(nxt[2]):
            return None
        self.counters["pool_lru_here"] += 1
        return g

    def _op_drop(self, st, g):
        """_op_here's unit g goes at its writer st: a drop (TierEvict: a victim for the P tier from st)."""
        return self._drop_unit(g, "capacity")

    def _check_one_pool(self):
        """A parked run cannot be taken where it is parked, by that index's or heap's own test now (a heap's: over its
        whole pool) (tests: check)."""
        now = self.now
        for run, ixs in self._op_park.items():
            for ix in ixs:
                assert run in ix.parked and run not in ix.cur, (run, ix.at)
                if ix.valid(run):
                    assert run not in self._edirty and not self._ebits(run, now, ix.at[0]) & ix.at[1], (run, ix.at)
        n = {}
        for run, es in self._pool_park.items():
            for h, hk, e in es:
                n[h] = n.get(h, 0) + 1
                if self._pool_key(h, hk, e[3]) is None:
                    continue
                self._pool_cutting = True
                try:
                    u = self._tail_unit(run, now, h.pool.set) if hk[0] == "main" else self._snap_unit(
                        e[3], now, h.pool.set)
                finally:
                    self._pool_cutting = False
                assert u is None, (run, h, hk)
        assert {h: k for h, k in self._pool_nparked.items() if k} == n, "parked pool entries"
