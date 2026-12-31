"""The candidate scans of one location's runs (_make_room: its at-rest main copies, the main copies only readers hold,
the tails held there), and what each scan found each run to be there, as bits per run and location. Every site that
changes a run's copies, snapshots, children or keys marks the run, which makes its bits unknown at its locations; a
scan builds the unit of a run whose bit it does not know (as a full walk does) and keeps the answer, passes over a run
it knows it cannot take by one lookup, and answers at once for a location where it knows no run can be taken. The
scans read the same runs in the same order, count the same skips and stop where a full walk stops: the same
candidates, counters and messages. Under LRU on the live directory; a dry run's overlay and the value policies walk."""
from __future__ import annotations

from .capacity import LocState
from .config import GEN, HOST
from .evicthint import HELD_PASS
from .resume import run_may_be_in

# Unit.src: 0 the pool's oldest-first lists, 1 its random sample, 2 the location's oldest-first lists, 3 its sample
CAND_SCAN, CAND_SAMPLE, CAND_LOCAL, CAND_LOCAL_SAMPLE = 0, 1, 2, 3
#: what a run can be at a location, as bits: an at-rest main copy (_local_unit), a main copy only readers hold
#: (_leased_cands), a tail that frees bytes there (_tail_unit for room there)
LOCAL, LEASED, TAIL = 1, 2, 4
_BITS = (LOCAL, LEASED, TAIL)
_ALL = LOCAL | LEASED | TAIL
#: a scan sorts the runs marked since the last one by location when they are at most this many (four walks' length);
#: after a burst, SORT_AHEAD of them (the rest as its walk passes them, or at later scans)
SORT_ALL, SORT_AHEAD = 512, 32
_EMPTY = {}
NO_STOP = float("inf")  # (a scan's skip cap where no known-busy run is in its way: onepool.py rule 6)
_NONE = dict.fromkeys(_BITS, 0)


def kind_name(st) -> str:
    """A LocState's kind in counter names: gen, ctx (any other GPU) or host."""
    return "host" if st.loc.kind == HOST else "gen" if st.loc.role == GEN else "ctx"


def scan_kind(where) -> str:
    """The kind of the locations a scan's list is for (a LocState, a set of them or None): theirs when they share one,
    else pool."""
    if where is None:
        return "pool"
    if isinstance(where, LocState):
        return kind_name(where)
    kinds = {kind_name(st) for st in where}
    return kinds.pop() if len(kinds) == 1 else "pool"


class _NoMarks:
    """Where no scan reads the bits (a value policy): runs marked as changed are not kept."""
    __slots__ = ()

    @staticmethod
    def add(run):
        pass


class Eligible:
    """A mixin of ``Directory``."""

    def _init_eligible(self):
        lru = self.pc.kind == "lru"
        self._edirty = set() if lru else _NoMarks()  # runs changed since they were sorted by location
        self._cmark = self._edirty  # (every change of a run: these marks, and d_yield's too once watched, yields.py)
        self._eat = {} if lru else None  # LocState -> {run: its known bits there that are set}
        self._en = {}  # LocState -> {bit: runs there with it set}
        self._eunk = {}  # LocState -> {run: its bits there not known since it changed}
        self._enunk = {}  # LocState -> {bit: runs there with it not known}
        self._ewhere = {}  # run -> the locations where it has bits or unknown bits
        self._skipstop_split = {}  # (stats) {location name: its pinned split at a skip stop}: Introspection

    @staticmethod
    def _local_copies(run, st):
        """Main copies of run at st that are at rest (_local_unit)."""
        return [c for c in run.ext if c.loc is st and c.main and not c.busy()]

    @staticmethod
    def _leased_copies(run, st):
        """Main copies of run at st that only readers hold: leased, not pinned, not moving (_leased_cands)."""
        return [c for c in run.ext if c.loc is st and c.main and c.leases and not c.pins and not c.moving]

    def _sample(self, k):
        """A random sample of k of the pool's runs and k snapshots (oracle; PolicyConfig.victim_sample), so that young
        low-value units are candidates too (the scans above look at the oldest ones only)."""
        import random

        o = self._osample
        if o is None:
            o = self._osample = {"n": 0, "rng": random.Random(0), "runs": [], "snaps": []}
        if o["n"] % 64 == 0:
            o["runs"] = list(self.lru_runs)
            o["snaps"] = list(self.lru_snaps)
        o["n"] += 1
        rng = o["rng"]
        runs = [r for r in (rng.sample(o["runs"], min(k, len(o["runs"]))) if o["runs"] else ()) if r in self.lru_runs]
        snaps = [s for s in (rng.sample(o["snaps"], min(k, len(o["snaps"]))) if o["snaps"] else ())
                 if s.run.snaps.get(s.q) is s and not s.secondary]
        return runs, snaps

    def _eloc(self, st):
        if st not in self._eat:
            self._eat[st], self._en[st], self._eunk[st], self._enunk[st] = {}, dict(_NONE), {}, dict(_NONE)

    def _eclear(self, run, st):
        """run has no bits at st any more (it left st, or the directory)."""
        b, m = self._eat[st].pop(run, 0), self._eunk[st].pop(run, 0)
        n, nu = self._en[st], self._enunk[st]
        for k in _BITS:
            n[k] -= b & k > 0
            nu[k] -= m & k > 0

    def _esort(self, run):
        """A marked run: its bits are unknown at each location it is at, and gone where it no longer is."""
        where = self._ewhere.get(run)
        live = run in self.lru_runs
        if where is not None:
            for st in [st for st in where if not live or st not in run.locs]:
                self._eclear(run, st)
                where.discard(st)
            if not live:
                del self._ewhere[run]
                return
        if not live or not run.locs:
            return
        if where is None:
            where = self._ewhere[run] = set()
        for st in run.locs:
            self._eloc(st)
            unk = self._eunk[st]
            m = unk.get(run, 0)
            if m != _ALL:
                unk[run] = _ALL
                nu = self._enunk[st]
                for k in _BITS:
                    nu[k] += not m & k
            where.add(st)

    def _eknow(self, run, st, bit, val):
        """A scan built run's unit for `bit` at st: whether it can take it there."""
        unk = self._eunk[st]
        m = unk[run] & ~bit
        if m:
            unk[run] = m
        else:
            del unk[run]
        self._enunk[st][bit] -= 1
        at = self._eat[st]
        b = at.get(run, 0)
        if bool(b & bit) != val:
            b ^= bit
            self._en[st][bit] += 1 if val else -1
            if b:
                at[run] = b
            else:
                del at[run]

    def _eready(self, st):
        """For a scan of st's runs: True when the bits are kept (LRU, the live directory), with the marked runs sorted
        by location (all of them, or SORT_AHEAD after a burst)."""
        if self._eat is None or self._view.dry:
            return False
        d = self._edirty
        for _ in range(len(d) if len(d) <= SORT_ALL else SORT_AHEAD):
            self._esort(d.pop())
        self._eloc(st)
        return True

    def _enone(self, st, bit):
        """No run at st can be taken for `bit`, as kept (none marked or unknown)."""
        return not self._edirty and not self._enunk[st][bit] and not self._en[st][bit]

    def _emake(self, st, bit, make, rel):
        """`make` for a scan of st's runs for `bit` (`rel`: the room it is for, else None): a run known not to be
        taken is passed over by a lookup; the unit of a run marked or unknown is built and the answer kept."""
        at, unk, d = self._eat[st], self._eunk[st], self._edirty
        if not d and not self._enunk[st][bit]:
            return lambda r, t: make(r, t) if at.get(r, 0) & bit else None

        def m(r, t):
            if r in d:
                d.discard(r)
                self._esort(r)
            if unk.get(r, 0) & bit:
                u = make(r, t)
                self._eknow(r, st, bit, u is not None and (rel is None or self._in(u, rel)))
                return u
            return make(r, t) if at.get(r, 0) & bit else None
        return m

    def _skip_stop(self, why):
        """A scan stopped at its skip limit; ``why`` = (its source, the location or locations its list is for):
        counted cand_skip_stop_<source>_<gen|ctx|host|pool> (scan_kind)."""
        self._skip_stops += 1
        self.counters[f"cand_skip_stop_{why[0]}_{scan_kind(why[1])}"] += 1

    def _cands(self, it, make, now, relevant, limit, pre=None, src=-1, cap=None, why=("scan", None)):
        """Up to `limit` eligible candidates from an iterator of objects in (roughly) oldest-first order. `pre`: a
        cheap necessary condition for an object's unit to hold bytes in `relevant` (objects failing it are skipped
        without building their unit: the same candidates, the same skip count). `cap`: the skips after which the scan
        stops (None: four times `limit`, at least 128). `why`: what a stop counts (_skip_stop)."""
        out, skipped, view = [], 0, self._view
        cap = 4 * max(limit, 32) if cap is None else cap
        for obj in it:
            if view.dry and view.dead(obj):  # (a dry run dropped it whole: real drops take it off the lists)
                continue
            u = make(obj, now) if pre is None or pre(obj, relevant) else None
            if u is None or (relevant is not None and not self._in(u, relevant)):
                skipped += 1
                if skipped > cap:
                    self._skip_stop(why)
                    break
                continue
            u.src = src
            out.append(u)
            if len(out) >= limit:
                break
        return out

    def _runs_at(self, st, bit, make, now, K, src):
        """`_cands` over st's runs (oldest first, relevant None) for the units `make` builds, which exist for exactly
        the runs with `bit` at st."""
        why = ("local", st)
        if not self._eready(st):
            return self._cands(iter(st.runs), make, now, None, K, None, src, None, why)
        ix = self._op_scan(st, bit)
        if ix is not None:  # (one_pool, a writer: no run known busy in its way, no stop: onepool.py rule 6)
            return self._cands(iter(ix), self._emake(st, bit, make, None), now, None, K, None, src, NO_STOP, why)
        if self._enone(st, bit):
            if len(st.runs) > 4 * max(K, 32):
                self._skip_stop(("enone", st))  # (every run is a skip: the walk stops at its limit)
            return []
        return self._cands(iter(st.runs), self._emake(st, bit, make, None), now, None, K, None, src, None, why)

    def _run_cands(self, runs, now, relevant, K, pr, tail, at=None):
        """Tail candidates of an oldest-first list of runs (`at`: the list is that location's runs, `relevant` {at}).
        With evict_hint the chains it holds back (`_kept`) are passed over (up to HELD_PASS of them), and are candidates
        only when nothing else is."""
        cap, why = None, ("tail", relevant if at is None else at)
        if at is not None and self._eready(at):
            ix = self._op_scan(at, TAIL)
            if ix is not None:  # (one_pool, a writer: no run known busy in its way, no stop: onepool.py rule 6)
                runs, cap = ix, NO_STOP
            else:
                short = len(runs) <= 4 * max(K, 32)
                if self._enone(at, TAIL) and (short and len(runs) < HELD_PASS or not self._hint):
                    if not short:
                        self._skip_stop(("enone", at))  # (every run is a skip: the walk stops at its limit)
                    return []  # (evict_hint walks a short list twice, under HELD_PASS runs: no stop, no held cap)
            tail0, pre = tail, pr
            tail, pr = self._emake(at, TAIL, lambda r, t: tail0(r, t) if pre(r, relevant) else None, relevant), None
        if self._hint:
            c = self._cands(self._not_held(runs, now), tail, now, relevant, K, pr, CAND_SCAN, cap, why)
            if c:
                return c
        return self._cands(iter(runs), tail, now, relevant, K, pr, CAND_SCAN, cap, why)

    def _ebits(self, run, now, st):
        """The bits of run at st, by the scans' own tests (under LRU a unit's existence does not depend on `now`)."""
        b = (LOCAL if self._local_copies(run, st) else 0) | (LEASED if self._leased_copies(run, st) else 0)
        rel = {st}
        if run_may_be_in(run, rel):
            u = self._tail_unit(run, now, rel)
            if u is not None and self._in(u, rel):
                b |= TAIL
        return b

    def _check_eligible(self):
        """Every bit known of a run not marked since is what its scan's test gives now (tests: check)."""
        if self._eat is None or self._view.dry:
            return
        dirty = self._edirty
        for st in self.states:
            at, unk = self._eat.get(st, _EMPTY), self._eunk.get(st, _EMPTY)
            for run in list(at) + list(unk):
                assert run in st.runs or run in dirty, (run, st)
                assert st in self._ewhere[run], (run, st)
            for run in st.runs:
                if run not in dirty:
                    known = _ALL & ~unk.get(run, 0)
                    assert at.get(run, 0) & known == self._ebits(run, self.now, st) & known, (run, st, at.get(run))
            n, nu = self._en.get(st, _NONE), self._enunk.get(st, _NONE)
            for k in _BITS:
                assert n[k] == sum(1 for b in at.values() if b & k), (st, k)
                assert nu[k] == sum(1 for m in unk.values() if m & k), (st, k)
