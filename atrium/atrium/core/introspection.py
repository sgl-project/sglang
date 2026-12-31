"""The directory's introspection: what it holds per location, and every invariant it keeps (``check``)."""
from __future__ import annotations

import collections

from .config import CTX, GEN, GPU, HOST
from .eligible import kind_name
from .views import Views

#: why a pinned span cannot be dropped now (pool_report "pinned_by"), first match wins: a request pins it, a move
#: reads it, a lease reads it (a transfer hold's, a gen-landing grant's, a plan's), or it is an idle copy below a
#: later busy copy of its run (below_busy) or only below a child's start (below_child)
PIN_REASONS = ("req", "moving", "hold", "grant", "plan", "below_busy", "below_child")
_HOLD, _GRANT, _PLAN = 1, 2, 4


class Introspection(Views):
    """Read-only views of a ``Directory``'s state and the check of its invariants (a mixin of ``Directory``), with the
    service's views (views.py) under it."""

    def unique_bytes(self):
        """Per location: (FA bytes of main copies, snapshot bytes)."""
        return {st.loc: (st.main_bytes, st.snap_bytes) for st in self.states}

    def secondary_split(self):
        """Per host name: the bytes of its secondary copies by where their blocks' main copy is ("gen", "host": another
        host, "ctx"; "none": none), and of its secondary snapshots ("snap"). O(secondary copies at hosts): a report
        asked for, never one a stats line makes."""
        out = {}
        for st in self.states:
            if st.loc.kind != HOST:
                continue
            row = dict.fromkeys(("gen", "host", "ctx", "none"), 0)
            for run in st.secondary_runs:
                mains = [m for m in run.ext if m.main]
                for c in run.ext:
                    if c.loc is st and c.secondary:
                        n = c.b - c.a
                        for m in mains:
                            k = min(c.b, m.b) - max(c.a, m.a)
                            if k > 0:
                                n -= k
                                w = m.loc.loc
                                row["host" if w.kind == HOST else "gen" if w.role == GEN else "ctx"] += st.fa_bytes(k)
                        row["none"] += st.fa_bytes(n)
            row["snap"] = sum(sn.total for sn in st.secondary_snaps)
            out[st.loc.name] = {k: int(v) for k, v in row.items()}
        return out

    def pool_report(self, waiting=()):
        """What the pool holds that it cannot drop now, and what it holds twice (read-only; O(runs + requests): a
        report asked for, never one every stats call makes). "pinned": per location name, the FA bytes that cannot
        be dropped now (a request pins or a reader leases them, a move reads them, or a branch hangs below them).
        "dup": the bytes of blocks a request holds a working copy of while their main copy is elsewhere, keyed
        "<where the request is>_<where the main copy is>": "running_host" (a request on a gen, its prefix's main copy
        on a host: the same bytes twice), "queued_host" / "queued_gpu" (a request on a ctx and the prefix its plan
        reads), of which "waiting_host" / "waiting_gpu" are held by the requests ``waiting`` names (refs of requests
        still in their engine's queue: admitted "staged" and not active yet, which the caller knows; the rest of
        "queued_*" is held by requests in a batch). "pinned_by": "pinned" per location by reason (PIN_REASONS; one
        reason per byte, the sum is "pinned"). "skipstop_split": per location where a room call found nothing after a
        scan stopped at its skip limit since the last report, the same split of its copies there at the first such
        call (``_note_skipstop``); the report takes it (the next one has those since)."""
        steps = self.pool_report_steps(waiting)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def pool_report_steps(self, waiting=(), unit=0):
        """``pool_report`` in units of about ``unit`` copies read (0: one unit), for a caller that must not hold the
        directory's thread for a whole walk: a generator that yields after each unit and returns the report. The
        runs and requests are those of its start; each is read whole within one unit, as it is then, and one that
        left the directory before its unit counts nothing. Between two units the directory may change: the report
        is then a gauge read over the units' span, not one moment's."""
        runs, reqs, live = list(self.lru_runs), list(self.reqs.values()), False
        split, self._skipstop_split = self._skipstop_split, {}
        pinned, n = collections.Counter(), 0
        by, kinds = collections.defaultdict(collections.Counter), self._lease_kinds()
        for run in runs:  # (a run that left since holds no copies: _drop_tail removed them all)
            self._pin_split(run, kinds, by, pinned)
            n += len(run.ext)
            if unit and n >= unit:
                yield
                n, live = 0, True
        dup = collections.Counter()
        for rq in reqs:
            if live and self.reqs.get(rq.ref) is not rq:
                continue
            where = "running" if rq.loc.loc.role == GEN else "queued"
            wait = where == "queued" and rq.ref in waiting
            for r, a, b, st in rq.pins:
                n += len(r.ext)
                for c in r.ext:
                    if c.main and c.loc is not st and c.a < b and c.b > a:
                        nb = c.loc.fa_bytes(min(c.b, b) - max(c.a, a))
                        dup[f"{where}_{c.loc.loc.kind}"] += nb
                        if wait:
                            dup[f"waiting_{c.loc.loc.kind}"] += nb
            if unit and n >= unit:
                yield
                n, live = 0, True
        return {"pinned": dict(pinned), "dup": dict(dup), "pinned_by": {k: dict(v) for k, v in by.items()},
                "skipstop_split": split}

    def _lease_kinds(self):
        """{(run, LocState): the kinds of the open leases reading run there, as bits}: one pass over the leases."""
        kinds = {}
        for lease in self.leases.values():
            k = _HOLD if lease.hold else _GRANT if lease.grant else _PLAN
            for r, _a, _b, st in lease.ranges:
                kinds[(r, st)] = kinds.get((r, st), 0) | k
        return kinds

    def _pin_split(self, run, kinds, by, pinned=None, only=None):
        """The pinned spans of run (pool_report "pinned": below its cut, the end of its last busy copy or its last
        child's start), each byte under one reason (PIN_REASONS) into ``by`` {location name: {reason: bytes}}; `only`:
        the copies at that LocState alone. An idle copy below the cut is below_busy up to the last busy copy's end,
        below_child past it: neither stops a demotion (eligible._local_copies reads neither)."""
        child = busy = run.pos0
        for ch in run.children:
            if ch.pos0 > child:
                child = ch.pos0
        for c in run.ext:
            if c.b > busy and c.busy():
                busy = c.b
        cut = max(child, busy)
        for c in run.ext:
            if c.secondary or c.a >= cut or only is not None and c.loc is not only:
                continue
            st, n = c.loc, min(c.b, cut) - c.a
            row = by[st.loc.name]
            if pinned is not None:
                pinned[st.loc.name] += st.fa_bytes(n)
            if c.pins:
                row["req"] += st.fa_bytes(n)
            elif c.moving:
                row["moving"] += st.fa_bytes(n)
            elif c.leases:
                k = kinds.get((run, st), 0)
                row["hold" if k & _HOLD else "grant" if k & _GRANT else "plan"] += st.fa_bytes(n)
            else:
                nb = max(0, min(c.b, busy) - c.a)
                if nb:
                    row["below_busy"] += st.fa_bytes(nb)
                if n > nb:
                    row["below_child"] += st.fa_bytes(n - nb)

    def _note_skipstop(self, st):
        """A room call at st found nothing after a scan stopped at its skip limit: counted by st's role
        (cand_scan_skip_limit_<gen|ctx|host>), and the first such call at st since the last pool report keeps st's
        pinned split (``_pin_split`` of its runs' copies there; pool_report "skipstop_split"), O(runs at st)."""
        name = st.loc.name
        self.counters["cand_scan_skip_limit_" + kind_name(st)] += 1
        if name not in self._skipstop_split:
            by = collections.defaultdict(collections.Counter)
            kinds = self._lease_kinds()
            for run in st.runs:
                self._pin_split(run, kinds, by, only=st)
            self._skipstop_split[name] = dict(by.get(name, {}))

    def _check_layout(self):
        """The layout rules: a sealed location's units leave
        only for the location exclusive to it, a sliced location's go only into hosts, an exclusive location takes only
        its owner's units, nothing moves between two passive hosts, nobody reads an unreadable location, and no main
        copy rests on one (a main copy pinned by a request, or the source of a move out, is not at rest; one whose spill
        failed or found no room waits for the next tick, which spills it again or drops it: _respill_unreadable)."""
        for st, ts in self._targets.items():
            for t in ts:
                assert not st.loc.sealed or t.loc.exclusive is st.loc, (
                    "a sealed location's target is not exclusive to it", st.loc, t.loc)
                assert t.loc.exclusive is None or t.loc.exclusive is st.loc, (
                    "another location's exclusive location as a target", st.loc, t.loc)
                assert not (st.loc.passive and t.loc.passive), ("a target between two passive hosts", st.loc, t.loc)
                assert not st.loc.sliced or t.loc.kind == HOST, ("a sliced location's target is a GPU", st.loc, t.loc)
        for mv in self.moves.values():
            assert not mv.src.sliced or mv.dst.kind == HOST, ("a sliced location's unit moves to a GPU", mv.src, mv.dst)
            assert not mv.src.sealed or mv.dst.exclusive is mv.src, (
                "a sealed location's unit moves out of its domain", mv.src, mv.dst)
            assert mv.dst.exclusive is None or mv.dst.exclusive is mv.src, (
                "a move into another location's exclusive location", mv.src, mv.dst)
            assert not (mv.src.passive and mv.dst.passive), ("a move between two passive hosts", mv.src, mv.dst)
        for lease in self.leases.values():
            for r, a, b, st in lease.ranges:
                assert st.loc.readable, ("a read of an unreadable location", st.loc, r, a, b)
            if lease.snap is not None:
                assert lease.snap.loc.loc.readable, ("a read of an unreadable location", lease.snap.loc.loc)
        for r in self.lru_runs:
            for c in r.ext:
                assert not c.main or c.loc.loc.readable or c.pins or c.moving or (r, c.loc) in self._respill, (
                    "a main copy at rest where nobody can read it", c.loc.loc, r, c)

    def check(self):
        """Verify every structural and accounting invariant; raises AssertionError. O(everything): tests only."""
        self._check_layout()
        self._check_grants()  # (prefix streaming: the grants, their staging moves and the staged copies)
        self._check_eligible()  # (what the scans of a location keep about its runs: eligible.py)
        if self._op is not None:
            self._check_one_pool()  # (one_pool: a parked run is busy where it is parked)
        self._check_yields()  # (d_yield: a watched location's index against a rebuild)
        exp_used = {st: collections.Counter() for st in self.states}
        exp_secondary = {st: collections.Counter() for st in self.states}
        runs = list(self.lru_runs)
        assert len(set(runs)) == len(runs)
        nkeys = 0
        for r in runs:
            assert r.keys, r
            nkeys += len(r.keys)
            for i, k in enumerate(r.keys):
                assert self.index.get(k) is r, (r, i)
            if r.parent is not None:
                assert r in r.parent.children
                assert r.parent.pos0 < r.pos0 <= r.parent.end, (r, r.parent)
                assert r.parent in self.lru_runs
            else:
                assert r.pos0 == 0, r
            for ch in r.children:
                assert ch.parent is r
            mains = sorted((c for c in r.ext if c.main), key=lambda c: c.a)
            x = r.pos0
            for c in mains:
                assert c.a == x, (r, mains)
                x = c.b
            assert x == r.end, (r, mains)
            per_loc = collections.defaultdict(list)
            secondary_at = collections.Counter()
            for c in r.ext:
                assert r.pos0 <= c.a < c.b <= r.end, (r, c)
                assert c.pins >= 0 and c.leases >= 0 and c.moving >= 0, c
                assert c.main or c.busy() or c.secondary, ("idle non-main copy", r, c)
                assert not c.secondary or (self.pc.copies and not c.main and not c.busy()), ("secondary state", r, c)
                if c.offered:  # (its process may drop it any moment; a read waits until it is secured)
                    assert c.loc.loc.kind == GPU and (c.loc.loc.role == GEN or (
                        c.loc.loc.role == CTX and self.pc.ctx_pool)), ("offered off a gen / ctx-pool GPU", r, c)
                    # (a tier location's: a local read pins it, a hand-off leaves it a working copy until reaped)
                    # (a transfer hold reads it: offered until its process's next offer leaves it out)
                    kept = c.secondary or c.leases and not c.main and self.pc.transfer_holds
                    assert c.loc.tier or not c.pins and (c.main or kept), ("offered copy in use", r, c)
                    assert kept or r in c.loc.offer_runs, ("offered main not listed", r, c)
                    # (gen_flip_ready: no read asks its process; a handoff or landing there drops an offered copy first)
                    assert kept or not (self.pc.gen_flip_ready and c.loc.loc.role == GEN), \
                        ("flip-ready gen's offered main", r, c)
                assert c.slots is None or len(c.slots) == c.b - c.a, ("slot count", r, c, len(c.slots))
                per_loc[c.loc].append(c)
                if c.secondary:
                    exp_secondary[c.loc]["fa"] += c.b - c.a
                    secondary_at[c.loc] += c.b - c.a
                else:
                    exp_used[c.loc]["fa"] += c.b - c.a
            assert dict(secondary_at) == r.secondary_at, (r, dict(secondary_at), r.secondary_at)
            for st in r.secondary_at:
                assert r in st.secondary_runs, (r, st.loc)
            for st, cs in per_loc.items():
                cs.sort(key=lambda c: c.a)
                for c1, c2 in zip(cs, cs[1:]):
                    assert c1.b <= c2.a, ("two copies at one location", r, c1, c2)
            locs = collections.Counter()
            for c in mains:
                locs[c.loc] += c.b - c.a
            assert dict(locs) == r.locs, (r, dict(locs), r.locs)
            for st in r.locs:
                assert r in st.runs
            assert sorted(r.snaps) == r.snap_q
            nsp = 0
            for q, sn in r.snaps.items():
                assert sn.run is r and sn.q == q and r.pos0 < q <= r.end
                assert sn.rb >= 0
                if sn.secondary:
                    nsp += 1
                    assert sn not in self.lru_snaps and sn in sn.loc.secondary_snaps and sn not in sn.loc.snaps
                    assert sn.pred is None and not sn.succ and not sn.busy(), sn
                    for lc, nb in sn.nbytes.items():
                        exp_secondary[sn.loc][sn.loc.lc_pool[lc]] += nb
                    continue
                assert sn in self.lru_snaps and sn in sn.loc.snaps
                assert not (sn.offered and sn.moving), ("an offered snapshot is never moved", sn)
                for t in sn.succ:
                    assert t.pred is sn and not t.secondary
                if sn.pred is not None:
                    assert sn in sn.pred.succ and not sn.pred.secondary
            assert nsp == r.n_secondary_snaps, (r, nsp, r.n_secondary_snaps)
        assert nkeys == len(self.index), (nkeys, len(self.index))
        for st in self.states:
            for r in st.runs:
                assert st in r.locs
            for r in st.secondary_runs:
                assert r.secondary_at.get(st), ("stale secondary copy run", st.loc, r)
            for sn in st.secondary_snaps:
                assert sn.secondary and sn.loc is st and sn.run.snaps.get(sn.q) is sn
        nsnap = sum(len(r.snaps) - r.n_secondary_snaps for r in runs)
        assert nsnap == self.n_snap == len(self.lru_snaps)
        assert self.n_sup == sum(1 for s in self.lru_snaps if s.succ and not self._fork_valued(s))
        assert all(s.succ and not self._fork_valued(s) for s in self.sup_snaps)
        assert all(r.single and r.keys for r in self.single_runs)
        for sn in self.lru_snaps:
            for lc, nb in sn.nbytes.items():
                exp_used[sn.loc][sn.loc.lc_pool[lc]] += nb
        for sn in self._dead_snaps:  # (drop_failed_snap: out of the directory, its pages held while leases read them)
            assert sn.leases > 0 and sn.run.snaps.get(sn.q) is not sn and sn not in self.lru_snaps, sn
            assert sn.leases == sum(1 for l in self.leases.values() if l.snap is sn), sn
            for lc, nb in sn.nbytes.items():
                exp_used[sn.loc][sn.loc.lc_pool[lc]] += nb
        for rq in self.reqs.values():
            for st, nb in rq.snap_res:
                for lc, n in nb.items():
                    exp_used[st][st.lc_pool[lc]] += n
        dead = list(self._dead_runs)  # (drop_location's _hold_cut: copies past a cut, held until their holders end)
        for r in dead:
            assert not r.keys and r not in self.lru_runs and not r.children, r
            for c in r.ext:
                assert not c.main and not c.secondary and not c.moving and (c.pins or c.leases), ("held copy", r, c)
                exp_used[c.loc]["fa"] += c.b - c.a
        # pins / leases / moving: on every block, the count equals the number of holders whose range covers it
        pin_ranges = [x for rq in self.reqs.values() for x in rq.pins]
        for r, a, b, st in pin_ranges:  # (a pin holds a copy: with none there, its block's count is not checked below)
            assert sum(min(c.b, b) - max(c.a, a) for c in r.ext if c.loc is st and c.pins > 0 and c.a < b and c.b > a
                       ) == b - a, ("pin without a copy", r, a, b, st)
        lease_ranges = [x for l in self.leases.values() for x in l.ranges]
        assert all(a < b for _, a, b, _ in pin_ranges + lease_ranges)  # (none empty: _cut_holders skips a walk)
        move_ranges = [(mv.run, mv.a, mv.b, self.ls[mv.src]) for mv in self.moves.values() if mv.kind == "fa"]
        for field, ranges in (("pins", pin_ranges), ("leases", lease_ranges), ("moving", move_ranges)):
            for r in runs + dead:
                for c in r.ext:
                    # count holders covering each block of c; must be uniform and equal to the field
                    pts = sorted({c.a, c.b} | {x for rr, a, b, st in ranges if rr is r and st is c.loc
                                               for x in (a, b) if c.a < x < c.b})
                    for x0, x1 in zip(pts, pts[1:]):
                        k = sum(1 for rr, a, b, st in ranges if rr is r and st is c.loc and a <= x0 and b >= x1)
                        assert k == getattr(c, field), (field, r, c, k)
        for sn in self.lru_snaps:
            assert sn.leases == sum(1 for l in self.leases.values() if l.snap is sn), sn
            assert sn.moving == sum(1 for mv in self.moves.values() if mv.snap is sn), sn
        reserved = collections.Counter()  # (uncounted locations: FA blocks of moves on their way there)
        for mv in self.moves.values():
            dst = self.ls[mv.dst]
            if mv.kind == "fa" and dst.working is not None:
                reserved[dst] += mv.b - mv.a
            elif mv.kind == "fa":
                exp_used[dst]["fa"] += mv.b - mv.a
            else:
                for lc, n in mv.snap.nbytes.items():
                    exp_used[dst][dst.lc_pool[lc]] += n
        for st in self.states:
            if st.working is not None:  # (Location.uncounted: its FA copies are kept apart from used)
                w = st.fa_bytes(exp_used[st].pop("fa", 0))
                assert abs(st.working - w) < 1e-3 * max(1, w) + 1, (st.loc, st.working, w)
                exp_used[st]["fa"] = reserved[st] + st.landed
            want = collections.Counter()
            for p, bpb in st.fa_pools:
                want[p] += exp_used[st]["fa"] * bpb
            for k, v in exp_used[st].items():
                if k != "fa":
                    want[k] += v
            for p in st.cap:
                assert abs(st.used[p] - want[p]) < 1e-3 * max(1, want[p]) + 1, (st.loc, p, st.used[p], want[p])
            # planned_apart: planned is the part of used the requests' unreported landings hold
            wpl = collections.Counter()
            for rq in self.reqs.values():
                if rq.planned and rq.loc is st:
                    wpl.update(rq.planned)
            for p in st.cap:
                assert abs(st.planned[p] - wpl[p]) < 1e-3 * max(1, wpl[p]) + 1, (st.loc, p, st.planned[p], wpl[p])
                assert st.planned[p] <= st.used[p] + 1e-3 * max(1, st.used[p]) + 1, (st.loc, p, st.planned[p])
            wsp = collections.Counter()
            for p, bpb in st.fa_pools:
                wsp[p] += exp_secondary[st]["fa"] * bpb
            for k, v in exp_secondary[st].items():
                if k != "fa":
                    wsp[k] += v
            for p in st.cap:
                assert abs(st.secondary[p] - wsp[p]) < 1e-3 * max(1, wsp[p]) + 1, (st.loc, p, st.secondary[p], wsp[p])
            wss = collections.Counter()
            for sn in st.secondary_snaps:
                for name, n in sn.nbytes.items():
                    wss[st.lc_pool[name]] += n
            for p in st.cap:
                assert abs(st.secondary_snap[p] - wss[p]) < 1e-3 * max(1, wss[p]) + 1, (st.loc, p, "secondary_snap")
            # secondary copies only ever occupy free space (checked after every public call has settled); a ctx's
            # private copies are what its engine reports, counted in its report already
            if not self._grew and (st.secondary_runs or st.secondary_snaps) and not self._private(st):
                assert st.over() <= 1e-3 * st.total_cap() + 1, ("secondary copies beyond capacity", st.loc, st.over())
            hb = sum(st.fa_bytes(c.b - c.a) for r in runs for c in r.ext if c.main and c.loc is st)
            assert abs(st.main_bytes - hb) < 1 + 1e-9 * hb, (st.loc, st.main_bytes, hb)
            pb = sum(st.fa_bytes(c.b - c.a) for r in runs for c in r.ext if c.main and c.pins and c.loc is st)
            assert abs(st.pinned_main - pb) < 1 + 1e-9 * pb, (st.loc, st.pinned_main, pb)
            lb = sum(c.b - c.a for r in runs + dead for c in r.ext
                     if c.loc is st and c.leases and not (c.main and c.pins))
            assert st.lease_blocks == lb, (st.loc, st.lease_blocks, lb)
        return True
