"""Drop comparisons: ctx_hold's (PolicyConfig.ctx_hold), what a full demotion target would lose to take bytes from a
location and whether dropping a unit held at that location alone loses less; and evict_global's room for a unit at
its targets (``CtxHold._room_for``), the same comparison made by the drops themselves, in the one drop order."""
from __future__ import annotations

import bisect
import collections
import heapq
import itertools

from .config import CTX, HOST

# most drop candidates of a target `CtxHold._losses` examines for what freeing bytes there loses
LOSS_SCAN = 256


class LiveRoom:
    """The directory as it is, as _tail_unit / _snap_unit / _snap_value read it (Directory._view)."""
    dry = False

    @staticmethod
    def end(run):
        return run.end

    @staticmethod
    def gone(sn):
        return False

    @staticmethod
    def pred(sn):
        return sn.pred

    @staticmethod
    def has_succ(sn):
        return bool(sn.succ)

    @staticmethod
    def counts(d):
        return d.n_sup, d.n_snap


LIVE = LiveRoom()


def _run_of(x):
    return x.snap.run if x.kind == "snap" else x.run


#: the most drops a dry run of _room_walk looks ahead (a target needing more: its static check, _room_static)
ROOM_DRY_MAX = 1024


class DryRoom(LiveRoom):
    """A dry run's drops over the directory, without making them (copy on write): each run's end after its dropped
    tails, the snapshots dropped (with a tail or alone), and the bytes freed at the target ({pool: bytes}, None: the
    FA main bytes _room's pool cap counts). Read through the same calls as LIVE."""
    dry = True
    __slots__ = ("ends", "dropped", "freed", "sup", "nsnap", "unsup")

    def __init__(self, freed=None):
        self.ends, self.dropped, self.sup, self.nsnap, self.unsup = {}, set(), 0, 0, set()
        self.freed = collections.Counter(freed or ())

    def end(self, run):
        return self.ends.get(run, run.end)

    def gone(self, sn):
        return sn in self.dropped

    def dead(self, x):  # (a snapshot dropped, or a run dropped down to its first block)
        return x in self.dropped or x in self.ends and self.ends[x] <= x.pos0

    def pred(self, sn):  # (a dropped snapshot's successors link to its predecessor: Directory._drop_snap)
        p = sn.pred
        while p is not None and p in self.dropped:
            p = p.pred
        return p

    def has_succ(self, sn):
        todo = list(sn.succ)
        while todo:
            x = todo.pop()
            if x not in self.dropped:
                return True
            todo += x.succ
        return False

    def counts(self, d):
        return d.n_sup - self.sup, d.n_snap - self.nsnap

    def drop(self, x, t, d):
        """Unit x dropped (Directory._drop_unit of directory d), and what that frees at target t."""
        fr = self.freed
        if x.kind == "snap":
            gone = [x.snap]
        else:
            end = self.end(x.run)
            fa = t.fa_pools
            for c in x.run.ext:
                if c.loc is t and c.main and not c.secondary and c.b > x.a and c.a < end:
                    nb = min(c.b, end) - max(c.a, x.a)
                    for p, b in fa:
                        fr[p] += nb * b
                    fr[None] += nb * sum(b for _, b in fa)  # (the main FA bytes held_rest counts: pool_cap)
            self.ends[x.run] = x.a
            gone = [x.run.snaps[q] for q in x.run.snap_q if q > x.a and x.run.snaps[q] not in self.dropped]
        for sn in gone:
            self.dropped.add(sn)
            if not sn.secondary:
                self.nsnap += 1
                self.sup += sn in d.sup_snaps and sn not in self.unsup
                # (its predecessor is superseded no more once no successor is left: Directory._drop_snap)
                p = self.pred(sn)
                if p is not None and p in d.sup_snaps and p not in self.unsup and not self.has_succ(p):
                    self.unsup.add(p)
                    self.sup += 1
                if sn.loc is t:
                    for name, b in sn.nbytes.items():
                        fr[t.lc_pool[name]] += b


class CtxHold:
    """A mixin of ``Directory``: with ctx_hold a unit a location holds alone goes, with no copy, when it is worth less
    than what its cheapest full target would lose to take it (``_cheaper_here``, in ``Directory._make_room``), and the
    ctx GPU's pool units are offered to its process on the same comparison (``_hold_losses``)."""

    _room_prune = True  # (_room_choose skips dry runs a lower bound rules out; off in tests: the same choice)
    _room_dry_max = ROOM_DRY_MAX  # (a dry run's window; smaller in tests, so that needs pass it)

    def _hold_losses(self, st, need):
        """ctx_hold: what st's cheapest demotion target would lose to take up to `need` bytes from st (`_losses`); None
        when it has nothing to drop or st has no target."""
        ts = self._targets.get(st) or ()
        if not ts:
            return None
        t0 = min(ts, key=lambda x: (self.path_cost(st, x), -x.free()[0]))
        losses = self._losses(t0, self.now, need)
        return losses if losses[0] else None

    def _cheaper_here(self, st, t0, now, keep, nbytes):
        """The unit held at st alone (that `keep` accepts) to drop instead of making room for `nbytes` at full target
        t0: st's first such drop candidate when it comes before the candidate t0 would have to reach to free that much
        (the same drop order every drop follows), else None (also when t0 has nothing to drop)."""
        pools = set(st.cap)

        def whole(x):  # (a unit with bytes elsewhere too would cost them as well: only one held here entirely)
            return (keep is None or keep(x)) and self._pool_bytes(x, st, pools) >= x.nbytes

        here = self._global_cands(now, {st}, whole)
        if not here:
            return None
        losses = self._losses(t0, now, nbytes)
        return here[0] if losses[0] and self._worth_less(here[0], nbytes, losses) else None

    def _losses(self, t, now, need):
        """t's drop candidates in drop order and the bytes at t freed up to each (cumulative): what making room for
        `need` bytes at t loses. The scan of t's lists widens (twice the candidates per list each time) until its
        candidates reach `need` -- a target's first ones may be many small superseded snapshots -- or the lists end,
        or it would examine more than LOSS_SCAN of them: then the list stops short of `need`."""
        pools = set(t.cap)
        k = self.pc.victim_scan
        while True:
            cands = self._global_cands(now, {t}, scan=k, n=LOSS_SCAN)
            cum, n = [], 0.0
            for x in cands:
                n += self._pool_bytes(x, t, pools)
                cum.append(n)
            if n >= need or k >= max(len(t.runs), len(t.snaps)) or 4 * k > LOSS_SCAN:
                return cands, cum
            k *= 2

    def _worth_less(self, u, nbytes, losses):
        """Unit u comes before the candidate a target reaches to free `nbytes` (its last listed one when the list
        does not reach that far): dropping u loses less than making room for it there."""
        cands, cum = losses
        x = cands[min(bisect.bisect_left(cum, nbytes), len(cands) - 1)]
        if u.kind != "snap" and x.kind != "snap" and u.run is x.run:
            return True  # (the same tail: what the target would lose anyway)
        return self._order([u, x])[0] is u

    def _room_for(self, st, u, ts, out, here=False, keep=None, hard=False):
        """evict_global: room for unit u at st, which no target `ts` takes now. The room goes to the target whose room
        costs the coldest units: per target that could take u once its at-rest units are gone (_room_bounds), the drop
        loop (_room_walk, over st and that target, in the one drop order) runs dry, on an overlay (DryRoom); its price
        is the order key of the warmest unit it drops. Then the same loop drops for real at the cheapest target only,
        and must end where its dry run did. st's own unit coming before any target is ready means u is worth less
        than any target's room. Returns (outcome, x):
          ("take", t): t takes u now.
          ("here", g): a unit at st comes first (u's own or a colder one; that `keep` accepts): the caller drops it.
            Also when no target could take u even empty, and (`hard`, a shortfall the engine cannot wait out, with no
            copy st may let go of on its own) when only leases, moves or planned landings hold the targets.
          ("wait", None): u stays and is tried again: the budget ran out (_room_budget), or what holds the targets
            ends on its own (leases, moves, planned landings).
          ("none", None): nothing to drop; or, without `here` (a spill: u is never dropped), a unit at st first."""
        now, ever, held = [], False, {}
        for t in ts:
            e, n, held[t] = self._room_bounds(t, st, u)
            ever |= e
            if n:
                now.append(t)
        hx = hard and here and not st.offer_runs and not st.secondary_total()
        if not now and ever and not hx:
            self.counters["room_wait_held"] += 1
            return "wait", None
        k = self.pc.victim_scan * 4 if self.pc.kind == "oracle" else self.pc.victim_sample
        self._fixed_sample = self._sample(k) if k else None  # (dry and real runs see the same sample)
        try:
            return self._room_choose(st, u, ts, now, held, out, here, keep, hx)
        finally:
            self._fixed_sample = None

    def _room_choose(self, st, u, ts, now, held, out, here, keep, hx):
        key = self._order_key()
        if not self._room_budget():  # (no drop is left to this call: no dry run either)
            self.counters["room_wait_budget"] += 1
            return "wait", None
        for _ in range(3):  # (a real run that does not end as its dry run did: once more from the new state)
            best, dry, plan, capped = None, set(), {}, []
            if now:
                # each target's first candidate bounds its price from below: a target whose bound is above the best
                # price so far is not run (the choice is the same); one target is run too (it may end at st's unit)
                lo = {t: self._room_first(t, u, st) for t in now}
                for t in sorted((x for x in now if lo[x] is not None), key=lambda x: (key(lo[x]), now.index(x))):
                    if self._room_prune and best is not None and key(lo[t]) > best[0]:
                        continue
                    r, seq, _, _ = self._room_walk(st, u, t, keep, DryRoom())
                    dry.add(r)
                    if r == "budget":
                        capped.append(t)
                    if r == "take":
                        plan[t] = seq
                        p = max(key(x) for x in seq)
                        if best is None or p < best[0] or p == best[0] and now.index(t) < now.index(best[1]):
                            best = (p, t)
                if capped:
                    # (a target whose dry run passed its window: the static check, over all its units, decides whether
                    # it takes u before st's unit comes, and at what price; its plan runs in batches like any other)
                    g0 = self._room_here_first(st, keep)
                    for t in capped:
                        r, p, lst = self._room_static(st, u, t, g0, keep)
                        dry.add(r)
                        if r != "take":
                            self.counters["room_static_no"] += 1
                        elif best is None or p < best[0] or p == best[0] and now.index(t) < now.index(best[1]):
                            best, plan[t] = (p, t), lst
                if best is None and "here" not in dry and not hx:
                    self.counters["room_wait_held"] += 1  # (what is left at the targets is busy: it ends on its own)
                    return "wait", None
                t = best[1] if best is not None else None
            else:
                t = None
            r, seq, g, nb = (self._room_replay(st, u, t, keep, plan[t], out) if best is not None else
                             self._room_walk(st, u, t, keep, LIVE, out))
            if r == "take":
                self.counters["room_take"] += 1
                return "take", t
            if r == "budget":  # (the drops so far are the chosen target's progress, not waste)
                self.counters["room_wait_budget"] += 1
                return "wait", None
            self._room_waste(t, seq, nb)  # (a real run that dropped at t without t taking u)
            if r == "gone":
                return "none", None
            if r == "here" and (best is None or not seq):
                if here and not hx and any(self._room_soon(x, st, g, held[x]) or self._room_held(st, u, x, keep, held[x])
                                           for x in ts):
                    # (a target takes the unit once what readers, moves and landings hold there ends: it waits)
                    self.counters["room_wait_held"] += 1
                    return "wait", None
                if not here:
                    self.counters["room_stay"] += 1
                    return "none", None
                self.counters["room_here"] += 1
                return "here", g
            if r == "none" and best is None:
                if t is not None and not hx:
                    self.counters["room_wait_held"] += 1  # (what is left there is busy: it ends on its own)
                    return "wait", None
                return "none", None
            self.counters["room_rerun"] += 1  # (the chosen target's real run ended unlike its dry run)
            now = [x for x in now if self._room_bounds(x, st, u)[1]]
        self.counters["room_wait_budget"] += 1
        return "wait", None

    def _room_replay(self, st, u, t, keep, plan, out):
        """The real run of the chosen target t: its dry run's drops (`plan`) made in order, each unit read again from
        the directory as it is; from the first that reads otherwise, the real drop loop (_room_walk) goes on."""
        pt, rel, seq, nb = self._unit_pools_at(t, u, st), {t}, [], 0.0
        for x in plan:
            if not self._room_budget():
                return "budget", seq, None, nb
            y = (self._snap_unit(x.snap, self.now, rel) if x.kind == "snap" else
                 self._tail_unit(x.run, self.now, rel) if x.run.end > x.a else None)
            if y is None or (y.kind, y.a, y.nbytes, y.v, y.age) != (x.kind, x.a, x.nbytes, x.v, x.age):
                break
            seq.append(y)
            nb += self._pool_bytes(y, t, pt)
            out += self._room_act(self._drop_unit(y, "capacity"))
            if not self._valid(u, st):
                return "gone", seq, None, nb
        else:
            if self._room(t, st, u.nbytes, self._unit_pools(t, u, st), self.pc.strict_room):
                return "take", seq, None, nb
        r, more, g, nb2 = self._room_walk(st, u, t, keep, LIVE, out)
        return r, seq + more, g, nb + nb2

    def _room_held(self, st, u, t, keep, held):
        """Would target t take unit u, by drops colder than st's, once what `held` counts there and its moves out
        end (a dry run that counts those bytes as freed)?"""
        if not held:
            return False
        freed = {p: held[p] + t.outgoing for p in t.cap}
        freed[None] = sum(held[p] for p, _ in t.fa_pools)
        return self._room_walk(st, u, t, keep, DryRoom(freed))[0] == "take"

    def _room_waste(self, t, seq, nb):
        """Counters of what a real run dropped at target t without t taking the unit: room_waste_bytes /
        room_waste_drops and room_waste_bytes@<target>."""
        if seq:
            c = self.counters
            c["room_waste_bytes"] += nb
            c["room_waste_drops"] += len(seq)
            c["room_waste_bytes@" + t.loc.name] += nb

    def _room_here_first(self, st, keep):
        """st's first drop candidate in the room walk (that `keep` accepts), None without one."""
        pools = set(st.cap)
        c = self._global_cands(self.now, {st}, lambda x: self._pool_bytes(x, st, pools) > 0 and (
            keep is None or keep(x)), n=1)
        return c[0] if c else None

    def _room_static(self, st, u, t, g0, keep):
        """Target t past its dry window: its units dropped on paper (a DryRoom), coldest first from all of them (no
        scan limit), until t takes u, each colder than st's first (`g0`). Each unit is read again from the
        overlay when its turn comes (an earlier drop may change its form or key: it then waits for its new key), and a
        drop's run and the run it branches from are read again (what the drop uncovers joins); st's first is read again
        as the walk does it (none, or of those runs). Returns ("take", price: the warmest key dropped, the units), ("here", None, None): t takes u only
        with units no colder than st's, or ("none", None, None): not even with all of them (the rest is held)."""
        pt, key, view = self._unit_pools_at(t, u, st), self._order_key(), DryRoom()
        pools, rel, ok = self._unit_pools(t, u, st), {t}, (lambda x: self._pool_bytes(x, t, pt) > 0)
        ps = set(st.cap)
        ok_st = (lambda x: self._pool_bytes(x, st, ps) > 0 and (keep is None or keep(x)))
        k0 = key(g0) if g0 is not None else None
        n = len(t.runs) + len(t.snaps) + 1
        heap, seq, seen, p = [], [], 0, None

        def push(x):
            nonlocal seen
            seen += 1
            heapq.heappush(heap, (key(x), seen, x))
        for x in self._global_cands(self.now, rel, ok, scan=n, n=n):
            push(x)
        self._view = view
        try:
            while heap:
                k, _, x = heapq.heappop(heap)
                y = (self._snap_unit(x.snap, self.now, rel) if x.kind == "snap" else
                     self._tail_unit(x.run, self.now, rel) if view.end(x.run) > x.a else None)
                if y is None:
                    continue
                if (y.kind, y.a, y.nbytes) != (x.kind, x.a, x.nbytes) or key(y) != k:
                    if ok(y):
                        push(y)
                    continue
                if k0 is not None and k >= k0:
                    return "here", None, None
                seq.append(x)
                p = k if p is None or k > p else p
                view.drop(x, t, self)
                if self._room(t, st, u.nbytes, pools, self.pc.strict_room, view.freed):
                    self.counters["room_static_take"] += 1
                    return "take", p, seq
                r = _run_of(x)
                for run in (r, r.parent):
                    if run is not None and view.end(run) > run.pos0:
                        y = self._tail_unit(run, self.now, rel)
                        if y is not None and ok(y):
                            push(y)
                if g0 is None or _run_of(g0) in (r, r.parent):
                    c = self._global_cands(self.now, {st}, ok_st, n=1)
                    g0 = c[0] if c else None
                    k0 = key(g0) if g0 is not None else None
        finally:
            self._view = LIVE
        return "none", None, None

    def _room_first(self, t, u, st):
        """Target t's first drop candidate for unit u (a unit that frees bytes there in the pools u's bytes go to)."""
        p = self._unit_pools_at(t, u, st)
        c = self._global_cands(self.now, {t}, lambda x: self._pool_bytes(x, t, p) > 0, n=1)
        return c[0] if c else None

    def _room_walk(self, st, u, t, keep, view, out=None):
        """The drop loop of _room_for over st and target t (None: st alone): each place's first candidate in its own
        drop order (st's: that `keep` accepts; t's: that frees bytes in the pools u's bytes go to), the colder of the
        two dropped, until t takes u or st's comes first. `view`: LIVE (real drops into `out`, counted against the
        budget) or a DryRoom (the drops only recorded; _tail_unit / _snap_unit read it, room is checked with what
        it freed). Returns (outcome, the units dropped at t, st's unit when it came first, the bytes they free at t in
        u's pools); outcome "take", "here", "none" (nothing left), "budget", "gone" (a real drop took u)."""
        pools = set(st.cap)
        pt = self._unit_pools_at(t, u, st) if t is not None else None
        here_ok = (lambda x: self._pool_bytes(x, st, pools) > 0) if keep is None else (
            lambda x: self._pool_bytes(x, st, pools) > 0 and keep(x))
        gens = [(st, here_ok)] + ([(t, lambda x: self._pool_bytes(x, t, pt) > 0)] if t is not None else [])
        key, first, seq, nb = self._order_key(), {}, [], 0.0
        dry = view.dry
        # (a dry run makes no drop: it sees the whole need, up to ROOM_DRY_MAX drops, whatever the budgets left; the
        # real drops past a budget go on in the next calls and ticks)
        left = self._room_dry_max if dry else None
        self._view = view
        try:
            while True:
                if (len(seq) >= left) if dry else not self._room_budget():
                    return "budget", seq, None, nb
                for loc, ok in gens:
                    if loc not in first:
                        c = self._global_cands(self.now, {loc}, ok, n=1)
                        first[loc] = c[0] if c else None
                c = [x for x in first.values() if x is not None]
                if not c:
                    return "none", seq, None, nb
                g = min(c, key=key)
                if self._pool_bytes(g, st, pools) > 0:
                    return "here", seq, g, nb
                seq.append(g)
                nb += self._pool_bytes(g, t, pt)
                # (a drop changes the units of its own run wherever they rest, a snapshot elsewhere than its tail
                # too, and the tail of the run it branches from, which may become a unit only now: those places, and
                # those that had none, read their first unit afresh)
                r = _run_of(g)
                for loc in [x for x, f in first.items() if f is None or _run_of(f) in (r, r.parent)]:
                    del first[loc]
                if dry:
                    view.drop(g, t, self)
                    if self._room(t, st, u.nbytes, self._unit_pools(t, u, st), self.pc.strict_room, view.freed):
                        return "take", seq, None, nb
                    continue
                out += self._room_act(self._drop_unit(g, "capacity"))
                if not self._valid(u, st):
                    return "gone", seq, None, nb
                if self._room(t, st, u.nbytes, self._unit_pools(t, u, st), self.pc.strict_room):
                    return "take", seq, None, nb
        finally:
            self._view = LIVE

    @staticmethod
    def _cached_cut(t, src):
        """{pool: bytes} of t's free bytes a unit from src cannot use: a host's unit evicts no cached prefix of the
        engine (Directory.report_free). _room and _fits, so _room_soon and _room_bounds too, read room by it."""
        return t.cached if src.loc.kind == HOST else {}

    @staticmethod
    def _room(t, src, nbytes, pools=None, strict=False, freed=None):
        """Can target t take nbytes of at-rest units from src (by a move or a flip)? `pools` ({pool: bytes},
        ctx_pool_room): check each pool the bytes go to instead of the tightest one. `strict` (strict_room): t's outgoing moves are
        bound to the capacity: its outgoing moves count against the watermark margin but never as capacity before
        they complete. `freed` ({pool: bytes}, and None: the FA main bytes): could it once those bytes are dropped."""
        if t.pool_cap and src.loc.role != CTX and t.held_rest() - (freed or {}).get(None, 0.0) + nbytes > t.pool_cap:
            return False  # (ctx_pool_cap: a ctx GPU's residency cap on units from another tier)
        cut = CtxHold._cached_cut(t, src)
        if freed is None and not cut:
            rows = ((*t.pool_free(p), b) for p, b in pools.items() if b) if pools else ((*t.free(), nbytes),)
        else:
            freed = freed or {}
            fc = {p: (f + freed.get(p, 0.0) - cut.get(p, 0.0), c) for p in t.cap for f, c in (t.pool_free(p),)}
            rows = ([(*fc[p], b) for p, b in pools.items() if b] if pools else
                    [(*min(fc.values(), key=lambda x: x[0] / x[1] if x[1] else float("inf")), nbytes)])
        for f, c, nb in rows:
            if f + t.outgoing - nb < t.low_free(c) or (strict and f - nb < 0):
                return False
            # host -> host: only into a host that stays above its high watermark (and counts no room from its own
            # outgoing moves): two full hosts must not trade units back and forth. Same for a ctx GPU taking units
            # from another tier (ctx pool): it keeps an extra reserve, so host <-> ctx do not trade units either.
            if src.loc.kind == HOST and t.loc.kind == HOST and (f - nb < t.high_free(c) or t.outgoing > 0):
                return False
            if t.accept_reserve and src.loc.role != CTX and (
                    f - nb < t.high_free(c) + t.accept_reserve * c or t.outgoing > 0):
                return False
        return True

    def _room_act(self, acts):
        """evict_global: one action of making room (a unit dropped or moved, its Drop / Move list `acts`) charged to
        this call's and this tick's budget (_room_budget); the decode-end spill's moves are not room and not
        charged."""
        if self.pc.evict_global:
            self._ops += 1
            self._tick_ops += 1
        return acts

    def _room_budget(self):
        """evict_global: drops and moves left to make room in this public call (max_moves_per_call, shared by all its
        units) and this tick (room_ops_per_tick); past them a unit waits for the next call."""
        return self._ops < self.pc.max_moves_per_call and self._tick_ops < self.pc.room_ops_per_tick

    def _room_bounds(self, t, st, u):
        """Could target t take unit u from st once all its at-rest units were dropped: ever (only its capacity, the
        engine's external bytes and the copies requests pin stay), and now (also what readers lease, the moves into it,
        its planned landings, and, host -> host, its moves out until they complete); and those bytes by pool (what
        ends on its own). No drop is simulated."""
        pin = t.pinned_main / max(sum(b for _, b in t.fa_pools), 1)
        mine = self._unit_pools_at(t, u, st)  # (only units that free bytes in these are dropped for u: the rest stay)
        fe = {p: c - t.external[p] if p in mine else t.pool_free(p)[0] + t.outgoing for p, c in t.cap.items()}
        for p, b in t.fa_pools:
            fe[p] -= pin * b if p in mine else 0.0
        held = self._held_at(t)
        lease_fa = sum(held[p] for p, _ in t.fa_pools)
        fn = {p: f - held[p] - (t.outgoing if self.pc.strict_room else 0.0) for p, f in fe.items()}
        pools = self._unit_pools(t, u, st)
        return (self._fits(t, st, u.nbytes, pools, fe, 0.0, False),
                self._fits(t, st, u.nbytes, pools, fn, lease_fa, True), held)

    def _held_at(self, t):
        """The bytes at target t (by pool) that only what ends on its own holds, each physical byte once: the copies
        readers lease (blocks, LocState.lease_blocks; the pinned main ones are not at rest at all), the leased
        snapshots, the moves into t and its planned landings."""
        held = collections.Counter()
        for p, x in t.fa_pools:
            held[p] += t.lease_blocks * x
        for sn in itertools.chain(t.snaps, self._dead_snaps):  # (drop_failed_snap's, held until their reads end)
            if sn.leases and sn.loc is t:
                for name, n in sn.nbytes.items():
                    held[t.lc_pool[name]] += n
        for mv in self.moves.values():
            if mv.dst is t.loc:
                if mv.kind == "fa":
                    for p, x in t.fa_pools:
                        held[p] += (mv.b - mv.a) * x
                elif mv.snap is not None:
                    for name, n in mv.snap.nbytes.items():
                        held[t.lc_pool[name]] += n
        if t.planned_on:
            for p in t.cap:
                held[p] += min(t.planned[p], t.demand[p])
        return held

    def _unit_pools_at(self, t, u, st):
        """The pools of target t unit u's bytes go to."""
        pools = self._unit_pools(t, u, st)
        if pools:
            return {p for p, b in pools.items() if b}
        if u.kind == "snap":
            return {t.lc_pool[name] for name in u.snap.nbytes}
        return {p for p, _ in t.fa_pools}

    def _room_soon(self, t, st, u, held):
        """Target t takes unit u, with no more drops, once what `held` counts there (_room_bounds) and its moves out
        end."""
        free = {p: t.pool_free(p)[0] + held[p] + t.outgoing for p in t.cap}
        return self._fits(t, st, u.nbytes, self._unit_pools(t, u, st), free,
                          t.held_rest() - sum(held[p] for p, _ in t.fa_pools), False)

    @staticmethod
    def _fits(t, src, nbytes, pools, free, held, now):
        """_room's rules against `free` ({pool: bytes}) and `held` (bytes held for the pool alone) instead of t's
        current ones; `now`: t's moves out not done yet keep a host from taking units from another host."""
        if t.pool_cap and src.loc.role != CTX and held + nbytes > t.pool_cap:
            return False
        cut = CtxHold._cached_cut(t, src)
        fc = {p: (free[p] - cut.get(p, 0.0), c) for p, c in t.cap.items()}
        rows = ([(*fc[p], b) for p, b in pools.items() if b] if pools else
                [(*min(fc.values(), key=lambda x: x[0] / x[1] if x[1] else float("inf")), nbytes)])
        busy = now and t.outgoing > 0
        for f, c, nb in rows:
            if f - nb < t.low_free(c):
                return False
            if src.loc.kind == HOST and t.loc.kind == HOST and (f - nb < t.high_free(c) or busy):
                return False
            if t.accept_reserve and src.loc.role != CTX and (f - nb < t.high_free(c) + t.accept_reserve * c or busy):
                return False
        return True
