"""Move, eviction and private-copy paths selected once for a prefill HBM tier.

The tier's extra counters and bookkeeping live here so the ordinary Directory paths run unchanged when off.
"""
from __future__ import annotations

import collections

from .config import CTX, GPU, HOST
from .ctxhold import CtxHold
from .directory import Directory
from .evicthint import GHOSTS
from .types import Drop, Move


SHORT_S = 80.0  # stats only: a short gap since the chain was last used


class TierPolicy:
    """Tier-only overrides for the directory's request and maintenance operations."""

    def complete(self, move, now=None, slots=None):
        """The mover finished `move` (bytes at the destination are complete). Loads need no completion. `slots`: the
        destination's slots (FA: one per block of [move.a, move.b); snapshot: the snapshot's), kept on the new copy."""
        self.calls["complete"] += 1
        if now is not None:
            self.now = now
        drops = []
        if move.reason == "load" or move.done:
            return drops
        if move.id in self._tier_pending:
            return self._tier_complete(move, slots)
        if move.reason == "stage":
            return self._stage_complete(move, slots)
        move.done = True
        self.moves.pop(move.id, None)
        src, dst = self.ls[move.src], self.ls[move.dst]
        self._end_outgoing(src, move)
        if move.kind == "fa":
            r, a, b = move.run, move.a, move.b
            self._unregister(move)
            dst.landed_fa(b - a)
            self._range_add(r, a, b, src, "moving", -1)
            # the main copy moves where the source copy is still the idle main copy; a follower's lease keeps it from
            # being idle, so the main copy moves under it and the follower is handed over to the new copy below
            ok = [c for c in r.ext if c.loc is src and c.main and c.a >= a and c.b <= b and not c.pins
                  and not c.moving]
            moved = 0
            if ok and (dst.offer_runs or dst.secondary_runs):
                self._unoffer(r, a, b, dst, drops)  # (the moved pages replace a copy offered there meanwhile)
            for c in ok:
                n = c.b - c.a
                self._set_main(r, c.a, c.b, dst, 0, drops, "moved", slots=None if slots is None else (a, slots))
                moved += n
            if moved < b - a:
                self.counters["move_stale_blocks"] += (b - a) - moved
            if move.reason == "spill" and moved and self._respill:
                self._respill_settled(move, moved)
            if moved and src.working is not None:
                src.left_fa(src.fa_bytes(moved))
            if dst.tier:
                self._tier_landed(move, dst)
            for lease, _, fa_, fb in move.followers:
                if lease.released:
                    continue
                for c in [c for c in r.ext if c.loc is dst and c.main and c.a < min(fb, b) and c.b > max(fa_, a)]:
                    x, y = max(c.a, fa_, a), min(c.b, fb, b)
                    self._range_add(r, x, y, dst, "leases", 1)
                    lease.ranges.append((r, x, y, dst))
            move.followers = []
            self._reap(r, a, b, drops, "moved")
            self._merge(r)
        else:
            sn = move.snap
            dst.add_bytes(sn.nbytes, -1)
            sn.moving -= 1
            self._cmark.add(sn.run)
            if sn.run.snaps.get(sn.q) is sn and sn.loc is src and not sn.leases:
                old = sn.slots
                self._snap_relocate(sn, dst)
                sn.slots = slots
                drops.append(Drop(src.loc, "snap", sn.total, "moved", q=sn.q, slots=old, run=sn.run))
            else:
                self.counters["move_stale_snaps"] += 1
        self.version += 1
        return self._settle(drops)


    def drop_local(self, location, slots, now=None):
        """The process at `location` dropped these slots of offered copies on its own (its engine needed the pages):
        the directory forgets them, as a lost part of the location (`drop_location`): an offered main copy cuts its
        chain there. Slots of copies that are not offered are ignored. Returns the orders: what dies with a cut, here
        and elsewhere, incl. its snapshots; the reported slots are left out of every drop here."""
        lost = {int(x) for x in slots}
        out = []
        for o in self.drop_offered(location, lambda c: [int(v) in lost for v in c.slots] if c.slots is not None
                                   else False, now, self._tier_runs(location, lost)):
            if isinstance(o, Drop) and o.loc is location and o.kind == "fa" and o.slots is not None:  # (a Move passes)
                keep = [int(v) for v in o.slots if int(v) not in lost]
                if not keep:
                    continue
                if len(keep) < len(o.slots):  # (a cut copy: the pages the process still holds go back to it)
                    o = Drop(o.loc, "fa", self.ls[location].fa_bytes(len(keep)), o.reason, o.a, o.b, slots=keep,
                             run=o.run)
            out.append(o)
        return out


    def drop_offered(self, location, which, now=None, runs=None):
        """`drop_local` by copy: `which(copy)` -> True, False or a bool per block of an offered copy at `location`
        (`runs`: the runs of those copies; None: every run offered there)."""
        self.calls["drop_local"] += 1
        st = self.ls[location]
        runs = list(st.offer_runs) + [r for r in st.secondary_runs if r not in st.offer_runs] if runs is None else runs

        def lost(c):
            if not hasattr(c, "main") or not c.offered:
                return False
            m = which(c)
            if m is True or m is False or m is None:
                return bool(m)
            return m if any(m) else False

        nb0 = st.held_rest()
        if self._mx is not None:
            for r in runs:
                for c in r.ext:
                    m = lost(c) if c.loc is st else False
                    if m is False:
                        continue
                    a = c.a if m is True else c.a + m.index(True)
                    n = (c.b - c.a) if m is True else sum(1 for v in m if v)
                    self._mx.drop_local(st, r, a, n, self.now - r.last_use)
        orders, _, _ = self.drop_location(location, lost, now, runs=runs, reason="local")
        self.counters["local_drop_bytes"] += max(0.0, nb0 - st.held_rest())
        return orders


    def report_free(self, location, free_bytes, shortfall=0.0, now=None, cached=None):
        """Engine report of free bytes (and an admission shortfall). Below the low watermark the location demotes
        its lowest-value at-rest units until it is back at the high watermark. `cached` ({pool: bytes}, if reads_cached):
        the engine's cached prefixes among the free bytes, no room for a host's unit (_room). Returns [Move | Drop]."""
        self.calls["report_free"] += 1
        if now is not None:
            self.now = now
        st = self.ls[location]
        st.set_free(free_bytes)
        if self.reads_cached:
            st.cached = dict(cached or {})
        if st.planned_on:
            st.set_demand(shortfall)
        p, f, c = st.tight()
        hard = shortfall > 0 or f < 0  # (the engine lacks pages now: a claim, or more in use than the pool holds)
        if st.planned_on:  # (the shortfall below holds the planned landings the demand reaches)
            f += min(st.planned[p], st.demand[p])
        need, out = st.room_due(f, c, shortfall), []
        if need is not None and not st.tier:  # (a tier location's process makes its own room: ctxtier.py)
            out = self._own_room(st, need, p, hard)
        if self._gen_capped(st) or st.pool_cap:
            out += self._rest_cap(st)
        return self._settle(out)


    def tick(self, now):
        """Background step: the reuse predictor's census, lease expiry, then per location the watermarks (a host's
        tier drain) and the gen rest cap. Returns [Move | Drop]."""
        self.calls["tick"] += 1
        self.now, self._tick_ops = now, 0
        if self._mx is not None:
            self._mx.tick(now)
        out = []
        self._learn_tick(now)  # (the reuse predictor's census; evict_value's episodes and table: evictvalue.py)
        if self.pc.lease_timeout_s is not None:
            for lease in [l for l in self.leases.values() if now - l.t > self.pc.lease_timeout_s]:
                self.counters["lease_expired"] += 1
                out += self.release(lease)
        if self.pc.move_stale_s is not None:
            gone = []
            for mv in self.moves.values():  # (in the order they were planned)
                if now - mv.t0 <= self.pc.move_stale_s:
                    break
                if mv.id in self._tier_pending:
                    gone.append(mv)
                    continue
                if not mv.stale:
                    # its bytes no longer count as free at its source (a later complete / abort subtracts nothing)
                    mv.stale = True
                    st = self.ls[mv.src]
                    st.out(-mv.nbytes * (mv.reason != "stage"), self._apart(self.ls[mv.dst]))
                    self.counters["move_stale"] += 1
                    self.counters["move_stale_bytes"] += mv.nbytes
                    if self.pc.move_deadline_s > 0 and mv.reason != "load":
                        gone.append(mv)  # (move_deadline_s: it stops pinning its source)
            for mv in gone:  # (as abort: the source stays the main copy; the service frees the destination on DONE)
                self.counters["move_stale_released"] += 1
                self._give_up_move(mv, out, "stale")
                if mv.kind == "fa" and not mv.src.readable:
                    self._queue_respill(mv.run, self.ls[mv.src])
            self.version += 1 if gone else 0
        if self.grants:
            out += self._end_grants(now)  # (prefix streaming: grants past their deadline, or whose lease ran out)
        if self._respill:
            self._respill_wake()  # (room gained by a call that does not settle: set_capacity)
            out += self._respill_unreadable()
        for st in self.states:
            p, f, c = st.tight()
            hard, need = f < 0, st.room_due(f, c)
            if c and need is not None and not st.tier:
                out += self._own_room(st, need, p, hard)
            if self._gen_capped(st) or st.pool_cap:
                out += self._rest_cap(st)
        return self._settle(out)


    def _remove_copy(self, run, c, drops, reason):
        self._cmark.add(run)
        self._pin_main(c, -1)
        run.ext.remove(c)
        st = c.loc
        if c.offered and st.tier:
            self._tier_forget(run, c)
        if c.secondary:
            st.add_secondary_fa(c.b - c.a, -1)
            self._secondary_delta(run, st, -(c.b - c.a))
        else:
            st.add_fa(c.b - c.a, -1)
        if c.main:
            self._main_delta(run, st, -(c.b - c.a))
        nb = st.fa_bytes(c.b - c.a)
        drops.append(Drop(st.loc, "fa", nb, reason, c.a, c.b, slots=c.slots, run=run))
        self.counters[f"drop_{reason}_bytes"] += nb


    def _drop_tail(self, run, u0, reason, drops):
        """Drop FA [u0, end) of `run` (all copies; none may be busy) and its snapshots beyond u0."""
        for q in [q for q in run.snap_q if q > u0]:
            self._drop_snap(run.snaps[q], reason, drops)
        self._split(run, u0)
        for c in [c for c in run.ext if c.a >= u0]:
            self._remove_copy(run, c, drops, reason)
        gone = run.keys[u0 - run.pos0:]
        collections.deque(map(self.index.__delitem__, gone), maxlen=0)
        del run.keys[u0 - run.pos0:]
        self._cmark.add(run)
        self.counters["fa_blocks_dropped"] += len(gone)
        if self._hint:
            self._hint_dropped(run, gone, reason)
        if self._es is not None:
            self._es_dropped(run, u0, gone)
        if not run.keys:
            self.lru_runs.pop(run, None)
            for st in list(run.locs):
                st.runs.pop(run, None)
            run.locs.clear()
            if run.parent is not None:
                run.parent.children.remove(run)
                self._cmark.add(run.parent)
        self.version += 1


    def _end_outgoing(self, src, mv):
        """Move `mv` out of `src` ended (complete or given up): its bytes stop counting as free there, unless they
        already did (stale)."""
        if mv.stale:
            self.counters["move_stale_ended"] += 1
        else:
            src.out(-mv.nbytes, self._apart(self.ls[mv.dst]))


    def _plan_moves(self, u, st, t, reason):
        if self._mx is not None:
            self._mx.plan_moves(u, st, t, reason)
        moves = []
        self._cmark.add(u.run if u.kind == "copies" else u.snap.run)
        if u.kind == "copies":
            for c in u.copies:
                n = c.b - c.a
                nb = st.fa_bytes(n)
                c.moving += 1
                st.out(nb, self._apart(t))
                t.reserve_fa(n, at=self.now)
                mv = Move(st.loc, t.loc, "fa", nb, reason, run=u.run, a=c.a, b=c.b, id=next(self._ids), t0=self.now)
                self.moves[mv.id] = mv
                self.moves_by_run.setdefault(u.run, []).append(mv)
                moves.append(mv)
        else:
            sn = u.snap
            sn.moving += 1
            st.outgoing += sn.total
            t.add_bytes(sn.nbytes)
            mv = Move(st.loc, t.loc, "snap", sn.total, reason, snap=sn, id=next(self._ids), t0=self.now)
            self.moves[mv.id] = mv
            moves.append(mv)
        self.version += 1
        return moves


    def _drop_unit(self, u, reason):
        moves = self._tier_instead(u) if reason == "capacity" and u.kind == "tail" else []
        drops = Directory._drop_unit(self, u, reason)
        return drops + moves

    def _targets_for(self, st, u):
        return self._tier_targets(st, u, Directory._targets_for(self, st, u))

    @staticmethod
    def _room(t, src, nbytes, pools=None, strict=False, freed=None):
        if t.tier:
            return True  # targets enter the tier only while _tier_targets found room
        return CtxHold._room(t, src, nbytes, pools, strict, freed)

    def _private(self, st):
        """ctx_private_copies: st is a ctx GPU, whose cache is its engine's own; so is a tier location (ctxtier.py)."""
        return st.tier or self.pc.ctx_private_copies and st.loc.kind == GPU and st.loc.role == CTX


    def _private_end(self, rq):
        """Request rq ended on its private ctx GPU (no gen took its main copy over): its main copies there that nothing
        else holds are no working copy any more, and what the engine keeps of them is its own cache, which no lookup
        reads (the prefill's HBM layer is only its tier). Where another live request holds a working copy of such a
        block elsewhere, that copy becomes the main one; the rest the directory forgets as it forgets lost pages
        (drop_location: handed over to a surviving copy, else the chain cut there). No FA drop goes to a whole-head
        ctx engine, whose pages they are; an attention-TP ctx instance (``device`` None) gets them: its members keep
        what they published until the directory drops it. Returns the other orders."""
        st, mine, out, left = rq.loc, {}, [], {}
        for r, a, b, s in rq.pins:
            if s is st:
                mine.setdefault(r, []).append((a, b))
        for r, spans in mine.items():
            here = [(max(a, c.a), min(b, c.b)) for c in r.ext if c.loc is st and c.main and not c.busy()
                    and not (c.offered and st.tier) for a, b in spans if max(a, c.a) < min(b, c.b)]  # (parked: kept)
            while here:
                x, y = here.pop()
                o = min((o for o in r.ext if o.pins and o.loc is not st and o.a < y and o.b > x),
                        key=lambda o: (o.a, o.loc.loc.id), default=None)
                if o is None:
                    left.setdefault(r, []).append((x, y))
                    continue
                u, v = max(o.a, x), min(o.b, y)
                self._set_main(r, u, v, o.loc, 0, out, "private_end")
                here += [(x, u)] * (x < u) + [(v, y)] * (v < y)
        gone = {id(c): m for r, spans in left.items() for c in r.ext if c.loc is st and c.main
                for m in [[any(a <= i < b for a, b in spans) for i in range(c.a, c.b)]] if any(m)}
        if gone:
            out += self.drop_location(st.loc, lambda x: gone.get(id(x)), runs=list(left), reason="private_end")[0]
        own = st.loc.device is not None
        return [o for o in out if not (own and isinstance(o, Drop) and o.kind == "fa" and o.loc is st.loc)]


    def _hint_back(self, run, ghost, rq):
        """A session came back to a chain whose tail was dropped (`ghost`: its last use, long_idle, single, why it was
        dropped and its bytes; ghost_back_<why>[_bytes], and ghost_back_short_<why>[_bytes] when the request `rq`
        that came back acquired within SHORT_S of that last use)."""
        t, long_idle, single, why, nb = ghost
        run.long_idle = max(run.long_idle, long_idle) + (self.now - t >= self.pc.cap_seen_frac * self.pc.max_idle_s)
        self.counters["hint_back_single" if single else "hint_back"] += 1
        self.counters["ghost_back_" + why] += 1
        self.counters["ghost_back_" + why + "_bytes"] += nb
        if (rq.lease.t if rq is not None and rq.lease is not None else self.now) - t < SHORT_S:
            self.counters["ghost_back_short_" + why] += 1
            self.counters["ghost_back_short_" + why + "_bytes"] += nb


    def _hint_dropped(self, run, gone, reason):
        """`gone`: the keys just dropped from the end of `run` for `reason` (its keys are what is left); a capacity drop
        the tier left to its drop is named by the tier's why (CtxTier._tier_instead): ghost_<why>[_bytes], and
        ghost_short_<why>[_bytes] when `run` was used within SHORT_S."""
        if gone:
            why = reason + "_" + self._tier_left if reason == "capacity" and self._tier_left else reason
            nb = len(gone) * self.cfg.fa_block_bytes
            self.ghosts[gone[0]] = (run.last_use, run.long_idle, run.single, why, nb)
            self.counters["ghost_" + why] += 1
            self.counters["ghost_" + why + "_bytes"] += nb
            if self.now - run.last_use < SHORT_S:
                self.counters["ghost_short_" + why] += 1
                self.counters["ghost_short_" + why + "_bytes"] += nb
            if len(self.ghosts) > GHOSTS:
                self.ghosts.popitem(last=False)
        self._tier_left = None
        if not run.keys:
            self.single_runs.pop(run, None)
        if self._ev is not None:
            self._ev_dropped(run, gone)


    def stage(self, ref, keys, a, b, host, now=None, push=None):
        """Stage blocks [a, b) of `keys` into host location `host` for request `ref`. Returns (its grant, orders): the
        staging moves, and the drops / demotions that make room there. A request already staged keeps its grant (no
        move). The grant's `b` is where the staged range ends. `push`: a registered request (its ref here) whose working
        copy may be the source of a piece no host main copy can be staged from (None: none)."""
        self.calls["stage"] += 1
        if now is not None:
            self.now = now
        g = self.grants.get(ref)
        if g is not None:
            self.counters["stage_repeated"] += 1
            return g, []
        t = self.ls[host]
        g = self._new_grant(ref, keys, t, a)
        moves = []
        b = min(b, len(keys))
        b = min(b, self._match(keys, b)) if b > 0 else 0
        x = a
        if a < b and t.loc.kind == HOST and t.loc.exclusive is None and not t.loc.sealed and not t.lost:
            rq = self.reqs.get(push) if push is not None else None
            for r, lo, hi in sorted(self._path(self.index[keys[b - 1]], b), key=lambda seg: seg[1]):
                lo, hi = max(lo, a), min(hi, b)
                if lo >= hi:
                    continue
                x = self._stage_run(g, r, lo, hi, moves, rq)
                if x < hi:
                    break
        g.b = g.hi = max(a, x)
        out = []
        if moves:
            p, f, c = t.tight()
            f += t.outgoing
            if c and f < t.low_free(c):
                out = self._own_room(t, t.high_free(c) - f, p, False)
        self.version += 1
        return g, self._settle(out) + moves


