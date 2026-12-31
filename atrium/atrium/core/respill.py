"""The gen side's retried spills: main copies left at rest on a gen whose spill a reader's lease put off, or whose
spill failed or found no room, planned again by the tick with a bounded, backed-off count (Directory._respill)."""
import bisect
from dataclasses import dataclass

from .config import GEN


@dataclass
class Respill:
    """A spill of a run's main copies off one location the tick plans again (Directory._respill): `fails`, its moves
    given up in a row since one took blocks out; no plan before `next_t`; the last one at `plan_t`; `bad`, the target
    the last one given up went to (the next plan takes another target with room first)."""
    fails: int = 0
    next_t: float = 0.0
    plan_t: float = float("-inf")
    bad: object = None


class Respills:
    """Directory's retried spills of a gen's main copies (state: _respill, _failed, _freed, _targets)."""

    def _queue_respill(self, run, st):
        if any(c.loc is st and c.main and not c.pins for c in run.ext):  # (a lease or a move out: once it ends)
            return self._respill.setdefault((run, st), Respill(next_t=self.now))
        return None

    def _rest_init(self):
        """GEN_REST_HOST, chosen once at init: on, the instance's finish is _rest_finish; off, nothing is bound and
        finish is Directory.finish as it was."""
        if self.pc.gen_rest_host:
            self.finish = self._rest_finish

    def _rest_finish(self, req_ref, now=None):
        """Directory.finish, then D's rest path for a request that ended on a gen (_rest_spill): its at-rest FA there
        unless that finish spilled it already (gen_finish spill, or a gen nobody reads), and its leaf windows."""
        rq = self.reqs.get(req_ref)
        out = type(self).finish(self, req_ref, now)
        m = self._match(rq.keys, len(rq.keys)) if rq.loc.loc.role == GEN else 0
        if not m:
            return out
        fa = self.pc.gen_finish != "spill" and rq.loc.loc.readable
        return out + self._settle(self._rest_spill(self.index[rq.keys[m - 1]], m, rq.loc, fa))

    def _rest_spill(self, r0, m, st, fa=True):
        """gen_rest_host: a request ended on gen st. Its at-rest FA there is spilled as _spill does (flips first; `fa`
        false: already spilled), and so is every leaf window snapshot of its path that rests there, each to the
        cheapest target with room: the gen's own host over C2C first, past that host's watermark another host over the
        NIC, straight from the gen's HBM (one hop). Room is made as for the FA (_rest_target; with evict_global by drops
        among the targets in the one order), and the snapshot itself is never dropped here: one that finds no room
        stays for the watermarks."""
        from .directory import Unit
        out = self._spill(r0, m, st) if fa else []
        for r, lo, hi in self._path(r0, m):
            for q in r.snap_q[bisect.bisect_right(r.snap_q, lo):bisect.bisect_right(r.snap_q, hi)]:
                sn = r.snaps[q]
                if sn.loc is not st or sn.secondary or sn.offered or sn.busy() or self._view.has_succ(sn):
                    continue  # (a superseded one is the first to go: it is not moved)
                u = Unit("snap", self._snap_value(sn, self.now), self.now - sn.last_use, sn.total, snap=sn)
                t = self._rest_target(st, u, out)
                if t is None:
                    self.counters["rest_snap_no_room"] += 1  # (the watermarks demote it later, or drop it by order)
                    continue
                self.counters["rest_snap_spills"] += 1
                out += self._plan_moves(u, st, t, "spill")
        return out

    def _rest_target(self, st, u, out):
        """The target unit u at st spills to, room made as _spill makes it (None: none takes it now)."""
        t, ts = self._choose_target(st, u.nbytes, u), self._targets_for(st, u)
        if t is None and ts and not self._drops_among(ts):
            if not self._make_room_for(st, u, ts, out, drop=not self.pc.evict_global):
                return None
            t = self._choose_target(st, u.nbytes, u)
            if t is not None or not self.pc.evict_global or self.pc.strict_room and self._room_pending(st, u):
                return t
        if t is None and ts and self.pc.evict_global:  # (drops among the targets in the one order; u never goes)
            how, t = self._room_for(st, u, ts, out)
            return t if how == "take" and self._valid(u, st) else None
        return t

    def _respill_wait(self, e):
        return min(self.pc.respill_base_s * 2 ** min(max(e.fails - self.RESPILL_TRIES, 0), 30), self.pc.respill_cap_s)

    def _respill_settled(self, mv, moved):
        """A spill of mv.run off a gen ended: one that took blocks out (`moved` > 0) starts the count again; one given
        up (`moved` None: abort, stale, lost) is a failure, its entry made if none is there, the next plan backed off
        past RESPILL_TRIES. Counted when it ends, so a later plan of the same run cannot hide it."""
        st = self.ls[mv.src]
        if moved is None:
            e = self._queue_respill(mv.run, st) if st.loc.role == GEN else None
            if e is not None:
                e.fails, e.bad = e.fails + 1, self.ls[mv.dst]
                self._failed.add((mv.run, st))
                if e.fails >= self.RESPILL_TRIES:
                    e.next_t = self.now + self._respill_wait(e)
        elif moved:
            e = self._respill.get((mv.run, st))
            if e is not None:
                e.fails, e.next_t, e.bad = 0, self.now, None

    def _respill_wake(self):
        """Room came at some locations (LocState.gained, the one place every gain goes through): the entries one of
        whose targets they are are planned again (_respill_rearm), but not one given up since the last settle (its
        own reservation coming back is no new room)."""
        if self._freed:
            if self._respill:
                self._respill_rearm([k for k in self._respill if k not in self._failed
                                     and not self._freed.isdisjoint(self._targets[k[1]])])
            self._freed.clear()

    def _respill_rearm(self, keys):
        """A reader's end or room at a target: the entries `keys` are planned at the next tick, at least respill_base_s
        after their last plan."""
        for k in keys:
            e = self._respill.get(k)
            if e is not None:
                e.next_t = min(e.next_t, max(self.now, e.plan_t + self.pc.respill_base_s))

    def _respill_unreadable(self):
        """Main copies left at rest on a gen whose spill a reader's lease put off (D5: no idle main copy in decode HBM),
        or whose spill failed or found no room where nobody can read them (an unreadable location), are planned again
        here. Their entry counts the moves given up in a row (_respill_settled, at their end: waiting for a lease or a
        move in flight counts nothing). Each plan picks its target again: another one with room before the one its last
        failed move went to; with none, room is made at the cheapest that could hold them (_make_room_for). On a readable location the entry stays until its copies are gone, moved or in
        use again; past RESPILL_TRIES failures, or without room, its next plan backs off (PolicyConfig.respill_base_s,
        respill_cap_s). On an unreadable one, past RESPILL_TRIES failures or without room, the copies are dropped with
        what follows them in the chain. While every move fails, an entry plans at most F + RESPILL_TRIES - 1 +
        floor(T / respill_base_s) times in T seconds, F the times its blocks came to rest other than by a failed move.
        On an unreadable one, room made that took the run itself ends the entry.
        Counters: respill_unreadable (plans), dead_main_dropped (+ _blocks), dead_main_blocked (a later block in use:
        tried next tick), respill_room_took (room made at an unreadable location took the entry's run)."""
        from .directory import Unit
        out = []
        for (r, st), e in list(self._respill.items()):
            copies = [c for c in r.ext if c.loc is st and c.main and not c.busy()] if r in self.lru_runs else []
            if not copies:
                if r not in self.lru_runs or not any(c.loc is st and c.main and not c.pins and (c.moving or c.leases)
                                                     for c in r.ext):
                    del self._respill[(r, st)]  # (moved, in use again, or gone)
                continue
            if st.loc.readable or e.fails < self.RESPILL_TRIES:
                if self.now < e.next_t:
                    continue
                u = Unit("copies", 0.0, 0.0, st.fa_bytes(sum(c.b - c.a for c in copies)), run=r, copies=copies)
                t = self._choose_target(st, u.nbytes, u, e.bad)
                ts = self._targets_for(st, u)
                if t is None and ts:
                    t = self._choose_target(st, u.nbytes, u, e.bad) if self._make_room_for(st, u, ts, out) else None
                if t is not None:
                    e.plan_t = self.now
                    self.counters["respill_unreadable"] += 1
                    out += self._plan_moves(u, st, t, "spill")
                    continue
                if st.loc.readable:  # (no room: it stays at rest, readable, until room comes or the back-off ends)
                    e.next_t = self.now + self._respill_wait(e)
                    continue
            if r not in self.lru_runs:  # (the room made for its copies took the run)
                self.counters["respill_room_took"] += 1
                del self._respill[(r, st)]
                continue
            x = min(c.a for c in copies)
            if self._busy_after(r, x):
                self.counters["dead_main_blocked"] += 1
                continue
            n0 = self.counters["fa_blocks_dropped"]
            self._drop_after(r, x, "dead_main", out)
            del self._respill[(r, st)]
            self.counters["dead_main_dropped"] += 1
            self.counters["dead_main_dropped_blocks"] += self.counters["fa_blocks_dropped"] - n0
        return out
