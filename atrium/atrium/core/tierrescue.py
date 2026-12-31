"""Permanent host victims rescued into detached prefill entries.

The ordinary trie, its index, victim queues, accounting and source slots undergo the ordinary drop immediately.
A rescue owns only its destination reservation: its source descriptor is unowned and the service cancels the rescue
before reusing any source slot. A landed entry never protects an ordinary ancestor from eviction.
"""
from __future__ import annotations

from .config import HOST
from .directory import Directory
from .tierstate import TierRun
from .types import Copy, Lease, Move


class TierRescue:
    """Installed only when the special prefill tier is enabled."""

    def _target_list(self, st):
        return [t for t in Directory._target_list(self, st) if not t.tier]

    def _tier_instead(self, u):
        """Offer exactly a selected permanent tail's host main extents, with ready landing credit only."""
        r, moves = u.run, []
        started = {t: (t.tier_inflight, t.tier_next) for t in self._tier_sids}
        self._tier_left = None
        self._split(r, u.a)
        for c in list(r.ext):
            if not c.main or c.a < u.a or c.loc.loc.kind != HOST:
                continue
            st, nb = c.loc, c.loc.fa_bytes(c.b - c.a)
            t, why = self._tier_pick(r, nb, hosts=(st,), started=started)
            if t is None:
                self._tier_left = why
                self.counters["tier_drop_" + why] += 1
                self.counters["tier_drop_" + why + "_bytes"] += nb
                continue
            entry = TierRun(c.a, list(r.keys[c.a - r.pos0:c.b - r.pos0]), None, r.last_use,
                            next(self._tier_ids))
            entry.home = r.home
            self._tier_entries[entry] = None
            # This descriptor only names bytes for the pull. The ordinary Drop releases its slots in this call.
            entry.ext.append(Copy(c.a, c.b, st, False, moving=1, slots=c.slots))
            t.reserve_fa(c.b - c.a, at=self.now)
            mv = Move(st.loc, t.loc, "fa", nb, "demote", run=entry, a=c.a, b=c.b,
                      id=next(self._tier_ids), t0=self.now)
            mv.tier_sent = False
            self.moves[mv.id] = self._tier_pending[mv.id] = mv
            moves.append(mv)
            self.counters["tier_moved_not_dropped"] += 1
            self.counters["tier_moved_not_dropped_bytes"] += nb
        return moves

    def _tier_source_end(self, mv):
        """Forget the unowned source descriptor; its slots already left with the ordinary capacity drop."""
        r, st = mv.run, self.ls[mv.src]
        for c in list(r.ext):
            if c.loc is st and c.a >= mv.a and c.b <= mv.b:
                r.ext.remove(c)
        self._tier_pending.pop(mv.id, None)
        self.moves.pop(mv.id, None)
        mv.done = True

    def _tier_complete(self, mv, slots):
        out, r, t = [], mv.run, self.ls[mv.dst]
        self._tier_source_end(mv)
        t.landed_fa(mv.b - mv.a)
        self._new_copy(r, mv.a, mv.b, t, True, slots=slots)
        self._tier_landed(mv, t)
        self._tier_index.update((k, r) for k in r.keys)
        self.version += 1
        return self._settle(out)

    def _tier_abort(self, mv, out, reason):
        if mv.id not in self._tier_pending:
            return
        t = self.ls[mv.dst]
        self.counters["tier_rescue_missed"] += 1
        self.counters["tier_rescue_missed_blocks"] += mv.b - mv.a
        self.counters["tier_rescue_missed_bytes"] += mv.nbytes
        if not mv.tier_sent:
            t.tier_grant += mv.b - mv.a
        self._tier_source_end(mv)
        t.reserve_fa(mv.b - mv.a, -1)
        self._tier_entries.pop(mv.run, None)
        self.version += 1

    def tier_cancel(self, move_id, now=None, reason="reused"):
        """Void a pending rescue, retaining the service's cancellation reason.

        No host drop is returned: the baseline capacity drop released the slots already. Repeated cancellation and
        a late completion are inert, and cannot publish bytes read across source reuse.
        """
        if now is not None:
            self.now = now
        mv = self._tier_pending.get(move_id)
        if mv is not None:
            self._tier_abort(mv, [], reason)
        return []

    def _give_up_move(self, mv, drops, reason):
        if mv.id in self._tier_pending:
            return self._tier_abort(mv, drops, reason)
        return Directory._give_up_move(self, mv, drops, reason)

    def _main_delta(self, run, st, n):
        if run not in self._tier_entries:
            return Directory._main_delta(self, run, st, n)
        k = run.locs.get(st, 0) + n
        if k:
            run.locs[st] = k
        else:
            run.locs.pop(st, None)
        st.main_bytes += st.fa_bytes(n)

    def _tier_hold(self, holder, r):
        """`holder` (a request by its pins, a lease by its ranges) names detached entry r (TierRequests.acquire)."""
        self._tier_holders.setdefault(r, {})[holder] = None
        self._tier_holds.setdefault(holder, {})[r] = None

    def _tier_unhold(self, holder):
        """After a change of holder's pins or ranges, or its end: it stays indexed only under the entries it names."""
        was = self._tier_holds.pop(holder, None)
        if was is None:
            return
        named = self._tier_named(holder)
        keep = {r: None for r, _, _, _ in named or () if r in was}
        for r in was:
            if r not in keep:
                hs = self._tier_holders[r]
                del hs[holder]
                if not hs:
                    del self._tier_holders[r]
        if keep:
            self._tier_holds[holder] = keep

    def _tier_named(self, holder):
        """A live holder's pins or lease ranges (None: it ended)."""
        if isinstance(holder, Lease):
            return holder.ranges if self.leases.get(holder.id) is holder else None
        return holder.pins if self.reqs.get(holder.ref) is holder else None

    def release(self, lease):
        out = Directory.release(self, lease)
        self._tier_unhold(lease)
        return out

    def _end_request(self, ref, out, reason):
        rq = Directory._end_request(self, ref, out, reason)
        self._tier_unhold(rq)
        return rq

    def void(self, lease):
        out = Directory.void(self, lease)
        self._tier_unhold(lease.req)
        return out

    def unpin(self, req_ref, a, b, location, mains=False):
        out = Directory.unpin(self, req_ref, a, b, location, mains)
        self._tier_unhold(self.reqs.get(req_ref))
        return out

    def lease_remove(self, lease, run, a, b, location):
        out = Directory.lease_remove(self, lease, run, a, b, location)
        self._tier_unhold(lease)
        return out

    def _tier_drop_ranges(self, r, st, ranges, out, reason):
        """Forget lost parked ranges without cutting the ordinary trie, or other detached entries. Only the requests
        and leases naming r change (_tier_holders)."""
        for a, b in ranges:
            self._split(r, a)
            self._split(r, b)
        for h in list(self._tier_holders.get(r, ())):
            named = self._tier_named(h)
            if named is not None:
                held = [(rr, x, y, s) for rr, a, b, s in named
                        for x, y in (self._minus(a, b, ranges) if rr is r and s is st else [(a, b)])]
                if isinstance(h, Lease):
                    h.ranges = held
                else:
                    h.pins = held
            self._tier_unhold(h)
        for c in list(r.ext):
            if c.loc is st and any(a <= c.a and c.b <= b for a, b in ranges):
                for x, y in self._tier_unindexed(r, c):
                    for k in r.keys[x - r.pos0:y - r.pos0]:
                        if self._tier_index.get(k) is r:
                            del self._tier_index[k]
                self._remove_copy(r, c, out, reason)
        if not r.ext:
            self._tier_entries.pop(r, None)
        self.version += 1

    def _tier_unindexed(self, r, c):
        """The block ranges of copy c of entry r, going, that the tier's index stops naming r at: all of them."""
        return ((c.a, c.b),)

    def _tier_forget_entry(self, r, drops, reason):
        for c in list(r.ext):
            self._tier_drop_ranges(r, c.loc, [(c.a, c.b)], drops, reason)

    def drop_location(self, location, lost=None, now=None, runs=None, reason="lost", handover=False):
        if now is not None:
            self.now = now
        entries = list(self._tier_entries) if runs is None else [r for r in runs if r in self._tier_entries]
        ordinary = None if runs is None else [r for r in runs if r not in self._tier_entries]
        out, settled, st = [], [], self.ls[location]
        for mv in list(self._tier_pending.values()):
            if lost is None and (mv.src is location or mv.dst is location) or (mv.run in entries and
                    any(c.loc is st and self._lost_ranges(c, lost) for c in mv.run.ext)):
                self._tier_abort(mv, out, reason)
                settled.append(mv)
        for r in entries:
            ranges = [ab for c in r.ext if c.loc is st for ab in self._lost_ranges(c, lost)]
            if ranges:
                self._tier_drop_ranges(r, st, ranges, out, reason)
        if lost is None and st.tier:
            st.tier_grant = st.tier_want = 0
            st.tier_askers.clear()
        drops, ended, normal = Directory.drop_location(self, location, lost, now, ordinary, reason, handover)
        return out + drops, ended, settled + normal
