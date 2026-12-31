"""Transfer holds (PolicyConfig.transfer_holds): what a request's engine reads at its pick with no lease (read_at_pick)
is held while it is read.

1. ``hold_transfer`` at the pick: each source the plan its engine reads names (its last ADVICE's or READVICE's: an FA
   range's copy at another location, its window snapshot) gets one lease more, as a plan's lease gives it, under a
   lease of its own (Lease.hold: no loads, no pins, no request working copies). A held copy is busy, so no remover
   takes it: a drop for room, a move or a flip, a hand-off's or a move's end release (the copy stays until the hold
   ends; Directory._reap). With d_yield the hold's path is in flight as a plan lease's is (yields.py
   ``_yield_lease``): the engine takes its pages last, and an admission waits for it. An offered gen copy, which its
   process may drop on its own, is named in the hold's ``secure`` (Directory._to_secure): the service asks its process
   to take it out of its offer and nothing waits for the answer (a copy it dropped first fails that read's check). An
   offered secondary copy stays offered while held (no longer secondary, its process may drop it until its next offer,
   which leaves it out, reaches it: that drop_local cuts the hold, ``_held_runs``, and fails the read's check);
   ``held_offered`` names where, and the service sends that process its next offer in the same call.
   When a part of the plan is no longer where it names, nothing is held: that read fails, and its request computes
   the whole prompt (counter transfer_hold_part_gone).
2. ``end_transfer`` when the reads ended. The service ends it at the last reading stage's LANDED "advised" (READY
   "advised_landed"), or at the first failed one, or at its end at its ctx (CTX_FREE: every stage's reads ended);
   never at the prefill report, which stage 0 alone sends while a later stage may still read or check. The request's
   end (Directory._end_request) or the lease time-out ends it too. The hold goes, and a copy released meanwhile goes
   as a read's end leaves it (read_done: a secondary copy where copies keep one, else dropped). Each end counts
   transfer_hold_end_<why> and the hold's lifetime from its pick (transfer_hold_life_ms, its sum;
   transfer_hold_life_le_<ms>, a histogram: HOLD_LIFE_MS). Each location a hold reads keeps the most bytes leased
   there when a hold began (transfer_hold_leased_peak_bytes_at_<location>: holds and any other lease, since start).
3. A hold is never broken: it lasts only while its read is in flight, and ending it would free nothing at once and
   make its request compute the whole prompt. A location whose engine lacks pages and whose room path finds nothing
   but held ranges skips them as any busy unit (``_held_skipped``: counter room_skipped_held, + _blocks); its room
   comes from its own offload at its watermarks.
"""
from __future__ import annotations

from .staging import _Holder
from .types import Lease

#: the upper edges (ms) of the hold-lifetime histogram (transfer_hold_life_le_<ms>; longer: _gt_ the last)
HOLD_LIFE_MS = (50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 10000, 30000)


class TransferHolds:
    """A mixin of ``Directory``."""

    def hold_transfer(self, req_ref, plan, now=None, also=()):
        """Hold what ``plan`` reads (the plan its engine reads at its pick: its last ADVICE's or READVICE's, maybe older
        than the directory), until end_transfer; nothing when the switch is off, the request is unknown, nothing is
        read elsewhere or a part is no longer where the plan names. ``also`` (hold_read_plan): later plans of the same
        request that another reader of it may have bound; each whose parts are all still where it names is held too.
        Returns [Drop] (an earlier hold's end)."""
        rq = self.reqs.get(req_ref)
        if not self.pc.transfer_holds or rq is None:
            return []
        if now is not None:
            self.now = now
        out = self._end_hold(rq, [], "repick")
        segs = [x for x in plan._segs if x[3] is not rq.loc]
        sn = plan._snap if plan._snap is not None and plan._snap.loc is not rq.loc else None
        if plan.version != self.version and (any(not _still_at(*x) for x in segs)
                                             or sn is not None and sn.run.snaps.get(sn.q) is not sn):
            self.counters["transfer_hold_part_gone"] += 1  # (its read fails whatever is held)
            return self._settle(out)
        for p in also:
            more = [(r, x, y, s) for r, a, b, s in p._segs if s is not rq.loc for x, y in _unheld(segs, r, a, b, s)]
            if p.version == self.version or all(_still_at(*x) for x in more):
                segs += more
        self._lease_ids += 1
        lease = Lease(self._lease_ids, _Holder(req_ref, rq.loc), [], None, [], self.now, hold=True,
                      secure=self._to_secure(segs))  # (offered gen copies: unoffered, nothing waits: pickreads.py)
        for r, a, b, src in segs:
            self._range_add(r, a, b, src, "leases", 1)
            lease.ranges.append((r, a, b, src))
            self._merge(r)
        if sn is not None:
            sn.leases += 1
            lease.snap = sn
            self._edirty.add(sn.run)
        if not lease.ranges and lease.snap is None:
            return self._settle(out)
        if self._yix is not None:  # (d_yield: in flight until its release, as a plan's lease, yields.py)
            lease.yread = self._yield_lease(plan)
        self.leases[lease.id] = lease
        rq.hold = lease
        self.counters["transfer_holds"] += 1
        self.counters["transfer_hold_blocks"] += sum(b - a for _r, a, b, _s in lease.ranges)
        for st in dict.fromkeys(s for _r, _a, _b, s in lease.ranges):  # (the most bytes leased there at a hold)
            k, nb = f"transfer_hold_leased_peak_bytes_at_{st.loc.name}", int(st.fa_bytes(st.lease_blocks))
            self.counters[k] = max(self.counters[k], nb)
        self.version += 1
        return self._settle(out)

    def transfer_hold(self, req_ref):
        """The request's transfer hold (a Lease: its ``secure`` names the offered gen copies it reads), or None."""
        rq = self.reqs.get(req_ref)
        return rq.hold if rq is not None else None

    def held_offered(self, req_ref) -> list:
        """The locations where the request's hold reads a copy its process got offered as a secondary one
        (gen_flip_ready, ctx_hold): that process may drop it on its own until its next offer leaves it out."""
        lease = self.transfer_hold(req_ref)
        return [] if lease is None else list(dict.fromkeys(
            st.loc for r, a, b, st in lease.ranges
            if any(c.loc is st and c.offered and not c.main and c.a < b and c.b > a for c in r.ext)))

    def _held_runs(self, st, runs) -> list:
        """The runs a transfer hold reads at st that ``runs`` lacks (drop_offered: an offered copy a hold reads)."""
        if not self.pc.transfer_holds:
            return []
        seen = set(runs)
        return [r for r in dict.fromkeys(r for x in self.leases.values() if x.hold for r, _a, _b, s in x.ranges
                                         if s is st) if r not in seen]

    def end_transfer(self, req_ref, now=None, why="landed"):
        """The request's reads ended (``why``: landed, every reading stage's; failed, the first failed one; ctx_free,
        its end at its ctx): its hold goes. Returns [Drop]."""
        rq = self.reqs.get(req_ref)
        if rq is None or rq.hold is None:
            return []
        if now is not None:
            self.now = now
        return self._settle(self._end_hold(rq, [], why))

    def _end_hold(self, rq, out, why="end"):
        lease, rq.hold = rq.hold, None
        if lease is not None:
            if not lease.released:  # (not its time-out's: counted once)
                c, ms = self.counters, (self.now - lease.t) * 1e3
                c[f"transfer_hold_end_{why}"] += 1
                c["transfer_hold_life_ms"] += ms
                edge = next((f"le_{x}" for x in HOLD_LIFE_MS if ms <= x), f"gt_{HOLD_LIFE_MS[-1]}")
                c[f"transfer_hold_life_{edge}"] += 1
            out += self.release(lease)
        return out

    def _held_skipped(self, st):
        """st's engine lacks pages and its room path found nothing to free but held ranges, which it skips as any busy
        unit (a hold is never broken). Counted room_skipped_held (+ _blocks: the blocks held at st)."""
        n = sum(b - a for x in self.leases.values() if x.hold for _r, a, b, s in x.ranges if s is st)
        if n:
            self.counters["room_skipped_held"] += 1
            self.counters["room_skipped_held_blocks"] += n

def _still_at(run, a, b, st):
    """Blocks [a, b) of run have copies at st (a part of a plan older than the directory, still where it names); the
    copies at one location never overlap."""
    return sum(min(c.b, b) - max(c.a, a) for c in run.ext if c.loc is st and c.a < b and c.b > a) == b - a


def _unheld(segs, run, a, b, st):
    """The parts of blocks [a, b) of run at st that no range of ``segs`` names there, in order."""
    out, x = [], a
    for _r, u, v, _s in sorted((g for g in segs if g[0] is run and g[3] is st), key=lambda g: g[1]):
        if u > x:
            out.append((x, min(u, b)))
        x = max(x, v)
        if x >= b:
            return out
    return out + [(x, b)]
