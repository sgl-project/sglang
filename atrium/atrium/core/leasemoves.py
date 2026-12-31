"""Leased copies moved under their readers (PolicyConfig.move_leased): which open leases read a copy, and the
lease moving with its reader from that copy to another one."""
from __future__ import annotations


class LeaseMoves:
    """A mixin of ``Directory``. With move_leased a gen GPU short of pages demotes main copies that only readers lease
    (``Directory._leased_cands``); the move completes under the leases. The caller then points each reader that has
    not started at the new copy: ``readers_of`` names them, ``lease_add`` makes the lease hold the new copy as well
    (from the moment the reader may read either), and ``lease_remove`` ends it on the copy the reader does not read
    (the old one when it switched, the new one when it had started already), which then goes if nothing else holds
    it."""

    def readers_of(self, run, a, b, location):
        """Open leases that read blocks of [a, b) of `run` from its copy at `location`: [(lease, lo, hi)]."""
        st = self.ls[location]
        out = []
        if not any(c.loc is st and c.leases and c.a < b and c.b > a for c in run.ext):
            return out  # (the usual case, asked at the end of a move: nobody reads it, no walk over the leases)
        for lease in self.leases.values():
            for r, x, y, s in lease.ranges:
                if r is run and s is st and x < b and y > a:
                    out.append((lease, max(x, a), min(y, b)))
        return out

    def lease_add(self, lease, run, a, b, location):
        """The reader of `lease` may read blocks [a, b) of `run` from its copy at `location` from now on: the lease
        holds the parts of [a, b) that have a copy there too. Returns the block ranges added ([] for a released
        lease)."""
        self.calls["lease_add"] += 1
        if lease.released:
            return []
        st = self.ls[location]
        got = [(max(c.a, a), min(c.b, b)) for c in run.ext if c.loc is st and c.a < b and c.b > a]
        for x, y in got:
            self._range_add(run, x, y, st, "leases", 1)
            lease.ranges.append((run, x, y, st))
        self._merge(run)
        self.version += 1
        return got

    def lease_remove(self, lease, run, a, b, location):
        """The reader of `lease` does not read blocks [a, b) of `run` from its copy at `location`: the lease on them
        ends there. Returns the orders (that copy goes, reason "moved", where nothing else holds it)."""
        self.calls["lease_remove"] += 1
        if lease.released:
            return []
        st = self.ls[location]
        out, ranges = [], []
        for r, x, y, s in lease.ranges:
            if r is not run or s is not st or x >= b or y <= a:
                ranges.append((r, x, y, s))
                continue
            lo, hi = max(x, a), min(y, b)
            self._range_add(r, lo, hi, st, "leases", -1)
            ranges += [(r, x, lo, s)] * (x < lo) + [(r, hi, y, s)] * (hi < y)
            self._reap(r, lo, hi, out, "moved")
            self._merge(r)
        lease.ranges = ranges
        self.version += 1
        return self._settle(out)

    def void(self, lease):
        """The reader of `lease` let go of its plan before it read anything (it computes the blocks instead): the lease
        ends, and so do the pins on the working copies its reads were to fill at the request's location (they would
        keep every other copy of those blocks from going: _tail_unit). A lease kept past its request's end (keep_lease)
        ends alone: that end released the request's pins. Returns [Drop]."""
        self.calls["void"] += 1
        if lease.released:
            return []
        rq, out = lease.req, []
        if self.reqs.get(rq.ref) is not rq:
            return self.release(lease)
        read = [(r, x, y) for r, x, y, _ in lease.ranges]
        keep = []
        for r, a, b, s in rq.pins:
            if any(r is r2 and a < y and b > x for r2, x, y in read):
                self._range_add(r, a, b, s, "pins", -1)
                self._reap(r, a, b, out, "void")
                self._merge(r)
            else:
                keep.append((r, a, b, s))
        rq.pins = keep
        out += self.release(lease)
        self.version += 1
        return self._settle(out)
