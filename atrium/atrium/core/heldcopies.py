"""Secondary copies a gen GPU holds (PolicyConfig.secondary_held).

A decode rank's keeper returns a secondary copy's pages only once the directory drops it, so at a gen GPU those pages
are held, not free: its watermarks count them as used, and a release does not drop a copy for room nobody needs.
1. A hand-off, a move's end or a flip leaves the old copy at a gen as a secondary copy (with copies, copies_at or
   not), unless the gen is below its low watermark: a read posted before the release still finds its pages.
2. Below its low watermark a gen drops its secondary copies first, least recently used first, before it moves or
   drops a main copy (no bytes move); its free bytes are then what its engine can allocate.
3. A touch of a run (an acquire, a probe's credit, a READVICE's) moves its secondary copies to the end of each
   location's list; a pool host orders them by the run's place in the LRU list already (poolorder.py), and its
   watermark counts them as held with host_pool_room "empty".
"""
from __future__ import annotations

from .config import GEN, GPU


class HeldCopies:
    """A mixin of ``Directory``."""

    def _held(self, st):
        """st counts its secondary copies as held: a gen GPU, with secondary_held."""
        return self.pc.secondary_held and st.loc.kind == GPU and st.loc.role == GEN

    def _keeps(self, st):
        """A copy released at held location st stays there as a secondary copy: st is not below its low watermark."""
        _, f, c = st.tight(True)
        return f >= st.low_free(c)

    def _touch_held(self, run):
        """secondary_held's `_touch` (bound over the class's at the build): Directory._touch's body, and the run's
        secondary copies to the end of their locations' lists."""
        run.last_use = self.now
        self.lru_runs.move_to_end(run)
        for st in run.locs:
            st.runs.move_to_end(run)
        self._held_touch(run)

    def _touch_held_op(self, run):
        """`_touch_held` under one_pool: one pool's touch (onepool.py), then the run's secondary copies."""
        self._op_touch(run)
        self._held_touch(run)

    def _held_touch(self, run):
        for st in run.secondary_at:
            if st.pool is None:  # (a pool host: by the run's LRU position)
                st.secondary_runs.move_to_end(run)

    def _drop_held(self, st, need, pools, drops):
        """Drop st's secondary copies least recently used first (FA copies, then secondary snapshots) until `need`
        bytes of `pools` are free; returns the bytes freed there."""
        freed, bpb = 0.0, sum(b for p, b in st.fa_pools if p in pools)
        while bpb and freed < need and st.secondary_runs:
            run = next(iter(st.secondary_runs))
            freed += bpb * sum(c.b - c.a for c in run.ext if c.loc is st and c.secondary)
            self._drop_oldest_secondary_run(st, 0.0, drops, "reclaim")
        for sn in list(st.secondary_snaps):
            if freed >= need:
                break
            nb = sum(n for lc, n in sn.nbytes.items() if st.lc_pool[lc] in pools)
            if nb:
                freed += nb
                self._drop_snap(sn, "reclaim", drops)
        self.counters["held_dropped_bytes"] += freed
        return freed
