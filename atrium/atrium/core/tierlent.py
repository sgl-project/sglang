# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Held host copies of the chain tier that a read has borrowed (with ctx_tier_evict: gen_land_tier, tier_kept_held).

A run is lent while a reader reads one of its held host copies: a gen's landing grant (TierLand) or, with
tier_kept_held, a lease that reads a landed entry's kept host copy (a transfer hold at a pick, or a plan's lease). A
write's reclaim passes over a lent run and takes the next one in its order (_evict_pick), as any busy unit: a hold is
never broken. A release of a lent run's slots meanwhile (a refused or aborted copy, its entry's P main gone) keeps its
Drop, and its bytes held, until its last reader ended; then its host takes back what a write may need now (_settle).
Insert at the read's start and delete at its end are O(1) per run.
"""
from __future__ import annotations

from .tierchain import TierChain
from .tierevict import TierEvict
from .tierevictcheck import TierEvictCheck
from .tierrescue import TierRescue
from .types import Lease


class TierLent:
    """Installed over TierEvict with gen_land_tier or tier_kept_held; with both off, no method here runs."""

    def _init_lent(self):
        self._land_lent = {}  # run whose held host copy a reader reads -> {reader (a grant's request, a Lease): None}
        self._land_runs = {}  # reader -> the runs lent to it
        self._land_drops = {}  # lent run -> [(host, Drop)]: its release, held back until its last reader ended

    def _land_lend(self, ref, r):
        refs = self._land_lent.setdefault(r, {})
        if ref not in refs:
            refs[ref] = None
            self._land_runs.setdefault(ref, []).append(r)

    def _lent_end(self, ref, out):
        """Reader ``ref`` ended: the runs lent to it are lent no more, the releases held back for them go out, and
        their hosts are marked grown (the caller's _settle takes back what a write may need now)."""
        for r in self._land_runs.pop(ref, ()):
            refs = self._land_lent[r]
            del refs[ref]
            if refs:
                continue
            del self._land_lent[r]
            for st, d in self._land_drops.pop(r, ()):
                st.tier_held -= d.nbytes
                out.append(d)
                self._grew.add(st)
            self._grew.update(c.loc for c in r.ext if not c.main)
        return out

    def _evict_pick(self, runs, newest=False):
        """TierEvict._evict_pick, passing over the runs lent to a reader."""
        return next((r for r in (reversed(runs) if newest else runs) if r not in self._land_lent), None)

    def _evict_split(self, r, k):
        """TierEvict._evict_split; the piece is lent wherever r is."""
        head = TierEvict._evict_split(self, r, k)
        for ref in self._land_lent.get(r, ()):
            self._land_lend(ref, head)
        return head

    def _evict_release(self, r, st, out, why, which=None):
        """TierEvict._evict_release; a lent run's Drops wait for its readers to end (their bytes stay held)."""
        if r not in self._land_lent:
            return TierEvict._evict_release(self, r, st, out, why, which)
        drops = []
        n = TierEvict._evict_release(self, r, st, drops, why, which)
        for d in drops:
            st.tier_held += d.nbytes
            self._land_drops.setdefault(r, []).append((st, d))
        return n

    def _adopted_free(self, r, h, lo, hi):
        """TierEvict._adopted_free; a landing grant's read holds the run, not a copy of it."""
        if any(not isinstance(ref, Lease) for ref in self._land_lent.get(r, ())):
            return []
        return TierEvict._adopted_free(self, r, h, lo, hi)

    def _evict_lent(self, st):
        parked = sum(d.nbytes for ds in self._land_drops.values() for h, d in ds if h is st)
        lent = sum(st.fa_bytes(c.b - c.a) for r in self._land_lent for c in r.ext if c.loc is st and not c.main)
        return parked, lent

    def check(self):
        """TierEvictCheck's invariants; a run is lent to live readers only (an open grant, a live lease), both ways;
        only a lent run's Drops wait."""
        TierEvictCheck.check(self)
        pairs = {(r, ref) for r, refs in self._land_lent.items() for ref in refs}
        assert pairs == {(r, ref) for ref, rs in self._land_runs.items() for r in rs}, "lent runs"
        assert all(self.leases.get(ref.id) is ref if isinstance(ref, Lease) else ref in self.grants
                   for ref in self._land_runs) and set(self._land_drops) <= set(self._land_lent)
        return True


class TierKeptHeld:
    """tier_kept_held: a lease that reads a landed entry's kept host copy (a transfer hold, a plan's lease) borrows
    its run until it is released, so no write takes those slots meanwhile (TierLent). Counted tier_evict_skipped_held
    each time a write's reclaim passes over a lent run."""

    def _tier_hold(self, holder, r):
        """TierRescue._tier_hold; a lease naming r's kept host copy borrows r."""
        TierRescue._tier_hold(self, holder, r)
        if isinstance(holder, Lease) and any(x is r and r in s.tier_kept for x, _, _, s in holder.ranges):
            self._land_lend(holder, r)

    def release(self, lease):
        """TierChain.release; the runs the lease borrowed are lent no more before its release settles its hosts."""
        out = self._lent_end(lease, []) if lease in self._land_runs else []
        return out + TierChain.release(self, lease)

    def _evict_pick(self, runs, newest=False):
        lent = self._land_lent
        for r in reversed(runs) if newest else runs:
            if r not in lent:
                return r
            self.counters["tier_evict_skipped_held"] += 1
        return None
