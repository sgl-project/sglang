# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A chain pull its P refused keeps its victim's host copy (PolicyConfig.ctx_tier_requeue_refused, with ctx_tier_evict).

A P's stage 0 refuses a pull when, at its pass, it has fewer free pages and pages ranked at or below the victim than
the pull needs: the directory planned it on a FREE report older than that P's turnover. The refusal is right; the
victim's host copy is still the copy plan B keeps until a write needs its slots. So the refused copy (its DONE says
"refused": "value") puts its victim back at the head of its host's queue, its host slots, held bytes and copy unchanged,
and the next FREE report of any P plans it again (_evict_drain), its place chosen without the P that refused it, that
once. Where no P has a place at or below it then, it drops as any victim worth less than every P page (lower_value); a
write that needs its slots first takes it as a queued victim (overwritten_queued). Counters tier_pull_refused_requeued
and tier_pull_refused_requeued_blocks; the copy's tier_evict_failed_abort is not counted for it. One set insert per
refusal and one dict read per plan while a requeued victim waits; with the switch off, no method here runs."""
from __future__ import annotations

from .tierchain import TierChain, TierSpread
from .tierevict import TierEvict


class TierRequeue:
    """Installed over TierEvict (and TierSpread) with ctx_tier_requeue_refused."""

    def _init_requeue(self):
        self._requeue_moves = set()  # chain copies whose P refused them, until their abort requeues their victim
        self._requeue_skip = {}  # requeued victim -> the P that refused it: left out of its next plan

    def tier_refused(self, move_id):
        """The P of pending chain copy ``move_id`` refused it for value (its DONE "refused"): its abort, which follows
        in the same call, puts its victim back in its host's queue instead of releasing its host copy."""
        if move_id in self._tier_pending:
            self._requeue_moves.add(move_id)

    def _tier_abort(self, mv, out, reason):
        if mv.id not in self._requeue_moves:
            return TierEvict._tier_abort(self, mv, out, reason)
        self._requeue_moves.discard(mv.id)
        r, t, st = mv.run, self.ls[mv.dst], self.ls[mv.src]
        if mv.id not in self._tier_pending or st.tier_flying.get(r) is not mv:
            return TierEvict._tier_abort(self, mv, out, reason)
        self._end_copy(mv, None)
        t.reserve_fa(mv.b - mv.a, -1)
        del st.tier_flying[r]
        for c in r.ext:
            if c.loc is st:
                c.moving = 0
        if r not in st.tier_victims:  # (a piece split off a victim: a victim of its own now, the oldest)
            self._evict_gone(r, st)
            st.tier_victims[r] = {}
            st.tier_victims.move_to_end(r, last=False)
        n = r.end - r.pos0
        for q in (self._tier_queue, st.tier_queued):
            q[r] = st if q is self._tier_queue else None
            q.move_to_end(r, last=False)
        self._evict_queued += n
        self._requeue_skip[r] = t
        self.counters["tier_pull_refused_requeued"] += 1
        self.counters["tier_pull_refused_requeued_blocks"] += n
        self.version += 1

    def _evict_unqueue(self, r, st):
        self._requeue_skip.pop(r, None)
        TierEvict._evict_unqueue(self, r, st)

    def _chain_target(self, r, now, source=None, cap=None):
        """The installed place rule (TierSpread's, else TierChain's); a requeued victim's next plan leaves its refuser
        out (_chain_skip), that once."""
        rule = TierSpread if self.pc.ctx_tier_spread else TierChain
        skip = self._requeue_skip.pop(r, None) if self._requeue_skip else None
        if skip is None:
            return rule._chain_target(self, r, now, source, cap)
        self._chain_skip = skip
        try:
            return rule._chain_target(self, r, now, source, cap)
        finally:
            self._chain_skip = None

    def report_free(self, location, free_bytes, shortfall=0.0, now=None, cached=None):
        """TierEvict.report_free; a P's report then plans the victims its refusals queued again."""
        out = TierEvict.report_free(self, location, free_bytes, shortfall, now, cached)
        if self._tier_queue and self.ls[location].tier:
            self._evict_drain(self.now, out)
        return out
