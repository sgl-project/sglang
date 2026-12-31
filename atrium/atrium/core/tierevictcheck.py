# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The chain eviction's invariants (PolicyConfig.ctx_tier_evict): installed with TierEvict."""
from __future__ import annotations

from .tiercheck import TierCheck


class TierEvictCheck:
    """TierEvict's check."""

    def check(self):
        """TierCheck's invariants, and each host's tier-held bytes: those of its queued, in-flight and landed victims'
        host copies, never more than its slots beyond the ordinary occupancy."""
        TierCheck.check(self)
        queued, plain, flip, victims = 0, 0, 0, set()
        for st in self.states:
            if st.tier_plain is not None:
                gen = {r for r in st.secondary_runs if any(t in self._evict_gens for t in r.locs)}
                assert set(st.tier_plain) == set(st.secondary_runs) - gen, ("host secondary classes", st.loc)
                plain += sum(r.secondary_at[st] for r in st.tier_plain)
                for ages in (list(st.tier_plain.values()), list(st.tier_kept.values())):
                    assert all(x < y for x, y in zip(ages, ages[1:])), ("age order", st.loc)
                flip += sum(r.secondary_at[st] for r in gen)
            held = wait = 0
            for entries in (st.tier_queued, st.tier_flying, st.tier_kept):
                victims.update(entries)
                for r in entries:
                    cs = [c for c in r.ext if c.loc is st]
                    assert cs and all(not c.main for c in cs), ("tier-held victim without its host copy", st.loc, r)
                    held += sum(st.fa_bytes(c.b - c.a) for c in cs)
                if entries is st.tier_flying:
                    wait = held
            parked, lent = self._evict_lent(st)
            assert abs(st.tier_held - held - parked) < 1 and abs(st.tier_wait - wait) < 1, (
                st.loc, st.tier_held, held, wait)
            for r in st.tier_queued:
                assert self._tier_queue.get(r) is st and r not in self._tier_entries, r
                queued += r.end - r.pos0
            for r, mv in st.tier_flying.items():
                assert self._tier_pending.get(mv.id) is mv and mv.run is r and r not in self._tier_entries, r
            for r in st.tier_kept:
                assert r in self._tier_entries, r
            pieces = [p for v, heads in st.tier_victims.items() for p in [*heads, v] if p is not v or
                      v in st.tier_queued or v in st.tier_flying]
            assert len(pieces) == len(set(pieces)) and set(pieces) == set(st.tier_queued) | set(st.tier_flying), st.loc
            assert all(self._evict_head.get(p) is v for v, heads in st.tier_victims.items() for p in heads), st.loc
            if not self._grew:
                assert st.over_evict() - parked - lent <= max(0.0, st.over()) + 1e-3 * st.total_cap() + 1, (
                    st.loc, st.over_evict())
        assert queued == self._evict_queued and len(self._tier_queue) == sum(len(st.tier_queued) for st in self.states)
        assert self._evict_inflight == sum(mv.b - mv.a for mv in self._tier_pending.values())
        assert all(ref in self.reqs for ref in self._evict_adopted) and self._evict_adopting is None
        assert (plain, flip) == (self._evict_plain, self._evict_flip), (plain, flip)
        assert self._evict_born is None or set(self._evict_born) <= victims
        return True

    def _evict_lent(self, st):
        """(parked, lent): bytes host st holds for a gen's read (gen_land_tier: TierLand), the Drops held back and the
        lent copies no write takes; none here."""
        return 0.0, 0.0
