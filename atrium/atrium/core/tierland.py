# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gen's landing grant past the trie, through the P tier (PolicyConfig.gen_land_tier, with ctx_tier_evict).

The hosts and the P tier are one pool: a block the trie no longer holds may still be in it. From the first block the
trie does not hold, the grant (Staging.grant) reads on through the tier: a landed entry's kept host copy, else its main
copy in P HBM, and a victim's held host copy, queued or in flight. A P main copy is named, not held: it stays
evictable, and the gen checks the P members' words after its read (a failed check: only that request recomputes). A
held host copy the grant reads is lent to it until the grant settles (tierlent.py): no write takes its slots, and a
release of them meanwhile keeps its Drop, and its bytes held, until then.
"""
from __future__ import annotations

from .staging import Staging
from .tierevict import TierEvict
from .tierlent import TierLent


class TierLand:
    """Installed over TierLent with gen_land_tier; with it off, no method here runs."""

    def _init_land(self):
        self._land_victims = {}  # first key of a victim (or a piece of one) not landed -> it

    # ------------------------------------------------------------------ the grant
    def _lease_tier(self, g, x, y):
        """Staging.grant past the trie: the tier's pieces of [x, y), in order, as ``g.unheld`` (a held host copy lent
        to the grant). Where they stop."""
        while x < y:
            got = self._land_piece(g.keys, x, y)
            if got is None:
                break
            r, c, b = got
            if not c.main:
                self._land_lend(g.ref, r)
            g.unheld.append((r, x, b, c.loc))
            self.counters["grant_tier_" + ("p_blocks" if c.main else "host_blocks")] += b - x
            x = b
        return x

    def _land_piece(self, keys, x, y):
        """(run, copy, end) of the tier's piece of [x, y) from block x: a landed entry's kept host copy, else its main
        copy in P HBM; or a victim's held host copy (queued or in flight). None: the tier does not hold block x."""
        k = keys[x]
        r = self._tier_index.get(k)
        if r is not None and r.pos0 <= x < r.end and r.keys[x - r.pos0] == k:
            cs = [c for c in r.ext if c.a <= x < c.b and (r in c.loc.tier_kept if not c.main else c.loc.tier)]
        else:
            r = self._land_victims.get(k)
            if r is None or not (r.pos0 <= x < r.end and r.keys[x - r.pos0] == k):
                return None
            cs = [c for c in r.ext if c.a <= x < c.b and (r in c.loc.tier_queued or r in c.loc.tier_flying)]
        c = next((c for c in sorted(cs, key=lambda c: c.main)  # (a host copy first: no P member is read)
                  if c.slots is not None and not c.loc.lost and c.loc.loc.readable), None)
        if c is None:
            return None
        b, z = min(c.b, y), x + 1
        while z < b and keys[z] == r.keys[z - r.pos0]:
            z += 1
        return r, c, z

    def settle_grant(self, ref, now=None):
        """Staging.settle_grant; the runs lent to the grant are lent no more: the releases held back for them go out,
        and their hosts take back what a write may need now (_settle)."""
        out = Staging.settle_grant(self, ref, now)
        if ref not in self._land_runs:
            return out
        return self._settle(self._lent_end(ref, out))

    # ------------------------------------------------------------------ the victims' held copies
    def _evict_new(self, r):
        self._land_victims[r.keys[0]] = r

    def _evict_split(self, r, k):
        """TierLent._evict_split; the piece is indexed."""
        head = TierLent._evict_split(self, r, k)
        self._land_victims[head.keys[0]] = head
        self._land_victims[r.keys[0]] = r
        return head

    def _evict_release(self, r, st, out, why, which=None):
        """TierLent._evict_release; a victim no copy of which is left at st leaves the index."""
        n = TierLent._evict_release(self, r, st, out, why, which)
        if r.keys and self._land_victims.get(r.keys[0]) is r and not any(c.loc is st for c in r.ext):
            del self._land_victims[r.keys[0]]
        return n

    def _tier_complete(self, mv, slots):
        r = mv.run
        if r.keys and self._land_victims.get(r.keys[0]) is r:
            del self._land_victims[r.keys[0]]  # (landed: in the tier's own index now)
        return TierEvict._tier_complete(self, mv, slots)

    # ------------------------------------------------------------------ invariants
    def check(self):
        """TierLent's invariants; the victims' index names each by its first key."""
        TierLent.check(self)
        assert all(r.keys and r.keys[0] == k for k, r in self._land_victims.items())
        return True
