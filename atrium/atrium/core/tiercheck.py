"""Tier-only invariant checks, including detached parked entries and unowned source descriptors.

The ordinary directory keeps its original checker. This checks the same host invariants and separately accounts
for detached entries; their keys need not be prefix closed and never belong to the host policy trie.
"""
from __future__ import annotations

import collections

from .config import CTX, GEN, GPU, HOST


class TierCheck:
    def _check_tier_holders(self):
        """The holder index (TierRescue._tier_hold) equals a scan of the live pins and lease ranges on entries."""
        scan, back = collections.defaultdict(set), collections.defaultdict(set)
        for h, named in [(rq, rq.pins) for rq in self.reqs.values()] + [(l, l.ranges) for l in self.leases.values()]:
            for r, _, _, _ in named:
                if r in self._tier_entries:
                    scan[r].add(h)
                    back[h].add(r)
        assert {r: set(hs) for r, hs in self._tier_holders.items()} == scan, "tier holder index"
        assert {h: set(rs) for h, rs in self._tier_holds.items()} == back, "tier holds"

    def check(self):
        """Verify every structural and accounting invariant; raises AssertionError. O(everything): tests only."""
        self._check_layout()
        self._check_grants()  # (prefix streaming: the grants, their staging moves and the staged copies)
        self._check_eligible()  # (what the scans of a location keep about its runs: eligible.py)
        if self._op is not None:
            self._check_one_pool()  # (one_pool: a parked run is busy where it is parked)
        self._check_tier_holders()
        exp_used = {st: collections.Counter() for st in self.states}
        exp_secondary = {st: collections.Counter() for st in self.states}
        ordinary = list(self.lru_runs)
        entries = list(self._tier_entries)
        runs = ordinary + entries
        assert len(set(runs)) == len(runs)
        nkeys = 0
        for r in runs:
            assert r.keys, r
            if r in self._tier_entries:
                assert r not in self.lru_runs and r.parent is None and not r.children
                assert all(r not in st.runs for st in self.states)
            else:
                nkeys += len(r.keys)
                for i, k in enumerate(r.keys):
                    assert self.index.get(k) is r, (r, i)
                if r.parent is not None:
                    assert r in r.parent.children
                    assert r.parent.pos0 < r.pos0 <= r.parent.end, (r, r.parent)
                    assert r.parent in self.lru_runs
                else:
                    assert r.pos0 == 0, r
                for ch in r.children:
                    assert ch.parent is r
                x = r.pos0
                for c in sorted((c for c in r.ext if c.main), key=lambda c: c.a):
                    assert c.a == x, (r, r.ext)
                    x = c.b
                assert x == r.end, (r, r.ext)
            mains = sorted((c for c in r.ext if c.main), key=lambda c: c.a)
            per_loc = collections.defaultdict(list)
            secondary_at = collections.Counter()
            for c in r.ext:
                assert r.pos0 <= c.a < c.b <= r.end, (r, c)
                assert c.pins >= 0 and c.leases >= 0 and c.moving >= 0, c
                assert c.main or c.busy() or c.secondary or r in c.loc.tier_kept, ("idle non-main copy", r, c)
                assert not c.secondary or (self.pc.copies and not c.main and not c.busy()), ("secondary state", r, c)
                if c.offered:  # (its process may drop it any moment; a read waits until it is secured)
                    assert c.loc.loc.kind == GPU and (c.loc.loc.role == GEN or (
                        c.loc.loc.role == CTX and self.pc.ctx_pool)), ("offered off a gen / ctx-pool GPU", r, c)
                    # (a tier location's: a local read pins it, a hand-off leaves it a working copy until reaped)
                    # (a transfer hold reads it: offered until its process's next offer leaves it out)
                    kept = c.secondary or c.leases and not c.main and self.pc.transfer_holds
                    assert c.loc.tier or not c.pins and (c.main or kept), ("offered copy in use", r, c)
                    assert kept or r in c.loc.offer_runs, ("offered main not listed", r, c)
                assert c.slots is None or len(c.slots) == c.b - c.a, ("slot count", r, c, len(c.slots))
                per_loc[c.loc].append(c)
                if c.secondary:
                    exp_secondary[c.loc]["fa"] += c.b - c.a
                    secondary_at[c.loc] += c.b - c.a
                elif r not in self._tier_entries or c.loc.loc.kind != HOST:
                    exp_used[c.loc]["fa"] += c.b - c.a
            assert dict(secondary_at) == r.secondary_at, (r, dict(secondary_at), r.secondary_at)
            for st in r.secondary_at:
                assert r in st.secondary_runs, (r, st.loc)
            for st, cs in per_loc.items():
                cs.sort(key=lambda c: c.a)
                for c1, c2 in zip(cs, cs[1:]):
                    assert c1.b <= c2.a, ("two copies at one location", r, c1, c2)
            locs = collections.Counter()
            for c in mains:
                locs[c.loc] += c.b - c.a
            assert dict(locs) == r.locs, (r, dict(locs), r.locs)
            for st in r.locs:
                assert r in st.runs or r in self._tier_entries and st.tier
            assert sorted(r.snaps) == r.snap_q
            nsp = 0
            for q, sn in r.snaps.items():
                assert sn.run is r and sn.q == q and r.pos0 < q <= r.end
                assert sn.rb >= 0
                if sn.secondary:
                    nsp += 1
                    assert sn not in self.lru_snaps and sn in sn.loc.secondary_snaps and sn not in sn.loc.snaps
                    assert sn.pred is None and not sn.succ and not sn.busy(), sn
                    for lc, nb in sn.nbytes.items():
                        exp_secondary[sn.loc][sn.loc.lc_pool[lc]] += nb
                    continue
                assert sn in self.lru_snaps and sn in sn.loc.snaps
                assert not (sn.offered and sn.moving), ("an offered snapshot is never moved", sn)
                for t in sn.succ:
                    assert t.pred is sn and not t.secondary
                if sn.pred is not None:
                    assert sn in sn.pred.succ and not sn.pred.secondary
            assert nsp == r.n_secondary_snaps, (r, nsp, r.n_secondary_snaps)
        assert nkeys == len(self.index), (nkeys, len(self.index))
        for st in self.states:
            for r in st.runs:
                assert st in r.locs
            for r in st.secondary_runs:
                assert r.secondary_at.get(st), ("stale secondary copy run", st.loc, r)
            for sn in st.secondary_snaps:
                assert sn.secondary and sn.loc is st and sn.run.snaps.get(sn.q) is sn
        nsnap = sum(len(r.snaps) - r.n_secondary_snaps for r in runs)
        assert nsnap == self.n_snap == len(self.lru_snaps)
        assert self.n_sup == sum(1 for s in self.lru_snaps if s.succ and not self._fork_valued(s))
        assert all(s.succ and not self._fork_valued(s) for s in self.sup_snaps)
        assert all(r.single and r.keys for r in self.single_runs)
        for sn in self.lru_snaps:
            for lc, nb in sn.nbytes.items():
                exp_used[sn.loc][sn.loc.lc_pool[lc]] += nb
        for sn in self._dead_snaps:  # (drop_failed_snap: out of the directory, its pages held while leases read them)
            assert sn.leases > 0 and sn.run.snaps.get(sn.q) is not sn and sn not in self.lru_snaps, sn
            assert sn.leases == sum(1 for l in self.leases.values() if l.snap is sn), sn
            for lc, nb in sn.nbytes.items():
                exp_used[sn.loc][sn.loc.lc_pool[lc]] += nb
        for rq in self.reqs.values():
            for st, nb in rq.snap_res:
                for lc, n in nb.items():
                    exp_used[st][st.lc_pool[lc]] += n
        dead = list(self._dead_runs)  # (drop_location's _hold_cut: copies past a cut, held until their holders end)
        for r in dead:
            assert not r.keys and r not in self.lru_runs and not r.children, r
            for c in r.ext:
                assert not c.main and not c.secondary and not c.moving and (c.pins or c.leases), ("held copy", r, c)
                exp_used[c.loc]["fa"] += c.b - c.a
        # pins / leases / moving: on every block, the count equals the number of holders whose range covers it
        pin_ranges = [x for rq in self.reqs.values() for x in rq.pins]
        lease_ranges = [x for l in self.leases.values() for x in l.ranges]
        assert all(a < b for _, a, b, _ in pin_ranges + lease_ranges)  # (none empty: _cut_holders skips a walk)
        move_ranges = [(mv.run, mv.a, mv.b, self.ls[mv.src]) for mv in self.moves.values() if mv.kind == "fa"]
        for field, ranges in (("pins", pin_ranges), ("leases", lease_ranges), ("moving", move_ranges)):
            for r in runs + dead:
                for c in r.ext:
                    # count holders covering each block of c; must be uniform and equal to the field
                    pts = sorted({c.a, c.b} | {x for rr, a, b, st in ranges if rr is r and st is c.loc
                                               for x in (a, b) if c.a < x < c.b})
                    for x0, x1 in zip(pts, pts[1:]):
                        k = sum(1 for rr, a, b, st in ranges if rr is r and st is c.loc and a <= x0 and b >= x1)
                        assert k == getattr(c, field), (field, r, c, k)
        for sn in self.lru_snaps:
            assert sn.leases == sum(1 for l in self.leases.values() if l.snap is sn), sn
            assert sn.moving == sum(1 for mv in self.moves.values() if mv.snap is sn), sn
        reserved = collections.Counter()  # (uncounted locations: FA blocks of moves on their way there)
        for mv in self.moves.values():
            dst = self.ls[mv.dst]
            if mv.kind == "fa" and dst.working is not None:
                reserved[dst] += mv.b - mv.a
            elif mv.kind == "fa":
                exp_used[dst]["fa"] += mv.b - mv.a
            else:
                for lc, n in mv.snap.nbytes.items():
                    exp_used[dst][dst.lc_pool[lc]] += n
        for st in self.states:
            if st.working is not None:  # (Location.uncounted: its FA copies are kept apart from used)
                w = st.fa_bytes(exp_used[st].pop("fa", 0))
                assert abs(st.working - w) < 1e-3 * max(1, w) + 1, (st.loc, st.working, w)
                exp_used[st]["fa"] = reserved[st] + st.landed
            want = collections.Counter()
            for p, bpb in st.fa_pools:
                want[p] += exp_used[st]["fa"] * bpb
            for k, v in exp_used[st].items():
                if k != "fa":
                    want[k] += v
            for p in st.cap:
                assert abs(st.used[p] - want[p]) < 1e-3 * max(1, want[p]) + 1, (st.loc, p, st.used[p], want[p])
            # planned_apart: planned is the part of used the requests' unreported landings hold
            wpl = collections.Counter()
            for rq in self.reqs.values():
                if rq.planned and rq.loc is st:
                    wpl.update(rq.planned)
            for p in st.cap:
                assert abs(st.planned[p] - wpl[p]) < 1e-3 * max(1, wpl[p]) + 1, (st.loc, p, st.planned[p], wpl[p])
                assert st.planned[p] <= st.used[p] + 1e-3 * max(1, st.used[p]) + 1, (st.loc, p, st.planned[p])
            wsp = collections.Counter()
            for p, bpb in st.fa_pools:
                wsp[p] += exp_secondary[st]["fa"] * bpb
            for k, v in exp_secondary[st].items():
                if k != "fa":
                    wsp[k] += v
            for p in st.cap:
                assert abs(st.secondary[p] - wsp[p]) < 1e-3 * max(1, wsp[p]) + 1, (st.loc, p, st.secondary[p], wsp[p])
            wss = collections.Counter()
            for sn in st.secondary_snaps:
                for name, n in sn.nbytes.items():
                    wss[st.lc_pool[name]] += n
            for p in st.cap:
                assert abs(st.secondary_snap[p] - wss[p]) < 1e-3 * max(1, wss[p]) + 1, (st.loc, p, "secondary_snap")
            # secondary copies only ever occupy free space (checked after every public call has settled); a ctx's
            # private copies are what its engine reports, counted in its report already
            if not self._grew and (st.secondary_runs or st.secondary_snaps) and not self._private(st):
                assert st.over() <= 1e-3 * st.total_cap() + 1, ("secondary copies beyond capacity", st.loc, st.over())
            hb = sum(st.fa_bytes(c.b - c.a) for r in runs for c in r.ext if c.main and c.loc is st)
            assert abs(st.main_bytes - hb) < 1 + 1e-9 * hb, (st.loc, st.main_bytes, hb)
            pb = sum(st.fa_bytes(c.b - c.a) for r in runs for c in r.ext if c.main and c.pins and c.loc is st)
            assert abs(st.pinned_main - pb) < 1 + 1e-9 * pb, (st.loc, st.pinned_main, pb)
            lb = sum(c.b - c.a for r in runs + dead for c in r.ext
                     if c.loc is st and c.leases and not (c.main and c.pins))
            assert st.lease_blocks == lb, (st.loc, st.lease_blocks, lb)
        for k, r in self._tier_index.items():
            assert r in self._tier_entries and k in r.keys
            i = r.pos0 + r.keys.index(k)
            assert any((c.main and c.loc.tier or r in c.loc.tier_kept) and c.a <= i < c.b for c in r.ext)
        for st in self.states:
            assert st.tier_out == 0, ("rescue source slots are not held", st.loc, st.tier_out)
        return True
