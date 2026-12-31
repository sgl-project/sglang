"""Request paths selected once when the directory enables the prefill HBM tier.

The ordinary Directory methods retain their tier-off implementation, including their calls and counters.
These methods add the tier's homes, sources, offered-page rules and run state only to a tier-enabled directory.
"""
from __future__ import annotations

import copy
from itertools import repeat

from .config import GEN
from .directory import Directory, Req, _slice
from .tierstate import TierRun as Run
from .types import Drop, Lease, Move


class TierReq(Req):
    """A request remembers the loaded prefix that the ordinary trie had already dropped."""
    __slots__ = ("tier_read",)

    def __init__(self, ref, keys, loc):
        super().__init__(ref, keys, loc)
        self.tier_read = 0


class TierRequests:
    """The tier-enabled acquire and publish paths."""

    def _lookup(self, keys, now, _observe):
        """Keep the ordinary plan, then extend it through contiguous, landed tier fragments.

        The ordinary index stays prefix-closed. The tier's index need not be: an ancestor may have been dropped
        since its descendant landed, so only a continuation of the prefix already found can extend a lookup.
        """
        p = Directory._lookup(self, keys, now, _observe)
        if not self.block_resume or p.resume_blocks != p.matched_blocks:
            return p
        x, n = p.resume_blocks, len(keys)
        while x < n:
            r = self._tier_index.get(keys[x])
            if r is None or not r.pos0 <= x < r.end:
                break
            c = next((c for c in r.ext if c.main and c.loc.tier and not c.loc.lost and c.loc.loc.readable
                      and c.a <= x < c.b), None)
            if c is None:  # (its P main went: its kept host copy is its main now, until a write takes it)
                c = next((c for c in r.ext if r in c.loc.tier_kept and not c.loc.lost and c.loc.loc.readable
                          and c.a <= x < c.b), None)
                if c is None:
                    break
            b = min(c.b, n)
            y = x
            while y < b and keys[y] == r.keys[y - r.pos0]:
                y += 1
            if y == x:
                break
            p._segs.append((r, x, y, c.loc))
            if p.fa_sources and p.fa_sources[-1][0] is c.loc.loc and p.fa_sources[-1][2] == x:
                p.fa_sources[-1] = (c.loc.loc, p.fa_sources[-1][1], y)
            else:
                p.fa_sources.append((c.loc.loc, x, y))
            x = y
        if x > p.resume_blocks:
            p._tier_base_matched = p.matched_blocks
            p.resume_blocks = p.matched_blocks = x
            p.est_cost = self.cfg.cost_ms(x, n - x)
            p.pending_ref, p.pending_blocks = None, 0
            if self.pc.dedupe and x < n:
                self._pending(p, keys, x, n)
        return p

    def credit(self, plan, now=None, probe=None):
        """Directory.credit of a plan's ordinary prefix alone: a tier-extended plan's matched tail is only in the tier
        index, and its lookup already updated the detached entries' own features (TierChain.lookup)."""
        if not hasattr(plan, "_tier_base_matched"):
            return Directory.credit(self, plan, now, probe)
        view = copy.copy(plan)
        view.matched_blocks = min(plan._tier_base_matched, plan.matched_blocks)
        view.resume_blocks = min(plan.resume_blocks, view.matched_blocks)
        return Directory.credit(self, view, now, probe)

    def acquire(self, plan, dst, req_ref, now=None, keys=None, meta=None, dedupe_source=True):
        """Lease the plan's sources and register request `req_ref` with its working copy at `dst`. Returns a Lease
        whose `loads` are the moves (source -> dst) the mover must perform; release the lease when they landed.
        `keys`: the request's whole chain when the plan was looked up on a prefix of it (later calls -- publish,
        hand-off, finish -- then cover the whole chain). `dedupe_source` False: the request does not compute yet (an
        engine's queued request whose landing starts early); in-flight dedupe makes no lookup wait for it until
        dedupe_source(req_ref)."""
        self.calls["acquire"] += 1
        if now is not None:
            self.now = now
        if plan.version != self.version:
            plan = self.lookup(plan.keys, _observe=False, exclude_roles=plan.exclude_roles)
        if req_ref in self.reqs:
            raise KeyError(f"request {req_ref!r} already registered")
        st = self.ls[dst]
        rq = TierReq(req_ref, plan.keys if keys is None else keys, st)
        matched = getattr(plan, "_tier_base_matched", plan.matched_blocks)
        rq.cold = min(plan.resume_blocks, matched) < self.pc.cold_frac * len(rq.keys)
        if meta:  # engine-visible request facts for the reuse predictor: max_tokens, system-prompt class
            rq.mt = int(meta.get("max_tokens", 0) or 0)
            rq.cls = meta.get("cls")
        if self.pc.dedupe and plan.matched_blocks < len(rq.keys):
            rq.first = rq.keys[plan.matched_blocks]
            rq.snap_at = tuple(plan.snap_at or ())
            rq.rb = plan.snap_rb
            if dedupe_source:
                self.inflight.setdefault(rq.first, []).append(rq)
            else:
                rq.later, rq.first = rq.first, None
        loads, ranges, unoffered, tier_pins, tier_ranges = [], [], [], [], []
        pick = self.pc.copies
        pl = {} if st.planned_on else None  # (planned_apart: what the loads' working copies add to used here)
        for r, a, b, src in plan._segs:
            if r in self._tier_entries:
                rq.tier_read = max(rq.tier_read, b)
                if src is st:
                    # The service names local sources through the request's pins; its rank copies the parked pages
                    # into the request's own pages. These pins belong only to the detached tier entry.
                    self._range_add(r, a, b, src, "pins", 1)
                    rq.pins.append((r, a, b, src))
                    tier_pins.append(r)
                else:
                    self._range_add(r, a, b, src, "leases", 1)
                    ranges.append((r, a, b, src))
                    tier_ranges.append(r)
                    loads.append(Move(src.loc, dst, "fa", src.fa_bytes(b - a), "load", run=r, a=a, b=b,
                                      id=next(self._tier_ids)))
                r.last_use = self.now
                self._merge(r)
                continue
            if src is st:
                self._range_add(r, a, b, st, "pins", 1)
                rq.pins.append((r, a, b, st))
            else:
                for x, y, s in (self._pick_sources(r, a, b, src, st) if pick else ((a, b, src),)):
                    if s is st:  # a secondary copy right here: zero load
                        self._ensure_copy(r, x, y, st, main=False, pin=1)
                        self.counters["load_local_bytes"] += st.fa_bytes(y - x)
                    else:
                        self._range_add(r, x, y, s, "leases", 1)
                        ranges.append((r, x, y, s))
                        u0 = dict(st.used) if pl is not None else None
                        self._unoffer(r, x, y, st, unoffered, mains=False)  # (the landing's pages replace them)
                        self._ensure_copy(r, x, y, st, main=False, pin=1)
                        for p in u0 or ():
                            pl[p] = pl.get(p, 0.0) + st.used[p] - u0[p]
                        loads += self._loads(r, x, y, s, dst, plan.exclude_roles)
                        if s is not src:
                            self.counters["load_from_secondary_bytes"] += st.fa_bytes(y - x)
                    rq.pins.append((r, x, y, st))
            self._merge(r)
        sn = plan._snap
        if sn is not None:
            if sn.secondary:
                self._snap_promote(sn)  # a speculative candidate proved useful: a fork snapshot from now on
            elif self.pc.fork_snapshots and (sn.kind == "fork" or sn.succ):
                # a resume at a fork point (a snapshot with a continuation beyond it): its hazard learns
                if sn.fork_uses == 0:
                    sn.kind = "fork"
                    sn.fork_uses = 1
                    self.fork.on_create()
                    self.sup_snaps.pop(sn, None)
                else:
                    self.fork.on_use(sn.fork_uses, self.now - sn.last_fork_use)
                    sn.fork_uses += 1
                sn.last_fork_use = self.now
                self.counters["fork_hits"] += 1
            sn.leases += 1
            self._cmark.add(sn.run)  # (a changed run: what the scans knew of it is unknown again, eligible.py)
            self.stats.observe_snapshot(bool(sn.succ) and sn.kind != "fork")
            self._touch_snap(sn)
            if sn.loc is not st:
                st.add_bytes(sn.nbytes)
                rq.snap_res.append((st, sn.nbytes))
                for lc, n in (sn.nbytes.items() if pl is not None else ()):
                    pl[st.lc_pool[lc]] = pl.get(st.lc_pool[lc], 0.0) + n
                loads.append(Move(sn.loc.loc, dst, "snap", sn.total, "load", snap=sn, id=next(self._ids)))
        if matched:
            r = self.index[plan.keys[matched - 1]]
            self._touch_path(r)
            if st.tier:
                self._tier_home(r, st)
            if self._hint:
                self._hint_matched(r)
            if self.pr is not None:
                x = r
                while x is not None:
                    self.pr.used(x.keys[0], self.now)
                    if x.parent is None or x.parent.pos0 == 0:
                        x.turns += 1  # (the lineage root: one more request resumed through the session)
                    x = x.parent
            if plan.resume_blocks:
                while r is not None:  # resumed through: no longer a cold one-shot chain
                    r.cold = False
                    r = r.parent
        if self._es is not None:
            self._es_arrive(plan, rq.keys, rq)
        if pl:
            rq.planned = pl
            st.add_planned(pl)
        self._lease_ids += 1
        lease = Lease(self._lease_ids, rq, ranges, sn, loads, self.now, secure=self._to_secure(plan._segs, st),
                      pins=self._to_pin(ranges))
        if self._yix is not None:  # (d_yield: its path is read until its release, core/yields.py)
            lease.yread = self._yield_lease(plan)
        self._snap_secure(lease)  # (an offered snapshot: its process confirms it first, snapoffer.py)
        for mv in loads:
            if mv.after is not None:
                mv.after.followers.append((lease, mv.run, mv.a, mv.b))
        self.leases[lease.id] = lease
        rq.lease = lease
        self.reqs[req_ref] = rq
        for h, held in ((rq, tier_pins), (lease, tier_ranges)):  # (indexed once registered: _tier_named)
            for r in held:
                self._tier_hold(h, r)
        if self._mx is not None:
            self._mx.acquire(plan, st, req_ref, lease)
        self.version += 1
        lease.drops = self._settle(unoffered)
        return lease


    def _loads(self, r, a, b, src, dst, roles=()):
        """Load moves for blocks [a, b) of r from src: parts whose source copy is the source of an in-flight move
        read that move's destination after it lands, but a tier location's (its pulls are paced: the source is read
        at once). With `load_moving_source`, a gen GPU source the plan may read (not of the excluded `roles`) is read
        at once too: its lease keeps the copy until the read ends, and the move completes under it."""
        out = []
        x = a
        moving = self.moves_by_run.get(r, ())
        if moving and self.pc.load_moving_source and src.loc.role == GEN and not self._excluded(src, roles):
            moving = ()  # (the plan reads the gen's copy itself)
        for mv in sorted(moving, key=lambda m: m.a):
            if mv.src is not src.loc or mv.b <= x or mv.a >= b or self.ls[mv.dst].tier:
                continue
            lo, hi = max(x, mv.a), min(b, mv.b)
            if lo > x:
                out.append(Move(src.loc, dst, "fa", src.fa_bytes(lo - x), "load", run=r, a=x, b=lo, id=next(self._ids)))
            out.append(Move(mv.dst, dst, "fa", src.fa_bytes(hi - lo), "load", run=r, a=lo, b=hi, after=mv,
                            id=next(self._ids)))
            x = hi
        if x < b:
            out.append(Move(src.loc, dst, "fa", src.fa_bytes(b - x), "load", run=r, a=x, b=b, id=next(self._ids)))
            if src.loc.role == GEN:
                busy = any(c.pins for c in r.ext if c.loc is src and c.a < b and c.b > x)
                self.counters["load_from_gen_inflight_bytes" if busy else "load_from_gen_rest_bytes"] += \
                    src.fa_bytes(b - x)
        return out


    def publish_fa(self, keys, a, b, location, slots=None, req=None, now=None, settle=True):
        """Blocks [a, b) of `keys` are resident at `location` (its engine's pages: add_fa's `engine`). New
        blocks get their main copy there; blocks that already have a main copy become a working copy of `req` (or,
        without a request, are redundant and come back as a drop order). Blocks beyond a gap are not recorded.
        `settle` False: the caller settles once it is done."""
        self.calls["publish_fa"] += 1
        if now is not None:
            self.now = now
        drops = []
        st = self.ls[location]
        rq = self.reqs.get(req) if req is not None else None
        b = min(b, len(keys))
        if a >= b:
            return drops
        m = self._match(keys, b)
        if m < a and (rq is None or rq.tier_read < a):
            self.counters["publish_gap"] += 1
            return drops
        if m < b:
            newkeys = keys[m:b]
            newkeys = newkeys if isinstance(newkeys, list) else list(newkeys)
            parent = self.index[keys[m - 1]] if m else None
            ghost = self._hint_ghost(newkeys[0]) if self._hint else None
            if parent is not None and parent.end == m and not any(c.pos0 == m for c in parent.children):
                run = parent
                run.keys.extend(newkeys)
                self._cmark.add(run)
                self._touch(run)
            else:
                run = Run(m, newkeys, parent, self.now, next(self._ids))
                if parent is not None:
                    parent.children.append(run)
                    self._cmark.add(parent)
                self.lru_runs[run] = None
                if rq is not None and rq.cold:
                    run.cold = True
                if rq is not None:
                    run.cls = rq.cls if rq.cls is not None else rq.keys[0]
                if self._hint:
                    run.single, run.long_idle = ghost is None, parent.long_idle if parent is not None else 0
            if ghost is not None:
                self._hint_back(run, ghost, rq)
            if rq is not None:
                run.mt = rq.mt
            self.index.update(zip(newkeys, repeat(run)))
            if self.pc.tier_second_first:
                self.tier_seconds(keys, m, b)
            cut = max(a, m)
            if m < cut:
                # A caller publishing only its computed suffix also confirms the tier prefix was loaded. The
                # service publishes the whole prefix with slots; suffix-only callers have no slots for this part.
                self._new_copy(run, m, cut, st, True, pins=1 if rq else 0, engine=True)
            self._new_copy(run, cut, b, st, True, pins=1 if rq else 0, slots=_slice(slots, cut - a, None), engine=True)
            if st.tier:
                run.home = st
            if rq:
                rq.pins.append((run, m, b, st))
            self._merge(run)
        if a < m:
            for r, lo, hi in self._path(self.index[keys[m - 1]], m):
                x, y = max(lo, a), min(hi, m)
                if x >= y:
                    continue
                if rq:
                    self._unoffer(r, x, y, st, drops, mains=False)  # (the request's own pages replace them)
                    self._ensure_copy(r, x, y, st, False, 1, slots=None if slots is None else (a, slots), engine=True)
                    rq.pins.append((r, x, y, st))
                    self._merge(r)
                else:
                    for c in r.ext:
                        if c.main and c.loc is not st and c.a < y and c.b > x:
                            nb = st.fa_bytes(min(c.b, y) - max(c.a, x))
                            drops.append(Drop(location, "fa", nb, "redundant", max(c.a, x), min(c.b, y), run=r))
                            self.counters["drop_redundant_bytes"] += nb
        if rq is not None and rq.first is not None:
            self._uninflight(rq)
        if rq is not None:
            rq.later = None
        if self._mx is not None and rq is not None:
            self._mx.publish_fa(req, st)
        self.version += 1
        return self._settle(drops) if settle else drops

    def transfer_main(self, req_ref, to_location, now=None, slots=None):
        """A hand-off also reports tier-loaded pages when the caller did not publish them separately."""
        rq = self.reqs[req_ref]
        m = self._match(rq.keys, len(rq.keys))
        out = []
        if m < rq.tier_read:
            out = self.publish_fa(rq.keys, m, rq.tier_read, to_location,
                                  slots=_slice(slots, m, rq.tier_read), req=req_ref, now=now)
        out = out + Directory.transfer_main(self, req_ref, to_location, now, slots)
        self._tier_unhold(rq)  # (its pins on the tier entries it read are gone)
        return out


    def _to_secure(self, segs, dst=None):
        """Directory._to_secure, but not the copies at a tier location: `dst`'s process checks its own as it reads; a
        peer's read is checked after it (epochs)."""
        peers = self.pc.ctx_tier_peers
        return Directory._to_secure(self, [x for x in segs if not (x[3].tier and (x[3] is dst or peers))])

