"""The chain tier's P side: its entries' ranks in one value order, the destination of a victim, and the publication
of touched entries (chain eviction itself: tierevict.py).

A victim's copy lands in its P's own pages: the P's free pages first, then its cheapest completed pages ranked at or
below the victim (the P's stage 0 picks them when the pull reaches it). Nothing is reserved ahead and no copy waits for
credit. A selected unit's full native priority is inherited uniformly by its exact subranges. Splitting a transfer
never invents a different marginal page-value policy. With ctx_tier_spread (TierSpread) a victim takes every P's free
pages before any landed page, then the lowest-ranked landed pages of all P's.
"""
from __future__ import annotations

import heapq
import math
from itertools import chain
from dataclasses import dataclass

from .directory import Directory, Unit
from .tierpolicy import TierPolicy
from .tierrescue import TierRescue
from .transferholds import TransferHolds
from .tierrank import RankIndex, chain_ranked, chain_sync, page_key as _page_key, priority_view, snapshot as _snapshot


#: the rank of a tier entry that is a second copy (PolicyConfig.tier_second_first): after free pages, below every copy
SECOND = (0, (0.0,))
#: the value a P range a read holds is published at: above every rank, so no pull and no prefill of its P takes it
HELD = (2,)


@dataclass
class TierPublish:
    """Update completed P pages' local reclaim priority, without moving bytes (``hit``: after a plan's hit; else a
    rank that changed with time)."""
    loc: object
    slots: object
    value: object
    hit: bool = True


class TierChain:
    """Installed only for ctx_tier_chain, with TierEvict; the tier-off and other tier paths keep their methods."""

    def _init_chain(self):
        assert not self._tier_entries
        self._tier_entries = RankIndex(self._chain_indexed(), self._hint and (*self._hint, self._dead_age()), self._ev)
        self._tier_plan_touched = {}
        self._tier_seen = {}  # (tier_taken) P location -> the last pull its stage 0 took before its last free report
        self._chain_skip = None  # (ctx_tier_requeue_refused) the P a requeued victim's next plan leaves out

    def lookup(self, keys, now=None, _observe=True, exclude_roles=None):
        """A selected tier source is a hit when the final plan names it, before acquisition or any byte transfer."""
        plan = Directory.lookup(self, keys, now, _observe, exclude_roles)
        if not _observe or not hasattr(plan, "_tier_base_matched"):
            return plan
        # TierRequests extends the ordinary prefix by appending tier segments; role cuts rebuild the same form.
        seen, roots, terminal = set(), set(), plan._segs[-1][0].policy[0].rid
        for r, a, b, src in plan._segs:
            if r not in self._tier_entries:
                continue
            if not src.tier:  # (a promoted entry's kept host copy: tier_evict_promoted_hit_blocks)
                self.counters["tier_evict_promoted_hit_blocks"] += b - a
                if self.pc.tier_kept_lru:  # (the newest kept copy there: the last a write takes, as tier-off LRU)
                    src.tier_kept[r] = self._evict_age = self._evict_age + 1
                    src.tier_kept.move_to_end(r)
            if r in seen:
                continue
            seen.add(r)
            snap, root = r.policy[0], r.policy_root
            r.second = False  # (the plan reads it: the trie no longer holds its blocks)
            if (snap.rid == terminal and snap not in seen and (self.pc.ladder or self._hint)
                    and self.now - r.last_use >= self.pc.cap_seen_frac * self.pc.max_idle_s):
                snap.long_idle += 1  # (once per lookup, as for the native run: a victim's parts share one snapshot)
            seen.add(snap)
            # Native lookup/acquire feature updates, confined to the detached policy context. Observing an
            # additional tier hit must not train the host's shared reuse model or change its later victims.
            r.last_use = snap.last_use = root.last_use = self.now
            snap.cold = root.cold = False
            if self._hint:
                snap.single = root.single = False
            if self.pr is not None and root not in roots:
                root.turns += 1
            roots.add(root)
            self._tier_plan_touched[r] = None
        return plan

    def tier_seconds(self, keys, m, b, pos0=0):
        """(tier_second_first) Blocks [m, b) of ``keys`` (keys[0]: block pos0) got main copies elsewhere: the tier
        entries whose blocks are all in ``keys`` up to b are second copies now (a key names every block before it, so
        the entry's last one tells; past a fork its blocks have no other copy). One index read a block."""
        for r in dict.fromkeys(map(self._tier_index.get, keys[m:b])):
            if (r is not None and pos0 <= r.pos0 and r.end <= pos0 + b and r.keys[-1] == keys[r.end - 1 - pos0]
                    and not r.second and r in self._tier_entries):
                self._tier_second(r)

    def _tier_second(self, r):
        """Entry r is a second copy: its P pages, and its kept host slots, are the next taken."""
        r.second = True
        self._tier_entries.dirty.add(r)
        self.counters["tier_second_blocks"] += len(r.keys)
        for c in r.ext:
            kept = c.loc.tier_kept
            if r in kept:
                kept[r] = next(iter(kept.values())) - 1
                kept.move_to_end(r, last=False)

    def tier_touch(self, plan, now):
        """(tier_advice_touch) An ADVICE or READVICE named ``plan``'s rows of P-tier entries at a P: each such entry is
        used now, as an observed lookup's hit makes it (its last use; touched: its rank goes out at the next
        tier_plan_updates), so its P's prefill takes its lower pages first. Returns how many it touched."""
        n = 0
        for r, _a, _b, src in plan._segs:
            if src.tier and r in self._tier_entries:
                if r.last_use < now:
                    r.last_use = r.policy[0].last_use = r.policy_root.last_use = now
                self._tier_plan_touched[r] = None
                n += 1
        return n

    def tier_plan_updates(self):
        """The tick's background publication: the touched entries' ranks (hits, coalesced), then with the rank index
        every entry whose rank changed since it was published (under evict_hint a class changes with the age alone),
        in insertion order: a P reclaims its lowest pages by the values it was sent."""
        touched, self._tier_plan_touched, out = self._tier_plan_touched, {}, []
        if touched:
            view = priority_view(self, self.now)
            for r in touched:
                if r not in self._tier_entries:
                    continue
                rank = self._chain_priority(r, self.now, view=view)
                out += [TierPublish(c.loc.loc, c.slots, HELD if c.leases else rank) for c in r.ext
                        if c.main and c.loc.tier]
                r.advertised = rank
        if self._chain_indexed():  # (a value order key changes with time: its pages keep their published values)
            self._chain_sync(self.now)
            ix = self._tier_entries
            for r in sorted(ix.unadvertised, key=lambda r: r.seq):
                if r.ranked != r.advertised:
                    out += [TierPublish(c.loc.loc, c.slots, HELD if c.leases else r.ranked, False) for c in r.ext
                            if c.main and c.loc.tier]
                    r.advertised = r.ranked
            ix.unadvertised.clear()
        return out

    def _chain_policy(self, u):
        end = u.a + round((u.nbytes - sum(s.total for s in u.snaps)) / self.cfg.fa_block_bytes)
        r = _snapshot(u.run, end, self.pc.kind == "oracle")
        r.single = u.run in self.single_runs
        for s in u.run.ses or ():
            if s.at > u.a:
                r.ses[s] = s.snaps[r] = None
        fallback = u.a
        if u.snaps:
            p = getattr(u, "tier_pred", u.snaps[-1].pred)
            fallback = min(p.q if p is not None else 0, u.a)
        return r, u.a, end, u.nbytes, fallback, not self.block_resume and not u.snaps

    def _chain_priority(self, r, now, view=None):
        """Native unit priority at now, in one order with every P page (free pages rank below every copy)."""
        if r.second:
            return SECOND
        snap, a, end, nbytes, fallback, dead = r.policy
        if r.last_use > snap.last_use:
            snap.last_use = r.last_use
            if self.pc.kind != "lru":
                r.policy_root.last_use = max(r.policy_root.last_use, r.last_use)
            if self.pc.kind == "oracle":
                x = snap.parent
                while x is not None:
                    x.last_use = max(x.last_use, r.last_use)
                    x = x.parent
        if self._es is not None:
            return 1, self._es_rank(snap.ses, snap.last_use)
        # (an LRU order key reads only the snapshot's last use: the rank changes only with it)
        static = self.pc.kind == "lru" and not self._hint and not self._oracle_alive
        if static:
            sig = snap.last_use
            if r.rank_memo is not None and r.rank_memo[0] == sig:
                return r.rank_memo[1]
            view = self if view is None else view  # (nor any predictor or hint state: no private view is needed)
        view, age = priority_view(self, now) if view is None else view, now - snap.last_use
        if view.pr is not None and not static:
            # The predictor asks for only this class and lineage root. Its training table and the ordinary
            # ancestors remain untouched; even an unbounded number of known classes costs one lookup here.
            classes = self.pr.cls_ids
            view.pr.cls_ids = {snap.cls: classes.get(snap.cls, min(len(classes), 63))}
            view.pr.lineage_root = lambda run: r.policy_root
        if self.pc.kind == "lru":
            value = snap.last_use
        elif self.pc.kind == "oracle":
            value = view._oracle_v(snap, a, end, fallback, nbytes, now, age)
        else:
            value = 0.0 if dead else view._p(age, snap) * self.cfg.cost_ms(fallback, end - fallback) / max(nbytes, 1)
        if self._hint:
            view.single_runs = {snap: None} if snap.single else {}
        unit = Unit("tail", value, age, nbytes, run=snap, a=a)
        key = view._order_key()(unit)
        key = key if isinstance(key, tuple) else (key,)
        rank = 1, key
        if static:
            r.rank_memo = sig, rank
        return rank

    def drop_local(self, location, slots, now=None):
        return TierPolicy.drop_local(self, location, slots, now)

    # ------------------------------------------------------------------ a read holds its P ranges
    def _chain_held(self, c):
        """P main copy c is read now (a lease: a transfer hold or a plan's): no victim's room counts it, the next
        lowest page goes instead. Counted tier_chain_skipped_held_ranges (+ _blocks), each time a choice passes it."""
        if not c.leases:
            return False
        self.counters["tier_chain_skipped_held_ranges"] += 1
        self.counters["tier_chain_skipped_held_blocks"] += c.b - c.a
        return True

    def hold_transfer(self, req_ref, plan, now=None, also=()):
        """TransferHolds.hold_transfer; the hold is indexed under the tier entries it reads (_tier_hold: a drop of
        their ranges cuts it, as a plan lease's), and tier_hold_publish names their P ranges at HELD."""
        out = TransferHolds.hold_transfer(self, req_ref, plan, now, also)
        rq = self.reqs.get(req_ref)
        lease = None if rq is None else rq.hold
        if lease is not None:
            for r in dict.fromkeys(r for r, _, _, _ in lease.ranges if r in self._tier_entries):
                self._tier_hold(lease, r)
        return out

    def tier_hold_publish(self, req_ref):
        """[TierPublish] of the P ranges request req_ref's transfer hold reads, at HELD, for the service to send in
        the hold's own call: a P's stage 0 then takes its next lowest pages for a pull (ptierchain.py ``_take``). Its
        end republishes their rank at the next tick (release)."""
        rq = self.reqs.get(req_ref)
        lease = None if rq is None else rq.hold
        if lease is None:
            return []
        return [TierPublish(s.loc, c.slots, HELD, False) for r, a, b, s in lease.ranges
                if s.tier and r in self._tier_entries for c in r.ext
                if c.loc is s and c.main and c.leases and a <= c.a and c.b <= b]

    def release(self, lease):
        """TierRescue.release; the tier entries it read at a P are republished at their rank at the next tick."""
        touched = self._tier_plan_touched
        for r, _, _, s in lease.ranges:
            if s.tier and r in self._tier_entries:
                touched[r] = None
        return TierRescue.release(self, lease)

    def tier_taken(self, location, last):
        """P location's stage 0 had taken its pulls up to move ``last`` (the ids it gets rise) when it counted the free
        report that follows: the pulls planned there after it are in used here, not yet in its report (report_free)."""
        self._tier_seen[self.ls[location]] = last

    def _tier_runs(self, location, lost):
        """drop_local's runs at a tier location, in offer order: the entries that own a reported SID, and the ordinary
        offered runs only when a reported slot is not a SID. Any other entry would lose nothing."""
        st = self.ls[location]
        ix = self._tier_sids.get(st)
        if ix is None:
            return None
        owners = [ix[v] for v in lost if v in ix]
        ordinary, owners, entries = len(owners) < len(lost), set(owners), self._tier_entries
        return [r for r in chain(st.offer_runs, (r for r in st.secondary_runs if r not in st.offer_runs))
                if r in owners or ordinary and r not in entries]

    def _chain_free(self, st):
        """Free pages at P location st, less those its planned copies take (the reservations are in used): below 0,
        that many of its lowest pages go to copies already planned there."""
        return math.floor(st.free()[0] / st.fa_bytes(1))

    def _chain_indexed(self):
        """LRU's order key reads a snapshot's last use, and with evict_hint its age's class (with evict_value its
        cell's level), which changes at times the rank index keeps: the index serves every read (see _chain_priority,
        RankIndex)."""
        return self.pc.kind == "lru" and not self._oracle_alive

    def _ev_rebuilt(self):
        """evict_value's table was rebuilt: the rank index re-ranks the entries of the cells whose level moved."""
        if self._chain_indexed():
            self._tier_entries.retable(self._ev.changed)

    def _es_snap(self, snap):
        """EvictSession._es_snap: the entries of ``snap`` are re-ranked at the next pass."""
        self._tier_entries.dirty.update(self._tier_entries.family.get(snap, ()))

    _chain_sync, _chain_ranked = chain_sync, chain_ranked  # (the rank index's own pass and reading: tierrank.py)

    def _chain_completed(self, now):
        view = priority_view(self, now)
        out = [(self._chain_priority(r, now, view=view), c.loc, r, c, c.b - c.a)
               for r in self._tier_entries for c in r.ext
               if c.main and c.loc.tier and not c.loc.lost and not self._chain_held(c)]
        out.sort(key=_page_key)
        return out

    def _chain_pages(self, now, lazy=False):
        """Free rows plus completed ranks, in one order, less the pages planned copies take (each location's lowest:
        _chain_free below 0). ``lazy``: an iterator that ranks no further than the caller reads."""
        free, owed = [], {}
        for st in self._tier_sids:
            if not st.lost and (n := self._chain_free(st)):
                if n > 0:
                    free.append(((0,), st, None, None, n))  # (free pages precede every copy)
                else:
                    owed[st] = -n
        free.sort(key=_page_key)
        if self._chain_indexed():
            self._chain_sync(now)
            completed = self._chain_ranked()
        else:
            completed = self._chain_completed(now)
        pages = heapq.merge(free, completed, key=_page_key)
        if owed:
            pages = _less(pages, owed)
        if (skip := self._chain_skip) is not None:
            pages = (row for row in pages if row[1] is not skip)
        return pages if lazy else list(pages)

    def _chain_target(self, r, now, source=None, cap=None):
        """The destination and its room for r: the P location whose lowest page (free pages first) ranks lowest, the
        source's node first on a tie; its room is its free pages and its own pages ranked at or below r, read only as
        far as the answer needs (to cap). Its copy starts at once into them. None: refused, why in _chain_refusal
        ("value": r is worth less than every P page; "native": there is no P page)."""
        pages = self._chain_pages(now, lazy=True)
        head = next(pages, None)
        if head is None:
            self._chain_refusal = "native"
            return None, 0
        incoming = self._chain_priority(r, now)
        if head[0] > incoming:
            self._chain_refusal = "value"
            return None, 0
        node = None if source is None else (source.loc.node if source.loc.machine is None else source.loc.machine)
        local = lambda t: (t.loc.node if t.loc.machine is None else t.loc.machine) == node
        st, first, n = None, None, 0
        for rank, t, _, _, size in chain((head,), pages):  # (ascending rank: no later page is at or below r)
            if rank > incoming or cap is not None and n >= cap and (rank != first or local(st)):
                break
            if t is not st:
                if st is not None and (rank != first or local(st) or not local(t)):
                    continue
                st, first, n = t, rank, 0  # (the first page; a tie goes to the source's node)
            n += size
        return st, n

    def _stop_unindexed(self, keys, x, ref):
        """Staging.grant_stop of block x outside the index: request ``ref``'s own P took it from its tier at its pick
        ("adopted": its engine's page since, freed with its hit prefix unless the hand-off carries it), a P-tier row
        holds it ("tier": landed, or its host copy on the way), else "gap"."""
        if any(a <= x < b for a, b in self._adopted_at.get(ref, ())):
            return "adopted"
        r = self._tier_index.get(keys[x])
        return "tier" if r is not None and r.pos0 <= x < r.end else "gap"


def _machine(st):
    return st.loc.node if st.loc.machine is None else st.loc.machine


class TierSpread:
    """(ctx_tier_spread) Installed over TierChain: a victim's place is the lowest-value place in all P HBM. Every P's
    free pages rank below every landed page, so no landed page is displaced while any P has a free one: the source's
    node's P when its free pages take the whole victim (a local copy), else the P with the most free pages (ties: the
    lowest location id); the room is those free pages alone, and _evict_drain sends the rest of the victim on to the
    next target. Once no P has a free page, the victim's length of pages from the start of the one order of all P's
    landed pages (those ranked at or below it) is displaced: the room is the first page's location's share of them."""

    def _chain_target(self, r, now, source=None, cap=None):
        size, node, best = r.end - r.pos0, None if source is None else _machine(source), None
        for st in self._tier_sids:  # (one O(1) free count per P location; no rank is read while a P has free pages)
            if not st.lost and st is not self._chain_skip and (n := self._chain_free(st)) > 0:
                key = (n >= size and _machine(st) == node, n, -st.loc.id)
                if best is None or key > best[0]:
                    best = key, st, n
        if best is not None:
            return best[1], best[2]
        pages = self._chain_pages(now, lazy=True)
        head = next(pages, None)
        if head is None:
            self._chain_refusal = "native"
            return None, 0
        incoming = self._chain_priority(r, now)
        if head[0] > incoming:
            self._chain_refusal = "value"
            return None, 0
        st, n, seen = head[1], 0, 0
        for rank, t, _, _, k in chain((head,), pages):  # (ascending rank: read only as far as the victim's length)
            if rank > incoming or seen >= size or cap is not None and n >= cap:
                break
            k = min(k, size - seen)
            seen += k
            if t is st:
                n += k
        return st, n


def _less(pages, owed):
    """Rows ``pages`` without each location's first ``owed[location]`` pages (copies planned there take them)."""
    for row in pages:
        k = owed.get(row[1])
        if k:
            m = min(k, row[4])
            owed[row[1]] = k - m
            if m == row[4]:
                continue
            row = (*row[:4], row[4] - m)
        yield row
