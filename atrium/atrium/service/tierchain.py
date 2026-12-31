# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chain eviction's pulls into the P's own pages.

The core's DRAM victims keep their host slots while they are copied (core/tierevict.py). A chain pull goes to the P's
stage 0 alone, as any tier pull, with the victim's value ("value"): at its next pass stage 0 takes the pull's pages
(its free pages first, then its cheapest parked pages ranked at or below that value, reported lost) and relays them to
the other stages. Each member answers its own DONE once its copy ended; the last one ends the pull (CtxTier._tier_done):
landed, the copy is the entry's published main. Nothing waits for P room or for credit; every exchange is asynchronous.
"""
import numpy as np

from atrium.service import protocol as P
from atrium.service.orders import Orders
from atrium.service.tierorders import TierOrders


class TierChain:
    """Installed only for the negotiated chain capability."""

    @staticmethod
    def install(svc):
        from .tiermembers import member_slots

        svc._tier_member_slots = member_slots.__get__(svc)
        for fn in (TierChain._tier_asks, TierChain._route_items, TierChain._route_pull, TierChain._tier_fetch,
                   TierChain._on_tier_labels, TierChain._publish_tier_hits, TierChain._send_tier_publish,
                   TierChain._on_free):
            setattr(svc, fn.__name__, fn.__get__(svc))
        svc.tier_page_slots = {}  # location -> first SID -> the exact, possibly fragmented pull SID vector
        svc.tier_page_index = {}  # location -> SID -> its run's (pull's first SID, column, first SID, end): tiermembers
        abort = svc.core._tier_abort

        def abort_known_move(mv, out, reason):
            pending = mv.id in svc.core._tier_pending
            result = abort(mv, out, reason)
            if pending and mv.id not in svc.core._tier_pending and mv.id in svc.moves:
                svc.void_moves.add(mv.id)
            return result

        # Core cancellation precedes its ordinary host Drop. Publish that exact delta immediately, so routing
        # never needs to rediscover cancelled moves and never quarantines their source grants.
        svc.core._tier_abort = abort_known_move
        overwrite = svc.core._evict_overwrite

        def overwrite_known_move(r, st, mv, need, out):
            k = len(out)
            overwrite(r, st, mv, need, out)
            grants = None if mv.done else svc._open_grants.get(("move", mv.id))
            if grants:  # (a cut copy still reads its last blocks, into pages it never publishes)
                cut = np.concatenate([np.asarray(d.slots, np.int64) for d in out[k:]])
                svc._open_grants[("move", mv.id)] = [(lid, o, ep, sl[~np.isin(sl, cut)]) for lid, o, ep, sl in grants]

        svc.core._evict_overwrite = overwrite_known_move
        hold = svc._hold_advised

        def hold_advised(r, name, req, keys, unread, now, out):
            # (the P ranges the hold reads go out at HELD in its own call: a pull sent after it never takes them)
            hold(r, name, req, keys, unread, now, out)
            svc._send_tier_publish(svc.core.tier_hold_publish(r.core_ref), out)

        svc._hold_advised = hold_advised
        if svc._detail is not None:
            svc.core.tier_timing(svc._detail.tier_time)  # (--stats-detail: the victims' times, detail.py)

    def _on_free(self, name, msg, now, out):
        """FREE; a P leader's names the last pull it had taken when it counted these pages ("tier_taken"): the core
        keeps the pages of the pulls planned there after it in use (core report_free)."""
        if "tier_taken" in msg:
            self.core.tier_taken(self.parts[name].loc, int(msg["tier_taken"]))
        Orders._on_free(self, name, msg, now, out)

    def _publish_tier_hits(self, out):
        """Background publication: repeated hits coalesce in the core, and ranks that changed with time join them;
        one message per destination."""
        TierChain._send_tier_publish(self, self.core.tier_plan_updates(), out)

    def _send_tier_publish(self, items, out):
        """[TierPublish] as one ORDERS "tier_publish" per destination."""
        per = {}
        for item in items:
            p = self.by_loc.get(item.loc.id)
            if p is not None and not p.lost:
                per.setdefault(p.name, []).append(
                    {"slots": P.pack(item.slots), "value": item.value, "hidden": False, "hit": item.hit})
        out.extend((name, {"t": P.ORDERS, "tier_publish": rows}) for name, rows in per.items())

    def _on_tier_labels(self, name, msg, now, out):
        """Native reclaim invalidates a pull's hold before freeing; surviving SIDs get its newer generation.

        Updates are asynchronous and per member. A racing reader retains the old generation and fails its existing
        post-read validation; another member's still-valid label needs no acknowledgement or synchronization.
        """
        p, epoch = self.parts[name], self._epoch_of(msg)
        if p.loc is None or epoch is None or not p.declares(P.CAP_TIER_CHAIN):
            return
        tab = self.tier_pages.get(p.loc.id, {})
        labels = self.tier_labels.get(p.loc.id, {})
        ix = self.core._tier_sids[self.core.states[p.loc.id]]
        rv = self.__dict__.get("_readvice") if self.slot_gens else None
        for row in msg.get("labels", ()):
            first, hold = int(row["first"]), row["hold"]
            pg, lab = tab.get(first), labels.get(first)
            if pg is None or lab is None or not any(s in ix for s in self.tier_page_slots[p.loc.id][first]):
                continue  # fully gone, or reclaimed before the original all-member completion
            for i, (member, sp, ep, slot, gen) in enumerate(lab):
                if (member == name and bytes(sp) == epoch[0] and ep == epoch[1]
                        and slot == int(hold[0]) and gen < int(hold[1])):
                    lab[i] = (member, sp, epoch[1], slot, int(hold[1]))
                    self.counters["tier_chain_labels_refreshed"] += 1
                    if rv is not None and rv.plans:  # (read_at_pick: an ADVICE of these pages goes again, readvice.py)
                        rv.dropped.update(ix[s] for s in self.tier_page_slots[p.loc.id][first] if s in ix)

    def _tier_fetch(self, r, deferred, loads, out):
        """Chain-capable readers copy each peer member directly into the request's final native destinations.

        The PLAN retains the existing member pages and hold/epoch labels. No extra native staging allocation or
        local copy is made; the adapter validates those labels on its completion worker before accepting a read.
        """
        return False

    def _tier_asks(self, out, tick=False):
        """Background only: publish hit ranks. Nothing is planned here: a victim's copy starts when it is chosen."""
        if not tick:
            return  # ordinary admissions never scan locations
        self._publish_tier_hits(out)
        self._tier_sweep()

    def _route_items(self, items, per):
        return Orders._route_items(self, items, per)  # (a chain copy owns its source slots: no rescue source watch)

    def _route_pull(self, mv, per):
        """A chain copy goes to its P's stage 0 alone, as any tier pull, with the victim's value: stage 0 picks its
        pages when it takes it."""
        if not getattr(mv, "tier_chain", False):
            return TierOrders._route_pull(self, mv, per)
        if mv.done:
            self._tier_unwatch(mv.id)
            return
        order = self._route_lead_pull(mv, per)
        if order is not None:
            order.update(chain=True, value=mv.tier_value)
            self.counters["tier_chain_ahead_sent"] += 1
            self.counters["tier_chain_ahead_bytes"] += mv.nbytes
