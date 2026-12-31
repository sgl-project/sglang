# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The prefill HBM as the last tier (the core's ctx_victim_tier):
what the ctx ranks that declare CAP_CTX_TIER change here, and the pulls into such a ctx group, which each member
(pipeline stage) answers with its own DONE after its own reads; the last one ends the pull. With ctx_tier_peers and
CAP_TIER_FETCH, a plan that reads another ctx's parked pages waits while its reader's members fetch them into staging
pages of their own (each member's DONE as a pull's), and then reads those. With the core's
ctx_tier_grant and CAP_TIER_GRANT, a pull goes only into a landing the ctx granted: the service asks for one when a unit
did or to replenish ahead credit (_tier_asks); the landing's answer retains permission for a later permanent drop.

A mixin of ``AtriumService`` (service.py): its methods read and change the service's state."""

import math
import itertools

import numpy as np

from atrium.core.config import TIER_READVICE
from atrium.core.types import gc_untrack
from atrium.service import protocol as P

#: (diagnostic) edges in ms of the pulls' held and skew histograms (tier_pull_held_ms_le_<edge>,
#: tier_pull_skew_ms_le_<edge>, then _le_inf): each pull counts once, in the first bucket its time does not exceed
HELD_MS = (10, 25, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000, 5000, 10000)
#: (ctx_tier_grant) an ASK unanswered this long is forgotten (its leader lost it, or was lost): asked again
TIER_ASK_S = 30.0


class CtxTier:
    """The tier's facts, its switch's needs, and its pulls' DONE by member."""

    tier_on = tier_peers_on = tier_grant_on = tier_fetch_on = tier_no_wait = tier_chain_on = False

    def _tier_paths(self) -> None:
        """Select the tier's request methods once the build has negotiated its policy and engine capabilities."""
        pc = self.core.pc
        if pc.tier_readvice and not (self.tier_on and self.tier_chain_on and pc.lease_at_pick and pc.readvice):
            print(f"[atrium-svc] feature | {TIER_READVICE} | idle | needs readvice, lease_at_pick and ctx_tier_chain",
                  flush=True)
            pc.tier_readvice = False
        if not self.tier_on:
            return
        from .tierdispatch import TierDispatch
        from .tierflow import TierFlow
        from .tierorders import TierOrders
        from .tiersources import TierSources

        self.tier_asks_out, self.tier_pages, self.tier_pulls = {}, {}, {}
        self.tier_labels, self.tier_fetches = {}, {}
        self._fetch_ids = itertools.count(1 << 52)
        self._slot_retry = False
        self._tick_units = TierDispatch.tick_units()
        self.stats_snap = TierDispatch.stats_snap.__get__(self)
        self.stats_build = TierDispatch.stats_build.__get__(self)

        for fn in (TierFlow._unread, TierFlow._on_admit, TierFlow._answer_admit, TierFlow._send_tier_plan,
                   TierFlow._on_peer, TierOrders._on_done, TierOrders._move_done, TierOrders._wait_slots,
                   TierOrders._retry_slot_waits, TierOrders._route_pull, TierOrders._route_lead_pull, TierOrders._abort,
                   TierOrders._host_drop_kept, TierOrders._lose, TierSources._on_hello,
                   TierSources._tier_allocators, TierSources._tier_allocate, TierSources._tier_allocated,
                   TierSources._tier_watch, TierSources._tier_unwatch, TierSources._tier_sweep, TierSources._route_items):
            setattr(self, fn.__name__, fn.__get__(self))
        self.tier_sources = {}  # move id -> source watch, never allocator ownership
        self._tier_source_ranges = {}  # (arena, lifecycle) -> allocated slot -> pending move ids
        self._tier_source_counts = {}  # active watches by arena/lifecycle, without stale flag cleanup on allocation
        self._tier_dead_sources = {}  # deferred flag cleanup, after synchronous whole-move invalidation
        self._tier_allocators()
        if self.tier_grant_on:
            self.tier_landings = {}  # location id -> unused granted [sid, count] ranges
            self.tier_landing_goal = {}  # location id -> credit to keep available between permanent drops
            self.handle = TierFlow.handle.__get__(self)
        if self.tier_chain_on:
            from .tierchain import TierChain

            TierChain.install(self)
            if self.cfg.policy.gen_land_tier and self.cfg.policy.release_at_prefill:  # (a P-tier hit stays parked)
                from .tierrepark import TierRepark

                TierRepark.install(self)
            if self.core.pc.lease_at_pick:  # (admission at the engine's pick: tierpick.py)
                from .tierpick import TierPick

                TierPick.install(self)
        if pc.tier_readvice:  # (after the tier replaced the service's methods readvice wraps)
            from . import readvice

            readvice.tier(self)
            print(f"[atrium-svc] feature | {TIER_READVICE} | on | a queued ADVICE is kept true with its own-tier hints",
                  flush=True)

    @staticmethod
    def _tier_ctx(p) -> bool:
        """A ctx whose HBM can be the last tier (CAP_CTX_TIER)."""
        return p.role == "ctx" and bool(p.declares(P.CAP_CTX_TIER))

    def _own_ctx(self, p) -> bool:
        """A ctx whose GPU's copies are its engine's own: private_copies, or ctx_tier (its own copies are as private)."""
        return self._private_ctx(p) or self._tier_ctx(p)

    def _tier_policy(self, pol, ctxs) -> None:
        """ctx_victim_tier needs ctx_pool and every ctx to declare ctx_tier: otherwise one line says why, and it is off.
        ctx_tier_peers (a unit may park away from its home) needs reads of another ctx's parked pages that the reader
        checks: every ctx declaring tier_fetch (fetched before the plan: tier_fetch_on), or --validate-export-epoch and
        every ctx declaring export_epoch and hold_slots (read in the plan); else one line, and off."""
        if pol.ctx_victim_tier:
            bad = [p.name for p in ctxs if not self._tier_ctx(p)]
            why = ("needs ctx_pool" if not pol.ctx_pool else
                   f"needs every ctx to declare {P.CAP_CTX_TIER} ({', '.join(bad)} do not)" if bad else None)
            if why:
                print(f"[atrium-svc] feature | ctx_victim_tier | idle | {why}", flush=True)
                pol.ctx_victim_tier = False
        fetch = all(p.declares(P.CAP_TIER_FETCH) for p in ctxs)
        chain = pol.ctx_tier_chain and all(p.declares(P.CAP_TIER_CHAIN) for p in ctxs)
        if pol.ctx_tier_peers:
            bad = [p.name for p in ctxs if not (p.declares(P.CAP_EXPORT_EPOCH) and p.declares(P.CAP_HOLD_SLOTS))]
            why = ("needs ctx_victim_tier" if not pol.ctx_victim_tier else None if fetch or chain else
                   f"needs every ctx to declare {P.CAP_TIER_FETCH}, or --validate-export-epoch"
                   if not self.validate_epoch else f"needs every ctx to declare {P.CAP_TIER_FETCH}, or "
                   f"{P.CAP_EXPORT_EPOCH} and {P.CAP_HOLD_SLOTS} ({', '.join(bad)} do not)" if bad else None)
            if why:
                print(f"[atrium-svc] feature | ctx_tier_peers | idle | {why}", flush=True)
                pol.ctx_tier_peers = False
        if pol.ctx_tier_chain:
            bad = [p.name for p in ctxs if not p.declares(P.CAP_TIER_CHAIN)]
            why = ("needs ctx_victim_tier" if not pol.ctx_victim_tier else
                   f"needs every ctx to declare {P.CAP_TIER_CHAIN} ({', '.join(bad)} do not)" if bad else None)
            if why:
                print(f"[atrium-svc] feature | ctx_tier_chain | idle | {why}", flush=True)
                pol.ctx_tier_chain = False
        if pol.ctx_tier_evict and not pol.ctx_tier_chain:
            print("[atrium-svc] feature | ctx_tier_evict | idle | needs ctx_tier_chain", flush=True)
            pol.ctx_tier_evict = False
        if pol.ctx_tier_spread and not pol.ctx_tier_chain:
            print("[atrium-svc] feature | ctx_tier_spread | idle | needs ctx_tier_chain", flush=True)
            pol.ctx_tier_spread = False
        if pol.gen_land_tier and not (pol.ctx_tier_evict and pol.ctx_tier_peers):
            # (a gen reads a P-tier copy from each P member: their pages and words come with ctx_tier_peers)
            print("[atrium-svc] feature | gen_land_tier | idle | needs ctx_tier_evict and ctx_tier_peers", flush=True)
            pol.gen_land_tier = False
        if pol.release_at_prefill and pol.ctx_tier_evict and pol.ctx_tier_peers and not pol.gen_land_tier:
            # (the ctx freed the hit it read: the pool is its only source, the P tier included; a grant that stopped at
            # the tier would fail a landing whose every block the pool holds)
            print("[atrium-svc] feature | gen_land_tier | on | release_at_prefill with chain eviction into the P tier",
                  flush=True)
            pol.gen_land_tier = True
        if pol.ctx_tier_grant and not pol.ctx_tier_chain:
            bad = [p.name for p in ctxs if not p.declares(P.CAP_TIER_GRANT)]
            why = ("needs ctx_victim_tier" if not pol.ctx_victim_tier else
                   "needs ctx_tier_peers off (a pull's hold slot is taken as it starts)" if pol.ctx_tier_peers else
                   f"needs every ctx to declare {P.CAP_TIER_GRANT} ({', '.join(bad)} do not)" if bad else None)
            if why:
                print(f"[atrium-svc] feature | ctx_tier_grant | idle | {why}", flush=True)
                pol.ctx_tier_grant = False
        self.tier_on, self.tier_peers_on = bool(pol.ctx_victim_tier), bool(pol.ctx_tier_peers)
        self.tier_chain_on = bool(pol.ctx_tier_chain)
        self.tier_fetch_on = self.tier_peers_on and fetch and not self.tier_chain_on
        self.tier_grant_on = bool(pol.ctx_tier_grant or pol.ctx_tier_chain)
        self.tier_no_wait = self.tier_on and bool(pol.ctx_tier_no_wait)

    def _tier_meta(self, q) -> dict:
        """PEER_EXPORT of a member of a ctx that fetches (tier_fetch_on): its word's and hold slots' metadata."""
        return ({"read_epoch": q.tier_epoch}
                if (self.tier_fetch_on or self.tier_chain_on) and q is not None and q.tier_epoch else {})

    def _tier_locs(self, parts) -> list:
        """The tier ctx ranks' names; with the tier on, their locations' running requests' pages are not read (no
        parked pages: Location.running_unread), set before the directory is built."""
        for p in parts:
            if self.tier_on and self._tier_ctx(p):
                p.loc.running_unread = True
        return [p.name for p in parts if self._tier_ctx(p)]

    def _tier_sent(self, mv) -> dict:
        """Pull ``mv`` into a tier ctx group goes out: its members' DONEs are gathered [members, all ok, kept, stage
        0's DONE, each member's DONE (peers), sent at, first DONE at]. Returns its order's own fields: with
        ctx_tier_idle "at_once" (its members copy it at once, slices back to back: the core paces between pulls; not
        with the chain tier, whose pulls are not paced)."""
        if len(self.tier_pulls) > 4096:  # (pulls a lost group or a give-up left: no DONE ends them)
            self.tier_pulls = {k: v for k, v in self.tier_pulls.items() if k in self.moves}
        self.tier_pulls[mv.id] = [set(), True, False, None, {}, self._now, None]
        self.counters["tier_pulls_sent"] += 1
        paced = (self.cfg.policy.ctx_tier_idle or self.tier_grant_on) and not self.tier_chain_on
        return {"at_once": True} if paced else {}

    def _tier_done(self, name, mid, msg, now, out) -> None:
        """A DONE of pull ``mid`` into a tier ctx group, from one of its members ("members": how many answer; stage 0's
        carries the slots). With the last: all ok, the leader is told "tier_landed" before the core completes it (the
        drops that returns go after; a chain copy a write cut in flight lands its first mv.b - mv.a slots, the rest
        dropped in the same order); not ok, the pages its members took are dropped in lockstep before the core gives
        it up, unless a member's reads may still land ("kept": never freed)."""
        if mid in self.tier_fetches:
            return self._tier_fetched(name, mid, msg, out)
        g, p, ent = self.tier_pulls[mid], self.parts.get(name), self.moves.get(mid)
        if ent is None or p is None or p.loc is not ent[0].dst:
            self.counters["done_foreign" if ent is not None else "done_unknown"] += 1
            return
        g[0].add(int(p.instance["member"]) if p.instance else 0)
        g[6] = now if g[6] is None else g[6]
        if self.tier_peers_on:
            g[4][p.name] = msg
        g[1] = g[1] and bool(msg.get("ok", True))
        g[2] = g[2] or bool(msg.get("kept"))
        if msg.get("slots") is not None:
            g[3] = msg
        if len(g[0]) < int(msg.get("members", 1)):
            return
        del self.tier_pulls[mid]
        self._tier_unwatch(mid)
        held, skew, c = int((now - g[5]) * 1e3), int((now - g[6]) * 1e3), self.counters
        c["tier_pull_held_ms"] += held  # (landing reserved from send to last DONE)
        c["tier_pull_held_ms_le_" + next((str(e) for e in HELD_MS if held <= e), "inf")] += 1
        c["tier_pull_skew_ms"] += skew  # (its first member's DONE to its last's)
        c["tier_pull_skew_ms_le_" + next((str(e) for e in HELD_MS if skew <= e), "inf")] += 1
        ent, void = self._unlist_move(self.moves, mid)
        if self._open_grants:
            self._epoch_settle(("move", mid), out)
        mv, lead, ok = ent[0], ent[2].name, g[1] and not void and not ent[0].done
        if ok:
            landed = {"t": P.ORDERS, "tier_landed": [mid]}
            if getattr(mv, "tier_chain", False) and g[3] is not None:
                sl = P.unpack(g[3]["slots"])
                if sl.size > mv.b - mv.a:
                    g[3] = dict(g[3], slots=P.pack(sl[:mv.b - mv.a]))
                    landed.update(moves=[], drops=[{"kind": "fa", "slots": P.pack(sl[mv.b - mv.a:])}])
            out.append((lead, landed))
            self.counters["tier_pulls_done"] += 1
            self.counters["tier_pull_bytes"] += mv.nbytes
        elif g[2]:
            self.counters["tier_pulls_kept"] += 1
            self.counters["pull_pages_kept"] += mv.b - mv.a
        else:
            self.counters["tier_pulls_failed"] += 1
            if g[3] is not None:
                out.append((lead, {"t": P.ORDERS, "moves": [], "drops": [{"kind": "fa", "slots": g[3]["slots"]}]}))
        msg = g[3] or msg
        if ok and g[4]:
            msg = self._tier_members(ent, msg, g[4])
        pc = self.core.pc
        if not ok and not void and msg.get("refused") and pc.ctx_tier_evict and pc.ctx_tier_requeue_refused:
            self.core.tier_refused(mid)  # (its abort below queues its victim again: core/tierrequeue.py)
        self._move_done(mid, ent, ok, msg, now, out, void)

    def _tier_members(self, ent, msg, per) -> dict:
        """(ctx_tier_peers) A pull landed on every member: stage 0's DONE with every member's export epoch and the hold
        slot it took for the pull's pages ("member_epochs", "member_holds", as a group's CLAIM: the label a reader of
        another ctx is granted under), and each member's page ids of the pull kept by its first slot."""
        group = self._group_of(ent[2]) or [ent[2]]
        dones = [per.get(m.name, {}) for m in group]
        if len(group) == 1:
            out = dict(msg, **{k: dones[0][k] for k in ("read_epoch", "hold") if k in dones[0]})
        else:
            out = dict(msg, member_epochs=[dict(d["read_epoch"], member=m.name) for m, d in zip(group, dones)
                                           if d.get("read_epoch")],
                       member_holds=[{"member": m.name, "slot": d["hold"][0], "gen": d["hold"][1]}
                                     for m, d in zip(group, dones) if d.get("hold") is not None])
        tab = self.tier_pages.setdefault(ent[0].dst.id, {})
        if all(d.get("pages") is not None for d in dones) and msg.get("slots") is not None:
            if len(tab) >= self._tier_prune_at:
                self._tier_prune(ent[0].dst.id)
            slots = P.unpack(msg["slots"])
            s0 = int(slots[0])
            tab[s0] = np.stack([P.unpack(d["pages"]) for d in dones])
            if self.tier_chain_on:
                from .tiermembers import index_members

                pulled = tuple(map(int, slots))
                gc_untrack(pulled)  # (ints only: its table stays untracked, as the page index's, tiermembers.py)
                self.tier_page_slots.setdefault(ent[0].dst.id, {})[s0] = pulled
                index_members(self.tier_page_index.setdefault(ent[0].dst.id, {}), slots, s0)
            if (self.tier_fetch_on or self.tier_chain_on) and all(
                    d.get("hold") is not None and d.get("read_epoch") for d in dones):
                self.tier_labels.setdefault(ent[0].dst.id, {})[s0] = [
                    (m.name, d["read_epoch"]["source_process"], int(d["read_epoch"]["export_epoch"]), *d["hold"])
                    for m, d in zip(group, dones)]
        return out

    _tier_prune_at = 1024

    def _tier_prune(self, loc_id) -> None:
        """Forget the page tables of pulls none of whose blocks is still parked there (the core's offered slots)."""
        tab, ix = self.tier_pages[loc_id], self.core._tier_sids[self.core.states[loc_id]]
        labels = self.tier_labels.get(loc_id, {})
        slots = self.tier_page_slots.get(loc_id, {}) if self.tier_chain_on else {}
        for s0 in [s0 for s0, pg in tab.items()
                   if not any(s in ix for s in slots.get(s0, range(s0, s0 + pg.shape[1])))]:
            del tab[s0]
            labels.pop(s0, None)
            if self.tier_chain_on:
                index = self.tier_page_index.get(loc_id, {})
                for sid in slots.pop(s0):
                    index.pop(sid, None)
        self._tier_prune_at = max(1024, 2 * len(tab))

    def _tier_member_slots(self, reader, loc_id, sl, whole=False):
        """A plan load of slots ``sl`` at a tier location read by another ctx: {"member_slots": each member's page ids,
        in member order}, with tier_fetch_on also "members": each member's name and label (its word and the hold slots
        of the pulls read); {} for any other source; None (not granted) when a block's pages or labels are unknown, its
        pull lost part of its blocks since it landed (legacy holds; chain refreshes residual hold generations),
        a member's word differs between those pulls, or the reader has another number of members (each member reads
        its own member's pages). ``whole``: the reader reads every member's pages (a gen: gen_land_tier)."""
        if not self.core.states[loc_id].tier or reader.loc is not None and reader.loc.id == loc_id:
            return {}
        tab = self.tier_pages.get(loc_id, {})
        ix = self.core._tier_sids[self.core.states[loc_id]]
        sl = np.asarray(sl, np.int64)
        columns = None
        if self.tier_chain_on:
            index = self.tier_page_index.get(loc_id, {})
            refs = [index.get(int(sid)) for sid in sl]
            if any(ref is None for ref in refs):
                self.counters["tier_peer_refused"] += 1
                return None
            keys, at = np.unique([ref[0] for ref in refs], return_inverse=True)
            columns = np.asarray([ref[1] + int(sid) - ref[2] for ref, sid in zip(refs, sl)], np.int64)
        else:
            keys = np.fromiter(sorted(tab), np.int64, len(tab))
            at = np.searchsorted(keys, sl, side="right") - 1
        labels = self.tier_labels.get(loc_id, {}) if self.tier_fetch_on or self.tier_chain_on else None
        pages, members = None, None
        for i in np.unique(at).tolist():
            s0 = int(keys[i]) if i >= 0 else 0
            pg = tab[s0] if i >= 0 else None
            k = sl[at == i] - s0 if columns is None else columns[at == i]
            lab = None if labels is None or pg is None else labels.get(s0)
            if (pg is None or not whole and len(pg) != len(self._group_of(reader) or (reader,))
                    or (k >= pg.shape[1]).any()
                    or not all(s in ix for s in (sl[at == i] if self.tier_chain_on
                                                 else range(s0, s0 + pg.shape[1])))
                    or labels is not None and lab is None):
                self.counters["tier_peer_refused"] += 1
                return None
            if pages is None:
                pages = np.empty((len(pg), len(sl)), np.int64)
                members = None if lab is None else [
                    {"name": n, "epoch": {"source_process": sp, "export_epoch": ep, "holds": []}}
                    for n, sp, ep, *_ in lab]
            pages[:, at == i] = pg[:, k]
            for m, (n, sp, ep, slot, gen) in zip(members or (), lab or ()):
                if m["name"] != n or m["epoch"]["export_epoch"] != ep or m["epoch"]["source_process"] != sp:
                    self.counters["tier_peer_refused"] += 1
                    return None
                m["epoch"]["holds"].append([slot, gen])
        self.counters["tier_peer_grants"] += 1
        return {"member_slots": [P.pack(x) for x in pages], **({"members": members} if members else {})}

    def _tier_fetch(self, r, deferred, loads, out) -> bool:
        """(tier_fetch_on) A plan with loads of another ctx's parked pages waits: its reader's members first fetch them
        into staging pages of their own (ORDERS move op "fetch", one per plan, its parts in load order); _tier_fetched
        answers it. False: nothing to fetch, the plan goes out now."""
        parts = [x for x in loads if "members" in x]
        if not parts:
            return False
        if len(self.tier_fetches) > 4096:  # (fetches a lost reader never answered)
            self.tier_fetches = {k: v for k, v in self.tier_fetches.items() if v[4].deferred is v[5]}
        fid = next(self._fetch_ids)
        mv = {"id": fid, "op": "fetch", "req": r.ref, "n": sum(x["b"] - x["a"] for x in parts),
              "parts": [{"src": x["src"], "a": x["a"], "b": x["b"],
                         "members": [dict(m, pages=pg) for m, pg in zip(x["members"], x["member_slots"])]}
                        for x in parts]}
        r.deferred = deferred
        self.tier_fetches[fid] = [set(), True, False, None, r, deferred, loads]
        self.counters["tier_fetches_sent"] += 1
        self.counters["tier_fetch_blocks"] += mv["n"]
        out.append((r.ctx.name, {"t": P.ORDERS, "moves": [mv]}))
        return True

    def _tier_fetched(self, name, fid, msg, out) -> None:
        """A DONE of fetch ``fid`` from a member of its reader. With the last, all ok and its request still waiting for
        that plan: the PLAN, its fetched loads read at its own location at stage 0's staging slots ("fetch": the id).
        Else a miss if it still waits, and the staging pages are dropped unless a member's reads may still land."""
        g, p = self.tier_fetches[fid], self.parts.get(name)
        r, deferred, loads = g[4], g[5], g[6]
        if p is None or p.loc is not r.ctx.loc:
            self.counters["done_foreign"] += 1
            return
        g[0].add(int(p.instance["member"]) if p.instance else 0)
        g[1] = g[1] and bool(msg.get("ok", True))
        g[2] = g[2] or bool(msg.get("kept"))
        if msg.get("slots") is not None:
            g[3] = msg
        if len(g[0]) < int(msg.get("members", 1)):
            return
        del self.tier_fetches[fid]
        live = r.deferred is deferred and not r.finished
        if g[1] and live and g[3] is not None:
            sids, x, plan = P.unpack(g[3]["slots"]), 0, deferred[0]
            for i, ld in enumerate(loads):
                if "members" in ld:
                    n = ld["b"] - ld["a"]
                    loads[i] = {"src": deferred[2].loc.id, "kind": "fa", "a": ld["a"], "b": ld["b"],
                                "slots": P.pack(sids[x:x + n])}
                    x += n
            r.deferred = None
            self.counters["tier_fetches_done"] += 1
            self._send_tier_plan(r, plan, plan.resume_blocks, loads, out, fetch=fid)
            return
        self.counters["tier_fetches_failed" if not g[1] else "tier_fetches_unused"] += 1
        self.counters["tier_fetches_kept"] += int(g[2])
        if g[3] is not None and not g[2]:
            out.append((r.ctx.name, {"t": P.ORDERS, "moves": [], "drops": [{"kind": "fa", "slots": g[3]["slots"]}]}))
        if live:
            self._answer_miss(r, out)

    # ---------------------------------------------------------------- ctx_tier_grant: landings asked for and granted
    def _tier_asks(self, out, tick=False) -> None:
        """Top up landing permission without selecting host victims. One outstanding ASK per location; a refused
        ASK is retried on the next tick. The configured ahead amount, or a previous victim's size, sets the goal."""
        if tick:
            self._tier_sweep()
        core, now = self.core, self._now
        wants = dict(core.tier_wants())
        for st in core.states:
            if not st.tier or st.lost:
                continue
            goal = max(wants.get(st, 0), self.tier_landing_goal.get(st.loc.id, 0),
                       math.ceil(self.cfg.policy.ctx_tier_ahead / max(st.fa_bytes(1), 1.0)))
            self.tier_landing_goal[st.loc.id] = goal
            n = goal - st.tier_grant
            if n <= 0:
                continue
            ask = self.tier_asks_out.get(st.loc.id)
            wait = ask is not None and (not tick if ask[0] < 0 else now - ask[1] < TIER_ASK_S)
            if wait:
                continue
            p = self.by_loc.get(st.loc.id)
            if p is None or p.lost:
                continue
            if ask is not None and ask[0] >= 0:
                self.counters["tier_ask_timeouts"] += 1
            core.tier_asked(st)
            self.tier_asks_out[st.loc.id] = (n, now)
            self.counters["tier_asks"] += 1
            out.append((p.name, {"t": P.ORDERS, "tier_ask": [int(n), int(goal)]}))

    def _on_tier_landing(self, name, msg, now, out) -> None:
        """A tier leader grants landing permission. Keep its ranges for a later permanent host drop; this callback
        neither picks victims nor starts transfers. Empty ranges refuse the ASK until the next tick."""
        p = self.parts.get(name)
        if p is None or p.loc is None or not self.core.states[p.loc.id].tier:
            self.counters["tier_landing_foreign"] += 1
            return
        ask, c = self.tier_asks_out.pop(p.loc.id, None), self.counters
        if ask is not None and ask[0] >= 0:
            ms = int((now - ask[1]) * 1e3)
            c["tier_grant_wait_ms"] += ms
            c["tier_grant_wait_ms_le_" + next((str(e) for e in HELD_MS if ms <= e), "inf")] += 1
        ranges = [[int(a), int(k)] for a, k in msg.get("r", ()) if int(k) > 0]
        n = sum(k for _, k in ranges)
        if n <= 0:
            c["tier_landings_refused"] += 1
            self.tier_asks_out[p.loc.id] = (-1, now)  # (asked again at the next tick)
            return
        c["tier_landings"] += 1
        self.tier_landings.setdefault(p.loc.id, []).extend(ranges)
        self.core.tier_granted(p.loc, n, now)

    def _route_credited_pull(self, mv, per):
        """A permanent-drop rescue consumes the SID permission already counted by the core's reservation."""
        ranges = self.tier_landings.get(mv.dst.id, [])
        n = mv.b - mv.a
        sids, left = _cut(ranges, n)
        if sum(k for _, k in sids) != n:
            self.counters["tier_landing_missing_blocks"] += n
            self._abort(mv, per)
            return
        orders = self._route_landing(mv, per, sids)
        if orders:
            self.tier_landings[mv.dst.id] = left
        return orders

    def _route_landing(self, mv, per, sids):
        """(ctx_tier_grant) Pull ``mv`` into slot id ranges ``sids`` of a landing: as _route_pull, but to every member
        at once ("sids"), each copying its own layers into its own pages of the landing. Returns the member orders;
        False means the move was given up."""
        src, dp = mv.src, self.by_loc.get(mv.dst.id)
        src_slots = self._src_slots(mv)
        if dp is None or src_slots is None:
            self.counters["move_pull_unsupported"] += 1
            self._abort(mv, per)
            return False
        granted, ep = self._move_grant(dp, mv, src_slots)
        if not granted:
            self._abort(mv, per)
            return False
        mv.tier_sent = True
        self.moves[mv.id] = (mv, None, dp)
        once = self._tier_sent(mv)
        self._epoch_record(("move", mv.id), src.id, src_slots, ep)
        self.counters[f"move_{mv.reason}_sent"] += 1
        self.counters["move_pull_sent"] += 1
        order = {"id": mv.id, "kind": mv.kind, "reason": mv.reason, "src": src.id, "dst": mv.dst.id, "op": "pull",
                 "src_slots": P.pack(src_slots), "sids": sids, **({"epochs": ep} if ep else {}), **once}
        orders = []
        for m in self._group_of(dp) or [dp]:
            member = dict(order, **self._read_boots(m, src.id, src_slots))
            per.setdefault(m.name, {"moves": [], "drops": []})["moves"].append(member)
            orders.append(member)
        return orders

    def _on_tier_fenced(self, name, msg, now, out) -> None:
        """(ctx_tier_grant) A tier ctx's member fenced its landing takes below "end": relayed to its leader."""
        p = self.parts.get(name)
        group = None if p is None else self._group_of(p)
        if group is None or p is group[0]:
            self.counters["tier_fenced_foreign"] += 1
            return
        out.append((group[0].name, {"t": P.ORDERS, "tier_fenced": [[int(p.instance["member"]), int(msg["end"])]]}))


def _cut(ranges, k) -> tuple:
    """The first k ids of ``ranges`` ([[first, count], ...]) as ranges, and the rest."""
    head, rest = [], [list(r) for r in ranges]
    while k > 0 and rest:
        m = min(k, rest[0][1])
        head.append([rest[0][0], m])
        rest[0] = [rest[0][0] + m, rest[0][1] - m]
        k -= m
        if not rest[0][1]:
            rest.pop(0)
    return head, rest
