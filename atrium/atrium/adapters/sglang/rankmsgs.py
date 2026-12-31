# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The service's messages to an SGLang rank (a mixin of ``rank.SglRank``, pool thread): WELCOME, READY, ADVICE,
READVICE, PLAN (a plan, its void, its new sources, a plan granted at a pick), ACK of a claim, ORDERS (drops, moves),
PEER_EXPORT, CLOCK, RESET and REFUSED."""

import dataclasses

import numpy as np

from atrium.service import protocol as P

from .rankstate import LOG, MISS, PENDING, READY, AtriumPlan, DropOrder, Source, mask_of, put_plan, take_plan
from .localroom import LocalItem
from .yieldcache import YieldItem


class ServiceMessages:
    """Pool thread: one handler per message type (``_m_<type>``)."""

    def _on_msg(self, m: dict) -> None:
        t = m.get("t")
        fn = getattr(self, f"_m_{t}", None)
        if fn is None:
            self.counters[f"msg_unhandled_{t}"] += 1
            return
        fn(m)

    def _refuse(self, why):
        self.refused = True
        self.counters["refused"] += 1
        self.say(f"REFUSED {why}; plain SGLang")
        self.ch.send({"t": P.BYE})  # (the directory drops its location now)

    def _m_welcome(self, m):
        self.counters["welcome"] += 1

    def _m_ready(self, m):
        if m.get("boot") is not None and m["boot"] != self.boot:
            # A READY for the process this rank was before it degraded (sent to everyone for another rank's hello,
            # or crossing this rank's own). The directory still counts what that process held and this one let go
            # of: only the READY that answers this process's hello ends the degraded state.
            self.counters["ready_ignored"] += 1
            return
        rest = m.get("gen_rest")  # (the service's local reclaim, gen_rest_reserve or gen_offer above 0)
        if self.local is not None:  # (local room: its secondary copies only, which no read waits on; none held yet)
            self._orders.append(LocalItem("reset", None))
        if rest is not None and not rest.get("flip_ready"):  # (flip_ready: secondary copies, which no read waits on)
            # (no ORDERS offer / unoffer handler: a plan reading an offered copy would wait for good)
            field = "gen_rest_reserve" if float(rest.get("reserve", 0)) > 0 else "gen_offer"
            return self._refuse(f"the service's local reclaim ({field} > 0): this rank answers no ORDERS offer or "
                                "unoffer")
        self.loc = m["loc"]
        self.node = int(m["node"])
        self.claim_ids = bool(m.get("claim_id"))  # (this service names claims by their id: CLAIMs carry it from now)
        if self.lander is not None:  # (its landings' bound: their grant's; under its low watermark no demotion stops)
            self.lander.grant_s = float(m.get("gen_land_deadline_s", "inf"))
            self.lander.tier_reads = bool(m.get("gen_land_tier"))  # (it reads P-tier copies member by member)
            self.lander.tier_sid = bool(m.get("tier_sid_words"))  # (each P-tier page read: its SID's word, after)
            low = float(m.get("gen_low", 0.0))
            if low > 0 and self.mover is not None:
                self._low_pages = low * self.cfg.num_pages
                self._pacer_hold = self.mover.pacer().hold_running
        if self._edge is not None:  # (ATRIUM_D_ROOM_EDGE: a FREE as the free pages cross below it, rankflow.room_edge)
            self._low_pages = float(m.get("gen_low", 0.0)) * self.cfg.num_pages
        self.locs = {int(x["id"]): x for x in m["locs"]}
        # host daemons' arenas (their owner has no location): the req line counts what a plan reads from them
        self._passive = {int(a["idx"]) for a in m.get("arenas", ()) if int(a.get("owner_loc", 0)) < 0}
        self.host_locs = {int(x["id"]): int(x["node"]) for x in m["hosts"]}
        stale = m.get("move_stale_s")  # (to a rank that declares CAP_MOVES_SURVIVE: its "keep" pings' pace)
        self._keep_every = min(self.cfg.rehello_s, float(stale) / 4) if stale else self.cfg.rehello_s
        if self.mover is not None:
            self.mover.on_ready(m)
            checks = getattr(self.mover, "native_checks", None)
            if checks is not None:
                checks.on_ready(m)  # (register before this rank becomes ready to accept any plan)
            if (self.role == "ctx" or self.lander is not None or m.get("writes_peers")) and not (
                    self.cfg.capabilities().head_slices):
                # a prefill stage reads every decode rank's pool (so does a decode rank landing hit prefixes, every
                # other one's; one writing their arenas, one_pool, attaches each owner by its export); a prefill server
                # of one process with the tier and export epochs, every other one's parked pages too (the service's
                # ctx_tier_peers); a stage that fetches them (CAP_TIER_FETCH), its own member's of every other one
                peers = self.tier_in is not None and self.epoch is not None and self.nstages == 1
                for lid, x in self.locs.items():
                    if lid != self.loc and (x["role"] == "gen" or peers and x["role"] == "ctx"):
                        self.ch.send({"t": P.PEER, "loc": lid})
                    elif self.tier_fetch and x["role"] == "ctx" and lid != self.loc:
                        self.ch.send({"t": P.PEER, "loc": lid, "member": self.stage})
                # (a P-tier copy, each member its layers; ATRIUM_SGL_CHECKSUM_D, each stage's buffers in its order)
                check = self.lander is not None and self.lander.check
                tier = self.lander is not None and self.lander.tier_reads or check
                for lid, x in m.get("instance_vram", {}).items() if tier else ():
                    if self.locs[int(lid)]["role"] == "ctx":
                        for i in range(len(x["members"])):
                            self.ch.send({"t": P.PEER, "loc": int(lid), "member": i})
                        if check and not check.members:
                            check.members = tuple(mb["name"] for mb in x["members"])
        self.at_pick = self.grant_at_pick and bool(m.get("admit_at_pick"))  # (ATRIUM_SGL_P_GRANT_AT_PICK)
        self.release_at_prefill = self.hit_prefix and bool(m.get("release_at_prefill"))  # (ATRIUM_SGL_HIT_PREFIX)
        self.tier_repark = self.release_at_prefill and bool(m.get("gen_land_tier"))  # (tier hits stay: tierrepark.py)
        self.read_at_pick = self.at_pick and self.slot_gens and bool(m.get("read_at_pick"))
        self.advised_landed = self.read_at_pick and bool(m.get("advised_landed"))
        self.lead_pick = self.advised_landed and bool(m.get("lead_pick"))
        self.tier_sid_words = bool(m.get("tier_sid_words"))
        if self.yields is not None:
            self._yield_ready(bool(m.get("d_yield")))
        was = self.degraded
        self.ready, self.degraded = True, False
        if was and self._ended:  # (said before, perhaps to a service that had lost this process: said again)
            now = self._clock()
            for tok, (mid, boot, _) in list(self._ended.items()):
                self._ended[tok] = (mid, boot, now)
                self.ch.send({"t": P.DONE, "id": mid, "ok": False, "ended": True, "boot": boot})
            self.counters["moves_ended_again"] += len(self._ended)
        self.say(f"ready: loc {self.loc}, {len(self.locs)} gpu locations, {len(m.get('arenas', []))} arenas"
                 f"{' (recovered)' if was else ''}")

    def _m_gen_plan(self, m):
        if self.lander is not None:  # (the hit prefix from its source: genland.py)
            self.lander.on_plan(m)
        else:
            self.counters["msg_unhandled_gen_plan"] += 1

    def _yield_ready(self, on: bool) -> None:
        """d_yield: whether the service took it (it validates export epochs, or counts this rank's reads). The keeper
        engages or lets go of the cache at its safe point; demotions start through it from a READY that took it until
        it let go."""
        if on == self._yield_want:
            return
        self._yield_want = on
        if on:
            self._yield_gate = True
        self._orders.append(YieldItem("engage", on))
        self.say("ATRIUM_D_YIELD: on: the allocator takes at-rest pages back" if on else
                 "ATRIUM_D_YIELD: off: the service did not take d_yield (it runs without --validate-export-epoch "
                 "and does not count this rank's reads, as with ATRIUM_SGL_D_READ_PINS=1); the deficit reports as "
                 "before")

    def _m_peer_export(self, m):
        if self.mover is None:
            return
        try:
            self.mover.on_peer(m)
            self.counters["peers"] += 1
        except Exception as e:
            self.counters["peer_errors"] += 1
            self.say(f"peer {m.get('name')} not connected: {type(e).__name__}: {e}")

    def _m_reset(self, m):
        self.counters["reset"] += 1
        self._degrade("reset")

    def _m_refused(self, m):
        self.refused = True
        self.counters["refused"] += 1
        self.say(f"REFUSED by the service ({m.get('why')}): plain SGLang")

    def _m_advice(self, m):
        """Stage 0, the ADVICE answering a request's probe (``at_pick``): what a plan would resume at now, nothing
        held; its lookups use it until a batch takes it (READY with q > 0, else a miss)."""
        rid, q = m["req"], int(m.get("q", 0))
        if self.read_at_pick and self.stage:  # (a later stage: its own reads at its pick, PickCalls._advise_plan)
            return self._advise_plan(m, rid, q)
        now = self._clock()
        t_sent, plen = self._sent.pop(rid, (now, 0))
        self._plan_lat.append(now - t_sent)
        if len(self._plan_lat) > 4096:
            del self._plan_lat[:2048]
        if self._state.get(rid) != PENDING:  # (gave up waiting, or gone)
            self.counters["advice_late"] += 1
            return
        if q > 0 and self.mover is not None:
            if self.read_at_pick:  # (before its state: a lookup that reads READY finds the plan its pick binds)
                self._advise_plan(m, rid, q)
            self._advice[rid] = q
            self._state[rid] = READY
            self.counters["advice_hit"] += 1
            self.counters["advice_hit_pages"] += q
        else:
            self._state[rid] = MISS
            self.counters["plan_miss"] += 1
        if (ready := self.rank_ready) is not None:
            ready.publish(rid)
        self._req_line(rid, plen, q if rid in self._advice else 0, (), now - t_sent, m.get("own_tier"))

    def _m_readvice(self, m):
        """Stage 0, a later ADVICE of a request still queued (the service's readvice): it replaces the one its lookups
        use, the value first and then the state, so the scheduler's lookup reads either one whole. Too late once a
        batch took the request (readvice_late)."""
        rid, q = m["req"], int(m.get("q", 0))
        if self.read_at_pick and self.stage:
            return self._advise_plan(m, rid, q)
        previous = self._state.get(rid)
        if rid not in self._waiting or previous not in (READY, MISS):
            self.counters["readvice_late"] += 1
            return
        hit = q > 0 and self.mover is not None
        if self.read_at_pick:
            self._advise_plan(m, rid, q if hit else 0)
        if hit:
            self._advice[rid] = q
            self._state[rid] = READY
        else:
            self._advice[rid] = 0
            self._state[rid] = MISS
        if (ready := self.rank_ready) is not None and (hit or previous == READY):
            ready.publish(rid, revoked=not hit)
        self.counters["readvice_taken"] += 1

    def _m_lead_pick(self, m):
        """LEAD_PICK (READY "lead_pick"): stage 0's claim gave a request this stage holds an ADVICE of the tier rows
        ``lead``; with ATRIUM_SGL_P_LEAD_PICK_READ it reads into its pages of them now (leadclaim.LeadPicks.lead), else
        at its own pick (counted lead_pick_idle)."""
        if self.lead_picks is None or not self.lead_pick:
            self.counters["lead_pick_idle"] += 1
            return
        self.lead_picks.lead(m["req"], int(m.get("n", 0)), m.get("lead") or ())

    def _pick_plan(self, m):
        """The PLAN answering a pick (it carries its plan id; every stage is sent its own): kept for the load that
        waits for it (``wait_pick``); dropped when that load gave up (its read failed, its LANDED went), reported
        unread when it was cancelled before it ran."""
        ref, q = m["req"], int(m.get("q", 0))
        t_sent = self._sent.pop(ref, (None,))[0]
        if t_sent is not None:
            self._pick_lat.append(self._clock() - t_sent)
            if len(self._pick_lat) > 4096:
                del self._pick_lat[:2048]
        if self.degraded:  # (its lease ended with this process's BYE: nothing here reads it)
            if q > 0:
                self.ch.send(self._landed(ref, False, self.nstages))
            self.counters["pick_plans_late"] += 1
            return
        plan = self._plan_of(m, ref, q) if q > 0 else None
        hand = None
        with self._pick_cv:
            unread = self._pick_gone.pop(ref, None)
            if unread is None and (hand := self._pick_hands.pop(ref, None)) is None:
                self._pick_plans[ref] = plan
                self._pick_cv.notify_all()
        if hand is not None:  # (ATRIUM_SGL_P_NATIVE_POST: its batch started without it, the poster takes it now)
            hand(plan)
        self.counters["pick_plans" if unread is None else "pick_plans_late"] += 1
        self.counters["pick_plan_pages"] += q
        if unread and plan is not None:  # (its load was cancelled before it ran: no LANDED went)
            self.ch.send(self._landed(ref, True, self.nstages))
            self.counters["pick_unread"] += 1

    def _plan_of(self, m, rid: str, q: int) -> AtriumPlan:
        """PLAN ``m``'s plan of ``q`` pages for ``rid``: its loads as sources (a host arena's, a GPU's), snapshots."""
        srcs, snaps = [], None
        for x in m.get("loads", ()):
            lid = int(x["src"])
            sl = P.unpack(x["slots"])
            if lid in self.host_locs:
                s = Source("host", lid, None, int(x["a"]), int(x["b"]), sl,
                           epochs=x.get("epochs"), owner_boots=self._grant_boots(x))
            else:
                g = self.locs.get(lid, {})
                s = Source("gpu", lid, g.get("name"), int(x["a"]), int(x["b"]), sl,
                           epochs=x.get("epochs"), owner_boots=self._grant_boots(x))
            if "gens" in x:  # (read_at_pick: its slots' generations or pages' tokens, checked after the read)
                s.gens, s.gens_win = P.unpack(x["gens"], np.uint64), x.get("kind") == "snap"
            checks = getattr(self.mover, "native_checks", None)
            if checks is not None:
                checks.source(s)
            if x.get("kind") == "snap":  # (window ids: never read into FA pages)
                snaps = (snaps or []) + [s]
            else:
                srcs.append(s)
        return AtriumPlan(q, srcs, int(m.get("version", 0)), rid, snaps=snaps)

    def _m_plan(self, m):
        if self.grant_at_pick and m.get("plan_id") is not None and not m.get("void") and m.get("replace") is None:
            return self._pick_plan(m)
        rid = m["req"]
        q = int(m.get("q", 0))
        now = self._clock()
        t0 = self._t_admit.get(rid, now)
        self._lat.append(now - t0)
        if len(self._lat) > 4096:
            del self._lat[:2048]
        t_sent, plen = self._sent.pop(rid, (now, 0))
        self._plan_lat.append(now - t_sent)
        if len(self._plan_lat) > 4096:
            del self._plan_lat[:2048]
        if m.get("void"):
            # the plan's sources are gone (their rank was lost, or reported the pages lost): the request computes,
            # unless the scheduler already took the plan (the lost rank's grace covers a read in flight)
            ok = self._state.get(rid) == READY and take_plan(self._open, rid) is not None
            if ok:
                self._state[rid] = MISS
                self._plans.pop(rid, None)
            self.counters["plan_void" if ok else "plan_void_late"] += 1
            if not ok and self.counters["plan_void_late"] <= 20:  # (its read may use what its source let go)
                self.say(f"plan void late: {rid} (the scheduler had taken its plan)")
            if m.get("n") is not None:  # (CAP_PLAN_VOID_ACK: whether it let the plan go, so its lease may end)
                self.ch.send({"t": P.REPLANNED, "req": rid, "n": int(m["n"]), "ok": ok})
            return
        rp = m.get("replace")
        if rp is not None:
            # blocks of the plan were demoted while the request waits here: it reads the new copy, if the scheduler
            # has not taken the plan yet; the answer lets the directory free the old one
            parts = [(int(x["a"]), int(x["b"]), int(x["src"]), P.unpack(x["slots"]),
                      x.get("epochs"), self._grant_boots(x)) for x in rp["parts"]]
            plan, cell = self._plans.get(rid), self._open.get(rid)
            ok = self._state.get(rid) == READY and plan is not None and bool(cell)
            if ok:  # (only this thread puts plans in the cell: ``plan`` is its content until the scheduler takes it)
                new = dataclasses.replace(plan, sources=self._resourced(plan.sources, parts))
                ok = put_plan(cell, new)
                if ok:
                    self._plans[rid] = new
            self.counters["plan_replaced" if ok else "plan_replace_late"] += 1
            self.ch.send({"t": P.REPLANNED, "req": rid, "n": int(rp["n"]), "ok": ok})
            return
        if self._state.get(rid) != PENDING:
            # gave up waiting (it computes) or the request is gone: release the sources now
            if q > 0:
                self.ch.send(self._landed(rid, False, 1))
                self.counters["plan_late"] += 1
            self._req_line(rid, plen, 0, (), now - t_sent)
            return
        if q <= 0:
            self._state[rid] = MISS
            self.counters["plan_miss"] += 1
            self._req_line(rid, plen, 0, (), now - t_sent)
            return
        if self.mover is None:  # nothing here can read: compute, release the sources
            self.ch.send(self._landed(rid, False, 1))
            self._state[rid] = MISS
            self.counters["plan_unreadable"] += 1
            self._req_line(rid, plen, 0, (), now - t_sent)
            return
        plan = self._plans[rid] = self._plan_of(m, rid, q)
        self._open[rid] = [plan]
        self._planned_n[rid] = self.nstages
        self._state[rid] = READY
        self.counters["plan_hit"] += 1
        self.counters["plan_hit_pages"] += q
        self._req_line(rid, plen, q, plan.sources, now - t_sent)

    def _tier_plan(self, m):
        rid = m["req"]
        q = int(m.get("q", 0))
        now = self._clock()
        t0 = self._t_admit.get(rid, now)
        self._lat.append(now - t0)
        if len(self._lat) > 4096:
            del self._lat[:2048]
        t_sent, plen = self._sent.pop(rid, (now, 0))
        self._plan_lat.append(now - t_sent)
        if len(self._plan_lat) > 4096:
            del self._plan_lat[:2048]
        if m.get("void"):
            # the plan's sources are gone (their rank was lost, or reported the pages lost): the request computes,
            # unless the scheduler already took the plan (the lost rank's grace covers a read in flight)
            ok = self._state.get(rid) == READY and take_plan(self._open, rid) is not None
            if ok:
                self._state[rid] = MISS
                self._plans.pop(rid, None)
            self.counters["plan_void" if ok else "plan_void_late"] += 1
            if not ok and self.counters["plan_void_late"] <= 20:  # (its read may use what its source let go)
                self.say(f"plan void late: {rid} (the scheduler had taken its plan)")
            if m.get("n") is not None:  # (CAP_PLAN_VOID_ACK: whether it let the plan go, so its lease may end)
                self.ch.send({"t": P.REPLANNED, "req": rid, "n": int(m["n"]), "ok": ok})
            return
        rp = m.get("replace")
        if rp is not None:
            # blocks of the plan were demoted while the request waits here: it reads the new copy, if the scheduler
            # has not taken the plan yet; the answer lets the directory free the old one
            parts = [(int(x["a"]), int(x["b"]), int(x["src"]), P.unpack(x["slots"]),
                      x.get("epochs"), self._grant_boots(x)) for x in rp["parts"]]
            plan, cell = self._plans.get(rid), self._open.get(rid)
            ok = self._state.get(rid) == READY and plan is not None and bool(cell)
            if ok:  # (only this thread puts plans in the cell: ``plan`` is its content until the scheduler takes it)
                new = dataclasses.replace(plan, sources=self._resourced(plan.sources, parts))
                ok = put_plan(cell, new)
                if ok:
                    self._plans[rid] = new
            self.counters["plan_replaced" if ok else "plan_replace_late"] += 1
            self.ch.send({"t": P.REPLANNED, "req": rid, "n": int(rp["n"]), "ok": ok})
            return
        if self._state.get(rid) != PENDING:
            # gave up waiting (it computes) or the request is gone: release the sources now
            if q > 0:
                self.ch.send(self._landed(rid, False, 1))
                self.counters["plan_late"] += 1
            self._req_line(rid, plen, 0, (), now - t_sent)
            return
        if q <= 0:
            self._state[rid] = MISS
            self.counters["plan_miss"] += 1
            self._req_line(rid, plen, 0, (), now - t_sent)
            return
        if self.mover is None:  # nothing here can read: compute, release the sources
            self.ch.send(self._landed(rid, False, 1))
            self._state[rid] = MISS
            self.counters["plan_unreadable"] += 1
            self._req_line(rid, plen, 0, (), now - t_sent)
            return
        from .tierstate import TierSource
        from .ptierread import sid_ranges

        srcs, snaps = [], None
        for x in m.get("loads", ()):
            lid = int(x["src"])
            sl = P.unpack(x["member_slots"][0] if "member_slots" in x else x["slots"])  # (a peer's parked pages)
            if lid in self.host_locs:
                s = Source("host", lid, None, int(x["a"]), int(x["b"]), sl,
                           epochs=x.get("epochs"), owner_boots=self._grant_boots(x))
            else:
                g = self.locs.get(lid, {})
                source_type = TierSource if lid == self.loc or "member_slots" in x else Source
                s = source_type("gpu", lid, g.get("name"), int(x["a"]), int(x["b"]), sl,
                           epochs=x.get("epochs"), owner_boots=self._grant_boots(x))
            if s.kind == "gpu" and lid == self.loc:
                s.tier_ranges = sid_ranges(sl, s.a)
            if "member_slots" in x and "members" in x and getattr(self, "tier_common_pages", 0):
                s.tier_members = [dict(member, pages=pages) for member, pages in zip(x["members"], x["member_slots"])]
            if x.get("kind") == "snap":  # (window ids: never read into FA pages)
                snaps = (snaps or []) + [s]
            else:
                srcs.append(s)
        plan = AtriumPlan(q, srcs, int(m.get("version", 0)), rid, snaps=snaps)
        if m.get("fetch") is not None and self.tier_in is not None:  # (staged pages: stage 0's tier lands them first)
            self.tier_in.append(("fetched", (int(m["fetch"]), rid, plan)))
        else:
            self._plans[rid] = plan
            self._open[rid] = [plan]
            self._planned_n[rid] = self.nstages
            self._state[rid] = READY
        self.counters["plan_hit"] += 1
        self.counters["plan_hit_pages"] += q
        self._req_line(rid, plen, q, srcs, now - t_sent)

    def exec_fetched(self, rid: str, plan, ok: bool = True) -> bool:
        """``rid``'s fetched plan is READY (stage 0's scheduler thread, once its staged pages landed: ptier.py). False
        when its request no longer waits for it, or (not ``ok``) its fetch's pages are gone: one report ends its lease,
        it computes."""
        if not ok or self._state.get(rid) != PENDING:
            if self._state.get(rid) == PENDING:
                self._state[rid] = MISS
            self._planned_n[rid] = 1
            self._inq.append(("landed", rid, False))
            self.counters["plan_late" if ok else "plan_fetch_lost"] += 1
            return False
        self._plans[rid] = plan
        self._open[rid] = [plan]
        self._planned_n[rid] = self.nstages
        self._state[rid] = READY
        return True

    def exec_waits(self, rid: str) -> bool:
        """Its request still waits for ``rid``'s plan (stage 0's tier, before it lands a fetch's pages)."""
        return self._state.get(rid) == PENDING

    def _grant_boots(self, source):
        # The handle is checked against the grant, never the latest READY.
        return source.get("boots")

    def _resourced(self, sources, parts) -> list:
        """The plan's sources with pages [a, b) of each part read from its new place."""
        out = []
        for s in sources:
            keep = [(s.a, s.b)]
            for a, b, _, _, _, _ in parts:
                keep = [(x, y) for lo, hi in keep for x, y in ((lo, min(hi, a)), (max(lo, b), hi)) if x < y]
            out += [dataclasses.replace(s, a=x, b=y, src_pages=s.src_pages[x - s.a:y - s.a]) for x, y in keep]
        for a, b, lid, sl, epochs, boots in parts:
            if lid in self.host_locs:
                out.append(Source("host", lid, None, a, b, sl, epochs=epochs, owner_boots=boots))
            else:
                out.append(Source("gpu", lid, self.locs.get(lid, {}).get("name"), a, b, sl,
                                  epochs=epochs, owner_boots=boots))
            checks = getattr(self.mover, "native_checks", None)
            if checks is not None:
                checks.source(out[-1])
        return sorted(out, key=lambda s: s.a)

    def _tier_resourced(self, sources, parts) -> list:
        """The plan's sources with pages [a, b) of each part read from its new place."""
        from .tierstate import TierSource
        from .ptierread import sid_ranges

        out = []
        for s in sources:
            keep = [(s.a, s.b)]
            for a, b, _, _, _, _ in parts:
                keep = [(x, y) for lo, hi in keep for x, y in ((lo, min(hi, a)), (max(lo, b), hi)) if x < y]
            out += [dataclasses.replace(s, a=x, b=y, src_pages=s.src_pages[x - s.a:y - s.a]) for x, y in keep]
        for a, b, lid, sl, epochs, boots in parts:
            if lid in self.host_locs:
                out.append(Source("host", lid, None, a, b, sl, epochs=epochs, owner_boots=boots))
            else:
                source_type = TierSource if lid == self.loc else Source
                out.append(source_type("gpu", lid, self.locs.get(lid, {}).get("name"), a, b, sl,
                                       epochs=epochs, owner_boots=boots))
        for source in out:
            if source.kind == "gpu" and source.loc == self.loc and source.tier_ranges is None:
                source.tier_ranges = sid_ranges(source.src_pages, source.a)
        return sorted(out, key=lambda s: s.a)

    def _req_line(self, rid: str, prompt: int, q: int, srcs, dt: float, own=None) -> None:
        """One line per answered ADMIT (a miss too): what the request reads (0: it computes everything), from where,
        and how long the service took; an ADVICE's own-tier pages (``own``: its hints), which its pick adopts."""
        if not self.cfg.req_log:
            return
        gpu = sum(s.b - s.a for s in srcs if s.kind == "gpu")
        host = sum(s.b - s.a for s in srcs if s.kind == "host")
        pa = 0
        if self._passive:
            pa = sum(int(np.isin(np.asarray(s.src_pages, np.int64) >> P.ARENA_SHIFT, list(self._passive)).sum())
                     for s in srcs if s.kind == "host")
        print(f"{LOG} {self.cfg.name} req rid={rid} prompt={prompt} hit_pages={q} gpu_pages={gpu} "
              f"host_pages={host} plan_ms={dt * 1e3:.2f} parena_pages={pa} "
              f"own_tier_pages={sum(int(r[2]) for r in own[0]['ranges']) if own and q else 0}", flush=True)

    def _m_ack(self, m):
        rid = m["req"]
        if not m.get("claim"):
            return  # (a PREFILL ack: the prefill server keeps nothing)
        cid = m.get("cid")
        g = self._gen.get(rid) if cid is None else self._claims.get(cid)  # (by its id: a later landing of rid is not it)
        if g is not None and cid is None and g.stamped:
            # (its CLAIM named its id; an answer that does not may be for an earlier landing of rid: an older service)
            self.counters["ack_without_cid"] += 1
            return
        if g is not None and cid is not None and g.rid != rid:
            # (a member whose landings were numbered apart from its leader's: never another request's landing)
            self.counters["ack_other_request"] += 1
            return
        if g is None:
            return
        g.answered = self._token()
        g.tracked = mask_of(m, g.k)
        g.acked = True
        if g.done:
            self._settle_gen(rid, g)

    def _settle_gen(self, rid: str, g) -> None:
        """Pool thread, after both the claim ACK and GEN_DONE: a hold taken before the ACK gives back the pages the
        directory does not track as this copy; the request's state here ends (the keeper keeps the hold)."""
        if g.full and g.held is not None:
            un = g.mine(~g.tracked)  # (land lend: never the pages another claim or a hold registered)
            if len(un):
                taken = None if g.adopted is None else g.pages[g.adopted[~g.tracked[g.adopted]]]
                self._orders.append(DropOrder(un, None, self._token(), why="untracked", taken=taken))
                self.counters["untracked_dropped"] += len(un)
        self._clear_live(g.mine(), g)
        if self._gen.get(rid) is g:
            del self._gen[rid]
        self._claims.pop(g.cid, None)
        self.end_hold(g, "drop")  # (none left once adopted: exec_adopt handed it to the keeper's hold)

    def _clear_live(self, pages: np.ndarray, g) -> None:
        """Claim ``g`` ended: the entries of ``pages`` that still name it. A landing may have taken them over and
        claimed them since (an ACK that waited for the prefill report comes after that): those are the later claim's."""
        pages = pages[pages < self._live.size]
        self._live[pages[self._live[pages] == g.cid]] = 0

    def _set_live(self, pages: np.ndarray, cid: int) -> None:
        n = int(pages.max()) + 1 if pages.size else 0
        if n > self._live.size:  # (cfg.num_pages is what the pool had free when the rank was built)
            self._live = np.concatenate([self._live, np.zeros(n - self._live.size, np.int64)])
        self._live[pages] = cid

    def _pin(self, q: dict) -> None:
        """ORDERS pin: a plan will read these pages. Each live landing among their claims keeps its pages through a
        retract until the unpin (exec_pinned); ok when every one is live and not being freed. A page of no live claim
        is a hold's (dropped only by order) or one whose loss this rank reported before this answer."""
        sid, sl = int(q["id"]), P.unpack(q["slots"])
        cids = np.unique(self._live[sl[sl < self._live.size]])
        got, ok = [], self.ready and not self.degraded
        for cid in cids[cids > 0].tolist() if ok else ():
            g = self._claims.get(cid)
            if g is not None:
                g.pins += 1  # (before freeing is read: exec_pinned)
                got.append(g)
            if g is None or g.freeing:
                ok = False
                break
        if not ok:
            for g in got:
                g.pins -= 1
            got = []
        if got:
            self._pinned[sid] = got
        self.counters["pins" if ok else "pins_refused"] += 1
        self.ch.send({"t": P.DONE, "id": sid, "ok": ok})

    def _untrack(self, pages: np.ndarray, invalidates: bool = False) -> None:
        """A drop order may name pages of a request that still decodes (its chain was cut under it): the keeper does
        not hold them yet and ignores the drop, so the request's adopt must not keep them (nobody would ever name or
        drop them again). One lookup table per order, not a search per request: this runs for every drop."""
        if not self._live[np.minimum(pages, self._live.size - 1)].any():
            return  # (the usual order: pages of a request that has ended; a mark left behind only costs the loop)
        hit = np.zeros(int(pages.max()) + 2, bool)
        hit[pages] = True
        for g in {id(g): g for g in (*self._gen.values(), *self._claims.values())}.values():
            if g.held is None and g.tracked is not None:
                cut = hit[np.minimum(g.pages, hit.size - 1)]
                if not cut.any():
                    continue  # (another claim's pages: its mask stays)
                if invalidates and (g.tracked & cut).any():
                    # (a grant reads them: the hold's owner moves its slot before they go back, at the adopt or end.
                    # Paired orders: cut here before the new mask; exec_adopt and exec_abandon read the mask, then cut
                    # (one thread's reads and writes stay in order under the GIL). Changing either side: check the
                    # other)
                    g.cut = True
                g.tracked = g.tracked & ~cut  # (a new mask: exec_adopt reads one, whole)

    def _m_orders(self, m):
        if m.get("invalidate_export") and self.epoch is not None:  # (host blocks a grant reads: #25 (d))
            self.invalidate_exports()
        for d in m.get("drops", ()):
            sl = P.unpack(d["slots"])
            if sl.size:
                invalidates = bool(d.get("invalidate_export"))
                if self.cfg.groups and d.get("kind") == "snap":  # window page ids: never the full-attention band's
                    if invalidates and self.epoch is not None:  # (a window has no hold slot on this line: the word)
                        self.invalidate_exports()
                        invalidates = False
                    self._orders.append(DropOrder(sl, None, self._token(), invalidate_export=invalidates, kind="snap"))
                    self.counters["drop_orders"] += 1
                    continue
                self._untrack(sl, invalidates or self.slot_gens)  # (the holds' slots move: Keeper.drop, not the word)
                self._orders.append(DropOrder(sl, None, self._token(), invalidate_export=invalidates))
                self.counters["drop_orders"] += 1
        if self.local is not None and (o := m.get("offer")) is not None and o.get("changes"):  # (at the safe point)
            self._orders.append(LocalItem("offer", (o["drop"], o["ids"], P.unpack(o["lens"]), P.unpack(o["slots"]))))
        # (d_yield: installed at the keeper's safe point, in order; a rank without it reads nothing of the message)
        if self.yields is not None and (yo := m.get("yield_offer")) is not None:
            kid = yo.get("kid")
            places = None if kid is None else (P.unpack(kid).tolist(), P.unpack(yo["kcl"]).tolist(),
                                               P.unpack(yo["kat"], np.float64).tolist())
            self._orders.append(YieldItem("offer", (yo["drop"], yo["ids"], yo["cls"], P.unpack(yo["lens"]),
                                                    P.unpack(yo["slots"]), bool(yo.get("reset")), places, yo.get("v"))))
        for mv in m.get("moves", ()):
            self._start_move(mv)
        if m.get("pin") is not None:
            self._pin(m["pin"])
        for sid in m.get("unpin", ()):
            for g in self._pinned.pop(int(sid), ()):
                g.pins -= 1

    def _tier_orders(self, m):
        if m.get("invalidate_export") and self.epoch is not None:  # (host blocks a grant reads: #25 (d))
            self.invalidate_exports()
        rr = m.get("release_req")
        if rr is not None:
            g = self._gen.pop(rr, None)
            if g is not None:
                self._claims.pop(g.cid, None)
                self.end_hold(g, "drop")
            if g is not None and g.held is not None:
                self._orders.append(DropOrder(None, rr, self._token()))
            self.counters["release_req"] += 1
        drops = m.get("drops", ())
        if self.tier_in is not None:  # (a prefill server with the HBM tier: its stage 0 applies them in order)
            if m.get("tier_landed"):
                self.tier_in.append(("landed", m["tier_landed"]))
            for k in ("tier_fenced", "tier_return", "tier_ask", "tier_publish"):
                if m.get(k) is not None:
                    self.tier_in.append((k[5:], m[k]))
            self.tier_in.extend(("drops", sl) for sl in map(P.unpack, (d["slots"] for d in drops)) if sl.size)
            drops = ()
        for d in drops:
            sl = P.unpack(d["slots"])
            if sl.size:
                invalidates = bool(d.get("invalidate_export"))
                if self.cfg.groups and d.get("kind") == "snap":  # window page ids: never the full-attention band's
                    if invalidates and self.epoch is not None:  # (a window has no hold slot on this line: the word)
                        self.invalidate_exports()
                        invalidates = False
                    self._orders.append(DropOrder(sl, None, self._token(), invalidate_export=invalidates, kind="snap"))
                    self.counters["drop_orders"] += 1
                    continue
                self._untrack(sl, invalidates or self.slot_gens)  # (the holds' slots move: Keeper.drop, not the word)
                self._orders.append(DropOrder(sl, None, self._token(), invalidate_export=invalidates))
                self.counters["drop_orders"] += 1
        moves = m.get("moves", ())
        if self.tier_order is not None and not self.degraded and any("sids" in mv for mv in moves):
            self.tier_order([mv for mv in moves if "sids" in mv])  # (pulls into landings: copied at once)
            self.counters["tier_pull_orders"] += sum("sids" in mv for mv in moves)
            moves = [mv for mv in moves if "sids" not in mv]
        for mv in moves:
            self._start_move(mv)
        if m.get("pin") is not None:
            self._pin(m["pin"])
        for sid in m.get("unpin", ()):
            for g in self._pinned.pop(int(sid), ()):
                g.pins -= 1

    def _m_clock(self, m):
        """The answer to a ping (not RESET: the service knows this process): every DONE "ended" said before that ping
        was read by it (one channel, in order)."""
        c0 = m.get("c0")
        while self._ybar and c0 is not None and self._ybar[0][0] <= c0:  # (d_yield: the reports before it were read)
            self._orders.append(YieldItem("tomb", self._ybar.popleft()[1]))
        lbar = self.local.bar if self.local is not None else ()
        while lbar and c0 is not None and lbar[0][0] <= c0:  # (local room: the same)
            self._orders.append(LocalItem("tomb", lbar.popleft()[1]))
        if c0 is not None and self._ended and self.ready and not self.degraded:
            for tok in [tok for tok, (_, _, t) in self._ended.items() if t < c0]:
                del self._ended[tok]
