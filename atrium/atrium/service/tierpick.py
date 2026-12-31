# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Admission at the engine's pick for the chain tier (lease_at_pick with ctx_tier_chain), selected once at the build.

The probe of a queued request is a reader-aware lookup answered ADVICE, with the reader's own landed tier ranges per
member ("own_tier": information only; nothing is held, mapped or reserved for them). The ADMIT "at_pick" carries the
own-tier ranges its picking stage accepted ("accepted_own_tier", its member's hint with the same triples): from that
ADMIT on they are its engine's pages, kept on the request's attempt (``TierPickReq``) and no longer tier rows of the
directory. Its plan names every accepted position it reaches as an owned row, never another source there, between
the lookup's other rows in chain order, and is cut at an own row it did not accept. Its PLAN goes to every member of
the reader's group with one plan id, each with its own grants and the peer tier's member pages. A failed chain read
makes that request a miss: its engine computes it again, and nothing is planned for it again.

With read_at_pick the probe's ADVICE carries every member's loads (pickreads.py), the tier's rows included
(``_advice_label``): the readers' own tier's as owned rows, a peer's tier's with its member pages and labels. Its ADMIT
at the pick then registers a pick of nothing (``_pick_advised``): no PLAN, no lease of the sources; the SIDs it
accepted still leave the directory's tier rows at that ADMIT.

Tier-off services, a tier without the chain and a chain with lease_at_pick off keep their existing methods: nothing
here is bound for them. A ctx that does not admit at its pick keeps the tier's arrival admission."""

import numpy as np

from atrium.metrics import schema as MS
from atrium.service import protocol as P
from atrium.service.flow import RequestFlow
from atrium.service.membership import Membership
from atrium.service.orders import miss_reason
from atrium.service.pickreads import PickReads
from atrium.service.records import SReq
from atrium.service.tierflow import TierFlow


def own_ranges(rows) -> list:
    """[(logical start, SIDs), ...] in chain order as [[logical start, first SID, count], ...]: consecutive positions
    with consecutive SIDs are one triple, a SID break starts another."""
    out = []
    for a, sl in rows:
        sl = np.asarray(sl, np.int64)
        cuts = np.r_[0, np.flatnonzero(np.diff(sl) != 1) + 1, len(sl)]
        for x, y in zip(cuts[:-1].tolist(), cuts[1:].tolist()):
            if out and out[-1][0] + out[-1][2] == a + x and out[-1][1] + out[-1][2] == int(sl[x]):
                out[-1][2] += y - x
            else:
                out.append([a + x, int(sl[x]), y - x])
    return out


def accepted_sids(triples, a, b) -> np.ndarray:
    """The SID each position of [a, b) was accepted at (-1: not accepted), from [[start, sid, count], ...]."""
    out = np.full(b - a, -1, np.int64)
    for x, s, k in triples or ():
        lo, hi = max(a, int(x)), min(b, int(x) + int(k))
        if lo < hi:
            out[lo - a:hi - a] = np.arange(int(s) + lo - int(x), int(s) + hi - int(x), dtype=np.int64)
    return out


def unaccepted(a, b, triples) -> list:
    """The pieces [(x, y), ...] of [a, b) outside the accepted [[start, sid, count], ...], in order."""
    out, x = [], a
    for s, _, k in sorted(triples):
        lo, hi = max(x, s), min(b, s + k)
        if lo < hi:
            if x < lo:
                out.append((x, lo))
            x = hi
    if x < b:
        out.append((x, b))
    return out


def covered(triples, q, n) -> int:
    """The end of [0, q) extended through the accepted [[start, sid, count], ...] that join it, at most ``n``."""
    for x, _, k in sorted(triples):
        if x > q:
            break
        q = max(q, x + k)
    return min(q, n)


class TierPickReq(SReq):
    """A request admitted at its pick: the own-tier triples its ADMIT accepted (``accepted``: owned rows of its
    plan)."""

    __slots__ = ("accepted",)


class TierPick:
    """Installed by CtxTier._tier_paths after TierChain.install, only with lease_at_pick on."""

    @staticmethod
    def install(svc):
        for fn in (TierPick._on_admit, TierPick._admit_at_pick, TierPick._tier_adopted, TierPick._lead_dropped,
                   TierPick._probe,
                   TierPick._pick_lookup, TierPick._answer_admit, TierPick._rank_ready, TierPick._own_rows,
                   TierPick._own_hint, TierPick._advice_label):
            setattr(svc, fn.__name__, fn.__get__(svc))

    def _on_admit(self, name, msg, now, out):
        if msg.get("probe"):
            return self._probe(name, msg, now, out)
        if msg.get("at_pick") is None:
            return TierFlow._on_admit(self, name, msg, now, out)
        return self._admit_at_pick(name, msg, now, out)

    def _admit_at_pick(self, name, msg, now, out):
        """RequestFlow._on_admit of an ADMIT "at_pick" (no park, no dedupe wait) with its request a ``TierPickReq``:
        the attempt keeps its accepted own-tier ranges through a deferred answer, and its engine owns their pages
        from this ADMIT on (``_tier_adopted``)."""
        req = msg["req"]
        p = self.parts[name]
        if self.core is None:
            self.counters["admit_not_ready"] += 1
            plan = {"t": P.PLAN, "req": req, "q": 0, "loads": []}
            if msg.get("attempt") is not None:
                plan["attempt"] = msg["attempt"]
            out.append((name, self._plan_id(p, plan)))
            return
        old = self.reqs.get(req)
        keys = P.key_list(msg["keys"]) if "keys" in msg else []
        if old is not None:
            if old.ctx is not p:
                self._orphan(old, out)
            else:
                del self.reqs[req]
                if old.pending_claim is not None:
                    self._given_up(old, "admission replaced")
                if not old.finished:
                    self.counters["admit_replaced"] += 1
                    self._keep_landing(old)
                    self._finish_core(old.core_ref, now, out)
                self._retire_plan(old)
        core = self.core
        r = TierPickReq(req, keys, p)
        r.accepted = tuple((int(x), int(s), int(k)) for x, s, k in
                           (msg.get("accepted_own_tier") or {}).get("ranges") or ())
        r.attempt = msg.get("attempt")
        self.reqs[req] = r
        self.counters["admits"] += 1
        self.counters["admit_blocks"] += len(keys)
        dst_st = core.ls[p.loc]
        excl = (() if self.gen_pool else ("gen",)) + self._sealed
        obs = not self.probes or (name, req) not in self.probes
        lead = msg.get("lead")
        if lead:  # (before anything is looked up, held or sent: no reader is advised these SIDs from now on)
            self._lead_dropped(p, lead, now, out)
        if self.slot_gens and int(msg["at_pick"]):  # (read_at_pick: its engine reads its ADVICE's sources)
            plan = self._pick_advised(r, keys, int(msg["at_pick"]), now)
        else:
            plan = self._pick_lookup(r, keys, int(msg["at_pick"]), excl, now, obs)
        if self.probes:
            self._probed(name, req, plan, msg["at_pick"])
        if plan.cut is not None and plan.cut[2] == "gpu_ctx":
            self.counters["lookup_cut_ctx_handoff"] += 1
            self.counters["lookup_cut_ctx_handoff_blocks"] += plan.cut[0] - plan.resume_blocks
        if self.instances:
            self._note_next_turn(keys, plan, msg, now)
        if self.trace_keys and "keys" in msg and P.trace_pick(msg["keys"], self.trace_keys):
            print(f"[atrium-svc] KEYS admit {req} from {name} {P.trace_keys(msg['keys'])}: matched "
                  f"{plan.matched_blocks}, resume {plan.resume_blocks}, sources "
                  f"{[(l.name, a, b) for l, a, b in plan.fa_sources][:4]}", flush=True)
        lease = core.acquire(plan, p.loc, r.core_ref, now, keys=keys)
        r.lease = lease
        if r.advised and core.pc.transfer_holds:  # (read_at_pick: what it reads is held until its reads end)
            self._hold_advised(r, name, req, keys, self._unread(p), now, out)  # (as _probe looks up)
            if lead and core.pc.lead_pick_reads and core.transfer_hold(r.core_ref) is not None:
                self._lead_pick(p, req, r.advised, lead, out)  # (its later stages read now, after the drop)
        if lease.drops:
            self._route(lease.drops, out)
        mx = getattr(core, "_mx", None)
        if mx is not None and msg.get("max_tokens"):
            mx.note_osl(r.core_ref, int(msg["max_tokens"]))
        r.deferred = (plan, lease, dst_st)
        if r.accepted:
            self._tier_adopted(r, now, out)
        if lease.secure or lease.secure_snap is not None or lease.pins:
            self._secure(r, lease, out)
        if any(mv.after is not None and not mv.after.done for mv in lease.loads):
            for mv in lease.loads:
                if mv.after is not None and not mv.after.done:
                    self.waiting_on_move[mv.after.id].append(r)
            self.counters["admit_deferred"] += 1
            return
        if r.securing:
            self.counters["admit_deferred_secure"] += 1
            return
        self._answer_admit(r, out)

    def _tier_adopted(self, r, now, out) -> None:
        """The SIDs its ADMIT accepted are its engine's pages from now on: the directory forgets them as tier rows
        (index, SIDs, reclaimable count; other readers' answered plans of them voided), as for a local reclaim of
        those SIDs, and sends no Drop for them (their host copies stay for its run: TierEvict.tier_adopt). A member
        still holding its own parked page under such a SID frees it in its own tier pool; physical reuse receives a
        fresh SID. Nothing waits for it."""
        sids = np.concatenate([np.arange(s, s + k, dtype=np.int64) for _, s, k in r.accepted])
        accepted = set(sids.tolist())
        index = self.core._tier_sids[self.core.ls[r.ctx.loc]]
        retired = sum(s in index for s in accepted)
        self._void_released(r.ctx, out, "fa", accepted, "local")
        self._route(self.core.tier_adopt(r.ctx.loc, sids, r.core_ref, now), out)
        self.counters["tier_adopted_admits"] += 1
        self.counters["tier_adopted_blocks"] += retired

    def _lead_dropped(self, p, rows, now, out) -> None:
        """ADMIT "lead" (lead_pick_reads; adapters/sglang/leadclaim.py): its picking stage took these [[SID, count,
        owner], ...] of its own tier as the request's pages, in place of the pages it would have evicted for them. The
        directory drops them as that eviction's report would (GEN_DONE "lost": a local reclaim; other readers' answered
        plans of them voided), in this call, before a LEAD_PICK lets a member write them. Counters lead_admits,
        lead_dropped_blocks."""
        sids = np.concatenate([np.arange(int(s), int(s) + int(k), dtype=np.int64) for s, k, _ in rows])
        self._void_released(p, out, "fa", set(sids.tolist()), "local")
        self._route(self.core.drop_local(p.loc, sids, now), out)
        self._offer(p, now, out)
        self.counters["lead_admits"] += 1
        self.counters["lead_dropped_blocks"] += len(sids)

    def _probe(self, name, msg, now, out) -> None:
        """LateLeases._probe with the requester's tier visibility; its ADVICE names the requester's own landed tier
        ranges per member (``_own_hint``). Nothing is registered, leased, pinned or mapped."""
        if self.core is None:
            return
        p = self.parts[name]
        plan = self.core.lookup(P.key_list(msg["keys"]), now, exclude_roles=self._unread(p))
        self.core.credit(plan, probe=(name, msg["req"]))  # (TierRequests.credit: the ordinary prefix only)
        self.probes[(name, msg["req"])] = plan.resume_blocks
        self.counters["admit_probes"] += 1
        self.counters["admit_probe_credit_blocks"] += plan.matched_blocks
        if self._at_pick(p):
            n = len(out)
            self._advise(name, msg["req"], plan, out)  # (read_at_pick: every member's loads, pickreads.py)
            advice = next(m for to, m in out[n:] if to == name)
            hint = self._own_hint(plan, p)
            if hint:
                advice["own_tier"] = hint
                self.counters["advice_own_tier"] += 1
                self.counters["advice_own_tier_blocks"] += sum(k for _, _, k in hint[0]["ranges"])
            self.counters["advice_sent"] += 1
            if self.core.yields_watched:  # (d_yield: read from now until its pick)
                self.core.yield_read((name, msg["req"]), plan)

    def _own_rows(self, plan, p, tier_only=False) -> list:
        """[(a, SIDs)] of the plan's rows at ``p``'s own location within its resume point, in chain order (SIDs None:
        not known); ``tier_only``: the tier's detached rows alone."""
        core = self.core
        st, q, tier = core.ls[p.loc], plan.resume_blocks, core._tier_entries
        return [(a, self._copy_slots(r, a, min(b, q), p.loc)) for r, a, b, s in plan._segs
                if s is st and a < q and (not tier_only or r in tier)]

    def _own_hint(self, plan, p):
        """ADVICE "own_tier": per member of ``p``'s group, in member order, the landed tier ranges of ``p``'s own
        location the plan reads, as [[logical start, SID, count], ...]; None when there are none."""
        rows = [(a, sl) for a, sl in self._own_rows(plan, p, tier_only=True) if sl is not None]
        if not rows:
            return None
        ranges = own_ranges(rows)
        group = self.instances[p.instance["name"]] if self._group_ctx(p) else (p,)
        return [{"member": i, "owner": m.name,
                 "source_process": bytes(m.tier_epoch["source_process"]) if m.tier_epoch else b"",
                 "ranges": ranges} for i, m in enumerate(group)]

    def _pick_lookup(self, r, keys, n, excl, now, obs):
        """LateLeases._pick_lookup with the reader's tier visibility, cut also at the first own row at a position its
        ADMIT did not accept (pick_own_cut, + _blocks). Its rows leave out every accepted position, whatever source
        the lookup found there (pick_accepted_elsewhere_blocks: another one's): the plan names those as the engine's
        own pages (``_answer_admit``), the lookup's rows before, between and after them as they are."""
        core, c = self.core, self.counters
        r.pick = (now, n)
        c["pick_admits"] += 1
        unread = self._unread(r.ctx)
        plan = core.lookup(keys, now, _observe=obs, exclude_roles=unread)
        top = min(n, plan.resume_blocks)
        cut, own = top, core.ls[r.ctx.loc]
        for run, a, b, st in plan._segs:
            if a >= top:
                break
            if st is own:
                bad = np.flatnonzero(accepted_sids(r.accepted, a, min(b, top)) < 0)
                if bad.size:
                    cut = a + int(bad[0])
                    c["pick_own_cut"] += 1
                    c["pick_own_cut_blocks"] += top - cut
                    break
        if plan.resume_blocks > n:
            c["pick_below_readable"] += 1
            c["pick_below_readable_blocks"] += plan.resume_blocks - n
        if plan.resume_blocks > cut:
            plan = core.lookup(keys[:cut], now, _observe=False, exclude_roles=unread)
            plan.keys, plan.est_cost = keys, core.cfg.cost_ms(plan.resume_blocks, len(keys) - plan.resume_blocks)
        cut, m = plan.cut, plan.matched_blocks
        skip = (min(cut[0], n) - plan.resume_blocks if self.excluded_wait_s > 0 and excl and cut is not None
                and core.cut_excluded(plan, excl)
                and not self._cut_by_another(keys, plan) else 0)
        if (core.pc.dedupe and self.dedupe_wait_s > 0 and plan.pending_ref is not None and m < n
                and plan.pending_blocks * self.cfg.tokens_per_block >= self.dedupe_min_tokens):
            skip = max(skip, min(plan.pending_blocks, n - m))
        if skip:
            c["at_pick_park_skipped"] += 1
            c["at_pick_park_skipped_blocks"] += skip
        if r.accepted:  # (its engine's own pages there: nothing is leased, loaded or pinned for them)
            segs = [(run, x, y, st) for run, a, b, st in plan._segs for x, y in unaccepted(a, b, r.accepted)]
            c["pick_accepted_elsewhere_blocks"] += sum(b - a for _, a, b, st in plan._segs if st is not own) - sum(
                y - x for _, x, y, st in segs if st is not own)
            plan._segs = segs
        return plan

    def _answer_admit(self, r, out):
        """RequestFlow._answer_admit with each peer tier load's member pages and labels (``_tier_member_slots``, one
        table for every reader: its group's member order) and the accepted own-tier ranges as owned rows (logical
        SIDs, "owned": no payload, nothing leased), read up to where they join the lookup's rows; an admission not at
        its pick keeps TierFlow's."""
        if r.pick is None:
            return TierFlow._answer_admit(self, r, out)
        plan, lease, dst_st = r.deferred
        r.deferred = None
        if not r.pick[1]:  # (lease_at_pick: its engine reads nothing and waits for no PLAN; read_at_pick: its ADVICE)
            self.counters["pick_no_load"] += not r.advised
            return
        core = self.core
        # (the lookup's rows, then the accepted rows that join them: a window snapshot ends where the lookup's does)
        q = plan.resume_blocks if core.cfg.win else covered(r.accepted, plan.resume_blocks, r.pick[1])
        readers = self._plan_readers(r)
        loads = [[] for _ in readers]
        ok = not r.secure_failed
        if q > 0:
            for mv in lease.loads:
                if mv.after is None and mv.src.kind == "gpu" and mv.src.role == "gen" and not self.gen_pool:
                    ok = False
                    self.counters["load_from_gen_refused"] += 1
                    break
                if mv.kind != "fa":
                    continue
                sl = self._copy_slots(mv.run, mv.a, mv.b, mv.src)
                if sl is None:
                    ok = False
                    self.counters["load_without_slots"] += 1
                    break
                gs = (self._counted_grants(readers, lease, mv, sl) if mv.src in self._counted_locs else
                      self._grants(readers, mv.src.id, sl, self._copy_labels(mv.run, mv.a, mv.b, mv.src)))
                ms = self._tier_member_slots(r.ctx, mv.src.id, sl) if gs is not None and self.tier_peers_on else {}
                if gs is None or ms is None:
                    ok = False
                    break
                for x, g in zip(loads, gs):
                    x.append({"src": mv.src.id, "kind": "fa", "a": mv.a, "b": mv.b, "slots": P.pack(sl), **ms, **g})
                self._epoch_record(("plan", r), mv.src.id, sl, gs[-1].get("epochs"))
            if ok:  # (owned rows: every accepted position of [0, q), its engine's own pages; never a payload)
                for x0, s, k in r.accepted:
                    b = min(x0 + k, q)
                    if x0 < b:
                        sl = P.pack(np.arange(s, s + b - x0, dtype=np.int64))
                        for x in loads:
                            x.append({"src": dst_st.loc.id, "kind": "fa", "a": x0, "b": b, "slots": sl,
                                      "owned": True})
                        self.counters["plan_owned_blocks"] += b - x0
                if r.accepted:  # (in chain order between the lookup's rows)
                    for x in loads:
                        x.sort(key=lambda row: row["a"])
            sn = plan._snap
            if ok and core.cfg.win:
                if sn is None or sn.slots is None or sn.q < q:
                    ok = False
                    self.counters["snap_without_slots"] += 1
                elif not core.snap_held(sn, lease):
                    ok = False
                    self.counters["plan_snap_gone"] += 1
                else:
                    gs = ([{}] * len(readers) if sn.loc is dst_st else
                          self._grants(readers, sn.loc.loc.id, sn.slots, getattr(sn.slots, "e", None)))
                    ok = gs is not None
                    if ok:
                        for x, g in zip(loads, gs):
                            x.append({"src": sn.loc.loc.id, "kind": "snap", "a": sn.q - len(sn.slots), "b": sn.q,
                                      "slots": P.pack(sn.slots), **g})
                        self._epoch_record(("plan", r), sn.loc.loc.id, sn.slots, gs[-1].get("epochs"))
        if not ok:
            loads, q = [[] for _ in readers], 0
            if self._open_grants:
                self._epoch_settle(("plan", r), out)
            self._route(core.release(lease), out)
            r.lease = None
            if getattr(core, "_mx", None) is not None:
                core._mx.plan_failed(r.core_ref, MS.M_LOAD_FAILED)
        msg = self._plan_id(r.ctx, {"t": P.PLAN, "req": r.ref, "q": q, "loads": loads[0]}, r)
        r.q = q
        if core.pc.fork_snapshots and plan.snap_at:
            msg["snap_at"] = [int(x) for x in plan.snap_at]
            self.counters["plan_fork_points"] += len(plan.snap_at)
        if q > 0 and (self.digests or self.snap_digests):
            dg = {}
            for x in loads[0]:
                if x["kind"] == "fa":
                    for i in range(x["a"], x["b"]):
                        v = self.digests.get(r.keys[i])
                        if v is not None:
                            alt = self.digests_alt.get(r.keys[i])
                            dg[i] = [v] + alt if alt else v
            msg["digests"] = dg
            sn = plan._snap
            sv = self.snap_digests.get((sn.run.keys[sn.q - 1 - sn.run.pos0], sn.q)) if sn is not None else None
            if sv is not None:
                msg["snap_digest"] = sv
        self.counters["plan_hits" if q > 0 else "plan_misses"] += 1
        self.counters[f"plan_miss_{miss_reason(core, plan)}" if q == 0 else "plan_hit_cut" if plan.cut else "plan_hit_uncut"] += 1
        self.counters["plan_hit_blocks"] += q
        for x in loads[0]:
            src = self.by_loc.get(x["src"])
            kind = "host" if src is None else ("self" if src is r.ctx else src.role)
            self.counters[f"load_{x['kind']}_{kind}_blocks"] += x["b"] - x["a"]
        self._send_plan(r, msg, out, readers, loads)

    def _advice_label(self, readers, run, a, b, loc, sl):
        """PickReads._advice_label with the tier's rows (read_at_pick): the readers' own tier's, "owned" (their engine
        adopts those pages at its pick, as a PLAN's owned rows); a peer's tier's, each member's pages and labels
        (``_tier_member_slots``: each pull's hold, which its reclaim moves before any reuse); None (the resume ends
        there) for any other row at a ctx's GPU."""
        if not self.core.states[loc.id].tier:
            return PickReads._advice_label(self, readers, run, a, b, loc, sl)
        if loc is readers[0].loc:
            return {"owned": True} if run in self.core._tier_entries else None
        return (self._tier_member_slots(readers[0], loc.id, sl) or None) if self.tier_peers_on else None

    def _rank_ready(self, p) -> dict:
        """Membership._rank_ready; to a tier ctx admitting at its pick, each tier ctx location and readable member
        carries its tier word's "read_epoch" (as PEER_EXPORT does), so a stage sizes its native checks from READY
        before any plan."""
        msg = Membership._rank_ready(self, p)
        if not (self._tier_ctx(p) and self._at_pick(p)):
            return msg
        for x in msg["locs"]:
            q = self.by_loc.get(x["id"])
            if q is not None and self._tier_ctx(q):
                x.update(self._tier_meta(q))
        for inst in msg.get("instance_vram", {}).values():
            for m in inst["members"]:
                q = self.parts.get(m["name"])
                if q is not None and self._tier_ctx(q):
                    m.update(self._tier_meta(q))
        return msg

