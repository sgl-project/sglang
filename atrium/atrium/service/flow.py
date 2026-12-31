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
"""A request's path through the service: the ctx rank's admission (the lookup and its plan, an admit parked
behind a gen main copy or behind the request computing its blocks), its landing and prefill report, the ctx's free,
the gen's claim and its end. (The parked admits' own bookkeeping is in orders.py; the questions a plan asks its gen
ranks first, local reclaim's and the pins of running pages, in facts.py.)

A mixin of ``AtriumService`` (service.py): its methods read and change the service's state."""

import math
from typing import Optional

from atrium.metrics import schema as MS
from atrium.service import protocol as P
from atrium.service.orders import miss_reason, park_class
from atrium.service.records import SReq


class RequestFlow:
    """A request's admission, prefill, claim and end."""

    # ------------------------------------------------------------------------------------------ ctx admission
    def _on_admit(self, name, msg, now, out):
        req = msg["req"]
        if msg.get("probe"):
            return self._probe(name, msg, now, out)
        p = self.parts[name]
        if self.core is None:
            self.counters["admit_not_ready"] += 1
            out.append((name, self._plan_id(p, {"t": P.PLAN, "req": req, "q": 0, "loads": []})))
            return
        old = self.reqs.get(req)
        if old is not None:
            if old.ctx is not p:
                # an earlier run of this request on another rank: an orphan until that rank frees it (its CTX_FREE
                # ends the orphan and its lease)
                self._orphan(old, out)
            else:
                del self.reqs[req]
                if old.pending_claim is not None:
                    self._given_up(old, "admission replaced")
                if not old.finished:
                    self.counters["admit_replaced"] += 1
                    self._keep_landing(old)
                    self._finish_core(old.core_ref, now, out)
                self._retire_plan(old)  # (its ctx takes a PLAN by request id: the new admission's)
        keys = P.key_list(msg["keys"])
        core = self.core
        # (not the private ctx GPUs: their copies never move, so nothing is worth a wait)
        excl = (() if self.gen_pool else ("gen",)) + self._sealed
        pick = msg.get("at_pick")  # (lease_at_pick: its engine picked it into a batch and waits on it: no park)
        if self.excluded_wait_s > 0 and excl and pick is None:
            # the chain's newest blocks whose main copy was still on a gen GPU nobody reads (the previous turn
            # decoding, or its GEN_DONE / spill not in yet; seen on hardware): the answer waits (bounded) for the spill.
            # Not behind another request still decoding (D7: nothing this request waits for ends it)
            cut0, until = core.counters["lookup_cut_excluded"], msg.get("_parked_until")
            pp = core.lookup(keys, now, _observe=False, exclude_roles=excl)
            park = self._park_verdict(keys, pp, cut0, until, now)
            if self.instances:
                self._note_park(keys, pp, msg, now, park)
            if park:
                if until is None:
                    self.counters["admit_parked"] += 1
                    msg = dict(msg, _park_cls=park_class(core, pp))
                    self.counters[f"admit_parked_{msg['_park_cls']}"] += 1
                self.parked.append((name, dict(msg, _parked_until=until if until is not None
                                               else now + self.excluded_wait_s)))
                return
            if until is not None:  # (a park that ended: by its wait running out, or its cut cleared)
                self._park_ended(msg, until, now)
        if (core.pc.dedupe and self.dedupe_wait_s > 0 and not msg.get("_dd_done") and pick is None
                and self._dedupe_park(name, msg, keys, now)):
            return
        r = SReq(req, keys, p)
        self.reqs[req] = r
        self.counters["admits"] += 1
        self.counters["admit_blocks"] += len(keys)
        dst = p.loc
        # gen HBM is not read: the plan resumes before blocks whose main copy is on a gen GPU (unless their spill is in
        # flight; the load then reads the spill's destination once it lands)
        obs = not self.probes or (name, req) not in self.probes  # (a probe observed the reuse age)
        if pick is None:
            plan = core.lookup(keys, now, _observe=obs, exclude_roles=self._unread())
        elif self.slot_gens and int(pick):  # (read_at_pick: its engine reads its ADVICE's sources, pickreads.py)
            plan = self._pick_advised(r, keys, int(pick), now)
        else:  # (cut at the pick: latelease.py)
            plan = self._pick_lookup(r, keys, int(pick), excl, now, obs)
        if self.probes:
            self._probed(name, req, plan, pick)
        if plan.cut is not None and plan.cut[2] == "gpu_ctx":
            # cut at a prefill server's main copy, a prompt in its P->D hand-off (private copies: no lookup reads it)
            self.counters["lookup_cut_ctx_handoff"] += 1
            self.counters["lookup_cut_ctx_handoff_blocks"] += plan.cut[0] - plan.resume_blocks
        if self.instances:
            self._note_next_turn(keys, plan, msg, now)
        if self.trace_keys and P.trace_pick(msg["keys"], self.trace_keys):
            print(f"[atrium-svc] KEYS admit {req} from {name} {P.trace_keys(msg['keys'])}: matched "
                  f"{plan.matched_blocks}, resume {plan.resume_blocks}, sources "
                  f"{[(l.name, a, b) for l, a, b in plan.fa_sources][:4]}", flush=True)
        if msg.get("staged"):  # (queued: no lookup waits for it until it computes, _on_active)
            self.counters["admits_staged"] += 1
            r.waiting = True
            lease = core.acquire(plan, dst, r.core_ref, now, keys=keys, dedupe_source=False)
        else:
            lease = core.acquire(plan, dst, r.core_ref, now, keys=keys)
        r.lease = lease
        if r.advised and core.pc.transfer_holds:  # (read_at_pick: what it reads is held until its reads end)
            self._hold_advised(r, name, req, keys, self._unread(), now, out)
        if lease.drops:  # secondary copies reclaimed for the working copy's room
            self._route(lease.drops, out)
        if msg.get("max_tokens"):  # (the metrics recorder only: the directory never sees it)
            core.note_osl(r.core_ref, msg["max_tokens"])
        r.deferred = (plan, lease, dst)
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

    def _retire_plan(self, r: SReq, out=None) -> None:
        """Record ``r`` is no longer its request's current one while its plan waits (_secure, a move): that PLAN never
        goes out; with ``out`` (an orphan's: its ctx may still wait) its ctx is answered a miss. Its pins' entries go
        (the lease's end unpins them, _unpin_ended); an unoffer's answer still settles its copies (Directory.secured),
        _secure_done answering no plan for it. Counter plans_retired."""
        if r.deferred is None:
            return
        self.counters["plans_retired"] += 1
        for sid in r.securing:
            if len(self.secures.get(sid, ())) == 4:  # (a pin's, with its send time)
                del self.secures[sid]
        r.securing.clear()
        if out is not None:
            self._answer_miss(r, out)
        r.deferred = None

    def _orphan(self, r: SReq, out) -> None:
        key = (r.ref, r.ctx.name)
        prev = self.orphans.pop(key, None)
        if prev is not None and prev.pending_claim is not None:
            self._given_up(prev, "orphan replaced")
        if prev is not None and self.core is not None and self.core.has_request(prev.core_ref):
            self.counters["orphan_replaced"] += 1
            self._route(self.core.finish(prev.core_ref, self._now), out)
        del self.reqs[r.ref]
        old_ref = r.core_ref
        if self.core is not None and self.core.has_request(r.core_ref):
            new = f"{r.ref}@{r.ctx.name}"
            self.core.rename_request(r.core_ref, new)
            r.core_ref = new
        else:
            r.core_ref = f"{r.ref}@{r.ctx.name}"
        if old_ref in self.dd_parked:  # (dedupe) admits waiting for its prefill follow it
            self.dd_parked[r.core_ref] = self.dd_parked.pop(old_ref)
        self.orphans[key] = r
        self.counters["orphaned"] += 1
        self._retire_plan(r, out)  # (its rank computes, and its lease and pins end now)

    def _ctx_req(self, name: str, ref: str) -> Optional[SReq]:
        """The request a ctx rank's message is about: the registered one if that rank admitted it, else its orphan."""
        r = self.reqs.get(ref)
        if r is not None and r.ctx.name == name:
            return r
        return self.orphans.get((ref, name))

    def _answer_admit(self, r: SReq, out):
        plan, lease, dst = r.deferred
        r.deferred = None
        if r.pick is not None and not r.pick[1]:  # (lease_at_pick: its engine reads nothing and waits for no PLAN)
            self.counters["pick_no_load"] += not r.advised
            return
        core = self.core
        q = plan.resume_blocks
        readers = self._plan_readers(r)  # (its ctx, or each member of its group: latelease.py)
        loads = [[] for _ in readers]
        ok = not r.secure_failed  # (a gen rank had dropped offered pages the plan reads: it computes)
        if q > 0:
            # FA sources elsewhere: the lease's loads (a load following a spill reads the spill's target)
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
                if gs is None:
                    ok = False
                    break
                gl = self._gens_label(mv.src, "fa", sl)  # (read_at_pick: a host block's generations)
                for x, g in zip(loads, gs):
                    x.append({"src": mv.src.id, "kind": "fa", "a": mv.a, "b": mv.b, "slots": P.pack(sl), **g, **gl})
                self._epoch_record(("plan", r), mv.src.id, sl, gs[-1].get("epochs"))
            # FA already at the destination (its main copy at rest there, or a secondary copy there): the receiver
            # copies it locally. These are the request's pins at the destination that no load fills.
            if ok:
                for r0, a, b in core.local_pins(lease, dst, q):
                    sl = self._copy_slots(r0, a, b, dst)
                    if sl is None:
                        ok = False
                        self.counters["local_without_slots"] += 1
                        break
                    for x in loads:
                        x.append({"src": dst.id, "kind": "fa", "a": a, "b": b, "slots": P.pack(sl)})
            sn = core.plan_snap(plan)
            if ok and core.cfg.win:  # (no window lifecycle: the FA loads are the whole resume)
                sv = core.snap_view(sn)
                if sv is None or sv.slots is None or sv.q < q:
                    ok = False
                    self.counters["snap_without_slots"] += 1
                elif not core.snap_held(sn, lease):  # (its pages went while the plan waited for a move)
                    ok = False
                    self.counters["plan_snap_gone"] += 1
                else:
                    gs = ([{}] * len(readers) if sv.loc is dst else
                          self._grants(readers, sv.loc.id, sv.slots, getattr(sv.slots, "e", None)))
                    ok = gs is not None
                    if ok:
                        gl = self._gens_label(sv.loc, "snap", sv.slots)
                        for x, g in zip(loads, gs):
                            x.append({"src": sv.loc.id, "kind": "snap", "a": sv.q - len(sv.slots), "b": sv.q,
                                      "slots": P.pack(sv.slots), **g, **gl})
                        self._epoch_record(("plan", r), sv.loc.id, sv.slots, gs[-1].get("epochs"))
        if not ok:
            loads, q = [[] for _ in readers], 0
            if self._open_grants:
                self._epoch_settle(("plan", r), out)  # (nothing is read: the plan computes)
            self._route(core.release(lease), out)
            r.lease = None
            core.note_plan_failed(r.core_ref, MS.M_LOAD_FAILED)
        msg = self._plan_id(r.ctx, {"t": P.PLAN, "req": r.ref, "q": q, "loads": loads[0]}, r)
        r.q = q
        pc = core.pc
        # the fork points the request snapshots during its prefill
        if pc.fork_snapshots and plan.snap_at:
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
            sn = core.plan_snap(plan)
            sv = self.snap_digests.get((core.snap_key(sn), core.snap_view(sn).q)) if sn is not None else None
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

    def _plan_id(self, p, msg: dict, r: Optional[SReq] = None) -> dict:
        """PLAN ``msg`` to ctx ``p``, with a new plan id if ``p`` declares CAP_PLAN_ID or ``r`` was admitted at its pick
        (request ``r`` keeps it: the LANDED reports of that plan name it)."""
        if p is not None and (p.declares(P.CAP_PLAN_ID) or r is not None and r.pick is not None):
            msg["plan_id"] = next(self._plan_ids)
            if r is not None:
                r.plan_id = msg["plan_id"]
                if r.attempt is not None:  # (its engine keys this attempt's PLAN handoff by it)
                    msg["attempt"] = r.attempt
        return msg

    def _on_landed(self, name, msg, now, out):
        p = self.parts.get(name)
        if p is not None and p.role == "gen" and p.declares(P.CAP_GEN_PREFIX_LANDING):
            self._gen_landed(name, msg, now, out)  # (its own landing of a request's prefix: prefixstream.py)
            return
        if msg.get("advised"):  # (a read of its ADVICE ended: its hold, pickreads.py)
            return self._advised_landed(name, p, msg, now, out)
        lead = self._leader_of(name)
        kept = self._landing.get((lead, msg["req"]), ()) if p is not None and p.instance else ()
        if msg.get("plan_id") is not None:  # (CAP_PLAN_ID: the plan it names, an ended one kept for its parts or not)
            r = next((x for x in (*kept, self._ctx_req(lead, msg["req"]))
                      if x is not None and x.plan_id == msg["plan_id"]), None)
            if r is None:
                self.counters["landed_plan_gone"] += 1  # (its lease ended already: its time-out, the rank's loss)
        else:
            # (an ended request whose lease waits for this member, the oldest first: _keep_landing)
            r = next((x for x in kept if int(p.instance["member"]) not in x.landed_by), None)
            if r is None:
                r = self._ctx_req(lead, msg["req"])
        if r is None or r.lease is None:
            return
        if r.pick is not None:
            self._pick_landed(p, r, now)
        group = self.instances.get(p.instance["name"]) if p is not None and p.instance else None
        n = min(int(msg.get("members", 1) or 1), len(group)) if group else 1
        if n > 1:
            # a group's member landed its part: the sources stay leased until that many members reported, each counted
            # once by its record (a report repeated does not stand for another member's), failed or not: a member
            # reports once its own reads ended, and one member's failure does not end the others' reads
            r.landed_by = (r.landed_by or set()) | {int(p.instance["member"])}
            r.landed_ok = r.landed_ok and bool(msg.get("ok", True))
            if msg.get("why") == "epoch":
                r.landed_why = "epoch"
            if len(r.landed_by) < n:
                self.counters["landed_member_wait"] += 1
                return
            msg = dict(msg, ok=r.landed_ok, **({"why": r.landed_why} if r.landed_why else {}))
        if msg.get("bad") and self.counters["landed_bad_logged"] < 20:
            self.counters["landed_bad_logged"] += 1
            self._log_bad(r, name, int(msg["bad"][0]), now)
        if not msg.get("ok", True):
            self.counters["landed_failed"] += 1
            if msg.get("why") == "epoch":  # (the owner's word had moved past the granted epoch)
                self.counters["epoch_rejected_landings"] += 1
            self.core.note_plan_failed(r.core_ref, MS.M_NOT_LANDED)
        self.counters["landed"] += 1
        if self._open_grants:
            self._epoch_settle(("plan", r), out)  # (every member reported: none reads under it any more)
        self._route(self.core.release(r.lease), out)
        if r.lease.pins:
            self._landed_pins(r, now, out)
        r.lease = None
        kept = self._landing.get((lead, r.ref))
        if kept and r in kept:
            kept.remove(r)
            if not kept:
                del self._landing[(lead, r.ref)]

    def _keep_landing(self, r) -> None:
        """Request r ends (its CTX_FREE, its gen's end, a new admission of it) while its ctx group's members may
        still land its plan: its plan was answered, it reads something, and not every member reported (LANDED, failed
        or not; none yet, too). Its lease outlives it (core keep_lease) until the last member's report, the group's
        loss (_lose), or an ok answer to a PLAN void of it (_on_voided), whatever its end says: a member's failure,
        the request's end it brings, or a new admission of it before any report, do not end the other members'
        reads. A member's report goes to the oldest such plan of the request it has not reported yet, then to the
        request's current one."""
        if r.lease is None or not self._group_ctx(r.ctx):
            return
        if r.landed_by is None and (r.deferred is not None or not self.core.lease_reads(r.lease)):
            return  # (its ctx never had the plan, or the plan reads nothing: no member reports it)
        if self.core.keep_lease(r.core_ref) is None:
            return
        if len(self._landing) > 4096:  # (reports that never came: their leases ran out, core lease_timeout_s)
            self._landing = {k: [x for x in xs if x.lease is not None and not x.lease.released]
                             for k, xs in self._landing.items()}
            self._landing = {k: xs for k, xs in self._landing.items() if xs}
        r.landed_by = r.landed_by or set()
        self._landing.setdefault((r.ctx.name, r.ref), []).append(r)
        self.counters["landing_kept_past_end"] += 1

    def _group_ctx(self, p) -> bool:
        """Participant p leads a ctx group of several members (each lands its own part of a plan)."""
        return bool(p.instance) and p.role == "ctx" and len(self.instances.get(p.instance["name"], ())) > 1

    # ------------------------------------------------------------------------------------------ ctx prefill / free
    def _on_prefill(self, name, msg, now, out):
        if self.core is not None and self.core.pc.claim_at_landing and self._late_prefill(name, msg, now, out):
            return  # (its gen's claim registered first: claimland.py)
        req = msg["req"]
        r = self._ctx_req(name, req)
        p = self.parts[name]
        if r is None or r.finished or self.core is None or r.ctx is not p:
            self.counters["prefill_unknown"] += 1
            out.append((name, {"t": P.ACK, "req": req, "fa_end": 0, "tracked": P.pack([]), "snap": False}))
            return
        core = self.core
        k = min(int(msg["k"]), len(r.keys))
        fa = P.unpack(msg["fa_slots"])[:k]
        if fa.size < k:  # (fewer slots than blocks: none is registered, as a pull with bad slots fails)
            self.counters["prefill_bad_slots"] += 1
            k, fa = 0, fa[:0]
        before = core.matched(r.keys, k) if k else 0
        tracked = self._ps_at_prefill(r, p, msg, k, now, out)  # (release_at_prefill: none registered; prefixstream.py)
        if tracked is None:
            fa_slots = self._prefill_fa_labelled(p, msg, P.SlotList(fa))
            self._route(core.publish_fa(r.keys, 0, k, p.loc, slots=fa_slots, req=r.core_ref, now=now), out)
            tracked = self._tracked(r.keys, k, p.loc, fa)
        r.prefilled, r.k = True, k
        self.counters["prefills"] += 1
        self.counters["prefill_new_blocks"] += k - before
        self.counters["prefill_untracked_blocks"] += int((~tracked).sum())
        dg = msg.get("digests")
        if dg:
            r.prefill_dg = {int(i): int(v) for i, v in dg.items()}
            # blocks new to the directory: their digest now. Blocks it recomputed although the directory had them
            # (resumed earlier than the chain's end): their bytes differ in the last bits (batch-dependent MoE
            # numerics) and become the main copy at the hand-off: their digests then (keeping only the first writer's
            # digest made thousands of sampled blocks "mismatch" on hardware and refused their landings)
            pend = {}
            for i, v in dg.items():
                i = int(i)
                if before <= i < k:
                    self.digests[r.keys[i]] = int(v)
                    self.digest_src[r.keys[i]] = (r.ref, "prefill", round(now, 1), name)
                elif 0 <= i < before:
                    pend[i] = int(v)
            r.digests_pending = pend or None
        snap_ok, forks_ok = self._prefill_snaps(p, msg, r.keys, k, now, out, r.core_ref)
        ack = {"t": P.ACK, "req": req, "fa_end": k, "tracked": self._ranges(tracked), "snap": snap_ok}
        if forks_ok:
            ack["forks_ok"] = forks_ok
        out.append((name, ack))
        self._dedupe_release(r.core_ref, now, out, "prefill")
        if r.pending_claim is not None:
            g, gslots, gmsg = r.pending_claim  # (the whole CLAIM: its hold and tokens are what a read is checked by)
            r.pending_claim = None
            self._claims_waiting.pop(r, None)
            self._claim(r, g, gslots, now, out, gmsg)
            if r.gen_done_pending is not None:
                # the gen finished decoding before this report: the request ends now (spill / at rest per policy)
                r.gen_done_pending = None
                self.counters["gen_dones"] += 1
                self.counters["gen_done_after_claim"] += 1
                self._finish(r, now, out)

    def _on_ctx_free(self, name, msg, now, out):
        if msg.get("lost") is not None:
            self._drop_lost(self.parts[name], msg["lost"], now, out)
        if msg.get("released") is not None:
            self._ps_ctx_released(name, msg, now, out)  # (its engine released them early: prefixstream.py)
        r = self._ctx_req(name, msg["req"])
        if r is None:
            self._unadvise((name, msg["req"]))  # (lease_at_read: a request that left its queue unadmitted)
            if self.dd_parked:  # (dedupe) its admit was still waiting: drop it
                self._dedupe_drop(name, msg["req"])
            if self.parked:  # its admit parked behind a gen main copy goes too (its wait's end would register it)
                gone = self._unpark(lambda n, m: n == name and m["req"] == msg["req"], "cancelled", now)
                self.counters["parked_dropped"] += gone
            return
        r.ctx_freed = True
        if r.advised and self.core is not None and self.core.pc.transfer_holds:  # (every stage's reads ended)
            self._route(self.core.end_transfer(r.core_ref, now, "ctx_free"), out)
        r.expect_gen = bool(msg.get("expect_gen", False))
        if self._ps or self._ps_dead:
            self._ps_ctx_freed(r, now, out)  # (prefix streaming: a kept grant, a request never claimed; prefixstream.py)
        if r.expect_gen and self.gen_none:
            # no gen is in the pool: nobody will claim it; it ends here like a request without a gen
            r.expect_gen = False
            self.counters["ctx_free_gen_none"] += 1
        if r.finished:
            self._forget(r)
            return
        if r.claimed is not None:
            return  # the gen ends it
        if r.expect_gen and r.prefilled and r.k:  # (k 0: nothing to claim, protocol.claim_blocks; it ends now)
            if self.reqs.get(r.ref) is r:
                r.claim_deadline = now + self.claim_timeout_s
                return
            # an orphan (its request admitted again on another rank): a claim goes to that admission, never to this
            # one, and the claim time-out reads registered requests only. It ends now, as one no claim will come for
            # (prefixstream.py _ps_unclaimed)
            self.counters["orphan_unclaimed_ended"] += 1
        self._finish(r, now, out)

    # ------------------------------------------------------------------------------------------ gen
    def _on_claim(self, name, msg, now, out):
        r = self.reqs.get(msg["req"])
        g = self.parts[name]
        slots = P.unpack(msg["slots"])
        if r is not None and msg.get("digests"):
            r.claim_dg = ({int(i): int(v) for i, v in msg["digests"].items()}, int(msg.get("rank", -1)))
        if r is None or r.finished or self.core is None:
            self.counters["claim_unknown"] += 1
            out.append((name, self._claim_ack(msg["req"], msg.get("cid"), 0, P.pack([]))))
            return
        if not r.prefilled and self.core.pc.claim_at_landing:
            self._claim_early(r, g, slots, now, out, msg)  # (claimland.py)
            return
        if not r.prefilled:
            if r.pending_claim is not None:
                self._given_up(r, "claim replaced")
            r.pending_claim = (g, slots, msg)
            self._claims_waiting[r] = None
            r.pending_cid = msg.get("cid")
            self.counters["claim_buffered"] += 1
            return
        self._claim(r, g, slots, now, out, msg)

    def _traced(self, r) -> bool:
        """Key tracing (ATRIUM_TRACE_KEYS=M): the conversations protocol.trace_pick picks (the key of block
        min(n - 1, 64) decides)."""
        return bool(self.trace_keys) and r is not None and bool(r.keys) and \
            P.trace_pick(b"".join(r.keys[:65]), self.trace_keys)

    def _claim(self, r, g, slots, now, out, msg=None):
        core = self.core
        k = min(r.k, len(slots))
        if self._traced(r):
            print(f"[atrium-svc] KEYS claim {r.ref} by {g.name}: k {r.k}, slots {len(slots)}, prefilled "
                  f"{r.prefilled}, ctx {r.ctx.name if r.ctx else None}", flush=True)
        if r.claim_dg is not None:
            self._check_claim(r, g, slots, k)
        self._ps_claim(r, out)  # (prefix streaming: a ctx release its gen told of first; prefixstream.py)
        if r.freed is not None:  # (release_at_prefill: the chain registers at the gen first; prefixstream.py)
            self._ps_claim_publish(r, g, slots, k, now, out, msg)
        labelled = self._claimed_slots(g, msg, slots, 0, k)
        drops = core.transfer_main(r.core_ref, g.loc, now, slots=labelled)
        if msg is not None and msg.get("adopted") is not None:  # (its landing took the gen's own pages over)
            self._ps_adopted(r, g, labelled, k, P.unpack(msg["adopted"]), msg.get("adopted_tokens"))
        tracked = self._tracked(r.keys, k, g.loc, slots[:k])
        if r.digests_pending:
            # blocks this request recomputed: their digests join the key's (whole chains were refused when the older
            # bytes stayed the main copy and only the new digest was kept, and when the new one replaced the old and a
            # spill then deduped onto a host copy of the old bytes)
            for i, v in r.digests_pending.items():
                self._add_digest(r.keys[i], v, (r.ref, "claim", round(now, 1), g.name))
            r.digests_pending = None
        r.claimed = g
        r.claimed_cid = (msg or {}).get("cid")
        r.claim_deadline = None
        self.counters["claims"] += 1
        self.counters["claim_untracked_blocks"] += int((~tracked).sum())
        if (~tracked).any():
            # of those, the blocks the directory already has a copy of on that gen (another request's pages of a
            # shared prefix: the claim's own pages are let go after its decode, by design) and the rest
            dup = int((~tracked & core.held_at(r.keys, k, g.loc)).sum())
            self.counters["claim_untracked_dup_blocks"] += dup
            self.counters["claim_untracked_other_blocks"] += int((~tracked).sum()) - dup
        self._route(drops, out)
        out.append((g.name, self._claim_ack(r.ref, (msg or {}).get("cid"), k, self._ranges(tracked))))

    @staticmethod
    def _claim_ack(ref, cid, fa_end, tracked) -> dict:
        """A claim's ACK; with the claim's id when its CLAIM carried one, so that the gen applies it to that landing,
        not to a later landing of the same request (#70)."""
        ack = {"t": P.ACK, "req": ref, "claim": True, "fa_end": fa_end, "tracked": tracked}
        if cid is not None:
            ack["cid"] = cid
        return ack

    def _add_digest(self, key, v, src) -> None:
        """Checksum mode: some copy of block `key` may hold a computation whose digest is v (see digests_alt)."""
        cur = self.digests.get(key)
        if cur is None:
            self.digests[key] = v
            self.digest_src[key] = src
            return
        if v == cur:
            return
        alt = self.digests_alt.setdefault(key, [])
        if v in alt:
            return
        alt.append(v)
        self.counters["digest_alts"] += 1
        if len(alt) > self.digest_alts_max:
            del alt[0]
            self.counters["digest_alts_evicted"] += 1

    def _check_claim(self, r, g, slots, k):
        """Checksum mode: the gen's claimed pages, digested at claim, against what the ctx had in those blocks: the
        ctx's own digest where it computed the block (its prefill report), else the directory's (it landed the block
        from there and checked it). Mismatches are counted and logged with where they are."""
        cdg, grank = r.claim_dg
        r.claim_dg = None
        pdg = r.prefill_dg or {}
        bad, n, unknown = [], 0, 0
        for i, v in cdg.items():
            if i >= k:
                continue
            want = pdg.get(i)
            if want is None:
                want = self.digests.get(r.keys[i])
                alts = self.digests_alt.get(r.keys[i]) or ()
            else:
                alts = ()
            if want is None:
                unknown += 1
                continue
            n += 1
            if v != want and v not in alts:
                bad.append(i)
        self.counters["claim_dg_checked"] += n
        self.counters["claim_dg_unknown"] += unknown
        if bad:
            self.counters["claim_dg_bad"] += len(bad)
            self.counters["claims_dg_bad"] += 1
            src = ["ctx" if i in pdg else "dir" for i in bad[:6]]
            print(f"[atrium-svc] CLAIM DIGEST MISMATCH {r.ref}: {len(bad)} of {n} sampled blocks on {g.name} "
                  f"(rank {grank}) differ from the ctx's ({r.ctx.name if r.ctx else '?'}, resumed at {r.q}, k {k}); "
                  f"bad positions {bad[:6]}..{bad[-1]} ({src}), their claimed slots "
                  f"{[int(slots[i]) for i in bad[:6]]}", flush=True)

    def _on_gen_done(self, name, msg, now, out):
        g = self.parts[name]
        if msg.get("req") is None:
            # local reclaim: the rank dropped offered pages on its own (its engine needed them): the lost-page path, for
            # those pages only; then its next offer
            lost = P.unpack(msg.get("lost"))
            self.counters["local_drops"] += 1
            self.counters["local_drop_blocks"] += int(lost.size)
            if self.core is not None and lost.size:
                self._void_released(g, out, "fa", set(lost.tolist()), "local")
                self._waiting_lost(g, lost, now, out)
                drop = self.core.drop_yielded if g.d_yield else self.core.drop_local
                self._route(drop(g.loc, lost, now), out)
                # (the holds that keep pages moved on; relabelled once no copy names a taken page: only kept blocks
                # carry the new label)
                if msg.get("holds") and g.d_yield:
                    self._relabel_holds(g, msg["holds"])
                (self._yield_offer if g.d_yield else self._offer)(g, now, out)
            if self.core is not None and msg.get("lost_win") is not None:  # (CAP_SNAP_OFFER: offered snapshots)
                win = P.unpack(msg["lost_win"])
                self.counters["local_snap_drop_slots"] += int(win.size)
                if not g.declares(P.CAP_SNAP_OFFER):  # (else offered snapshots only: nothing reads or moves them)
                    self._void_released(g, out, "snap", set(win.tolist()), "local")
                self._route(self.core.drop_local_snaps(g.loc, win, now), out)
            return
        r = self.reqs.get(msg["req"])
        if r is not None and not self._same_landing(r, msg):
            # another landing of the request on this gen than the one its record's claim names (#70): not its end
            self.counters["gen_done_other_landing"] += 1
            r = None
        if not self._gen_holds(r, g):
            # the gen claimed an earlier admission of the request, one admitted again on another rank since (an
            # orphan): that record holds the gen's claim in the core, and this GEN_DONE is its end
            o = next((o for (ref, _), o in self.orphans.items() if ref == msg["req"] and self._gen_holds(o, g)
                      and self._same_landing(o, msg)), None)
            if o is not None:
                r = o
                self.counters["gen_done_orphan"] += 1
        lost = msg.get("lost")  # (the gen let these pages go itself)
        if lost is not None:
            if r is not None and r.pending_claim is not None and r.pending_claim[0] is g:
                # its claim waits for the prefill report: it must not make those pages the main copy later
                r.pending_claim = r.gen_done_pending = None
                self._claims_waiting.pop(r, None)
                self.counters["claim_dropped_lost"] += 1
            self._drop_lost(g, lost, now, out)
            if msg["req"] in g.given_up_claims:
                self._given_up_back(g, msg["req"], lost)
        if (r is not None and not r.finished and r.claimed is None and r.pending_claim is not None
                and r.pending_claim[0] is g):
            # its claim waits for the ctx's prefill report (the gen decoded faster than the ctx reported): the gen keeps
            # the pages until that claim's ACK; the request ends right after the claim. Answered "release" instead (as
            # it once was, for about half of the GEN_DONEs on hardware), the request never ended, its chain's main copy
            # stayed "in flight" on the gen (every later lookup cut there) and the late claim put its main copy on
            # released pages
            r.gen_done_pending = now
            self.counters["gen_done_buffered"] += 1
            return
        if r is None or r.claimed is not g or r.finished:
            self.counters["gen_done_untracked"] += 1
            if self.counters["gen_done_untracked"] <= 20:
                why = ("unknown" if r is None else "finished" if r.finished else
                       "claim pending elsewhere" if r.pending_claim is not None else
                       "not claimed" if r.claimed is None else f"claimed by {r.claimed.name}")
                print(f"[atrium-svc] GEN_DONE UNTRACKED {msg['req']} from {name}: {why} (prefilled "
                      f"{getattr(r, 'prefilled', None)}, ctx {getattr(getattr(r, 'ctx', None), 'name', None)}, "
                      f"orphan {any(k[0] == msg['req'] for k in self.orphans)})", flush=True)
            if r is not None and not r.finished and r.claimed is None and r.pending_claim is None and lost is None:
                # a landing of this admission with no CLAIM: what the gen kept of it
                # stays held there (#70)
                self.counters["gen_done_unclaimed"] += 1
                print(f"[atrium-svc] GEN_DONE UNCLAIMED {msg['req']} from {name}: no claim of it came from the gen; "
                      f"what the gen kept of it stays held until the gen restarts", flush=True)
            return
        self.counters["gen_dones"] += 1
        if self._traced(r):
            print(f"[atrium-svc] KEYS gen_done {r.ref} by {name}", flush=True)
        self._finish(r, now, out)
        if g.d_yield:  # (its pages rest there now: offered one round trip after its end)
            self._yield_offer(g, now, out)

    @staticmethod
    def _same_landing(r, msg) -> bool:
        """A GEN_DONE is of the landing r's claim names, as far as the ids tell (either side without one: yes)."""
        cid = msg.get("cid")
        own = r.pending_cid if r.claimed is None else r.claimed_cid
        return cid is None or own is None or cid == own

    @staticmethod
    def _gen_holds(r, g) -> bool:
        """Record r is open and its claim is gen g's (made, or waiting for the prefill report)."""
        return r is not None and not r.finished and (
            r.claimed is g or (r.claimed is None and r.pending_claim is not None and r.pending_claim[0] is g))

    def _finish_core(self, req, now, out):
        core = self.core
        if core.has_request(req):
            self._route(core.finish(req, now), out)
        self._dedupe_release(req, now, out, "finish")

    def _given_up(self, r, why: str) -> None:
        """Record r's buffered gen claim ends unapplied. A claim with an id is released: a zero ACK naming that id
        (the gen gives back that landing's pages, never a later landing's). One without an id gets no order (an order
        by rid could reach a later landing there, #70): its pages stay held on the gen until it degrades, is reset or
        runs release_all."""
        g, slots = r.pending_claim[0], r.pending_claim[1]
        self._claims_waiting.pop(r, None)
        if r.pending_cid is not None:
            self.counters["claim_released"] += 1
            self.counters["claim_released_pages"] += len(slots)
            print(f"[atrium-svc] CLAIM RELEASED {r.ref} on {g.name}: claim {r.pending_cid}, {len(slots)} pages go back "
                  f"({why}, gen_done {'in' if r.gen_done_pending is not None else 'not in'})", flush=True)
            if not g.lost:
                self._claim_releases.append((g.name, self._claim_ack(r.ref, r.pending_cid, 0, P.pack([]))))
            r.pending_claim = r.gen_done_pending = r.pending_cid = None
            return
        self.counters["claim_given_up"] += 1
        self.counters["claim_given_up_pages"] += len(slots)
        print(f"[atrium-svc] CLAIM GIVEN UP {r.ref} on {g.name}: {len(slots)} pages stay held until the gen restarts "
              f"({why}, gen_done {'in' if r.gen_done_pending is not None else 'not in'})", flush=True)
        r.pending_claim = r.gen_done_pending = None
        if not g.lost and len(slots):  # (a lost gen's pages went with its process: _lose; no page, nothing held)
            g.given_up_claims.setdefault(r.ref, []).append(slots)
            self._given_up_held(g, len(slots))

    def _given_up_back(self, g, ref, lost) -> None:
        """Gen g reported its pages of request ``ref`` lost (its engine freed them): each given-up claim of ``ref`` on g
        whose pages are all among them leaves the gauge, once. Matched by pages, not by the request: a later landing of
        it may be held on g too, on other pages (#70)."""
        back = set(P.unpack(lost).tolist())
        keep = []
        for slots in g.given_up_claims.pop(ref):
            if back.issuperset(slots.tolist()):
                g.given_up_pages -= len(slots)
                self.counters["claim_given_up_returned"] += 1
                self.counters["claim_given_up_returned_pages"] += len(slots)
            else:
                keep.append(slots)
        if keep:
            g.given_up_claims[ref] = keep

    def _given_up_held(self, g, k: int) -> None:
        """Gen g holds k more pages of given-up claims (its gauge, given_up_pages: down when g reports a claim's pages
        lost, _given_up_back; 0 at _lose): one alert line when the gauge crosses given_up_alert_frac of g's pool,
        again at the next crossing after it fell below."""
        was = g.given_up_pages
        g.given_up_pages += k
        frac = self.given_up_alert_frac
        if frac > 0:
            pool = next((int(x["num_slots"]) for x in g.groups if x.get("window") is None), 0)
            at = max(1, math.ceil(frac * pool))
            if was < at <= g.given_up_pages:
                self.counters["claim_given_up_alerts"] += 1
                print(f"[atrium-svc] ALERT given-up claims on {g.name} hold {g.given_up_pages} pages of its {pool}-page"
                      f" pool (alert at {at}: --given-up-alert-frac {frac:g}); held until the gen degrades, is reset or"
                      f" restarts", flush=True)

    def _finish(self, r, now, out):
        if r.pending_claim is not None:  # (a finished record never applies it: _on_prefill)
            self._given_up(r, "ended unreported")
        if self.instances and r.claimed is not None and r.claimed.instance:
            self._note_chain_end(r, now)
        r.finished = True
        r.claim_deadline = None
        self._keep_landing(r)
        self._finish_core(r.core_ref, now, out)
        private = self.cfg.policy.ctx_private_copies
        # (a private ctx: a request that ended on its gen before its ctx released it is kept until that release; a ctx
        # that never says so is given the lease time-out, _ctx_free_missing)
        if r.ctx_freed or (r.claimed is not None and not private):
            self._forget(r)
        elif private and self.lease_timeout_s:
            r.claim_deadline = now + self.lease_timeout_s
        self._retry_parked(now, out)  # (its spill is ordered: an admit parked behind its gen main copy can be answered)

    def _ctx_free_missing(self, r) -> None:
        """Request r ended on its gen, and its private ctx never said it released it within the lease time-out (it was
        kept for that release): forgotten now."""
        self.counters["ctx_free_missing"] += 1
        r.ctx_freed = True
        self._forget(r)

    def _forget(self, r):
        if not r.finished:
            return
        if self.reqs.get(r.ref) is r:
            del self.reqs[r.ref]
        elif self.orphans.get((r.ref, r.ctx.name)) is r:
            del self.orphans[(r.ref, r.ctx.name)]
