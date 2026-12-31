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
"""The tier service's request methods, selected once at the directory build.

The ordinary service keeps its plain request methods; a deployment whose negotiated policy enables the HBM tier
binds these implementations before it accepts requests. No tier dispatch runs on a tier-off request.
"""

import time
from typing import List

from atrium.metrics import schema as MS
from atrium.service import protocol as P
from atrium.service.orders import miss_reason, park_class
from atrium.service.records import SReq
from atrium.service.service import _ANY_SENDER


class TierFlow:
    """The tier's admission, peer metadata and landing-grant request handling."""

    def _unread(self, p=None) -> tuple:
        """What a lookup does not read: gen GPUs without the gen pool, the instances' locations and host domains that
        no reader gathers, ctx GPUs whose copies are private (their engines' own) and ctx groups; with the tier on, but
        the location of the requester ``p`` where it declares ctx_tier (its own HBM, the only one it reads; with
        ctx_tier_peers every tier location: their running requests' pages stay unread, Location.running_unread)."""
        cu = self._ctx_unread
        if self.tier_on and p is not None and self._tier_ctx(p):
            cu = tuple(x for x in cu if x is not p.loc and not (self.tier_peers_on and self.core.ls[x].tier))
        return (() if self.gen_pool else ("gen",)) + self._sealed + cu

    def _on_admit(self, name, msg, now, out):
        req = msg["req"]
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
        if self.excluded_wait_s > 0 and excl:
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
        if (core.pc.dedupe and self.dedupe_wait_s > 0 and not msg.get("_dd_done")
                and self._dedupe_park(name, msg, keys, now)):
            return
        r = SReq(req, keys, p)
        self.reqs[req] = r
        self.counters["admits"] += 1
        self.counters["admit_blocks"] += len(keys)
        dst = p.loc
        dst_st = core.ls[dst]
        # gen HBM is not read: the plan resumes before blocks whose main copy is on a gen GPU (unless their spill is in
        # flight; the load then reads the spill's destination once it lands)
        plan = core.lookup(keys, now, exclude_roles=self._unread(p))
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
            lease = core.acquire(plan, dst, r.core_ref, now, keys=keys, dedupe_source=False)
        else:
            lease = core.acquire(plan, dst, r.core_ref, now, keys=keys)
        r.lease = lease
        if lease.drops:  # secondary copies reclaimed for the working copy's room
            self._route(lease.drops, out)
        mx = getattr(core, "_mx", None)
        if mx is not None and msg.get("max_tokens"):  # (the metrics recorder only: the directory never sees it)
            mx.note_osl(r.core_ref, int(msg["max_tokens"]))
        r.deferred = (plan, lease, dst_st)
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

    def _answer_admit(self, r: SReq, out):
        plan, lease, dst_st = r.deferred
        r.deferred = None
        core = self.core
        q = plan.resume_blocks
        loads = []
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
                # (_read_grant: at a counted location, under the running copies' holds, as flow.py and tierpick.py)
                granted, ep = self._read_grant(r.ctx, lease, mv.src, mv.run, mv.a, mv.b, sl)
                ms = self._tier_member_slots(r.ctx, mv.src.id, sl) if granted and self.tier_peers_on else {}
                if not granted or ms is None:
                    ok = False
                    break
                loads.append({"src": mv.src.id, "kind": "fa", "a": mv.a, "b": mv.b, "slots": P.pack(sl), **ms,
                              **({"epochs": ep} if ep else {}), **self._read_boots(r.ctx, mv.src.id, sl)})
                self._epoch_record(("plan", r), mv.src.id, sl, ep)
            # FA already at the destination (its main copy at rest there, or a secondary copy there): the receiver
            # copies it locally. These are the request's pins at the destination that no load fills.
            if ok:
                leased = {(id(r0), a0, b0) for r0, a0, b0, _ in lease.ranges}
                for r0, a, b, s0 in lease.req.pins:
                    if s0 is not dst_st or (id(r0), a, b) in leased or a >= q:
                        continue
                    b = min(b, q)
                    sl = self._copy_slots(r0, a, b, dst_st.loc)
                    if sl is None:
                        ok = False
                        self.counters["local_without_slots"] += 1
                        break
                    loads.append({"src": dst_st.loc.id, "kind": "fa", "a": a, "b": b, "slots": P.pack(sl)})
            sn = plan._snap
            if ok and core.cfg.win:  # (no window lifecycle: the FA loads are the whole resume)
                if sn is None or sn.slots is None or sn.q < q:
                    ok = False
                    self.counters["snap_without_slots"] += 1
                elif not core.snap_held(sn, lease):  # (its pages went while the plan waited for a move)
                    ok = False
                    self.counters["plan_snap_gone"] += 1
                else:
                    granted, ep = ((True, None) if sn.loc is dst_st else
                                   self._grant(r.ctx, sn.loc.loc.id, sn.slots, getattr(sn.slots, "e", None)))
                    ok = granted
                    if granted:
                        loads.append({"src": sn.loc.loc.id, "kind": "snap", "a": sn.q - len(sn.slots), "b": sn.q,
                                      "slots": P.pack(sn.slots), **({"epochs": ep} if ep else {}),
                                      **({} if sn.loc is dst_st else self._read_boots(r.ctx, sn.loc.loc.id, sn.slots))})
                        self._epoch_record(("plan", r), sn.loc.loc.id, sn.slots, ep)
        if not ok:
            loads, q = [], 0
            if self._open_grants:
                self._epoch_settle(("plan", r), out)  # (nothing is read: the plan computes)
            self._route(core.release(lease), out)
            r.lease = None
            if getattr(core, "_mx", None) is not None:
                core._mx.plan_failed(r.core_ref, MS.M_LOAD_FAILED)
        if q > 0 and self.tier_fetch_on and self._tier_fetch(r, (plan, lease, dst_st), loads, out):
            return  # (another ctx's parked pages: its members fetch them first, ctxtier.py)
        self._send_tier_plan(r, plan, q, loads, out)

    def _send_tier_plan(self, r: SReq, plan, q, loads, out, fetch=None):
        """``r``'s PLAN (``fetch``: the fetch whose staging pages it reads, ctxtier.py)."""
        msg = self._plan_id(r.ctx, {"t": P.PLAN, "req": r.ref, "q": q, "loads": loads}, r)
        if fetch is not None:
            msg["fetch"] = fetch
        r.q = q
        core = self.core
        pc = core.pc
        # the fork points the request snapshots during its prefill
        if pc.fork_snapshots and plan.snap_at:
            msg["snap_at"] = [int(x) for x in plan.snap_at]
            self.counters["plan_fork_points"] += len(plan.snap_at)
        if q > 0 and (self.digests or self.snap_digests):
            dg = {}
            for x in loads:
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
        for x in loads:
            src = self.by_loc.get(x["src"])
            kind = "host" if src is None else ("self" if src is r.ctx else src.role)
            self.counters[f"load_{x['kind']}_{kind}_blocks"] += x["b"] - x["a"]
        out.append((r.ctx.name, msg))

    def _on_peer(self, name, msg, now, out):
        q = self.by_loc.get(int(msg["loc"]))
        if q is not None and q.instance and msg.get("member") is not None:  # (a context member reads its peer member)
            q = self.instances[q.instance["name"]][int(msg["member"])]
        out.append((name, {"t": P.PEER_EXPORT, "loc": int(msg["loc"]), "export": q.export if q else None,
                           "nic": q.nic if q else None, "name": q.name if q else None, **self._epoch_meta(q),
                           **self._tier_meta(q),
                           **self._boot_meta(self.parts.get(name), q, "export_boot")}))

    def handle(self, name: str, msg: dict, now: float) -> List[tuple]:
        t = msg.get("t")
        c0, w0 = time.process_time(), time.perf_counter()
        self._now = now
        out: List[tuple] = []
        try:
            fn = getattr(self, f"_on_{t}", None)
            p = self.parts.get(name)
            if t not in _ANY_SENDER and (p is None or p.lost):
                # a process the directory does not know (the service restarted) or declared lost: it lets go of what it
                # holds for the pool and says hello again
                self.counters["reset_sent"] += 1
                out.append((name, {"t": P.RESET}))
            elif fn is None:
                self.counters[f"unknown_msg_{t}"] += 1
            else:
                self.last_seen[name] = now
                fn(name, msg, now, out)
                if self._aborted:
                    self._resolve_aborted(out)
                if self._claim_releases:
                    out.extend(self._claim_releases)
                    self._claim_releases.clear()
                if t == P.HELLO and self._rank_settings is not None and name in self.parts:
                    self._rank_settings.hello(name, msg)
                    self._report_settings()
        finally:
            dc = time.process_time() - c0
            dw = time.perf_counter() - w0
            self.cpu[t] += dc
            self.wall[t] += dw
            self.nmsg[t] += 1
            if self._detail is not None:
                self._detail.note(t, dw, out, msg, name, w0, dc)
            if self._mx is not None:
                ns = int(dc * 1e9)
                self._mx.hist(self._mx_cpu, ns)
                hid = self._mx_cpu_t.get(t)
                if hid is None:
                    hid = self._mx_cpu_t[t] = self._mx.hist_id(f"service_{t}_cpu_ns", "ns")
                self._mx.hist(hid, ns)
        return out
