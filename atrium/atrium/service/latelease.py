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
"""A ctx's lease started near its read instead of at the arrival (``lease_at_read``,
``lease_at_pick``), and the PLAN of a request to each of its readers. Off, a request's lease starts at its ADMIT at the
arrival and is renewed while the request waits in its engine's queue (CAP_LONG_QUEUES).

- lease_at_read (READY "admit_at_read"): an ADMIT "probe" at the arrival is a lookup alone; the request's own ADMIT
  comes about a pass before its read, and its lookup is counted against the probe's (``late_admit_*``).
- lease_at_pick (READY "admit_at_pick"; it supersedes lease_at_read for a ctx that declares both): the probe is
  answered ADVICE, what a plan would resume at (the engine orders its queue by it), and holds nothing. The request's
  ADMIT "at_pick": n comes once its engine picked it into a batch, every picked request's (n 0: it reads nothing), and
  registers it. Its lease holds what the pick reads and the current match has, no more, and is never renewed. It never
  parks (its engine waits on it): what a wait would have gained is not read. Its PLAN goes to every member of the
  ctx's group, each with its own grants (no member relays it to another); a pick of nothing (n 0) is answered no PLAN
  (no member waits for one). A PLAN void or replace of it goes to every member too, under its plan id; their REPLANNED
  answers count as one, once every member's came. A plan waiting for its pins (_secure) still delays its PLAN (until
  the pins go).
  Counters: advice_sent; pick_admits; pick_no_load (n 0); pick_short_of_advice (+ _blocks: the pick was less than the
  ADVICE); pick_below_readable (+ _blocks: more was readable at the pick); at_pick_park_skipped (+ _blocks: what a
  wait at the arrival's admit would have gained); pick_plans and pick_plan_us (service time from the lookup at the
  pick to its PLAN); pick_grant_short (+ _blocks: a grant short of the pick); plan_fanout (PLANs sent to a group's
  members); replanned_member_wait, replan_mixed (members answered a replace both ways: the lease keeps both copies);
  pick_landed_m<member> and pick_lease_age_us_m<member> (the lease's age at a member's LANDED).

An ACTIVE of a request admitted "staged" at its arrival (an engine's queued request) marks it in its engine's batch
from then on (``_on_active``): until then what it holds counts as a waiting request's (Directory.pool_report
"waiting_*"), so a ctx that admits at the arrival shows what its queue holds.

Both: the probe gives the matched prefix acquire's recency credit (core.credit) and observes the reuse age, which the
later lookup does not observe again. A mixin of ``AtriumService`` (service.py): its methods read and change the
service's state."""

from atrium.service import protocol as P


class LateLeases:
    """Probes and their ADVICE, admits at the engine's pick, a PLAN to each of its readers, and ACTIVE."""

    def _at_pick(self, p) -> bool:
        """Participant p admits its requests at its engine's pick (what READY tells it)."""
        return self.core.pc.lease_at_pick and bool(p.declares(P.CAP_ADMIT_AT_PICK))

    def _admit_ready(self, p) -> dict:
        """READY's word to ctx p on when it admits: at its pick, near its read, or (none) at the arrival."""
        if self._at_pick(p):  # (read_at_pick: its engine reads at its pick what its ADVICE names, pickreads.py)
            rap = self.slot_gens and (not self.tier_on or self.tier_chain_on)  # (the chain tier: tierpick.py)
            return {"admit_at_pick": True, **({"read_at_pick": True} if rap else {}),
                    **({"advised_landed": True} if rap and self.core.pc.transfer_holds else {}),
                    **({"lead_pick": True} if rap and self.core.pc.transfer_holds and self.core.pc.lead_pick_reads
                       else {})}
        return {"admit_at_read": True} if p.declares(P.CAP_ADMIT_AT_READ) and self.core.pc.lease_at_read else {}

    def _probe(self, name, msg, now, out) -> None:
        """An ADMIT "probe" at a request's arrival, a lookup alone (no registration, lease or hold); what it finds is
        counted against the lookup of the request's own ADMIT (_probed). The reuse age is observed here, not at the
        later admit; the matched prefix gets acquire's recency credit (core.credit). A ctx that admits at its pick is
        answered ADVICE."""
        if self.core is not None:
            plan = self.core.lookup(P.key_list(msg["keys"]), now, exclude_roles=self._unread())
            self.core.credit(plan, probe=(name, msg["req"]))  # (it ages from now, not its last turn: it is read soon)
            self.probes[(name, msg["req"])] = plan.resume_blocks
            self.counters["admit_probes"] += 1
            self.counters["admit_probe_credit_blocks"] += plan.matched_blocks
            if self._at_pick(self.parts[name]):
                self._advise(name, msg["req"], plan, out)  # (read_at_pick: with its loads, pickreads.py)
                self.counters["advice_sent"] += 1
                if self.core.yields_watched:  # (d_yield: read from now until its pick)
                    self.core.yield_read((name, msg["req"]), plan)

    def _probed(self, name, req, plan, pick=None) -> None:
        """The admit of a probed request: the blocks its lookup lost (late_admit_failed: all of them, a miss the late
        lease made) or gained against the probe's, or against its ``pick`` when its engine picked less."""
        if self.core.yields_watched:  # (d_yield: its lease reads what the pick reads, until its LANDED)
            self.core.yield_unread((name, req))
        q0 = self.probes.pop((name, req), None)
        if q0 is None:
            return
        q, c = plan.resume_blocks, self.counters
        if pick is not None and pick < q0:  # (its engine's own cut: not a loss of the pool's)
            c["pick_short_of_advice"] += 1
            c["pick_short_of_advice_blocks"] += q0 - pick
            q0 = pick
        c["late_admits"] += 1
        if q < q0:
            c["late_admit_shorter"] += 1
            c["late_admit_lost_blocks"] += q0 - q
            c["late_admit_failed"] += q == 0
        elif q > q0:
            c["late_admit_longer"] += 1
            c["late_admit_gained_blocks"] += q - q0

    def _pick_lookup(self, r, keys, n, excl, now, obs):
        """The lookup of request r's ADMIT at its engine's pick of blocks [0, n): the full lookup an admit at the
        arrival makes, its lease holding no more than the pick reads. Where more is readable now (pick_below_readable,
        + _blocks beyond n: its ADVICE was short of what came since, or its engine cut its pick), it is looked up again
        cut at n, for the whole chain (acquire registers all of it), as an excluded cut's (Directory.lookup). The wait
        an admit at the arrival would have made instead of reading less (excluded_wait_s: a cut at an excluded
        location not held by another request, ``excl``; in-flight dedupe) is not made."""
        core, c = self.core, self.counters
        r.pick = (now, n)
        c["pick_admits"] += 1
        plan = core.lookup(keys, now, _observe=obs, exclude_roles=self._unread())
        if plan.resume_blocks > n:
            c["pick_below_readable"] += 1
            c["pick_below_readable_blocks"] += plan.resume_blocks - n
            plan = core.lookup_upto(keys, n, now, exclude_roles=self._unread())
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
        return plan

    def _plan_readers(self, r) -> tuple:
        """Who request r's PLAN goes to: its ctx; for an admit at the pick of a ctx group's leader, every member (each
        reads at its own pick)."""
        if r.pick is not None and self._group_ctx(r.ctx):
            return tuple(self.instances[r.ctx.instance["name"]])
        return (r.ctx,)

    def _grants(self, readers, loc_id, slots, labels):
        """Each reader's grant of a read of ``slots`` at location ``loc_id``: its "epochs" and "boots" (a dict per
        reader); None when one of them is refused (the plan is the readers', never a part of them)."""
        out = []
        for m in readers:
            granted, ep = self._grant(m, loc_id, slots, labels)
            if not granted:
                return None
            out.append({**({"epochs": ep} if ep else {}), **self._read_boots(m, loc_id, slots)})
        return out

    def _counted_grants(self, readers, lease, mv, slots):
        """Every stage's counted FA grant, under the running copies' holds (``_read_grant``). The grant is the same for
        every stage: it is made once; a later stage is refused only by its own capabilities (_counted_reader)."""
        out = []
        for i, reader in enumerate(readers):
            if i == 0 or ep is not None and not self._counted_reader(reader):
                granted, ep = self._read_grant(reader, lease, mv.src, mv.run, mv.a, mv.b, slots)
            elif ep is not None:
                self.counters["epoch_grants_counted"] += 1
            if not granted:
                return None
            out.append({**({"epochs": ep} if ep else {}), **self._read_boots(reader, mv.src.id, slots)})
        return out

    def _send_plan(self, r, msg, out, readers=None, loads=None) -> None:
        """PLAN ``msg`` of request r to its readers (_plan_readers), member i's with its own ``loads[i]`` (``msg``
        carries the first's). An admit at the pick counts its answer."""
        readers = readers or self._plan_readers(r)
        if r.pick is not None:
            t0, n = r.pick
            c = self.counters
            c["pick_plans"] += 1
            c["pick_plan_us"] += round((self._now - t0) * 1e6)
            if msg["q"] < n:  # (its engine reads less than it picked, or computes)
                c["pick_grant_short"] += 1
                c["pick_grant_short_blocks"] += n - msg["q"]
            if len(readers) > 1:
                c["plan_fanout"] += len(readers)
        for i, m in enumerate(readers):
            out.append((m.name, msg if loads is None or i == 0 else dict(msg, loads=loads[i])))

    def _send_order(self, r, msgs, out, n=None) -> None:
        """A PLAN void or replace about request r's answered PLAN to each of its readers (``msgs``: one message, or one
        per reader with its own grants), under the plan's id when it was answered at its pick. ``n``: the readers
        answer REPLANNED to it, taken as one answer once every reader's came (_replanned)."""
        readers = self._plan_readers(r)
        if n is not None and len(readers) > 1:
            if len(self.fanned) > 4096:  # (answers that never came: their requests are long gone)
                self.fanned = {k: v for k, v in self.fanned.items() if k in self.voids or k in self.replans}
            self.fanned[n] = [len(readers), 0, len(readers)]
        for i, m in enumerate(readers):
            x = msgs[i] if isinstance(msgs, list) else msgs
            out.append((m.name, x if r.pick is None else dict(x, plan_id=r.plan_id)))

    def _replanned(self, msg):
        """A REPLANNED, or None while it waits for the other readers a void or replace went to (_send_order); the last
        one's carries "ok" if every reader's did, and "mixed" if only some did."""
        ent = self.fanned.get(int(msg["n"])) if self.fanned else None
        if ent is None:
            return msg
        ent[0] -= 1
        ent[1] += bool(msg.get("ok"))
        if ent[0] > 0:
            self.counters["replanned_member_wait"] += 1
            return None
        del self.fanned[int(msg["n"])]
        return dict(msg, ok=ent[1] == ent[2], **({"mixed": True} if 0 < ent[1] < ent[2] else {}))

    def _pick_landed(self, p, r, now) -> None:
        """A member's LANDED of a plan answered at its pick: the age of the plan's lease then."""
        m = int(p.instance["member"]) if p.instance else 0
        self.counters[f"pick_landed_m{m}"] += 1
        self.counters[f"pick_lease_age_us_m{m}"] += round((now - r.lease.t) * 1e6)

    def _on_active(self, name, msg, now, out):
        """A request admitted "staged" (the engine's queue; its landing started early) computes now: it becomes the
        in-flight dedupe source for its first block to compute, as a request admitted computing is from its admit. A
        request that does not compute never makes another wait for it. An admit of it still parked loses its mark.
        What it holds counts as a waiting request's until then (pool_report "waiting_*", the detailed stats)."""
        req = msg["req"]
        for n, m in [x for lst in self.dd_parked.values() for x in lst] + self.parked:
            if n == name and m["req"] == req and m.pop("staged", None):
                self.counters["active_parked"] += 1
        r = self._ctx_req(name, req)
        if r is not None:
            r.waiting = False  # (in its engine's batch: what it holds counts as in a batch, Directory.pool_report)
        if r is None or r.finished or r.prefilled or self.core is None:
            return
        if self.core.dedupe_source(r.core_ref):
            self.counters["dedupe_source_active"] += 1
