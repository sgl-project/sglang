# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a prefill reads at its pick with the core switch ``read_at_pick``: its ADVICE carries the sources the probe
found, so its engine posts its reads at the pick, with no reply of the service waited for.

The probe's lookup is answered ADVICE {"req", "q", "loads"} to every member of the ctx group (each with its own
"boots"), as a PLAN's loads. Only sources a reader checks by itself are advised, each after its data read: a host
block under its slot's generation ("gens", atrium/service/slotgens.py), a counted gen's (epochs._read_counted) under
its blocks' labels, one word and every hold they name (the gen moves a hold before it returns any of its pages, and
reports the holds it moved that keep pages: epochs._relabel_holds) or, a gen with page words (its read_epoch
"page_address", adapters/sglang/exportepoch.PageWords) read by readers that all declare page_tokens, the word and
each block's page under its claim's token ("gens", from the label as the claim made it: a relabel changes only its
hold): a drop moves only its own pages' words. With the chain tier (tierpick.py) its rows are advised too: the
readers' own tier's as "owned" (adopted at the pick, never read), a peer's tier's with each member's pages and labels
(a reclaim invalidates the pull's hold before any reuse). The resume ends at the first block read from anywhere else
(another ctx GPU row, a gen read under pins). Nothing is leased or recorded: a source dropped or written
again before the read ends fails that read's check, and that request recomputes. READVICE (readvice.py) sends the
loads again when they changed.

READY tells such a ctx "read_at_pick": each member reads at its pick what its own ADVICE named, at once, and waits for
no PLAN. Its ADMIT "at_pick": n of those blocks registers the request as a pick of nothing (``_pick_advised``): no
PLAN, no lease of the sources, no LANDED. With transfer_holds the same ADMIT holds what it reads (``_hold_advised``,
the tier's too) and READY also says "advised_landed": each member reports its read's end, after its post-read check,
as LANDED "advised" (``_advised_landed``), and the request's hold ends with the last of them or the first that failed,
or at its CTX_FREE, never at the prefill report (stage 0's alone: a later stage may still read or check); a stage that
never reports (a lost rank) leaves it to the CTX_FREE, the request's end or the lease time-out.
With lead_pick_reads (READY "lead_pick") the chain tier's ADMIT that names its lead claim's tier rows tells members
1..n-1 to read into their pages of them now (LEAD_PICK, ``_lead_pick``, tierpick.py), so the hold lasts about one read,
not the pipeline's stagger between stage 0's pick and the last stage's.

Off, the ADVICE is {"req", "q"} as before. A mixin of ``AtriumService`` (service.py)."""

import numpy as np

from atrium.core.transferholds import HOLD_LIFE_MS
from atrium.service import protocol as P


class PickReads:
    """ADVICE with what to read at the pick (read_at_pick), and the ADMIT of a pick that read it."""

    def _pick_advised(self, r, keys, n, now):
        """The lookup of request r's ADMIT at its engine's pick of blocks [0, n) read from its ADVICE's sources: cut at
        0 (acquire registers the whole chain, leasing nothing), and answered no PLAN (r.pick of nothing). It resumes
        at n all the same (r.q, as a PLAN's q: its ctx's working copy of [0, n) is what a release unpins). Its probe
        is not counted against it (late_admit_*): its engine read what the ADVICE named. Counters pick_admits,
        pick_advised (+ _blocks)."""
        core, c = self.core, self.counters
        r.pick, r.advised, r.q, r.hold_landed = (now, 0), n, n, None
        c["pick_admits"] += 1
        c["pick_advised"] += 1
        c["pick_advised_blocks"] += n
        self.probes.pop((r.ctx.name, r.ref), None)
        return core.lookup_upto(keys, 0, now, exclude_roles=self._unread())

    def _hold_advised(self, r, name, req, keys, unread, now, out) -> None:
        """transfer_holds, in the call of r's ADMIT at its pick: what its engine reads (with hold_read_plan the plan of
        the ADVICE or READVICE its ADMIT's v names, and those sent after it that a later member may have bound; else
        its last one's; else its ADVICE's, as of now: a lookup that does not read ``unread``, as its probe's) is held
        until its reads end (core/transferholds.py). What it reads that a process may drop on its own leaves that
        process's offer in the same call, and nothing waits for an answer: an offered main copy is asked out (_secure,
        ORDERS unoffer), an offered secondary one goes with the process's next offer, sent now (_offer)."""
        core = self.core
        rv = self.__dict__.get("_readvice")
        adv, also = rv.read_plan((name, req)) if rv is not None else (None, ())
        plan = adv or core.lookup_upto(keys, r.advised, now, unread)
        self._route(core.hold_transfer(r.core_ref, plan, also=also) if also else core.hold_transfer(r.core_ref, plan),
                    out)
        hold = core.transfer_hold(r.core_ref)
        if hold is None:
            return
        if hold.secure:
            asked = set(r.securing)
            self._secure(r, hold, out)
            r.securing &= asked  # (no answer is waited for: _secure_done only settles the copies)
        for loc in core.held_offered(r.core_ref):
            g = self.by_loc.get(loc.id)
            if g is not None and not g.lost:
                self._offer(g, now, out)

    def _advised_landed(self, name, p, msg, now, out) -> None:
        """LANDED "advised" (READY "advised_landed"): one member's read of its request's ADVICE ended, after its
        post-read check. The request's transfer hold ends once every reading member reported (``members``), or at once
        on a failed one (it computes the whole prompt: nothing held is read); its lease is not touched. Counters
        advised_landed, advised_landed_failed; transfer_hold_member_ms_le_<ms> (gt_ the last edge: HOLD_LIFE_MS), the
        time from the hold's start to each member's report while it is held."""
        ok = bool(msg.get("ok", True))
        self.counters["advised_landed" if ok else "advised_landed_failed"] += 1
        r = self._ctx_req(self._leader_of(name), msg["req"])
        if r is None or not r.advised or self.core is None:
            return
        group = self.instances.get(p.instance["name"]) if p is not None and p.instance else None
        n = min(int(msg.get("members", 1) or 1), len(group)) if group else 1
        r.hold_landed = (r.hold_landed or set()) | {int(p.instance["member"]) if group else 0}
        hold = self.core.transfer_hold(r.core_ref)
        if hold is not None:  # (its pick to this member's report: one count per member, the hold's life its last)
            ms = (now - hold.t) * 1e3
            self.counters["transfer_hold_member_ms_" + next(
                (f"le_{x}" for x in HOLD_LIFE_MS if ms <= x), f"gt_{HOLD_LIFE_MS[-1]}")] += 1
        if ok and len(r.hold_landed) < n:
            return
        self._route(self.core.end_transfer(r.core_ref, now, "landed" if ok else "failed"), out)

    def _lead_pick(self, p, req, n, rows, out) -> None:
        """lead_pick_reads: LEAD_PICK {req, n, lead} to members 1..n-1 of ctx ``p``'s group, after each one's last
        ADVICE or READVICE of ``req`` (the same channel), so each reads blocks [0, n) of that plan now, into its pages of
        the tier rows ``rows`` its stage 0's lead claim took (tierpick.py), not at its own pick. Rows of fewer than n
        blocks (a partial claim, ATRIUM_SGL_P_LEAD_CLAIM_SHORTFALL) get none: the hold lasts until the picks read the
        rest anyway, so every stage reads the whole plan at its pick. Counters lead_pick_sent, lead_pick_partial."""
        if sum(int(k) for _, k, _ in rows) != n:
            self.counters["lead_pick_partial"] += 1
            return
        for m in self._advice_readers(p):
            if m is not p:
                out.append((m.name, {"t": P.LEAD_PICK, "req": req, "n": int(n), "lead": rows}))
                self.counters["lead_pick_sent"] += 1

    def _advice_readers(self, p) -> tuple:
        """Who reads at ctx ``p``'s pick: its group's members, or ``p``."""
        return tuple(self.instances[p.instance["name"]]) if self._group_ctx(p) else (p,)

    def _advise(self, name, req, plan, out, t=P.ADVICE) -> None:
        """ADVICE (or READVICE) of ``plan`` to ctx ``name``: with read_at_pick its loads, to every reader."""
        if not self.slot_gens:
            out.append((name, {"t": t, "req": req, "q": int(plan.resume_blocks)}))
            return
        readers = self._advice_readers(self.parts[name])
        q, loads = self._advice_loads(readers, plan)
        for m, x in zip(readers, loads):
            out.append((m.name, {"t": t, "req": req, "q": q, "loads": x}))
        self.counters["advice_loads"] += sum(len(x) for x in loads[:1])
        self.counters["advice_cut_blocks"] += int(plan.resume_blocks) - q
        self._count_loads("advised", plan, loads[0])

    def _count_loads(self, pre, plan, loads) -> None:
        """Counters ``<pre>_load_fa_<source>_blocks`` and ``_bytes`` of the FA loads ``loads`` of ``plan`` (one
        reader's: an ADVICE's, "advised"; a READVICE's, "readvised"), by where each reads: host, a ctx GPU's tier
        (self: the readers' own, adopted; ctx: a peer's), a gen GPU's main copy (gen_main: at rest or a running
        request's) or its secondary copy (gen_secondary; gen_copy: neither)."""
        c, bb = self.counters, self.core.cfg.fa_block_bytes
        for x in loads:
            if x["kind"] != "fa":
                continue
            p, n = self.by_loc.get(x["src"]), x["b"] - x["a"]
            if p is None:
                s = "host"
            elif p.role != "gen":
                s = "self" if x.get("owned") else "ctx"
            else:
                kinds = {k for at, k, *_ in self.core.block_copies(plan.keys[x["a"]], x["a"]) if at == p.loc.name}
                s = "gen_main" if "main" in kinds else "gen_secondary" if "secondary" in kinds else "gen_copy"
            c[f"{pre}_load_fa_{s}_blocks"] += n
            c[f"{pre}_load_fa_{s}_bytes"] += n * bb

    def _advice_loads(self, readers, plan) -> tuple:
        """(q, [loads of each reader]) of ``plan``: its FA sources in chain order while each is checked by its reader
        (a host block's generation, a counted gen's labels), then its window snapshot at a host location; q ends at
        the first block that is not (0 when the snapshot is not)."""
        core, q = self.core, int(plan.resume_blocks)
        loads = [[] for _ in readers]
        for run, a, b, loc in sorted(core.plan_segments(plan), key=lambda s: s[1]):
            if a >= q:
                break
            b = min(b, q)
            sl = self._copy_slots(run, a, b, loc)
            label = None if sl is None else self._advice_label(readers, run, a, b, loc, sl)
            if label is None:
                q = a
                break
            for x, m in zip(loads, readers):
                x.append({"src": loc.id, "kind": "fa", "a": a, "b": b, "slots": P.pack(sl), **label,
                          **self._read_boots(m, loc.id, sl)})
        if q and core.cfg.win:
            sv = core.snap_view(core.plan_snap(plan))
            if sv is None or sv.slots is None or sv.q < q or sv.loc.kind != "host":
                q = 0
            else:
                gl = self._gens_label(sv.loc, "snap", sv.slots)
                for x, m in zip(loads, readers):
                    x.append({"src": sv.loc.id, "kind": "snap", "a": sv.q - len(sv.slots), "b": sv.q,
                              "slots": P.pack(sv.slots), **gl, **self._read_boots(m, sv.loc.id, sv.slots)})
        if not q:
            return 0, [[] for _ in readers]
        return q, loads

    def _advice_label(self, readers, run, a, b, loc, sl):
        """What a reader checks blocks [a, b) of ``run`` at ``loc`` (slots ``sl``) by after its data read: {"gens"} at a
        host location, {"epochs"} at a counted gen (and "gens", its pages' tokens, with page words); None when it
        cannot check them."""
        if loc.kind == "host":
            return self._gens_label(loc, "fa", sl)
        if loc not in self._counted_locs or not all(self._counted_reader(m) for m in readers):
            return None
        owner = self.by_loc.get(loc.id)
        lab = self.core.copy_labels(run, a, b, loc)
        if owner is None or owner.epoch is None or lab is None or (lab < 0).any():
            return None
        ids = [int(lab[0])] if (lab == lab[0]).all() else np.unique(lab).tolist()  # (one claim's: one label)
        labels = [self._epoch_labels[i] for i in ids]
        if "page_address" not in (owner.read_epoch or {}) or not all(m.declares(P.CAP_PAGE_TOKENS) for m in readers):
            e = self._word_grant(owner, labels)
            return None if e is None else {"epochs": {owner.name: e}}
        claims = [self._epoch_claims[i] for i in ids]  # (the token its claim stored: a relabel changes only the hold)
        if any(len(c[2]) != 1 for c in claims):  # (page words: each block under its one claim's token)
            return None
        e = self._word_grant(owner, [(sp, ep, ()) for sp, ep, _ in labels])
        token = dict(zip(ids, (P.page_token(*c[2][0]) for c in claims)))
        gens = np.array([token[i] for i in lab.tolist()], np.uint64)
        return None if e is None else {"epochs": {owner.name: e}, "gens": P.pack(gens, np.uint64)}
