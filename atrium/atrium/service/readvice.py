# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""readvice (a core switch, with lease_at_pick): a queued request's ADVICE kept true while it waits.

Under lease_at_pick a ctx's engine sizes a picked request from the ADVICE its arrival's probe was answered, and commits
its batch before the PLAN of its pick comes. A drop of what that ADVICE reads while the request waits (a window
snapshot that is its chain's only resume point, FA blocks) made that PLAN short and the request's load fail; an ADVICE
of 0 never grew. With readvice the service looks a queued request up again, as at its arrival (no credit, no
observation, nothing held):

- with the message (or tick) whose drops reached a run its ADVICE reads (an FA copy of its path, its window snapshot):
  the directory's ``_remove_copy`` and ``_drop_snap``, whatever made the drop;
- at most every READVICE_UP_S when the directory changed and its chain may resume later: a cut at a location it does
  not read, its next block indexed, or a window snapshot past its resume point on its matched path.

A pass looks only at the requests a change may concern, never at the whole queue: each plan is indexed by the runs it
reads (a drop there), and, once a pass found it may not grow, by what would let it grow (its next key, the key that ends
its match: ``publish_fa`` indexing it; the runs of its matched path past its resume point: ``publish_snapshot`` there).
A plan that may grow, a new one, and one such a change named are looked at by the next pass that looks for growth, in
the order the requests were advised. A request that left the queue (``svc.probes``, which tells it) is forgotten by the
next pass. Work per pass: the plans named, not the plans waiting.

A changed resume point goes to the ctx as READVICE {"req", "q"}, which replaces the ADVICE its engine sizes the request
by at its pick. It is a hint like the ADVICE: the lookup at the pick still grants, and a grant short of the pick is
still that request's miss (it recomputes). The service's probes count against the last one.

With read_at_pick (slot generations), a removal of a copy a request's engine reads, from its ADVICE until its prefill
report (its end, or PICKED_KEEP_S after its pick), is what its post-read check fails on: each prints one line
``ADVISED_FREE req loc reason blocks age_s picked held`` (age_s: since the ADVICE or READVICE its engine read; held:
under its transfer hold) and counts advised_freed_<gpu_role|host>_<reason> (+ _blocks; a window snapshot's _snap), so
a run's failed reads join to their release by request.

Installed once, at the directory's build when the switch is on (Membership._build): it replaces the service's
``handle``, ``tick`` and ``_probe`` and ``probes``, and the directory's ``credit``, ``_remove_copy``, ``_drop_snap``,
``publish_fa`` and ``publish_snapshot`` on these instances. Off, this module is not imported and nothing is replaced.
Counters: readvice_passes, readvice_lookups, readvice_down / readvice_up (+ _blocks).

With tier_readvice (``tier``, at every build once the tier's methods replaced the service's: ctxtier._tier_paths) its
hooks wrap the tier's ``handle`` and ``_probe`` again, and the directory's ``_tier_complete``. A tier ctx's request
is looked up with its own tier visibility (TierFlow._unread), and a READVICE goes when its resume point or its own-tier
hints changed, with the new plan's hints ("own_tier", TierPick._own_hint): its engine adopts at its pick what landed in
its own tier since, and sizes its pick by what is readable now, so neither a drop nor a landing while it waits cuts its
plan at the pick. A victim's landing names the plans whose next block it holds (as an FA publish does), and a pass
for growth looks again at a plan whose next block is in the tier's index. Counters readvice_own_tier (its hints
alone changed), readvice_own_tier_blocks (the hinted blocks sent). With read_at_pick its READVICE carries every
member's loads, as ``_again``'s (peer-tier rows with their pages' current labels), the hints to the leader; a relabel
of tier pages it reads (TIER_LABELS, tierchain.py) looks it up again, as a drop does. ADVISED_FREE skips a removal
at the reader's own location (its pick adopts those pages)."""

import bisect
import collections
import itertools
import time

from atrium.service import protocol as P

#: the shortest time between two passes over the queued ADVICEs for what may lengthen them (s); a drop of an advised
#: unit is looked at with the message that made it
READVICE_UP_S = 0.02
#: read_at_pick: the longest a picked request's plan is kept for ADVISED_FREE without its prefill report or end (s)
PICKED_KEEP_S = 120.0


def install(svc) -> None:
    """At a build with the switch on: the service's hooks once, the new directory's every build."""
    rv = svc.__dict__.get("_readvice")
    if rv is None:
        rv = svc._readvice = ReAdvice(svc)
    rv.attach(svc.core)


def tier(svc) -> None:
    """tier_readvice, at every build after the tier's methods replaced the service's (ctxtier._tier_paths): the hooks
    on those, once each, and on the new directory's landings."""
    rv = svc._readvice
    rv.tier = True
    for name, handler in (("handle", rv._handle), ("tick", rv._tick), ("_probe", rv._probe)):
        if svc.__dict__.get(name) is not rv.hooks[name]:
            rv.hooks[name] = _wrap(svc, name, handler)
    _wrap(svc.core, "_tier_complete", rv._tier_complete)


def _wrap(obj, name, handler):
    original = getattr(obj, name)

    def wrapped(*args, **kwargs):
        return handler(original, *args, **kwargs)

    setattr(obj, name, wrapped)
    return wrapped


class _Probes(dict):
    """``svc.probes`` while readvice is installed: it notes each advised request that leaves it (O(1) per removal)."""

    __slots__ = ("plans", "left")

    def __init__(self, items, plans, left):
        super().__init__(items)
        self.plans, self.left = plans, left

    def pop(self, key, *default):
        if key in self.plans:
            self.left.add(key)
        return super().pop(key, *default)

    def __delitem__(self, key):
        if key in self.plans:
            self.left.add(key)
        super().__delitem__(key)

    def popitem(self):
        key, q = super().popitem()
        if key in self.plans:
            self.left.add(key)
        return key, q

    def clear(self):
        self.left.update(k for k in self if k in self.plans)
        super().clear()


class ReAdvice:
    """The plans of the queued requests' last ADVICE, indexed by what a change to them would touch."""

    def __init__(self, svc):
        self.svc = svc
        self.plans = {}  # (ctx, request) -> the Plan of its last ADVICE, while it is one of svc.probes
        self.seq = {}  # (ctx, request) -> its place in plans' order (the order a pass looks at them)
        self.reads = {}  # run -> the requests whose plan reads it (an FA copy, its window snapshot)
        self.next = {}  # key -> the requests whose plan may grow once it is indexed
        self.path = {}  # run -> the requests whose plan may grow by a window snapshot there
        self.marks = {}  # (ctx, request) -> (runs read, keys, path runs) it is indexed under
        self.grow = set()  # the requests the next pass for growth looks at
        self.left = set()  # advised requests that left svc.probes since the last pass
        self.sent = {}  # read_at_pick: (ctx, request) -> (q, loads) of its last ADVICE (PickReads._advise)
        self.dropped = set()
        self.t_adv = {}  # read_at_pick: (ctx, request) -> when its last ADVICE or READVICE went (service s)
        self.picked = {}  # read_at_pick: (ctx, request) -> (plan, t_adv) from its pick to its prefill report or end
        self.picked_reads = {}  # run -> the picked requests whose plan reads it
        self.picked_at = collections.deque()  # (t, key) of each pick, oldest first: PICKED_KEEP_S
        self.vs = {}  # hold_read_plan: (ctx, request) -> [its last ADVICE's or READVICE's v, {v: (plan, when sent)}]
        self.bound = {}  # hold_read_plan: (ctx, request) -> (the plan its pick's ADMIT names, the later ones sent)
        self.last = None  # (the plan the probe being answered credited)
        self.t, self.v = float("-inf"), -1
        self._n = itertools.count()
        self.tier = False  # (tier_readvice: ``tier``)
        self.hooks = {name: _wrap(svc, name, handler)
                      for name, handler in (("handle", self._handle), ("tick", self._tick), ("_probe", self._probe))}

    def attach(self, core) -> None:
        for x in (self.plans, self.seq, self.sent, self.reads, self.next, self.path, self.marks, self.grow,
                  self.left, self.dropped, self.t_adv, self.picked, self.picked_reads, self.picked_at, self.vs,
                  self.bound):
            x.clear()
        self.svc.probes = _Probes(self.svc.probes, self.plans, self.left)
        self.t, self.v = float("-inf"), -1
        _wrap(core, "credit", self._credit)
        _wrap(core, "_remove_copy", self._remove_copy)
        _wrap(core, "_drop_snap", self._drop_snap)
        _wrap(core, "publish_fa", self._publish_fa)
        _wrap(core, "publish_snapshot", self._publish_snapshot)

    # ---- the index
    def _set(self, key, plan) -> None:
        """Request ``key``'s plan is ``plan``: indexed by the runs it reads, looked at by the next pass for growth."""
        if key not in self.plans:
            self.seq[key] = next(self._n)
        self._unmark(key)
        self.plans[key] = plan
        runs = _runs_of(plan)
        for run in runs:
            self.reads.setdefault(run, set()).add(key)
        self.marks[key] = (runs, (), ())
        self.grow.add(key)

    def _mark(self, key, keys, runs) -> None:
        """A pass found request ``key``'s plan may not grow: what would let it grow names it."""
        old = self.marks[key]
        _unindex(self.next, key, old[1])
        _unindex(self.path, key, old[2])
        for k in keys:
            self.next.setdefault(k, set()).add(key)
        for run in runs:
            self.path.setdefault(run, set()).add(key)
        self.marks[key] = (old[0], keys, runs)

    def _unmark(self, key) -> None:
        old = self.marks.pop(key, None)
        if old is not None:
            _unindex(self.reads, key, old[0])
            _unindex(self.next, key, old[1])
            _unindex(self.path, key, old[2])

    def _forget(self, key) -> None:
        self._unmark(key)
        del self.plans[key], self.seq[key]
        self.sent.pop(key, None)
        self.t_adv.pop(key, None)
        self.vs.pop(key, None)
        self.grow.discard(key)

    def _left_queue(self) -> None:
        """The requests that left svc.probes since the last pass are forgotten (their admit, a free, a lost ctx)."""
        svc, probes = self.svc, self.svc.probes
        if type(probes) is not _Probes:  # (a rebuild replaced it: Membership's removal of a participant)
            self.left.update(k for k in self.plans if k not in probes)
            svc.probes = probes = _Probes(probes, self.plans, self.left)
        for key in self.left:
            if key in self.plans and key not in probes:
                self._forget(key)
        self.left.clear()

    # ---- hooks
    def _credit(self, original, plan, *args, **kwargs):
        self.last = plan
        return original(plan, *args, **kwargs)

    def _probe(self, original, name, msg, now, out):
        self.last = None
        original(name, msg, now, out)
        svc = self.svc
        if self.last is not None and svc._at_pick(svc.parts[name]):
            self._set((name, msg["req"]), self.last)
            if self.tier:  # (the hints it was advised: a READVICE goes when they change)
                m = next((m for n, m in reversed(out) if n == name and m.get("t") == P.ADVICE), None)
                if m is not None:
                    self.sent[(name, msg["req"])] = (m["q"], m.get("own_tier"))
                    self._touch(self.last, now, out)
            m = next((m for n, m in reversed(out) if n == name and "loads" in m), None) if svc.slot_gens else None
            if m is not None:  # (read_at_pick: the loads it was advised; a READVICE goes when they change)
                self.sent[(name, msg["req"])] = (m["q"], m["loads"])
                self.t_adv[(name, msg["req"])] = now
                if svc.core.pc.hold_read_plan:
                    self._version((name, msg["req"]), self.last, now, [
                        m for _, m in out if m.get("t") == P.ADVICE and m.get("req") == msg["req"] and "loads" in m])
        self.last = None

    def _remove_copy(self, original, run, c, drops, reason):
        if self.plans:
            self.dropped.add(run)
        if run in self.reads or run in self.picked_reads:
            self._advised_free(run, c, None, reason)
        return original(run, c, drops, reason)

    def _drop_snap(self, original, sn, reason, drops):
        if self.plans:
            self.dropped.add(sn.run)
        if sn.run in self.reads or sn.run in self.picked_reads:
            self._advised_free(sn.run, None, sn, reason)
        return original(sn, reason, drops)

    def _version(self, key, plan, now, msgs) -> None:
        """hold_read_plan: the ADVICE or READVICE ``msgs`` of request ``key`` (one per reader) carry its next sequence
        number "v", and ``plan`` is kept under it until the request's pick or its leaving the queue: its pick's ADMIT
        echoes the v its engine bound, and the hold takes that plan (``read_plan``)."""
        got = self.vs.get(key)
        if got is None:
            got = self.vs[key] = [0, {}]
        got[0] += 1
        got[1][got[0]] = (plan, now)
        for m in msgs:
            m["v"] = got[0]

    def _touch(self, plan, now, out) -> None:
        """tier_advice_touch: the peers' P-tier entries an ADVICE or READVICE names are used now and their ranks go to
        their P in this call (core tier_touch, the service's _publish_tier_hits), not at the next tick: a P's prefill
        takes its lowest pages at once, and a landed victim lands at its own low value. Counted
        tier_advice_touched (entries)."""
        svc = self.svc
        if svc.slot_gens and svc.core.pc.tier_advice_touch and (n := svc.core.tier_touch(plan, now)):
            svc.counters["tier_advice_touched"] += n
            svc._publish_tier_hits(out)

    def read_plan(self, key) -> tuple:
        """(plan, later plans) request ``key``'s engine read at its pick: the one its ADMIT's v names, which its first
        member bound, and those sent after it, which a later member may have bound (hold_read_plan); else its last
        ADVICE's or READVICE's and none. (None, ()) when it has none."""
        return self.bound.get(key) or (self.plans.get(key), ())

    def _publish_fa(self, original, keys, a, b, *args, **kwargs):
        m = self.svc.core._match(keys, min(b, len(keys))) if self.next else b  # (it indexes keys [m, b), if any)
        out = original(keys, a, b, *args, **kwargs)
        if m < b:
            nxt = self.next
            for k in filter(nxt.__contains__, keys[m:b]):
                self.grow.update(nxt[k])
        return out

    def _tier_complete(self, original, mv, slots):
        out = original(mv, slots)
        nxt = self.next
        if nxt:  # (a landed victim's blocks: as _publish_fa's)
            for k in filter(nxt.__contains__, mv.run.keys):
                self.grow.update(nxt[k])
        return out

    def _publish_snapshot(self, original, keys, q, *args, **kwargs):
        out = original(keys, q, *args, **kwargs)
        if self.path and 0 < q <= len(keys):
            got = self.path.get(self.svc.core.index.get(keys[q - 1]))
            if got:
                self.grow.update(got)
        return out

    def _handle(self, original, name, msg, now):
        pick = None
        if self.svc.slot_gens and "req" in msg:
            key = (name, msg["req"])
            if msg.get("at_pick") and key in self.plans:
                pick = key, self.plans[key], self.t_adv.get(key, now)
                if "v" in msg:  # (hold_read_plan: the plan its engine bound, maybe older than the last sent)
                    pick = self._bind(key, int(msg["v"]), pick)
            elif key in self.picked and msg["t"] in (P.PREFILL, P.CTX_FREE):  # (its reads ended, or it did)
                self._unpick(key)
        out = original(name, msg, now)
        if pick is not None:
            self.bound.pop(key, None)
            self._pick(now, *pick)
        if self.plans and self.svc.core is not None:
            self.pass_(now, out)
        return out

    def _tick(self, original, now):
        detail = self.svc._detail
        if detail is not None:
            detail.carved = 0.0
        out = original(now)
        if self.plans and self.svc.core is not None:
            if detail is None:
                self.pass_(now, out)
            else:  # (--stats-detail: the pass is its own unit, not part of the tick unit that ran just before it)
                t0 = time.perf_counter()
                try:
                    self.pass_(now, out)
                finally:
                    detail.carve("tick_readvice", time.perf_counter() - t0)
        return out

    def _bind(self, key, v, pick) -> tuple:
        """hold_read_plan: the (key, plan, when sent) of the v request ``key``'s pick ADMIT names; it and the ones sent
        after it are held in that ADMIT's call (``read_plan``). Counters hold_read_plan_bound (_older: a later one had
        gone; _unknown: not kept)."""
        c, got = self.svc.counters, self.vs.get(key)
        if got is None or v not in got[1]:
            c["hold_read_plan_unknown"] += 1
            return pick
        c["hold_read_plan_bound"] += 1
        c["hold_read_plan_older"] += v < got[0]
        plan, t = got[1][v]
        self.bound[key] = plan, [got[1][u][0] for u in range(v + 1, got[0] + 1)]
        return key, plan, t

    # ---- ADVISED_FREE (read_at_pick)
    def _pick(self, now, key, plan, t_adv) -> None:
        """Request ``key`` was picked: the plan its engine reads stays looked at until its prefill report or end (no
        longer as a queued one: it left svc.probes)."""
        if key in self.picked:
            self._unpick(key)
        if key in self.plans and key not in self.svc.probes:
            self._forget(key)
            self.left.discard(key)
        self.picked[key] = (plan, t_adv)
        for run in _runs_of(plan):
            self.picked_reads.setdefault(run, set()).add(key)
        at = self.picked_at
        at.append((now, key))
        while at[0][0] < now - PICKED_KEEP_S:
            t, k = at.popleft()
            if k in self.picked:
                self._unpick(k)

    def _unpick(self, key) -> None:
        _unindex(self.picked_reads, key, _runs_of(self.picked.pop(key)[0]))

    def _advised_free(self, run, c, sn, reason) -> None:
        """Copy ``c`` of ``run`` (or its window snapshot ``sn``) is removed: each request whose engine reads it, queued
        or picked, gets its ADVISED_FREE line and counters."""
        svc = self.svc
        if not svc.slot_gens:
            return
        st = sn.loc if c is None else c.loc
        lab = "host" if st.loc.kind == "host" else f"gpu_{st.loc.role}"
        now = svc.core.now
        for key in sorted(self.reads.get(run, set()) | self.picked_reads.get(run, set()), key=str):
            own = svc.parts.get(key[0]) if self.tier else None
            if own is not None and st.loc is own.loc:  # (its own tier's pages: its engine adopts them, never reads)
                continue
            picked = key in self.picked
            plan, t_adv = self.picked[key] if picked else (self.plans[key], self.t_adv.get(key, now))
            if c is None:
                n, unit = 0, "_snap"
                if plan._snap is not sn:
                    continue
            else:
                n, unit = sum(min(b, c.b) - max(a, c.a) for r, a, b, s in plan._segs
                              if r is run and s is st and a < c.b and b > c.a), ""
                if not n:
                    continue
            held = self._held(key[1], run, st, c)
            svc.counters[f"advised_freed_{lab}_{reason}{unit}"] += 1
            svc.counters[f"advised_freed_{lab}_{reason}{unit}_blocks"] += n
            print(f"[atrium-svc] ADVISED_FREE req={key[1]} loc={st.loc.name} reason={reason}{unit} blocks={n} "
                  f"age_s={now - t_adv:.3f} picked={int(picked)} held={int(held)}", flush=True)

    def _held(self, req, run, st, c) -> bool:
        r = self.svc.reqs.get(req)
        rq = self.svc.core.reqs.get(r.core_ref) if r is not None else None
        h = rq.hold if rq is not None else None
        if h is None:
            return False
        if c is None:
            return h.snap is not None and h.snap.run is run
        return any(x is run and s is st and a < c.b and b > c.a for x, a, b, s in h.ranges)

    # ---- passes
    def pass_(self, now, out) -> None:
        """Each queued ADVICE that a drop may have shortened, and at most every READVICE_UP_S each one that may have
        grown, looked up again; a changed resume point is sent. Only the requests a change named are looked at."""
        svc, core, dropped = self.svc, self.svc.core, self.dropped
        up = now - self.t >= READVICE_UP_S and core.version != self.v
        if not (dropped or up):
            return
        if up:
            self.t, self.v = now, core.version
        svc.counters["readvice_passes"] += 1
        self._left_queue()
        named = set()
        for run in dropped:
            named.update(self.reads.get(run, ()))
        if up:
            named |= self.grow
            self.grow = set()
        for key in sorted(named, key=self.seq.__getitem__):
            plan = self.plans[key]
            if dropped and _reads_from(plan, dropped):
                self._again(key, plan, now, out)
                continue
            if not up:
                continue
            keys, runs = [], []
            if _may_grow(core, plan, keys, runs) or self.tier and _tier_next(core, plan):
                self._again(key, plan, now, out)
            else:
                self._mark(key, keys, runs)
        dropped.clear()

    def _again(self, key, old, now, out) -> None:
        if self.tier:
            return self._again_tier(key, old, now, out)
        svc = self.svc
        name, req = key
        plan = svc.core.lookup(old.keys, now, _observe=False, exclude_roles=svc._unread())
        self._set(key, plan)
        if svc.core.pc.secondary_held:  # (read soon, as a probe's: its copies age from now, core/heldcopies.py)
            svc.core.credit(plan)
        c, q0, q = svc.counters, old.resume_blocks, plan.resume_blocks
        c["readvice_lookups"] += 1
        if svc.slot_gens:  # (read_at_pick: what it reads changed, its resume point or a source)
            readers = svc._advice_readers(svc.parts[name])
            q, loads = svc._advice_loads(readers, plan)
            q0, loads0 = self.sent.get(key, (q0, None))
            if (q, loads[0]) == (q0, loads0):
                return
            self.sent[key] = (q, loads[0])
            self.t_adv[key] = now
            svc.probes[key] = q
            c["readvice_loads" if q == q0 else "readvice_down" if q < q0 else "readvice_up"] += 1
            msgs = [{"t": P.READVICE, "req": req, "q": int(q), "loads": x} for x in loads]
            if svc.core.pc.hold_read_plan:
                self._version(key, plan, now, msgs)
            out.extend((m.name, x) for m, x in zip(readers, msgs))
            svc._count_loads("readvised", plan, loads[0])
            return
        if q == q0:
            return
        svc.probes[key] = q  # (its admit at the pick counts against this one: LateLeases._probed)
        if svc.core.yields_watched:  # (d_yield)
            svc.core.yield_read(key, plan)
        c["readvice_down" if q < q0 else "readvice_up"] += 1
        c["readvice_down_blocks" if q < q0 else "readvice_up_blocks"] += abs(q - q0)
        out.append((name, {"t": P.READVICE, "req": req, "q": int(q)}))

    def _again_tier(self, key, old, now, out) -> None:
        """tier_readvice: looked up with its ctx's tier visibility; a READVICE when its resume point or its own-tier
        hints changed, with the hints."""
        svc = self.svc
        name, req = key
        p = svc.parts[name]
        plan = svc.core.lookup(old.keys, now, _observe=False, exclude_roles=svc._unread(p))
        self._set(key, plan)
        if svc.core.pc.secondary_held:
            svc.core.credit(plan)
        c, q, hint = svc.counters, plan.resume_blocks, svc._own_hint(plan, p)
        c["readvice_lookups"] += 1
        if svc.slot_gens:  # (read_at_pick: what its members read changed, its resume point or a source or label)
            readers = svc._advice_readers(p)
            q, loads = svc._advice_loads(readers, plan)
            q0, now0 = self.sent.get(key, (old.resume_blocks, None))
            if (q, loads[0]) == (q0, now0):
                return
            self.sent[key] = (q, loads[0])
            self.t_adv[key] = now
            msgs = [(m.name, {"t": P.READVICE, "req": req, "q": int(q), "loads": x}) for m, x in zip(readers, loads)]
            svc._count_loads("readvised", plan, loads[0])
            self._touch(plan, now, out)
            if svc.core.pc.hold_read_plan:
                self._version(key, plan, now, [m for _, m in msgs])
        else:
            q0, h0 = self.sent.get(key, (old.resume_blocks, None))
            if q == q0 and hint == h0:
                return
            self.sent[key] = (q, hint)
            msgs = [(name, {"t": P.READVICE, "req": req, "q": int(q)})]
        svc.probes[key] = q  # (its admit at the pick counts against this one: LateLeases._probed)
        if svc.core.yields_watched:  # (d_yield)
            svc.core.yield_read(key, plan)
        if q == q0:
            c["readvice_loads" if svc.slot_gens else "readvice_own_tier"] += 1
        else:
            c["readvice_down" if q < q0 else "readvice_up"] += 1
            c["readvice_down_blocks" if q < q0 else "readvice_up_blocks"] += abs(q - q0)
        msg = next(m for to, m in msgs if to == name)
        if hint:
            msg["own_tier"] = hint
            c["readvice_own_tier_blocks"] += sum(k for _, _, k in hint[0]["ranges"])
        out.extend(msgs)


def _unindex(index, key, at) -> None:
    for x in at:
        got = index.get(x)
        if got is not None:
            got.discard(key)
            if not got:
                del index[x]


def _runs_of(plan) -> set:
    runs = {seg[0] for seg in plan._segs}
    if plan._snap is not None:
        runs.add(plan._snap.run)
    return runs


def _reads_from(plan, runs) -> bool:
    """The ADVICE ``plan`` reads a unit of one of ``runs``: an FA copy of its path or its window snapshot."""
    return any(seg[0] in runs for seg in plan._segs) or plan._snap is not None and plan._snap.run in runs


def _tier_next(core, plan) -> bool:
    """tier_readvice: ``plan``'s next block is in the tier's index (landed since its lookup)."""
    ks, m = plan.keys, plan.matched_blocks
    return m < len(ks) and ks[m] in core._tier_index


def _may_grow(core, plan, keys=None, runs=None) -> bool:
    """A lookup of ``plan``'s chain now may resume later than it: a cut at a location it does not read (it may read
    there now), its next block indexed, or a window snapshot past its resume point on its matched path. When it may
    not, ``keys`` and ``runs`` (lists) get what would change that: the keys whose indexing, the runs whose snapshot."""
    ks, m, q = plan.keys, plan.matched_blocks, plan.resume_blocks
    if plan.cut is not None or m < len(ks) and ks[m] in core.index:
        return True
    if keys is not None and m < len(ks):
        keys.append(ks[m])
    if m <= q:
        return False
    if keys is not None:
        keys.append(ks[m - 1])  # (its match indexed again, at another run: another path)
    r0 = core.index.get(ks[m - 1])
    if r0 is None:
        return False  # (its match was dropped: that drop looks it up)
    for run, lo, hi in core._path(r0, m):
        if hi <= q:
            break
        if runs is not None:
            runs.append(run)
        sq = run.snap_q
        if bisect.bisect_right(sq, hi) > bisect.bisect_right(sq, max(lo, q)):
            return True
    return False
