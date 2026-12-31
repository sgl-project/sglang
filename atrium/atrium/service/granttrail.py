# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in history for PLANs shorter than the engine's pick (``--pick-grant-trail``).

Installed on this service and its directory only, at construction/build. Off, no method is replaced, no history
exists and no request/removal path tests a flag. On, a removal appends one bounded ring entry in O(1), retaining
the existing slots and the immutable service-owned publish keys by reference. Run.keys is NOT retained: the core
truncates and extends it, possibly with a different suffix. The publication hook associates each new main extent
with its full input keys before any removal can occur. No locks, clock reads, messages or policy changes.

ADVICE snapshots cost O(advised blocks); history is joined and formatted only on a short PLAN. Times are the
service's supplied monotonic clock, so a removal's time is its handling time, not the owner's physical free time.
The ring and pending advice are bounded; missing evidence is explicit. Epoch advances are invalidations, not
physical removals. In particular, a sender without epoch_why cannot identify why its epoch advanced.
"""

from collections import OrderedDict, deque
from dataclasses import dataclass
import json

from atrium.service import protocol as P


@dataclass
class Removal:
    seq: int
    keys: object
    a: int
    b: int
    loc: object
    slots: object
    owners: dict
    reason: str
    mechanism: str
    move_reason: object
    mono_s: float
    kind: str = "fa"


def _wrap(obj, name, handler):
    original = getattr(obj, name)

    def wrapped(*args, **kwargs):
        return handler(original, *args, **kwargs)

    setattr(obj, name, wrapped)


class PickGrantTrail:
    EVENT_LIMIT = 65536
    ADVICE_LIMIT = 4096

    def __init__(self, svc):
        self.svc, self.core = svc, None
        self.events = deque(maxlen=self.EVENT_LIMIT)
        self.advice = OrderedDict()
        self.picked = OrderedDict()
        self.keys = {}
        self.owners = {}
        self.epochs = {}
        self.seq = 0
        self.publishing = self.probing = self.grant = None
        self.failures = []
        self.mechanism, self.move_reason = "copy_remove", None
        for name, handler in (("_build", self._build), ("_on_hello", self._hello), ("_probe", self._probe),
                              ("_send_plan", self._send_plan), ("_on_admit", self._admit),
                              ("_pick_lookup", self._pick_lookup), ("_retire_plan", self._retire_plan),
                              ("_lose", self._lose),
                              ("_on_ctx_free", self._ctx_free), ("_answer_admit", self._answer),
                              ("_epoch_advance", self._epoch), ("_refuse_grant", self._refuse),
                              ("_grant", self._grant), ("_read_grant", self._read_grant)):
            _wrap(svc, name, handler)

    def _build(self, original):
        result = original()
        core = self.svc.core
        if core is not None and core is not self.core:
            self.core = core
            self.keys.clear()
            self.events.clear()
            self.advice.clear()
            self.picked.clear()
            for name, handler in (("lookup", self._lookup), ("publish_fa", self._publish),
                                  ("_new_copy", self._new_copy), ("_remove_copy", self._remove),
                                  ("_drop_tail", self._tail), ("complete", self._complete),
                                  ("_drop_snap", self._drop_snap), ("_snap_relocate", self._relocate)):
                _wrap(core, name, handler)
            self._owners()
        return result

    def _owners(self):
        # Replace, never mutate: historical entries retain the ownership at removal, even across a rehello.
        svc = self.svc
        owners = {("gpu", i): tuple(m.name for m in svc._group_of(p) or [p]) for i, p in svc.by_loc.items()}
        owners.update({("host", i): tuple(a.owner.name for a in ar.members) if hasattr(ar, "members")
                       else (ar.owner.name,) for i, ar in enumerate(svc.arenas)})
        self.owners = owners

    def _hello(self, original, name, *args, **kwargs):
        before = self.svc.parts.get(name)
        result = original(name, *args, **kwargs)
        if self.svc.parts.get(name) is not before:
            self.epochs.pop(name, None)
        self._owners()
        return result

    def _lose(self, original, p, *args, **kwargs):
        names = {m.name for m in self.svc._group_of(p) or [p]}
        self.advice = OrderedDict((key, value) for key, value in self.advice.items() if key[0] not in names)
        self.picked = OrderedDict((r, value) for r, value in self.picked.items() if r.ctx.name not in names)
        return original(p, *args, **kwargs)

    def _publish(self, original, keys, *args, **kwargs):
        old, self.publishing = self.publishing, keys
        try:
            return original(keys, *args, **kwargs)
        finally:
            self.publishing = old

    def _new_copy(self, original, run, a, b, st, main, *args, **kwargs):
        if main and self.publishing is not None:
            self.keys[run.rid] = self.publishing
        return original(run, a, b, st, main, *args, **kwargs)

    def _event(self, run, a, b, loc, slots, reason, kind="fa"):
        self.seq += 1
        self.events.append(Removal(self.seq, self.keys.get(run.rid), a, b, loc, slots, self.owners,
                                   reason, self.mechanism, self.move_reason, self.svc._now, kind))

    def _remove(self, original, run, copy, drops, reason):
        original(run, copy, drops, reason)
        self._event(run, copy.a, copy.b, copy.loc.loc, copy.slots, reason)

    def _tail(self, original, run, a, reason, drops):
        old, self.mechanism = self.mechanism, "chain_cut"
        try:
            return original(run, a, reason, drops)
        finally:
            self.mechanism = old
            if not run.keys:
                self.keys.pop(run.rid, None)

    def _complete(self, original, move, *args, **kwargs):
        old, self.move_reason = self.move_reason, move.reason
        try:
            return original(move, *args, **kwargs)
        finally:
            self.move_reason = old

    def _drop_snap(self, original, sn, reason, drops):
        original(sn, reason, drops)
        self._event(sn.run, sn.q - 1, sn.q, sn.loc.loc, sn.slots, reason, "snap")

    def _relocate(self, original, sn, dst):
        self._event(sn.run, sn.q - 1, sn.q, sn.loc.loc, sn.slots, "moved", "snap")
        return original(sn, dst)

    @staticmethod
    def _source(loc, slots, offset, owners):
        host = loc.kind == "host"
        ai = int(slots[offset]) >> P.ARENA_SHIFT if host and slots is not None else None
        names = owners.get(("host", ai) if host else ("gpu", loc.id), ())
        return {"tier": "host" if host else "gpu_" + loc.role, "location": loc.name,
                "owner": ",".join(names) or "unknown"}

    def _probe(self, original, name, msg, now, out):
        old, self.probing = self.probing, (name, msg["req"], now)
        try:
            return original(name, msg, now, out)
        finally:
            self.probing = old

    def _lookup(self, original, *args, **kwargs):
        plan = original(*args, **kwargs)
        if self.probing is not None and self.svc._at_pick(self.svc.parts[self.probing[0]]):
            name, req, now = self.probing
            sources = [None] * plan.resume_blocks
            for run, a, b, st in plan._segs:
                for c in run.ext:
                    if c.main and c.loc is st:
                        for i in range(max(a, c.a), min(b, c.b)):
                            sources[i] = self._source(st.loc, c.slots, i - c.a, self.owners)
            sn = plan._snap
            snap = None if sn is None else (sn.q, sn.run.keys[sn.q - sn.run.pos0 - 1])
            self.advice.pop((name, req), None)
            self.advice[name, req] = (now, self.seq, sources, snap)
            if len(self.advice) > self.ADVICE_LIMIT:
                self.advice.popitem(last=False)
        return plan

    def _admit(self, original, name, msg, now, out):
        result = original(name, msg, now, out)
        if msg.get("at_pick") == 0:
            self.advice.pop((name, msg["req"]), None)
        return result

    def _pick_lookup(self, original, r, keys, n, excl, now, obs):
        # A deferred PLAN belongs to this admission even if another probe reuses the same room meanwhile.
        advice = self.advice.pop((r.ctx.name, r.ref), None)
        if n > 0:
            self.picked[r] = advice
            if len(self.picked) > self.ADVICE_LIMIT:
                self.picked.popitem(last=False)
        return original(r, keys, n, excl, now, obs)

    def _retire_plan(self, original, r, *args, **kwargs):
        try:
            return original(r, *args, **kwargs)
        finally:
            self.picked.pop(r, None)

    def _ctx_free(self, original, name, msg, now, out):
        self.advice.pop((name, msg["req"]), None)
        r = self.svc._ctx_req(name, msg["req"])
        try:
            return original(name, msg, now, out)
        finally:
            self.picked.pop(r, None)

    def _answer(self, original, *args, **kwargs):
        old, self.failures = self.failures, []
        try:
            return original(*args, **kwargs)
        finally:
            self.failures = old

    def _epoch(self, original, p, msg, out):
        before = p.epoch
        result = original(p, msg, out)
        if p.epoch != before:
            self.epochs[p.name] = {"owner": p.name, "mono_s": self.svc._now,
                                   "from": None if before is None else before[1], "to": p.epoch[1],
                                   "cause": p.epoch_why or "unknown"}
        return result

    def _grant(self, original, reader, loc_id, slots, labels):
        old, self.grant = self.grant, (loc_id, slots)
        try:
            return original(reader, loc_id, slots, labels)
        finally:
            self.grant = old

    def _read_grant(self, original, reader, lease, src, run, x, y, slots):
        old, self.grant = self.grant, (src.id, slots)
        try:
            return original(reader, lease, src, run, x, y, slots)
        finally:
            self.grant = old

    def _refuse(self, original, why):
        failure = {"reason": why}
        if self.grant is not None:
            loc_id, slots = self.grant
            loc = self.core.states[loc_id].loc
            owners = {self._source(loc, slots, i, self.owners)["owner"] for i in range(len(slots))}
            failure.update(location=loc.name, owners=sorted(owners),
                           epoch_events=[self.epochs[n] for owner in sorted(owners) for n in owner.split(",")
                                         if n in self.epochs])
        self.failures.append(failure)
        return original(why)

    def _send_plan(self, original, r, msg, out, readers=None, loads=None):
        if r.pick is not None:
            advice = self.picked.pop(r, None)
            if msg["q"] < r.pick[1]:
                self._log(r, msg, advice)
        return original(r, msg, out, readers, loads)

    def _removal(self, event, i):
        source = self._source(event.loc, event.slots, i - event.a if event.kind == "fa" else 0, event.owners)
        if event.kind == "snap" and event.loc.kind == "host" and event.slots is not None:
            source["owner"] = ",".join(sorted({name for slot in event.slots
                                             for name in event.owners.get(("host", int(slot) >> P.ARENA_SHIFT),
                                                                           ("unknown",))}))
        return dict(source,
                    reason=event.reason, mechanism=event.mechanism, move_reason=event.move_reason,
                    mono_s=event.mono_s, seq=event.seq)

    def _log(self, r, msg, advice):
        now, n = r.pick
        q = msg["q"]
        t0, seq, sources, snap = advice if advice is not None else (None, 0, (), None)
        removed, snapshot = {}, None
        for e in self.events:
            if e.seq <= seq or e.keys is None:
                continue
            if e.kind == "snap":
                if snap is not None and e.b == snap[0] and e.keys[e.b - 1] == snap[1]:
                    snapshot = self._removal(e, e.a)
                continue
            for i in range(max(q, e.a), min(n, e.b)):
                if e.keys[i] == r.keys[i]:
                    removed[i] = self._removal(e, i)
        common = {"ctx": r.ctx.name, "req": r.ref, "advice_mono_s": t0, "pick_mono_s": now,
                  "plan_mono_s": self.svc._now, "advice_to_pick_s": None if t0 is None else now - t0,
                  "granted": q, "picked": n, "grant_failure": self.failures, "snapshot_removal": snapshot,
                  "history_overrun": bool(self.events and seq < self.events[0].seq - 1),
                  "advice_missing": advice is None}
        start, previous = q, None
        for i in range(q, n):
            run = self.core.index.get(r.keys[i])
            current = None
            if run is not None:
                for c in run.ext:
                    if c.main and c.a <= i < c.b:
                        current = self._source(c.loc.loc, c.slots, i - c.a, self.owners)
                        break
            data = {"advice_source": sources[i] if i < len(sources) else None, "last_removal": removed.get(i),
                    "plan_source": current, "status": "resident" if current else "absent"}
            if previous is not None and data != previous:
                self._line(r.keys, start, i, common, previous)
                start = i
            previous = data
        if previous is not None:
            self._line(r.keys, start, n, common, previous)

    @staticmethod
    def _line(keys, a, b, common, data):
        line = dict(common, **data, a=a, b=b, blocks=b - a, key_first=keys[a].hex(), key_last=keys[b - 1].hex())
        print("[atrium-svc] PICK_GRANT_TRAIL " + json.dumps(line, sort_keys=True, separators=(",", ":")), flush=True)
