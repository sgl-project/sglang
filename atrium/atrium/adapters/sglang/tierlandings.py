# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load attempts of the chain tier at the pick with the landing thread (ATRIUM_SGL_P_LAND_THREAD), selected once at
the rank's start (``TierPlans.install``): EngineEvents._tier_do per attempt instead of per request.

``exec_landing`` (scheduler thread, at a load's start) returns a ``LandingRef``: the request's id as main resolves it,
with ``seq`` naming that one attempt. Its LANDED carries it back, from ``exec_landed_ref`` or as the ref of the
attempt's receipt (``exec_landed_receipt``); a plain id names the request's oldest attempt not landed yet. An attempt
with no receipt to report (its PLAN never came) ends locally (``exec_landing_closed``, after its QUIET): no LANDED.
On the pool thread each attempt holds the request's events that came after its start and before the next attempt's
start, and the attempts go in the order they started: an attempt's LANDED, then its held events. An older attempt's
LANDED never sends a newer one's events, and only the newest attempt's LANDED ends the request's planned-member count
and, at a later stage, its stored plan; an identified LANDED of an attempt that already went (a grant rejected after
its close) is its report alone. Nothing waits: an attempt goes as soon as it and every older one ended."""

import collections

#: the events a pending LANDED holds back (EngineEvents._tier_do's), and the local end of an attempt with no LANDED
ENDS = frozenset(("landed", "prefill", "ctx_free", "release", "landing_closed"))


class LandingRef(str):
    """One load attempt's id: the request's id, with ``seq`` (this rank's count of load starts)."""

    def __new__(cls, ref: str, seq: int):
        s = str.__new__(cls, ref)
        s.seq = seq
        return s


class Attempts:
    """A request's open load attempts, oldest first, each [its LandingRef, its LANDED event or None, events held]."""

    __slots__ = ("keys", "open")

    def __init__(self):
        self.keys, self.open = [], collections.deque()


class TierLandings:
    """Rank methods: ``exec_landing`` on the scheduler thread, ``_do`` on the pool thread."""

    @staticmethod
    def install(rank) -> None:
        for fn in (TierLandings.exec_landing, TierLandings.exec_landing_closed, TierLandings._do,
                   TierLandings._attempt_landed):
            setattr(rank, fn.__name__, fn.__get__(rank))
        rank._land_seq = 0  # (scheduler thread only)

    def exec_landing(self, rid: str) -> LandingRef:
        """SglRank.exec_landing, its id one attempt's."""
        self._land_seq += 1
        ref = LandingRef(self._alias.pop(rid, rid) if self.stage else self._alias.get(rid, rid), self._land_seq)
        self._inq.append(("landing", ref, rid))
        return ref

    def exec_landing_closed(self, ref: LandingRef) -> None:
        """Any thread, after the load's QUIET: attempt ``ref`` (``exec_landing``'s) ended with no receipt to report
        (its PLAN never came): it ends here alone, no LANDED is sent for it, and its held events go in order."""
        self._inq.append(("landing_closed", ref))

    def _do(self, it: tuple) -> None:
        kind = it[0]
        if kind == "landing":  # (ref, rid): an attempt whose LANDED comes from the landing thread, under ref
            keys = (it[1],) if it[2] == it[1] else (it[1], it[2])
            att = next((self._land_held[key] for key in keys if key in self._land_held), None) or Attempts()
            for key in keys:
                if key not in self._land_held:
                    att.keys.append(key)
                    self._land_held[key] = att
            att.open.append([it[1], None, []])
            return
        if not (self._land_held and kind in ENDS and it[1] in self._land_held):
            if kind == "landed" and type(it[1]) is LandingRef:  # (its attempt already went: a late identified report)
                return self._attempt_landed((kind, str(it[1])) + it[2:])
            if kind != "landing_closed":  # (a closed attempt that already went: nothing more)
                self._do_event(it)
            return
        att = self._land_held[it[1]]
        entry = None
        if kind in ("landed", "landing_closed"):
            seq = it[1].seq if type(it[1]) is LandingRef else None
            entry = next((e for e in att.open if e[1] is None and e[0] == it[1] and (seq is None or e[0].seq == seq)),
                         None)
            if entry is None and kind == "landed" and seq is not None:
                return self._attempt_landed((kind, str(it[1])) + it[2:])
            if entry is None and kind == "landing_closed":
                return
        if entry is None:
            att.open[-1][2].append(it)  # (after its attempt's LANDED, as when the scheduler thread reported it)
            return
        entry[1] = (kind, str(it[1])) + it[2:]
        while att.open and att.open[0][1] is not None:
            _, end, held = att.open.popleft()
            last = not att.open
            if last:
                for key in att.keys:
                    del self._land_held[key]
            if end[0] == "landing_closed":
                self.counters["landing_closed"] += 1
            elif last:
                self._do_event(end)
            else:
                self._attempt_landed(end)
            for ev in held:
                self._do_event(ev)

    def _attempt_landed(self, it: tuple) -> None:
        """The LANDED of an attempt a newer one followed: its report alone (the request's count and plan stay)."""
        rid, ok = it[1], it[2]
        why = it[3] if len(it) > 3 else None
        if len(it) > 4 and it[4] is None and self.read_at_pick:  # (read from its ADVICE: no LANDED)
            return self._advised_landed(rid, ok, why)
        members = self._planned_n.get(rid, self.nstages)
        self.ch.send(self._landed_id(rid, ok, it[4], why, members) if len(it) > 4 else
                     self._landed(rid, ok, members, why))
        self.counters["landed_ok" if ok else "landed_failed"] += 1
        self.counters["landed_older_attempt"] += 1
