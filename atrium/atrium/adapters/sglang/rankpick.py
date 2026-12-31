# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The calls of a request admitted at its pick (``ATRIUM_SGL_P_GRANT_AT_PICK``) on a rank (a mixin of ``rank.SglRank``),
from the scheduler and load threads: each queues its event for the pool thread (``rankflow.EngineEvents``) or waits
for the PLAN it hands over (``wait_pick``)."""

import collections
import time
from typing import Callable, Dict, Optional

from .rankstate import AtriumPlan

#: the upper edges (ms) of the read-at-pick delay histograms (``pick_plan_age_ms_le_<ms>``, ``pick_admit_ms_le_<ms>``;
#: longer: ``_gt_`` the last)
PICK_MS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)


def count_ms(counters, name: str, seconds: float) -> None:
    """One sample of ``seconds`` into histogram ``name`` (``<name>_ms_le_<edge>``) and its sum (``<name>_us``)."""
    ms = seconds * 1e3
    counters[name + "_us"] += int(ms * 1e3)
    counters[name + "_ms_" + next((f"le_{x}" for x in PICK_MS if ms <= x), f"gt_{PICK_MS[-1]}")] += 1


def inner(plan):
    """The AtriumPlan of a stored plan (a prepared one is a tuple holding it)."""
    return plan.plan if isinstance(plan, tuple) else plan


def bound_age(counters, plan) -> None:
    """At a bind: the plan's age since its process applied its ADVICE or READVICE (``pick_plan_age_ms_le_<ms>``, its
    sum ``pick_plan_age_us``)."""
    t = inner(plan).advice_t
    if t:
        count_ms(counters, "pick_plan_age", time.monotonic() - t)


class PickCalls:
    advised_landed = False  # READY "advised_landed" (the service's transfer holds): a read of an ADVICE says its end
    lead_pick = False  # READY "lead_pick" (the service's lead_pick_reads): LEAD_PICK starts its early read
    #: READY "tier_sid_words" (the service's tier_sid_words): a peer tier page read is checked by its SID word, and this
    #: stage's own tier (ATRIUM_SGL_P_TIER_SID_WORDS) moves no hold slot at a take
    tier_sid_words = False
    lead_picks = None  # ATRIUM_SGL_P_LEAD_PICK_READ: a later stage's early reads (leadclaim.LeadPicks)
    lead_claim_shortfall = False  # ATRIUM_SGL_P_LEAD_CLAIM_SHORTFALL: stage 0's lead claim takes only what free lacks

    def _init_advised(self) -> None:
        """read_at_pick's state (pool thread): each stage reads at its pick what its ADVICE named."""
        self.read_at_pick = False  # READY "read_at_pick"
        self._advised: Dict[str, AtriumPlan] = {}  # request -> its ADVICE's plan, until read or gone
        self._advised_read: set = set()  # requests read from their ADVICE (no LANDED: nothing leased)
        self._advised_gone: collections.OrderedDict = collections.OrderedDict()  # stages 1..: released here
        self._advised_bound: Dict[str, object] = {}  # stage 0: request -> the plan its pick's ADMIT names (its v)
        self._pick_v: Dict[str, tuple] = {}  # stage 0: request -> (that plan's v or None, when it was picked)

    def exec_advice(self, rid: str) -> Optional[tuple]:
        """Stage 0's lookup of a request probed at its arrival: (its ADVICE's q, its id at the service); None for any
        other request."""
        ref = self._alias.get(rid, rid)
        q = self._advice.get(ref)
        return None if q is None else (q, ref)

    def exec_pick(self, rid: str, n: int) -> None:
        """Stage 0's load of a request probed at its arrival: its ADMIT at its pick of blocks [0, ``n``). A void or a
        new source of the PLAN that answers it comes too late: its grant never enters the ordinary plan cells."""
        ref = self._alias.get(rid, rid)
        self._waiting.discard(ref)
        self._advice.pop(ref, None)  # (admitted once: a later lookup of it, re-queued, reads nothing)
        self._pick_refs.add(ref)
        if self.read_at_pick:
            self._bind_advised(ref)
        self._inq.append(("pick", ref, int(n)))
        if self.ch is not None:
            self.ch.wake()

    def exec_pick_alias(self, rid: str, ref: str) -> None:
        """Stages 1..: a request admitted at its pick is ``ref`` at the service (its LANDED names it)."""
        if ref != rid:
            self._alias[rid] = ref

    def exec_picked(self, ref: str) -> None:
        """Stages 1..: this stage's load took request ``ref`` admitted at its pick (its PLAN is owed here)."""
        self._pick_refs.add(ref)

    def exec_pick_unread(self, ref: str) -> None:
        """A load of request ``ref`` admitted at its pick was cancelled before it ran: its PLAN is reported unread."""
        self._inq.append(("pick_unread", ref))

    def wait_pick(self, ref: str, timeout_s: float) -> Optional[AtriumPlan]:
        """Load thread: what the PLAN answering request ``ref``'s pick grants this process (None: nothing), waited for
        up to ``timeout_s``; given up, a PLAN that comes later is dropped (the request's read failed here and its
        LANDED went with its batch). A degraded process reads nothing."""
        end = time.monotonic() + timeout_s
        with self._pick_cv:
            self._pick_refs.discard(ref)
            while not self.degraded:
                if ref in self._pick_plans:
                    return self._pick_plans.pop(ref)
                left = end - time.monotonic()
                if left <= 0:
                    self._gone(ref, False)
                    return None
                self._pick_cv.wait(left)
            return None

    def hand_pick(self, ref: str, hand: Callable) -> None:
        """Scheduler thread: enqueue the native poster's PLAN handoff; the pool thread alone calls ``hand``. Its batch
        wakes the pool thread once if a PLAN is here already (``nativepost.AtPicks.hand``)."""
        self._inq.append(("pick_hand", ref, hand))

    def drop_pick(self, ref: str) -> None:
        """Scheduler or load thread: discard an unread native pick on the pool thread; its batch sends LANDED."""
        self._inq.append(("pick_drop", ref))

    def _gone(self, ref: str, unread: bool) -> None:
        """(``_pick_cv`` held) The PLAN of ``ref``'s pick, still to come, is not read here: reported unread when it
        comes (``unread``), or dropped (its LANDED went)."""
        self._pick_gone[ref] = unread
        if len(self._pick_gone) > 4096:
            self._pick_gone.popitem(last=False)

    # ------------------------------------------------------------------ read_at_pick
    def _bind_advised(self, ref: str) -> None:
        """Scheduler thread, stage 0 at its pick of ``ref``: the plan its ADVICE (or READVICE) gave it now is the one
        its batch binds (``_advised_bound``, read once: the pool thread may replace ``_advised`` meanwhile), and its v
        is the one its ADMIT echoes (``_echo_v``), with the time of the pick."""
        plan = self._advised.get(ref)
        v = None if plan is None else inner(plan).advice_v
        if v is not None:
            self._advised_bound[ref] = plan
        self._pick_v[ref] = (v, time.monotonic())

    def _echo_v(self, rid: str, msg: dict) -> None:
        """Pool thread, stage 0: ADMIT ``msg`` at the pick of ``rid`` echoes the v of the plan its batch binds (the
        service's hold_read_plan holds that plan). Counted: the pick to this send (``pick_admit_ms_le_<ms>``, its sum
        ``pick_admit_us``)."""
        got = self._pick_v.pop(rid, None)
        if got is None:
            return
        if got[0] is not None:
            msg["v"] = got[0]
        count_ms(self.counters, "pick_admit", time.monotonic() - got[1])

    def _advise_plan(self, m, ref: str, q: int) -> None:
        """The plan of ADVICE or READVICE ``m`` that request ``ref``'s pick reads here: its ``q`` pages from its own
        loads, each source with its checks (``_plan_of``); none when ``q`` is 0. Stage 0 keeps one its lookups took; a
        later stage every one, until its pick or its release (one after that release is dropped)."""
        if ref in self._advised_gone:
            return
        if q > 0:
            plan = self._plan_of(m, ref, q)
            p = inner(plan)
            p.advice_v, p.advice_t = m.get("v"), time.monotonic()
            self._advised[ref] = plan
            self.counters["advised_plans"] += 1
        else:
            self._advised.pop(ref, None)

    def _advised_hand(self, ref: str, hand: Callable) -> None:
        """Native posting's handoff of ``ref``'s pick: its ADVICE's plan at once, no PLAN waited for. None (a degraded
        process, no ADVICE here): its read fails and the request computes. Counters pick_advised, pick_unadvised."""
        plan, bound = self._advised.pop(ref, None), self._advised_bound.pop(ref, None)
        plan = None if self.degraded else plan if bound is None else bound  # (the one its ADMIT names)
        self.counters["pick_advised" if plan is not None else "pick_unadvised"] += 1
        if plan is not None:
            self._advised_read.add(ref)
            bound_age(self.counters, plan)
        hand(plan)

    def _advised_landed(self, ref: str, ok: bool, why) -> None:
        """The landing of a read from ``ref``'s ADVICE, after its post-read check (pool thread): no LANDED (nothing was
        leased), unless READY said "advised_landed": then LANDED "advised", whose last member's (or first failed) ends
        the request's transfer hold at the service. Counters landed_advised, landed_advised_failed,
        landed_advised_moved (its post-read check: a source written again since)."""
        self._advised_read.discard(ref)
        self.counters["landed_advised" if ok else "landed_advised_failed"] += 1
        self.counters["landed_advised_moved"] += why == "epoch"
        if self.advised_landed:
            self.ch.send(dict(self._landed(ref, ok, self.nstages, why), advised=1))

    def _advised_release(self, ref: str) -> None:
        """A later stage released request ``ref``: its ADVICE goes, and one that comes after is dropped."""
        self._advised.pop(ref, None)
        self._advised_bound.pop(ref, None)
        self._pick_v.pop(ref, None)
        self._advised_read.discard(ref)
        self._advised_gone[ref] = True
        if len(self._advised_gone) > 4096:
            self._advised_gone.popitem(last=False)
        if self.lead_picks is not None:
            self.lead_picks.release(ref)
