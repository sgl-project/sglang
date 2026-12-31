# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The chain tier admitted at the engine's pick (ATRIUM_SGL_P_TIER with ATRIUM_SGL_P_GRANT_AT_PICK): the ADVICE and
PLAN decoders and the rank's at-pick events, selected once at the rank's start (``TierPlans.install``, rank.py). A
rank without both keeps its existing methods.

- ADVICE "own_tier" decodes to an immutable ``TierAdvice`` (q, and per member its owner, its word's process and its
  own landed tier ranges as (logical start, SID, count)). Decoding reads nothing else: no mapping, generation, hold,
  allocation or check reservation. Stage 0 keeps it for its lookup until its pick (``exec_tier_advice``); the stage
  that consumes it at the pick (the local consumer) owns everything after that.
- The ADMIT at the pick carries the own-tier set the picking stage accepted ("accepted_own_tier", its member's hint cut
  to what it fixed: ``exec_tier_pick``; "ranges" [] for none); the service plans own rows only inside it.
- A PLAN at the pick decodes to a ``TierPlan`` with its receipt (request id and plan id), an identified q 0 reply too.
  Host and decode-GPU loads are the ordinary ``Source``; an own tier load is a ``TierSource`` of logical SIDs with their
  ranges (no physical lookup); a peer tier load is a ``TierSource`` of this stage's member pages under its physical
  owner's grant, its native check prepared after that selection. The native handoff validates own rows against its
  exact pick's accepted set at submission. Decoding may precede a follower's claim and makes no claim verdict.
- LANDED by receipt (``exec_landed_receipt``) names its plan id, so an older attempt's report never ends a newer
  attempt's lease; a PLAN that comes after its pick was given up is reported unread under its own plan id.
- The engine's events take the main rank's state machine; only the tier's own events take the tier's."""

import dataclasses
from typing import NamedTuple, Optional, Tuple

import numpy as np

from atrium.service import protocol as P

from .ptierread import sid_ranges
from .rankflow import EngineEvents
from .rankmsgs import ServiceMessages
from .rankstate import MISS, READY, AtriumPlan, Source
from .settings import PrefillSettings
from .tierlandings import TierLandings
from .tierstate import TierSource


class StageHint(NamedTuple):
    """One member's own landed tier ranges in an ADVICE: logical SIDs, never page ids."""

    member: int
    owner: str
    source_process: bytes
    ranges: Tuple[Tuple[int, int, int], ...]  # (logical start, SID, count), in chain order


class TierAdvice(NamedTuple):
    """An ADVICE's q and its per-member own-tier hints (empty: none), immutable; rides the PP envelope as is."""

    q: int
    own_by_member: Tuple[StageHint, ...] = ()

    def member(self, stage: int) -> Optional[StageHint]:
        return self.own_by_member[stage] if stage < len(self.own_by_member) else None


def tier_advice_of(m: dict) -> TierAdvice:
    """ADVICE ``m`` as a ``TierAdvice``."""
    return TierAdvice(int(m.get("q", 0)), tuple(
        StageHint(int(h["member"]), str(h["owner"]), bytes(h["source_process"]),
                  tuple((int(x), int(s), int(k)) for x, s, k in h["ranges"]))
        for h in m.get("own_tier", ())))


def clip_ranges(ranges, lo: int, hi: int) -> Tuple[Tuple[int, int, int], ...]:
    """(logical start, SID, count) triples cut to the positions [lo, hi) (a pick of [dev, dev + n))."""
    out = []
    for x, s, k in ranges:
        a, b = max(lo, x), min(hi, x + k)
        if a < b:
            out.append((a, s + a - x, b - a))
    return tuple(out)


def outside(ranges, fixed) -> bool:
    """Some position of ``ranges`` is not at the same SID in ``fixed`` (both (logical start, SID, count) triples)."""
    for x, s, k in ranges:
        while k > 0:
            f = next(((fx, fs, fk) for fx, fs, fk in fixed if fx <= x < fx + fk), None)
            if f is None or f[1] + x - f[0] != s:
                return True
            n = min(k, f[0] + f[2] - x)
            x, s, k = x + n, s + n, k - n
    return False


class Receipt(NamedTuple):
    """The attempt a PLAN answered: the request's id at the service and the plan's id."""

    ref: str
    plan_id: Optional[int]


@dataclasses.dataclass
class TierPlan(AtriumPlan):
    """An at-pick PLAN of the chain tier: AtriumPlan plus its plan id; ``local_after_submit``: the (a, b) own rows it
    names that this stage did not fix at its pick (that request fails alone)."""

    plan_id: Optional[int] = None
    local_after_submit: Tuple[Tuple[int, int], ...] = ()

    @property
    def receipt(self) -> Receipt:
        return Receipt(self.ref, self.plan_id)


def receipt_of(plan) -> Optional[Receipt]:
    """A pick's stored plan's receipt (a prepared one's plan: earlygrant.Prepared is a tuple); None for no reply."""
    inner = plan.plan if isinstance(plan, tuple) else plan
    return None if inner is None else inner.receipt


class TierPlans:
    """Rank methods for the chain tier at the pick (pool thread, but the ``exec_*`` ones: the scheduler thread)."""

    _TIER_EVENTS = frozenset(("tier_lost_ranges", "tier_done", "tier_lost", "tier_labels", "tier_landing",
                              "tier_fenced", "tier_reparked"))

    @staticmethod
    def install(rank, early: bool = False) -> None:
        """Startup only, before the native poster's EARLY wraps ``_plan_of`` (earlygrant.configure). ``early``: an
        EARLY follower, whose stored plans are prepared slots. Identified q 0 replies use the same preparation."""
        for fn in (TierPlans._plan_of, TierPlans._m_plan, TierPlans._pick_plan, TierPlans._m_advice,
                   TierPlans._m_readvice, TierPlans._do_event, TierPlans._admit_at_pick, TierPlans._pick_unread,
                   TierPlans._pick_drop,
                   TierPlans._forget_ctx, TierPlans.exec_tier_pick, TierPlans.exec_tier_advice, TierPlans.exec_landed_receipt,
                   TierPlans.tier_fixed, TierPlans._landed_id):
            setattr(rank, fn.__name__, fn.__get__(rank))
        rank._tier_short = TierPlans._tier_short.__get__(rank)
        rank._tier_advice = {}  # stage 0: request -> its ADVICE's TierAdvice with own-tier hints, until its pick

        TierLandings.install(rank)
        # (GRANT_TRACE, as rank.py installs it next: its recorder stamps the accepted-set ADMIT, RankTrace's admit is
        # never called here)
        traced = PrefillSettings.read("native_post") and PrefillSettings.read("grant_trace")
        rank._tier_admit = (TierPlans._traced_admit_at_pick if traced else TierPlans._admit_at_pick).__get__(rank)

    # ------------------------------------------------------------------ the local consumer's boundary
    def tier_fixed(self, ref: str, m: dict) -> tuple:
        """The own-tier triples this stage fixed at its pick for the attempt PLAN ``m`` answers. The local consumer
        rebinds it; until then nothing is fixed, so no own row is read."""
        return ()

    def exec_tier_pick(self, rid: str, n: int, accepted: Optional[StageHint] = None, attempt=None, lead=None) -> None:
        """Scheduler thread, stage 0: ``exec_pick`` whose ADMIT carries the own-tier ranges its pick ``accepted`` (this
        stage's hint with the ranges it fixed; None: none), the pick's ``attempt`` (``chainadopt.Pick``) and the tier
        rows its lead claim took (``lead``, leadclaim.py)."""
        ref = self._alias.get(rid, rid)
        self._waiting.discard(ref)
        self._advice.pop(ref, None)
        self._tier_advice.pop(ref, None)  # (this attempt's hint, consumed at its pick: never a later attempt's)
        if not self.read_at_pick:  # (read_at_pick: no PLAN is owed)
            self._pick_refs.add(ref if attempt is None else (ref, attempt))  # (its Pick.key)
        else:
            self._bind_advised(ref)
        self._inq.append(("pick", ref, int(n), accepted, attempt, lead))
        if self.ch is not None:
            self.ch.wake()

    def exec_tier_advice(self, rid: str) -> Optional[TierAdvice]:
        """Scheduler thread, stage 0's lookup: its request's ADVICE with own-tier hints (None: none)."""
        return self._tier_advice.get(self._alias.get(rid, rid))

    def exec_landed_receipt(self, receipt: Receipt, ok: bool, why=None) -> None:
        """Any thread: this stage's LANDED of the attempt ``receipt`` names (its plan id)."""
        self._inq.append(("landed", receipt.ref, bool(ok), why, receipt.plan_id))

    # ------------------------------------------------------------------ pool thread: messages
    def _m_plan(self, m):
        if m.get("plan_id") is not None and not m.get("void") and m.get("replace") is None:
            return self._pick_plan(m)
        return ServiceMessages._tier_plan(self, m)

    def _m_advice(self, m):
        """ServiceMessages._m_advice; its own-tier hints are kept first, so the scheduler's lookup never reads its q
        without them."""
        rid = m["req"]
        if "own_tier" in m:
            self._tier_advice[rid] = tier_advice_of(m)
        else:
            self._tier_advice.pop(rid, None)
        ServiceMessages._m_advice(self, m)
        if rid not in self._advice:
            self._tier_advice.pop(rid, None)

    def _m_readvice(self, m):
        """ServiceMessages._m_readvice; its own-tier hints (the service's tier_readvice) replace the ADVICE's first, so
        the scheduler's lookup never sizes a pick by a later value with an earlier hint."""
        rid = m["req"]
        if rid in self._waiting and self._state.get(rid) in (READY, MISS):
            if "own_tier" in m and int(m.get("q", 0)) > 0:
                self._tier_advice[rid] = tier_advice_of(m)
            else:
                self._tier_advice.pop(rid, None)
        ServiceMessages._m_readvice(self, m)

    def _tier_short(self, m, ref) -> TierPlan:
        """An identified q 0 reply keeps its receipt through the startup-selected preparation hook."""
        return self._plan_of(m, ref, 0)

    def _pick_plan(self, m):
        """ServiceMessages._pick_plan with the receipt kept: a q 0 reply is an identified short plan, and a reply whose
        pick was given up is reported unread under its own plan id."""
        ref, q = m["req"], int(m.get("q", 0))
        t_sent = self._sent.pop(ref, (None,))[0]
        if t_sent is not None:
            self._pick_lat.append(self._clock() - t_sent)
            if len(self._pick_lat) > 4096:
                del self._pick_lat[:2048]
        if self.degraded:  # (q 0 too: the service holds an identified plan's lease for every member's LANDED)
            self.ch.send(self._landed_id(ref, False, m.get("plan_id")))
            self.counters["pick_plans_late"] += 1
            return
        plan = self._plan_of(m, ref, q) if q > 0 else self._tier_short(m, ref)
        hand, a = None, m.get("attempt")
        key = ref if a is None else (ref, a)  # (its pick's attempt: an earlier attempt's hand or drop never meets it)
        with self._pick_cv:
            unread = self._pick_gone.pop(key, None)
            if unread is None and (hand := self._pick_hands.pop(key, None)) is None:
                self._pick_plans[key] = plan
                self._pick_cv.notify_all()
        if hand is not None:
            hand(plan)
        self.counters["pick_plans" if unread is None else "pick_plans_late"] += 1
        self.counters["pick_plan_pages"] += q
        if unread:  # (q 0 too: the service holds an identified plan's lease for every member's LANDED)
            self.ch.send(self._landed_id(ref, True, m.get("plan_id")))
            self.counters["pick_unread"] += 1

    def _plan_of(self, m, rid: str, q: int) -> TierPlan:
        """PLAN ``m`` at the pick as this stage's ``TierPlan`` (module docstring)."""
        srcs, snaps = [], None
        checks = getattr(self.mover, "native_checks", None)
        for x in m.get("loads", ()):
            lid, a, b = int(x["src"]), int(x["a"]), int(x["b"])
            if lid in self.host_locs:
                s = Source("host", lid, None, a, b, P.unpack(x["slots"]), epochs=x.get("epochs"),
                           owner_boots=self._grant_boots(x))
            elif lid == self.loc:  # (own tier: logical SIDs; the stage mapped and holds what it fixed at its pick)
                sl = P.unpack(x["slots"])
                s = TierSource("gpu", lid, self.locs.get(lid, {}).get("name"), a, b, sl, tier_ranges=sid_ranges(sl, a))
            elif "member_slots" in x:  # (a peer's tier: this stage's member pages, its physical owner's grant)
                mem = x["members"][self.stage] if "members" in x else None
                s = TierSource("gpu", lid, mem["name"] if mem else self.locs.get(lid, {}).get("name"), a, b,
                               P.unpack(x["member_slots"][self.stage]),
                               epochs={mem["name"]: mem["epoch"]} if mem else x.get("epochs"),
                               owner_boots=self._grant_boots(x))
                if self.tier_sid_words:  # (READY: each page's word, after the read, holds its SID + 1 of "slots")
                    s.gens = P.unpack(x["slots"], np.uint64) + np.uint64(1)
            else:
                s = Source("gpu", lid, self.locs.get(lid, {}).get("name"), a, b, P.unpack(x["slots"]),
                           epochs=x.get("epochs"), owner_boots=self._grant_boots(x))
            if "gens" in x and not isinstance(s, TierSource):  # (read_at_pick: as rankmsgs._plan_of)
                s.gens, s.gens_win = P.unpack(x["gens"], np.uint64), x.get("kind") == "snap"
            if checks is not None and lid != self.loc:
                checks.source(s)
            if x.get("kind") == "snap":
                snaps = (snaps or []) + [s]
            else:
                srcs.append(s)
        return TierPlan(q, srcs, int(m.get("version", 0)), rid, snaps=snaps, plan_id=m.get("plan_id"))

    # ------------------------------------------------------------------ pool thread: engine events
    def _do_event(self, it: tuple) -> None:
        """The tier's own events, an arrival ADMIT and an ACTIVE of a request not probed through the tier's handler
        (as before); the pick's events (a probe, a pick, its handoff, drop or unread report, a zero pick's ACTIVE)
        and every other one through the main rank's (identical but for the pick's cancellation reports)."""
        kind = it[0]
        if (kind in TierPlans._TIER_EVENTS or kind == "admit" and len(it) <= 5
                or kind == "active" and it[1] not in self._probed):
            return EngineEvents._tier_event(self, it)
        if kind == "pick":
            return self._tier_admit(*it[1:])
        if kind == "active":  # (a probed request a batch took with nothing to read)
            return self._tier_admit(it[1], 0)
        if kind == "landed" and len(it) > 4:
            _, rid, ok, why, plan_id = it
            if plan_id is None and self.read_at_pick:  # (read from its ADVICE: nothing leased, no LANDED)
                self._advised_landed(rid, ok, why)
            else:
                self.ch.send(self._landed_id(rid, ok, plan_id, why, self._planned_n.pop(rid, self.nstages)))
                self.counters["landed_ok" if ok else "landed_failed"] += 1
            if self.stage > 0:
                self._plans.pop(rid, None)
                self._state.pop(rid, None)
            return
        return EngineEvents._do_event(self, it)

    def _landed_id(self, rid: str, ok: bool, plan_id, why=None, members=None) -> dict:
        msg = self._landed(rid, ok, self.nstages if members is None else members, why)
        if plan_id is not None:
            msg["plan_id"] = int(plan_id)
        return msg

    def _admit_at_pick(self, rid: str, n: int, accepted: Optional[StageHint] = None, attempt=None, lead=None) -> None:
        """EngineEvents._admit_at_pick naming the own-tier ranges accepted (none: "ranges" []) and the lead claim's tier
        rows ("lead", [[SID, count, owner], ...]: the directory drops them from the tier in that call)."""
        keys = self._probed.pop(rid, None)
        if keys is None:
            self.counters["pick_unprobed"] += 1
            return
        msg = {"t": P.ADMIT, "req": rid, "keys": keys, "at_pick": int(n),
               "accepted_own_tier": {"member": self.stage, "ranges": []} if accepted is None else
               {"member": accepted.member, "owner": accepted.owner, "source_process": accepted.source_process,
                "ranges": [[x, s, k] for x, s, k in accepted.ranges]}}
        if attempt is not None:  # (a chain pick's: its PLAN echoes it)
            msg["attempt"] = attempt
        self._echo_v(rid, msg)
        if lead:
            msg["lead"] = lead
        self.ch.send(msg)
        self.counters["pick_admits" if n else "pick_admits_none"] += 1
        if n and not self.read_at_pick:  # (read_at_pick: no PLAN answers it)
            self._sent[rid] = (self._clock(), 0)

    def _traced_admit_at_pick(self, rid: str, n: int, accepted: Optional[StageHint] = None, attempt=None,
                              lead=None) -> None:
        """``_admit_at_pick`` under GRANT_TRACE (granttrace.RankTrace.admit's stamp): an ADMIT that reads carries its
        recorder row's "grant_trace"."""
        keys = self._probed.pop(rid, None)
        if keys is None:
            self.counters["pick_unprobed"] += 1
            return
        msg = {"t": P.ADMIT, "req": rid, "keys": keys, "at_pick": int(n),
               "accepted_own_tier": {"member": self.stage, "ranges": []} if accepted is None else
               {"member": accepted.member, "owner": accepted.owner, "source_process": accepted.source_process,
                "ranges": [[x, s, k] for x, s, k in accepted.ranges]}, "grant_trace": None}
        if attempt is not None:
            msg["attempt"] = attempt
        self._echo_v(rid, msg)
        if lead:
            msg["lead"] = lead
        if n:
            self.grant_trace.admit(msg)
        self.ch.send(msg)
        self.counters["pick_admits" if n else "pick_admits_none"] += 1
        if n and not self.read_at_pick:  # (read_at_pick: no PLAN answers it)
            self._sent[rid] = (self._clock(), 0)

    def _pick_unread(self, key) -> None:
        """EngineEvents._pick_unread of a pick ``key`` (a cancelled load's) or a released request's id; the unread
        report names the stored plan's request and id (an identified q 0 one too)."""
        with self._pick_cv:
            there, picked = key in self._pick_plans, key in self._pick_refs
            self._pick_refs.discard(key)
            plan = self._pick_plans.pop(key, None)
            if picked and not there:
                self._gone(key, True)
        if plan is not None:
            receipt = receipt_of(plan)
            self.ch.send(self._landed_id(receipt.ref, True, receipt.plan_id))
            self.counters["pick_unread"] += 1

    def _pick_drop(self, key) -> None:
        """EngineEvents._pick_drop under plan-id receipts: a batch reports only the receipts it bound, so a pick it
        never read is reported unread here, under its PLAN's own id: a stored PLAN now, one still to come when it comes
        (else its lease and sources stay pinned until the service's lease time-out). read_at_pick: as EngineEvents'."""
        if self.read_at_pick:
            return EngineEvents._pick_drop(self, key[0] if type(key) is tuple else key)
        pending = self._pick_hands.pop(key, None) is not None or key in self._pick_refs
        self._pick_refs.discard(key)
        plan = self._pick_plans.pop(key, None)
        if plan is None:
            if pending and not self.degraded:
                self._gone(key, True)
            return
        receipt = receipt_of(plan)
        self.ch.send(self._landed_id(receipt.ref, True, receipt.plan_id))
        self.counters["pick_unread"] += 1

    def _forget_ctx(self, rid: str) -> None:
        EngineEvents._forget_ctx(self, rid)
        self._tier_advice.pop(rid, None)

