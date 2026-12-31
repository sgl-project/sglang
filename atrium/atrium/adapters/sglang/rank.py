# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``SglRank``: atrium's agent in one SGLang GPU process (a prefill pipeline stage or an attention-DP decode rank).

Two threads. The scheduler thread calls ``exec_*``: each appends one tuple to a deque or reads a dict (O(1), no I/O,
no lock; ``exec_take`` empties the plan's one-element cell, which the pool thread's void empties too and its re-source
replaces only while nonempty: one list operation decides each). The pool thread (``run``) owns the service channel,
computes chain keys, turns PLAN / ACK / ORDERS into plans, drop orders and mover jobs, and polls the mover. SGLang's allocator
and radix tree are touched only on the scheduler thread, by the engine hooks (keeper, linker), from what this class
hands them.

Roles. ``ctx``: a pipeline stage of a prefill server. The stages are one group of the directory (hello ``instance``,
``kv_logical``: the whole block's bytes): stage 0 leads it, it admits requests (lookup + acquire at arrival), reports
the prefill and the release, and reports the free pages (FREE, in whole-block bytes). Every stage gets the plan with
the request (stage 0's scheduler forwards it), reads its own layers and reports its own LANDED; the service releases
the sources once every stage reported. ``gen``: a decode rank. It claims the prompt KV once it landed, holds the
request's pages at its end (the directory's main copy stays in decode HBM), runs demotions to host arenas and drops.

Degraded mode (``service_timeout_s`` without an answer, or RESET): a prefill server plans nothing (every request
computes), a decode rank lets go of every hold; hello again every ``rehello_s``, once every demotion into its own
arena has completed (the service starts that arena afresh at the hello). The parts of the agent are mixins:
``rankflow.EngineEvents`` (the engine's events, as messages), ``rankmsgs.ServiceMessages`` (the service's) and
``rankstats.RankStats`` (the log lines); the records are in ``rankstate``.
"""

import collections
import os
import sys
import threading
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from atrium.service import protocol as P

from . import caps as C
from .arenamem import device_thread
from .rankflow import EngineEvents
from .rankmsgs import ServiceMessages
from .rankstate import (LOG, MISS, PENDING, READY, UNKNOWN, AtriumPlan, DropOrder, GenRequest, RankConfig, Source,
                        now, request_ref)
from .rankstats import RankStats
from .rankpick import PickCalls
from .ranktier import TierCalls
from .settings import PrefillSettings, RankSettings

#: a degraded rank's wait, per try, for the copies into its own arena before it says hello again (_own_copies_done)
OWN_COPY_WAIT_S = 1.0

__all__ = ["AtriumPlan", "DropOrder", "LOG", "MISS", "PENDING", "READY", "RankConfig", "SglRank", "Source", "UNKNOWN",
           "request_ref"]


class SglRank(EngineEvents, ServiceMessages, RankStats, TierCalls, PickCalls):
    rank_ready = None
    tier_in, tier_export, tier_fetch, tier_order = None, None, False, None

    def __init__(self, cfg: RankConfig, channel_factory, mover=None, clock=now, epoch=None):
        self.cfg = cfg
        self.role = cfg.role
        self.stage, self.nstages = cfg.stage, cfg.nstages
        self.caps = cfg.capabilities()
        self.mover = mover
        self.epoch = epoch
        self._clock = clock
        self._make_channel = channel_factory
        self.ch = None
        self.boot = f"{os.getpid()}-{int(time.time() * 1e3)}"
        self._inq: collections.deque = collections.deque()  # scheduler thread -> pool thread
        if epoch is not None:
            epoch.on_advance = self._epoch_advanced
        self._orders: collections.deque = collections.deque()  # pool thread -> scheduler thread (DropOrder)
        # ATRIUM_SGL_P_TIER: pulls, landings and drops in order, for stage 0's next safe point (ptier.py)
        if C.tier_on(self.caps):
            self.tier_in = collections.deque()
            self.tier_export, self.tier_fetch, self.tier_order = epoch, False, None
            if PrefillSettings.read("tier_chain"):
                from .chaininput import ChainInputs

                page_bytes = getattr(mover, "page_bytes", cfg.page_bytes)
                self.tier_in = ChainInputs(max(1, (PrefillSettings.read("tier_slice_mib") << 20) // page_bytes))
            # Select tier message handling once; a tier-off rank keeps the original pool-thread handlers.
            self._m_plan = self._tier_plan
            self._m_orders = self._tier_orders
            self._start_move = self._tier_start_move
            self._do_event = self._tier_event
            self._do = self._tier_do
            self._resourced = self._tier_resourced
        self.yields = None  # d_yield: the allocator's cache (yieldcache.YieldCache), set before the hello
        self._yield_want = None  # d_yield: whether the last READY took it (None: no READY yet)
        self._yield_gate = False  # d_yield: demotions start through the keeper (a READY took it; until it let go)
        self._ybar: collections.deque = collections.deque()  # d_yield: (barrier ping's c0, barrier id)
        self._ysrc: Dict[int, tuple] = {}  # d_yield: a demotion's token -> (its source pages, the reclaims before it)
        # ctx state (read by the scheduler thread: plain dict reads)
        self._state: Dict[str, int] = {}
        self._plans: Dict[str, AtriumPlan] = {}
        self._passive: set = set()
        self.free_fn = None  # () -> free pages of the engine's pool, for a rank nobody calls note_free on
        self._t_admit: Dict[str, float] = {}
        self._planned_n: Dict[str, int] = {}  # rid -> stages that will report LANDED for its plan
        self._open: Dict[str, list] = {}  # stage 0: rid -> [its plan] until the scheduler takes it or a void does
        self._taken: Dict[str, AtriumPlan] = {}  # scheduler thread: the exact plan returned by an earlier take
        self._relayed: set = set()  # scheduler thread: plans stage 0's lookup handed on (each stage reports them)
        if self.stage:
            self.exec_take = self._take_attached
        #: ATRIUM_SGL_P_STAGED_ADMIT (stage 0 of a prefill server): its ADMITs say "staged", and the requests so
        #: admitted that no batch took yet (scheduler thread) each get an ACTIVE when one does (``exec_active``)
        self.staged = (self.role == "ctx" and self.stage == 0 and not self.caps.head_slices
                       and PrefillSettings.read("staged_admit"))
        self._waiting: set = set()
        #: ATRIUM_SGL_P_GRANT_AT_PICK (a whole-head prefill rank without a window group or owner boot):
        #: it declares admit_at_pick and, once READY says so (``at_pick``), stage 0 sends a probe at a request's
        #: arrival (its ADVICE holds nothing) and the request's ADMIT when a batch takes it (``exec_pick``,
        #: ``exec_active``); every stage reads what its own PLAN grants (``wait_pick``, the load thread), including
        #: its epochs and hold slots (the landing thread's per-request ReadChecks on an exporting pipeline stage)
        self.grant_at_pick = (self.role == "ctx" and not self.caps.head_slices and not cfg.groups
                              and not cfg.owner_boot and PrefillSettings.read("grant_at_pick"))
        self.at_pick = False
        #: ATRIUM_SGL_HIT_PREFIX: a whole-head prefill rank frees a request's hit pages after its forward; a decode rank
        #: declares it once SGLang took its lander (genland.attach, before the first hello), which then runs here
        self.hit_prefix = (self.role == "ctx" and not self.caps.head_slices and not cfg.groups
                           and RankSettings.read("hit_prefix"))
        self.release_at_prefill = self.tier_repark = False  # (READY's words: freed hit pages, tier hits reparked)
        #: ATRIUM_SGL_READ_AT_PICK (the service's read_at_pick): host-slot generations (slotgens.py) written by a decode
        #: rank of its own location, checked by a native-posting prefill admitting at its pick (EARLY: chain tier only)
        self.slot_gens = RankSettings.read("read_at_pick") and ((self.role == "gen" and not self.caps.gen_instance)
            or (self.grant_at_pick and PrefillSettings.read("native_post")
                and (not PrefillSettings.read("grant_early") or C.chain_tier(self.caps))))
        self.lander = None
        self._advice: Dict[str, int] = {}  # stage 0: request -> its ADVICE's q (> 0), until it ends (pool thread)
        self._probed: Dict[str, list] = {}  # stage 0: request -> its probe's chain keys, until its ADMIT at its pick
        self._pick_cv = threading.Condition()  # the pool and load threads (the scheduler thread at a reset only)
        self._pick_plans: Dict[str, Optional[AtriumPlan]] = {}  # request -> its PLAN at its pick, until a load takes it
        self._pick_refs: set = set()  # requests picked here whose PLAN no load took yet (the scheduler thread adds)
        #: requests whose PLAN at the pick is not read here once it comes: True to report it unread, False to drop it
        self._pick_gone: collections.OrderedDict = collections.OrderedDict()
        #: ATRIUM_SGL_P_NATIVE_POST: request -> what its PLAN at the pick is handed to as it comes (``hand_pick``)
        self._pick_hands: Dict[str, Callable] = {}
        self._pick_lat: List[float] = []  # ADMIT at the pick sent -> its PLAN received (s)
        self._init_advised()  # read_at_pick (rankpick.PickCalls)
        if C.chain_tier(self.caps) and self.grant_at_pick:
            from .tierplans import TierPlans  # (the chain tier at the pick; before EARLY wraps _plan_of)

            TierPlans.install(self, early=self.stage > 0 and PrefillSettings.read("grant_early"))
        self._release_at = 0.0  # a degraded decode rank: when it frees what it held (degrade_grace_s)
        self._alias: Dict[str, str] = {}  # this server's rid -> the request's id at the service (scheduler thread)
        #: ATRIUM_SGL_P_LAND_THREAD (pool thread): id (the service's, and this server's) -> (both ids, events) of a
        #: request whose LANDED the landing thread still owes; its events queued meanwhile go once that came (the
        #: service sees them in the order the scheduler thread reported them before)
        self._land_held: Dict[str, tuple] = {}
        self._sent: Dict[str, tuple] = {}  # rid -> (ADMIT sent at, prompt tokens): pool thread
        self._plan_lat: List[float] = []  # ADMIT sent -> PLAN received (s)
        #: scheduler-thread hook cost of this process: () -> {hook: (calls, ns)} (decode / prefill set it)
        self.hook_stats = None
        self.load_stats = None  # prefill: () -> load failure/wait counts, sampled only for a stats line
        self.loop_stats = None  # decode: () -> the scheduler loop's timed sections, as stats-line text
        self.keeper_stats = None  # decode: () -> the keeper's counters
        self.gather_stats = None  # decode: () -> the mover's page gather counters or None (the connector sets it)
        # gen state
        self._gen: Dict[str, GenRequest] = {}
        self._adopted: Dict[tuple, tuple] = {}  # (rid, row) -> its claim's hold slot, until the keeper's hold takes it
        #: claim id -> its hold slot (slot, value) while the claim owns it: the one thread that pops it ends the hold or
        #: hands it to the keeper's hold (a dict pop is atomic under the GIL), so each slot has one owner at a time
        self._holds: Dict[int, tuple] = {}
        # every landing's state by its claim id, until settled: an ACK names the landing, not the rid (#70)
        self._claims: Dict[int, GenRequest] = {}
        self._claim_seq = 0
        self.claim_ids = False  # (the service's READY says claim_id: rankmsgs._m_ready)
        # per page, the claim id of the claim sent and not settled yet that names it, 0 if none (pool thread only):
        # what a drop order must be checked against, and whose landing a pin keeps
        self._live = np.zeros(int(cfg.num_pages) + 2, np.int64)
        self._pinned: Dict[int, list] = {}  # ORDERS pin id -> the landings it pinned (pool thread only)
        #: degraded: (rid, row) -> the pages of each landing a pin held at the degrade, kept until the grace ends
        #: (release_all), as the holds are: a read under that pin may still run (exec_pinned, exec_adopt)
        self._pin_grace: Dict[tuple, np.ndarray] = {}
        self._free_pages = int(cfg.num_pages)  # (until the engine reports: its pool is free at start)
        #: hit-prefix landings: the free pages under which a running demotion does not stop for a landing (READY
        #: gen_low of the pool) and the shared pacer's hold, set on the scheduler thread as the free pages cross them
        self._low_pages, self._pacer_hold, self._pacer_held = 0.0, None, False
        self._window_pages = int(cfg.groups[1]["num_slots"]) if cfg.groups else 0  # (grouped: the window band's)
        self._shortfall = 0
        self._moved_holds = []  # (read_at_pick: holds_moved, for the next FREE)
        self._tokens = 0
        # service state
        self.ready = False
        self.degraded = False
        self.refused = False  # the service refused this rank's layout: it stays out
        self.loc = None
        self.locs: Dict[int, dict] = {}
        self.host_locs: Dict[int, int] = {}
        self._last_rx = clock()
        self._last_hello = 0.0
        # while degraded: a ping that lists the moves still running (CLOCK "keep") every _keep_every s, from the
        # degrade on; a quarter of the service's move_stale_s (READY), the re-hello period at most
        self._keep_every = cfg.rehello_s
        self._last_keep = 0.0
        self._last_ping = clock()
        self._last_free = 0.0
        self._last_stats = clock()
        # The moves this rank runs survive its degrade (protocol CAP_MOVES_SURVIVE): each is reported as the process
        # that received it (its boot). A move in flight at a degrade, or reported hung, ends with DONE "ended" once its
        # transfers did. Every terminal DONE of a move (ok, failed or ended) is kept until a service that knows this
        # process is known to have read it (the answer to a later ping), and said again after every new READY until
        # then, as "ended" with that boot (a service that lost the process had given the move up for its source and
        # kept its destination). Every hello after a degrade lists the moves whose transfers still run ("carrying").
        # Each move's transfers are the mover's under a token of this process (_token), not the move id: a service
        # that starts again numbers its moves from 1 again, while transfers ordered by the one before may still run.
        self._moves: Dict[int, tuple] = {}  # token -> (move id, boot of the process that received it): in flight
        self._hung_moves: Dict[int, tuple] = {}  # token -> (move id, boot): reported DONE hung, transfers still run
        self._carried: Dict[int, tuple] = {}  # token -> (move id, boot): in flight when the rank degraded
        self._ended: Dict[int, tuple] = {}  # token -> (move id, boot, when said): terminal DONE not known to be read
        self._move_dst, self._moving, self._src_gens = {}, {}, {}  # token -> its arena; its pages moving; (pages, tokens)
        self.dst_bytes: Dict[int, int] = collections.defaultdict(int)  # arena -> bytes this rank copied into it
        self._nic_said = None
        self.counters = collections.Counter()
        self._lat: List[float] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._pool_failed = False
        if self.grant_at_pick and PrefillSettings.read("native_post") and PrefillSettings.read("grant_trace"):
            from .granttrace import install_rank

            install_rank(self)

    @property
    def group(self) -> bool:
        """A pipeline stage of a prefill server of several stages: a member of the directory's group."""
        return self.role == "ctx" and self.caps.group

    @property
    def follower(self) -> bool:
        """A member other than the leader of an attention-TP decode instance: the leader claims, ends and reports the
        free pages of the instance's one whole KV (only its CLAIM, GEN_DONE and FREE count)."""
        return self.caps.gen_instance and self.stage != 0

    # ================================================================== scheduler thread (O(1))
    def exec_admit(self, rid: str, token_ids, prompt_len: int, ref: Optional[str] = None, salt=None) -> None:
        """``ref``: the id the prefill and decode sides share for the request (``request_ref``); later calls name it
        by ``rid``. ``salt``: its ``cache_salt`` (its blocks' keys are its salt's: ``rankstate.reuse_salt``)."""
        if ref is not None and ref != rid:
            self._alias[rid] = ref
            rid = ref
        self._taken.pop(rid, None)
        if self.degraded or not self.ready:
            self._state[rid] = MISS
            return
        self._state[rid] = PENDING
        self._t_admit[rid] = self._clock()
        pick = self.at_pick
        if pick and self.rank_ready is not None:
            self.rank_ready.admit(rid)
        if self.staged or pick:
            self._waiting.add(rid)
        ids = np.array(token_ids[:prompt_len], dtype=np.int64, copy=True)
        self._inq.append(("admit", rid, ids, int(prompt_len), salt, True) if pick else
                         ("admit", rid, ids, int(prompt_len), salt))
        if self.ch is not None:
            self.ch.wake()

    def exec_active(self, rid: str) -> None:
        """Stage 0, a batch took ``rid``: once, ACTIVE for a request admitted "staged", the ADMIT at its pick of
        nothing for a request probed at its arrival that ``exec_pick`` did not admit."""
        rid = self._alias.get(rid, rid)
        if rid in self._waiting:
            self._waiting.discard(rid)
            self._advice.pop(rid, None)  # (a later lookup of it, re-queued, reads nothing: a miss)
            self._inq.append(("active", rid))

    def exec_plan_state(self, rid: str) -> int:
        rid = self._alias.get(rid, rid)
        s = self._state.get(rid, UNKNOWN)
        if s == PENDING:
            t0 = self._t_admit.get(rid)
            if t0 is not None and self._clock() - t0 > self.cfg.admit_timeout_s:
                self._state[rid] = MISS
                self._inq.append(("gave_up", rid))
                return MISS
        return s

    def exec_plan(self, rid: str) -> Optional[AtriumPlan]:
        """Stage 0's lookup: the plan, which goes to every stage from here on (each one reports it, after its read or
        at its release). None: no plan (a miss, or voided since)."""
        rid = self._alias.get(rid, rid)
        plan = self._plans.get(rid) if self._state.get(rid) == READY else None
        if plan is not None:
            self._relayed.add(rid)
        return plan

    def exec_ref(self, rid: str) -> str:
        """The request's id at the service."""
        return self._alias.get(rid, rid)

    def exec_peek_plan(self, rid: str) -> Optional[AtriumPlan]:
        """Read the current plan for ranking without handing its release obligation to other stages."""
        ref = self._alias.get(rid, rid)
        return self._plans.get(ref) if self._state.get(ref) == READY else None

    def exec_take(self, rid: str) -> Optional[AtriumPlan]:
        """Stage 0, when the scheduler queues the read: the plan as it is now, taken from here on (a void or a new
        source that comes later does not apply). None: it was voided since the lookup."""
        rid = self._alias.get(rid, rid)
        if self._state.get(rid) != READY:
            return None
        try:
            plan = self._open[rid].pop()
        except (KeyError, IndexError):
            return self._taken.get(rid)  # repeat the first take, or None if a void took the cell
        self._taken[rid] = plan
        return plan

    def _take_attached(self, rid: str) -> Optional[AtriumPlan]:
        """A follower reads the plan stage zero handed on."""
        rid = self._alias.get(rid, rid)
        return self._plans.get(rid) if self._state.get(rid) == READY else None

    def exec_attach_plan(self, rid: str, plan: Optional[AtriumPlan]) -> None:
        if plan is None or plan.resume_pages <= 0 or self.degraded:
            self._state[rid] = MISS
            return
        if plan.ref and plan.ref != rid:
            self._alias[rid] = plan.ref
            rid = plan.ref
        self._plans[rid] = plan
        self._state[rid] = READY

    def exec_landed(self, rid: str, ok: bool, why=None) -> None:
        rid = self._alias.pop(rid, rid) if self.stage else self._alias.get(rid, rid)
        self._inq.append(("landed", rid, bool(ok)) if why is None else ("landed", rid, bool(ok), why))

    def exec_landing(self, rid: str) -> str:
        """Scheduler thread, at the start of the load of ``rid`` (ATRIUM_SGL_P_LAND_THREAD): its LANDED comes later
        from the load's completion thread (``exec_landed_ref``), under the id returned here (the alias resolved now,
        as ``exec_landed`` resolves it); the pool thread holds this request's later events until it came."""
        ref = self._alias.pop(rid, rid) if self.stage else self._alias.get(rid, rid)
        self._inq.append(("landing", ref, rid))
        return ref

    def exec_landed_ref(self, ref: str, ok: bool, why=None) -> None:
        """Any thread: ``exec_landed`` of a request whose id ``exec_landing`` resolved."""
        self._inq.append(("landed", ref, bool(ok)) if why is None else ("landed", ref, bool(ok), why))

    def exec_prefill_end(self, rid: str, n_tokens: int, released: int = 0) -> None:
        """``released``: the hit prefix SGLang freed after the forward, in tokens (release_at_prefill)."""
        epoch = None if self.epoch is None else self.epoch.report()
        event = ("prefill", self._alias.get(rid, rid), int(n_tokens), epoch)
        self._inq.append((*event, int(released)) if released else event)

    def exec_ctx_free(self, rid: str) -> None:
        rid = self._alias.pop(rid, rid)
        if (tracker := self.rank_ready) is not None:
            tracker.forget(rid)
        relayed = rid in self._relayed
        self._relayed.discard(rid)
        self._taken.pop(rid, None)
        self._inq.append(("ctx_free", rid, relayed))

    def exec_release(self, rid: str, ref: Optional[str] = None) -> None:
        """A prefill stage: the request is released here. Stage 0: ``exec_ctx_free``. Stages 1..: what was attached
        for it goes; a plan this stage never read is reported as done with (every stage reports once per plan: after
        its read, or here), so the lease ends when the last stage lets the request go, not when it ends on decode.
        ``ref``: its id at the service (``request_ref``), for a request never picked here."""
        if self.stage == 0:
            self.exec_ctx_free(rid)
        else:
            self._inq.append(("release", self._alias.pop(rid, ref or rid)))

    def exec_received(self, rid: str, token_ids, pages, prompt_len: int, row: Optional[int] = None, adopted=None, lent=None):
        self._claim_seq += 1  # (first: every TP member numbers the same landings alike)
        boot = self.boot  # (before the check: a degrade sets degraded, then boot, then clears the claims)
        if self.degraded or not self.ready:
            return
        k = min(P.claim_blocks(int(prompt_len), self.cfg.tpb), len(pages))
        pg = np.array(pages[:k], dtype=np.int64, copy=True)
        g = GenRequest(pg, k)
        g.cid, g.rid, g.row, g.adopted, g.lent, g.since = self._claim_seq, rid, row, adopted, lent, self._tokens
        event = ("claim", rid, pg, g)
        if self.epoch is not None:
            hold = self.epoch.take(g.written())  # (with page words: the pages it wrote take its token first)
            if hold is None:  # (cannot happen: one slot per page of the pool, exportepoch.ExportEpoch)
                self.counters["hold_slots_exhausted"] += 1
                return
            self._holds[g.cid] = hold
            event = (*event, self.epoch.report(), hold, self.epoch.words_of(g))
        self._gen[rid] = g
        self._claims[g.cid] = g
        if self.boot is not boot:  # (a degrade ran since the check, its clears perhaps before these: the claim ends
            # as its others did, the word moved; a degrade that sets boot after this read clears it)
            self._forget_landing(g)
            self.end_hold(g, "degrade", False)
            return
        self._inq.append(event)

    def exec_adopt(self, rid: str, token_ids, pages, row: Optional[int] = None) -> Optional[np.ndarray]:
        g = self.adopted_claim = self._landing(rid, row)  # (the keeper's hold of the pages it returns names it)
        if g is None or self.degraded or g.k == 0:
            kept = self._pin_grace.pop((rid, row), None) if self.degraded else None
            # (held until the grace's release_all: a pinned read may still run. Its own pages only: an adopt that
            # crossed the degrade leaves a stale entry)
            if kept is not None:
                return pages[np.isin(pages, kept)]
            if g is not None:
                self._forget_landing(g)
                self.end_hold(g, "drop", sched=True)
                self._inq.append(("gen_abandon", rid))
            return None
        tr = g.tracked  # (paired orders: the mask, then cut, against _untrack's cut, then mask. Changing either: check)
        held = g.mine(tr)
        g.full = tr is None
        g.held = held
        hold = self._holds.pop(g.cid, None)  # (before GEN_DONE: the keeper's hold takes it unless an end took it)
        if hold is not None:
            if g.cut:  # (read after the mask: pages it returns now may be read under a grant; the slot moves first)
                # (last: the generation the service labelled them with, until a report names the move)
                hold = (hold[0], self.epoch.holds.invalidate(hold[0], "drop"), hold[1])
                self._inq.append(("hold_moved", "drop"))
                if self.slot_gens and len(held):  # (read_at_pick: the blocks it keeps are relabelled, holds_moved)
                    self._inq.append(("holds_moved", [[hold[0], hold[2], hold[1]]]))
                    hold = hold[:2]
            self._adopted[(rid, row)] = hold
        self._inq.append(("gen_done", rid, g))
        return held

    def _landing(self, rid: str, row: Optional[int]):
        """The landing of ``rid`` a native request ends: the one received on its row and not adopted yet (another
        native request of the same rid is another landing, #70). Without a row: the rid's latest."""
        g = self._gen.get(rid)
        if row is None or (g is not None and g.row == row and g.held is None):
            return g
        # (a snapshot: the pool thread settles and degrades claims meanwhile)
        return next((x for x in list(self._claims.values()) if x.rid == rid and x.row == row and x.held is None), None)

    def _forget_landing(self, g) -> None:
        if self._gen.get(g.rid) is g:
            del self._gen[g.rid]
        self._claims.pop(g.cid, None)

    def exec_abandon(self, rid: str, row: Optional[int] = None) -> None:
        """Decode: a request whose KV landed was released natively (aborted, retracted): its claimed pages are gone."""
        g = self._landing(rid, row)
        if g is not None:
            self._forget_landing(g)
        if g is not None and g.cid in self._holds:
            # (its slot moves before the native free: a read granted on its pages fails its check. Paired orders: the
            # mask, then cut, against _untrack's cut, then mask, so one of the two reads sees a cut. Changing either
            # side: check the other)
            tr = g.tracked
            self.end_hold(g, "retract", bool(g.pages.size and (tr is None or tr.any())) or g.cut, sched=True)
        if g is not None and not self.degraded:
            self._inq.append(("gen_lost", rid, g.pages if g.lent is None else g.mine(), g))

    def exec_pinned(self, rid: str, row: Optional[int] = None) -> bool:
        """Decode, before SGLang frees a received request's pages on its own (a retract): True when a plan reads them
        under a pin (ORDERS pin): the keeper then keeps them as a finished request's. ``freeing`` is set before the
        pins are read and a pin sets its count before it reads ``freeing`` (_m_orders): one sees the other."""
        g = self._landing(rid, row)
        if g is None:  # (degraded: a landing a pin held at the degrade keeps its pages until the grace ends)
            kept = (rid, row) in self._pin_grace
            self.counters["pin_kept"] += kept
            return kept
        g.freeing = True
        if g.pins:
            self.counters["pin_kept"] += 1
        return g.pins > 0

    def end_hold(self, g, why: str, invalidate: bool = True, sched: bool = False) -> None:
        """A claim's hold slot goes back, by the thread that pops it from ``_holds`` (none left once exec_adopt
        handed it to the keeper's hold). ``invalidate``: its pages may be read under a grant; the slot moves first
        (exportepoch.HoldGens), never the word. ``sched``: the scheduler thread, whose moves the pool thread counts."""
        hold = self._holds.pop(g.cid, None)
        if hold is None:
            return
        if invalidate:
            self.epoch.holds.invalidate(hold[0], why)
            if sched:
                self._inq.append(("hold_moved", why))
            else:
                self.counters["hold_invalidated_" + why] += 1
        self.epoch.put(hold[0], g.mine(), why)  # (with page words: they go to 0 first)

    def adopt_hold(self, rid: str, row: Optional[int] = None):
        """The keeper's hold of ``rid`` takes over its claim's slot (None without export epochs); same thread as
        ``exec_adopt``, right after it."""
        return self._adopted.pop((rid, row), None)

    def exec_deficit(self, pages: int) -> None:
        self._shortfall = max(self._shortfall, int(pages))
        self._inq.append(("deficit",))

    def note_free(self, free_pages: int) -> None:
        self._free_pages = int(free_pages)
        if self._pacer_hold is not None and (self._free_pages < self._low_pages) != self._pacer_held:
            self._pacer_held = not self._pacer_held
            self._pacer_hold(self._pacer_held)

    def note_window_free(self, free_pages: int) -> None:
        """Grouped: the window band's free pages (the keeper's report, beside ``note_free``'s full-attention ones)."""
        self._window_pages = int(free_pages)

    def exec_round(self) -> list:
        if self._pool_failed and self._release_at and self._clock() >= self._release_at:
            self._release_at = 0.0
            self.release_all()
        if not self._orders:
            return []
        out = []
        while self._orders:
            out.append(self._orders.popleft())
        return out

    def holds_moved(self, moved: list) -> None:
        """read_at_pick: [slot, old, new] of holds moved that keep pages (scheduler thread); the next FREE carries
        them, and the service relabels what they keep (epochs._relabel_holds)."""
        self._inq.append(("holds_moved", moved))

    def drop_done(self, token: int, freed: int) -> None:
        self._inq.append(("drop_done", int(token), int(freed)))

    def release_all(self) -> None:
        self._pin_grace = {}  # (before the order: an adopt that took its pages from it is held when the order runs)
        self._orders.append(DropOrder(None, "*", self._token(), invalidate_export=True))

    def invalidate_exports(self) -> None:
        """Before an unprotected allocator return; the native store completes before this call returns."""
        if self.epoch is not None:
            self.epoch.bump()

    def _epoch_advanced(self) -> None:
        self._inq.append(("epoch",))

    def write_sources_version(self):
        """Changes to matching movers or their registered source counts, including retired movers."""
        return tuple((id(m), m._source_version) for m in tuple(self.epoch.movers)
                     if self.mover is not None and m.bufs == self.mover.bufs)

    def write_sources(self, pages: np.ndarray) -> np.ndarray:
        """The pages still used by demotions, including movers retained across a logical rebuild."""
        busy = np.zeros(len(pages), bool)
        if self.mover is not None:
            for mover in tuple(self.epoch.movers):
                if mover.bufs == self.mover.bufs:
                    busy |= mover.write_sources(pages)
        return busy

    def say(self, text: str, prefix: bool = True) -> None:
        line = f"{LOG} {self.cfg.name} {text}" if prefix else text
        print(line, flush=True)
        if self.cfg.log_path:
            try:
                with open(self.cfg.log_path, "a") as f:
                    f.write(f"{time.strftime('%FT%T')} {line}\n")
            except OSError:
                pass

    # ================================================================== pool thread
    def start(self) -> None:
        if self.cfg.switch_interval_us > 0:
            sys.setswitchinterval(self.cfg.switch_interval_us * 1e-6)
        self._thread = device_thread(self.run, self.cfg.device, f"atrium-{self.cfg.name}")
        self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop.set()
        if self.ch is not None:
            try:
                self.ch.send({"t": P.BYE})
            except Exception:
                pass
            self.ch.wake()
        if self._thread is not None:
            self._thread.join(timeout_s)

    def run(self) -> None:
        try:
            self.ch = self._make_channel()
            self.hello()
            while not self._stop.is_set():
                busy = self._inq or self._moves or self._carried or self.lander is not None and self.lander.busy
                self.pump(0.02 if not busy else 0.002)
        except Exception as e:  # the engine keeps serving without atrium
            self.say(f"pool thread died: {type(e).__name__}: {e}")
            self._degrade("pool thread died")
            self._pool_failed = True  # No pump can resume after the scheduler takes over the grace.
            raise
        finally:
            if self.lander is not None:
                self.lander.abandon()

    def hello_msg(self) -> dict:
        """The hello (protocol HELLO): its pool as one layer group of whole pages of its own bytes, its KV buffers by
        key, the engine facts and the record of its server (``caps``); a pipeline stage also its group and the whole
        block's bytes; the mover's ``nic``, ``export`` and ``arena`` (a decode rank's, with its regions); after a
        degrade, ``carrying``: the moves whose transfers still run (``carrying()``)."""
        c = self.cfg
        groups = [dict(g) for g in c.groups] if c.groups else [
            {"lg": 0, "window": None, "page_bytes": int(c.page_bytes), "num_slots": int(c.num_pages),
             "tpb": int(c.tpb), "pools": []}]
        if getattr(self, "tier_common_pages", 0):  # (the chain tier: pages kept out at boot are no capacity)
            groups[0]["num_slots"] = self.tier_common_pages
        msg = {"t": P.HELLO, "name": c.name, "role": c.role, "host": c.host, "device": c.device, "rank": c.rank,
               "fingerprint": c.fingerprint, "boot": self.boot, "groups": groups,
               "pool_capacity": {str(g["lg"]): int(g["page_bytes"]) * int(g["num_slots"]) for g in groups},
               "capabilities": C.hello_capabilities(
                   self.caps, export_epoch=self.epoch is not None, owner_boot=c.owner_boot,
                   grouped=bool(c.groups), ascending=PrefillSettings.read("ascending_slots"),
                   at_pick=self.grant_at_pick, tier=self.tier_in is not None, tier_fetch=self.tier_fetch,
                   tier_grant=self.tier_in is not None and PrefillSettings.read("tier_grant"),
                   tier_chain=self.tier_in is not None and PrefillSettings.read("tier_chain"),
                   hit_prefix=self.hit_prefix, slot_gens=self.slot_gens, d_yield=self.yields is not None),
               "export": None, "nic": None, "arena": None}
        if self.yields is not None:
            msg["capabilities"] |= {P.CAP_D_YIELD: True, **({P.CAP_D_YIELD_READ_END: True} if self.yields.read_end else {})}
        if c.token is not None:
            msg["token"] = c.token
        if c.layouts:
            msg["layout"] = dict(c.layouts)
        if c.kv_bufs:
            msg["kv_bufs"] = dict(c.kv_bufs)
        if self.group or self.caps.gen_instance:
            msg["instance"] = {"name": c.group_name, "member": int(c.stage), "members": int(c.nstages)}
            msg["kv_logical"] = {str(lg): int(b) for lg, b in c.logical.items()} if c.groups else {"0": c.block_bytes}
        if self.mover is not None:
            msg.update(self.mover.desc())  # nic (NIXL metadata), export (pool buffers by key), arena
        if self.counters["degraded"]:  # (after a degrade, every hello: the moves the processes it was still run)
            msg["carrying"] = self.carrying()
        msg.update(c.hello_settings())  # (the connector's ranks: the settings in effect, which --profile compares)
        return msg

    def hello(self) -> None:
        if self.epoch is not None and self.counters["hello"]:
            self.invalidate_exports()
        self._last_hello = self._clock()
        self.ch.send(self.hello_msg())
        self.counters["hello"] += 1

    def pump(self, timeout_s: float) -> None:
        """One round: queued engine events, service messages, mover completions, periodic reports."""
        n = len(self._inq)
        for _ in range(n):
            self._do(self._inq.popleft())
        if self.lander is not None and self.lander.busy:
            self.lander.step()
        msgs = self.ch.poll(timeout_s if not self._inq else 0.0)
        if self.ch.broken:
            msgs = self._broken()
        for m in msgs:
            self._last_rx = self._clock()
            self._on_msg(m)
        if self.mover is not None:
            for tok, ok, nbytes, t0, t1 in self.mover.poll():
                self._move_done(tok, ok, nbytes, t0, t1)
        t = self._clock()
        if self.ready and not self.degraded and t - self._last_rx > self.cfg.service_timeout_s:
            self._degrade("service silent")
            # (a service that is alive after all gives this rank up now: until the hello, which comes after the pages
            # are let go, it went on planning reads of them)
            self.ch.send({"t": P.BYE})
        if self._release_at and t >= self._release_at:
            self._release_at = 0.0
            self.release_all()
        if self.degraded and t - self._last_hello > self.cfg.rehello_s:
            if self._own_copies_done():
                self.hello()
            else:
                self._last_hello = t  # (stays degraded: tried again after rehello_s)
        if self.degraded and t - self._last_keep >= self._keep_every:
            self._keep_carried(t)
        if not (self.degraded or self.refused) and t - self._last_ping > self.cfg.ping_s:
            self._last_ping = t
            # "joined": this rank believes the directory knows it; a service that does not answers RESET
            self.ch.send({"t": P.CLOCK, "c0": t, "joined": self.ready})
        if self.ready and not self.degraded and (self.role == "gen" or self.free_fn is not None) and (
                self.stage == 0 or self.epoch is not None):
            if t - self._last_free > self.cfg.free_every_s:
                self._send_free()
        if t - self._last_stats > self.cfg.stats_every_s:
            self._last_stats = t
            self.say(self.stats_line(), prefix=False)
            self._nic_line()

    # ------------------------------------------------------------------ reports / failover
    def _send_free(self) -> None:
        """FREE, in whole-block bytes (a pipeline stage's pages are the whole block's slots: only stage 0 reports)."""
        if self.free_fn is not None:  # (a prefill stage: its allocator's free pages, read here, on the pool thread)
            self._free_pages = int(self.free_fn())
        free = float(self._free_pages) * self.cfg.block_bytes
        msg = {"t": P.FREE, "free": {"0": free}}
        if self.cfg.groups:  # (each group's free pages from its own band, in that group's whole-block bytes)
            msg["free"]["1"] = float(self._window_pages) * self.cfg.logical[1]
        if self.epoch is not None:
            msg["read_epoch"] = self.epoch.report()
        if getattr(self, "tier_taken", None) is not None:  # (a chain leader: the last pull it took before these pages)
            msg["tier_taken"] = self.tier_taken
        if self._shortfall:
            msg["shortfall"] = float(self._shortfall) * self.cfg.block_bytes + free
            self._shortfall = 0
            self.counters["shortfalls"] += 1
        if self._moved_holds:
            msg["holds"], self._moved_holds = self._moved_holds, []
        self.ch.send(msg)
        self._last_free = self._clock()

    def _own_copies_done(self) -> bool:
        """Before a degraded rank says hello again: has every demotion into its own arena completed? The service
        starts that arena afresh at the hello (it cannot keep a destination there for a move this rank carries), so a
        copy still landing there would write slots it may hand out again. They are local copy-engine jobs: waited for
        OWN_COPY_WAIT_S at most per try, and their reports taken now, so that they are settled as usual (DONE with
        the receiving boot), not carried. One that has not completed keeps the rank degraded until a later try."""
        done = getattr(self.mover, "own_copies_done", None)
        if done is None:
            return True
        if not done(OWN_COPY_WAIT_S):
            self.counters["hello_held_own_copies"] += 1
            if self.counters["hello_held_own_copies"] <= 5:
                self.say("hello held: a copy into this rank's own arena has not completed")
            return False
        for tok, ok, nbytes, t0, t1 in self.mover.poll():
            self._move_done(tok, ok, nbytes, t0, t1)
        return True

    def _keep_carried(self, t: float) -> None:
        """While degraded, from the degrade until the hello (whatever holds it: the grace, the re-hello period, a copy
        into its own arena): a ping that lists the moves whose transfers still run (CLOCK "keep"), so that a service
        that lost this rank's earlier process keeps their destinations past move_stale_s until the hello lists them in
        "carrying" (CAP_MOVES_SURVIVE)."""
        self._last_keep = t
        keep = self.carrying()
        if keep:
            self.ch.send({"t": P.CLOCK, "c0": t, "keep": keep})
            self.counters["keep_pings"] += 1

    def _broken(self) -> list:
        """The connection to the service broke (service/client.py, #64): a report written to the old connection may be
        lost while later frames arrive, so the service's view of this rank is not its own any more. Handled as
        silence: degrade and BYE (the service drops this rank's state); before READY, say hello again. Nothing the
        poll read is used."""
        self.counters["channel_breaks"] += 1
        self.ch.mend()  # (a new socket first: the service drops what the old one's connection still delivers)
        if self.ready and not self.degraded:
            self._degrade("the connection to the service broke")
            self.ch.send({"t": P.BYE})
        elif not self.degraded:
            self.hello()
        return []

    def _degrade(self, why: str) -> None:
        if self.degraded:
            return
        if self.epoch is not None:
            self.invalidate_exports()
        if self.role == "gen":  # (before degraded is set: a scheduler thread that reads it finds them, exec_adopt)
            self._pin_grace = {(g.rid, g.row): g.pages for gs in self._pinned.values() for g in gs if g.held is None}
        self.degraded = True
        self.counters["degraded"] += 1
        self._last_keep = float("-inf")  # (its first "keep" goes at the next round)
        self.say(f"DEGRADED ({why}): plain SGLang until the service answers")
        # The logical boot changes, not the physical export identity. Validated readers reject bytes from a source
        # returned after this invalidation; local demotions still own their sources until they complete.
        self.boot = f"{os.getpid()}-{int(time.time() * 1e3)}-{self.counters['degraded']}"
        self._last_hello = self._clock()
        for rid in list(self._state):
            self._state[rid] = MISS
        self._plans.clear()
        self._open.clear()
        if self.grant_at_pick:  # (a pick looked up before sends no ADMIT; a load waiting for its PLAN reads nothing)
            self._advice.clear()
            self._probed.clear()
            with self._pick_cv:
                self._pick_plans.clear()
                self._pick_gone.clear()
                self._pick_hands.clear()
                self._pick_refs.clear()
                self._pick_cv.notify_all()
            self._advised.clear()
            self._advised_read.clear()
        if self.role == "gen":
            self._gen.clear()
            self._claims.clear()
            # (every claim's slot goes back unmoved, the word moved: from _holds, which also has a claim received
            # while this ran and not yet in _gen; one received after finds it degraded or ends its own hold)
            for cid in list(self._holds):
                hold = self._holds.pop(cid, None)
                if hold is not None:
                    self.epoch.holds.put(hold[0])
            self._pinned.clear()  # (the landings they held stay in _pin_grace until the grace ends)
            self._live[:] = 0
            if self.cfg.degrade_grace_s > 0:  # (a prefill server may be reading these pages: they go later)
                self._release_at = self._clock() + self.cfg.degrade_grace_s
                self._last_hello = self._release_at
            else:
                self.release_all()
        # every move in flight, hung or not, is kept as the process that received it: its destination stays reserved
        # in the service (another process's arena) until it hears the transfers ended (CAP_MOVES_SURVIVE)
        self._carried.update(self._moves)
        self.counters["moves_carried"] += len(self._moves)
        self._moves.clear()

    def _token(self) -> int:
        self._tokens += 1
        return self._tokens
