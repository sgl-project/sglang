# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The prefill side (one pipeline stage of a prefill server): atrium's plan executed through SGLang's layer-wise cache
linker.

Stage 0 asks the service at arrival (``prefill.py``); its admission gate and lookup verdicts ride the request
stream to stages 1..n-1 (``ppfwd.PPRelay``), so every stage takes the same decisions in the same order and builds the
same batch. Each stage reads only its own buffers of the planned prefix pages into the pages SGLang gave the request:
``load`` copies the page ids to the host without a sync, the load thread waits for them and posts the batch's reads
layer by layer into its ``NotifyGroup`` (``mover.load_batch``: a layer is sealed once its reads are out, and reports
when they land, while the next layers are still being posted); the forward waits per layer on the GPU
(``NotifyGroup.wait_layer``) and so overlaps the posting and the transfers of its later layers.

The scheduler thread blocks in two places only, both bounded: before the GPU wait of a layer until that layer's
reads are posted (nothing a Python thread still has to do may sit behind a GPU wait: a launch that blocks with the
interpreter lock held would freeze the stage), and in ``finish`` (SGLang needs the verdict before it uses the output).
With ATRIUM_SGL_P_LAND_THREAD SGLang calls no ``finish``: a landing thread reports each batch once its group is quiet
(``_land_run``), a failed group's flags wait for its quiet (the forward past its waits shares no page with a read),
and SGLang reads ``load_failed`` per request at the batch's result, before any KV goes to decode.

Accepted owner-bound mappings stay with the group until its final transfer is quiet.
A Python post must never sit behind a GPU wait that holds the interpreter lock.

``LinkerCore`` holds all the logic and imports neither torch nor SGLang (CPU tests drive it directly);
``prefill.make_linker`` wraps it in SGLang's ``UnifiedCacheLinker``, which the connector passes in. ``pageids``
stages page indices from the scheduler stream to the load worker."""

import collections
import dataclasses
import os
import queue
import select
import time
from typing import Callable, Dict, Optional

import numpy as np

from .arenamem import device_thread
from .exportepoch import EpochVerdict
from .layercounter import LayerCounter, _Batch
from .loads import ReadPrepFailure, covered, load_batch
from .loadwatchdog import LoadQuarantine
from .notify import REQ_MOVED
from .ownerboot import bind_plan
from .pageids import BatchCopies, page_ids
from .peerhandles import keep_sources
from .ppfwd import AtPick
from .schedpost import DeferredLogger, PostQueue, flush_logs, unregister_scheduler

log = DeferredLogger("atrium.sglang.p")

PENDING, READY, MISS, UNKNOWN = 0, 1, 2, 3  # SglRank.exec_plan_state
_TIMED_OUT = float("-inf")


@dataclasses.dataclass(frozen=True)
class StageInfo:
    stage: int
    nstages: int
    start_layer: int  # first model layer of this stage's pool
    n_layers: int  # layers in this stage's pool (SGLang waits on pool-local indices 0..n_layers-1)
    page_size: int

    @property
    def layers(self) -> range:
        return range(self.start_layer, self.start_layer + self.n_layers)


def sub_source(src, lo: int, hi: int):
    """The part [lo, hi) (prefix page numbers) of a plan source."""
    pages = src.src_pages[lo - src.a: hi - src.a]
    if dataclasses.is_dataclass(src):
        return dataclasses.replace(src, a=lo, b=hi, src_pages=pages)
    return src._replace(a=lo, b=hi, src_pages=pages)


class LinkerCore:
    """Scheduler lookup is O(1); owner-boot acceptance scans source records and the pages of host sources."""

    def __init__(self, rank, mover, relay, stage: StageInfo, *, make_group: Optional[Callable[[], object]],
                 admit_timeout_s: float = 2.0, current_stream: Optional[Callable[[], int]] = None, fence=None,
                 clock: Callable[[], float] = time.monotonic, start_thread: bool = True,
                 finish_timeout_s: float = 60.0, new_event: Optional[Callable[[], object]] = None,
                 owner_boot: bool = False, gate_wait_s: float = 0.0,
                 may_wait: Callable[[], bool] = lambda: False, groups: Optional[tuple] = None,
                 land_thread: bool = False, wake: Optional[tuple] = None, land_poll_s: float = 1e-3,
                 native_post: bool = False, at_pick: bool = False, grant_wait_ms: float = 25.0, recompute: bool = False,
                 watchdog=None):
        self.rank, self.mover, self.relay, self.stage = rank, mover, relay, stage
        #: ATRIUM_SGL_P_GRANT_AT_PICK (``rank.grant_at_pick``): a request probed at its arrival is looked up by its
        #: ADVICE (nothing held), admitted by stage 0's load; native posting hands each PLAN on from the pool thread
        self.at_pick = at_pick
        #: grouped regions: (FA buffer keys, window buffer keys) of this process; None: every buffer in FA page ids
        self.groups = groups
        self.owner_boot = owner_boot
        self.admit_timeout_s = admit_timeout_s
        # stage 0, off by default: a request checked in the pass it arrived in has its ADMIT out and its plan about a
        # millisecond away; held, it waits a whole pass. When ``may_wait()`` (nothing older is waiting: the pass would
        # go without it) the gate gives the plan up to ``gate_wait_s`` per pass, the interpreter lock released
        self.gate_wait_s, self.may_wait, self.wait_left = gate_wait_s, may_wait, 0.0
        self.clock = clock
        self.fence = fence  # the forward stream when it is not the scheduler's (PP, overlap)
        self.reads = make_group is not None  # without a group factory (no mover) no plan is ever a hit
        capturing = None
        if current_stream is None:
            import torch

            def current_stream():
                return torch.cuda.current_stream().cuda_stream
            capturing = torch.cuda.is_current_stream_capturing
        # notify layer (the mover's: position among this process's layers) of each pool layer; the rest are extra
        try:
            index = [mover.layer_index[layer] for layer in stage.layers]
        except KeyError as e:
            raise ValueError(f"the mover's layout has no buffer of layer {e.args[0]} (stage {stage.stage} holds "
                             f"layers {stage.start_layer}..{stage.start_layer + stage.n_layers - 1})") from None
        extra = sorted(set(range(mover.nlayers)) - set(index))
        self.counter = LayerCounter(stage.n_layers, make_group, current_stream, index, extra, finish_timeout_s,
                                    new_event=new_event)
        if capturing is not None:
            self.counter.capturing = capturing
        #: ATRIUM_SGL_P_NATIVE_POST: the native poster (``nativepost``) posts every load batch from its start, and the
        #: scheduler waits for none of it; ``copies``: the page-id copies of the next batch. It needs the landing thread
        #: (SGLang then calls no ``finish``: nothing waits for a batch's end on the scheduler thread either)
        self.poster, self.copies, self.picks = None, None, None
        if native_post and make_group is not None:
            if not land_thread:
                raise ValueError("ATRIUM_SGL_P_NATIVE_POST needs ATRIUM_SGL_P_LAND_THREAD=1")
            from .nativepost import AtPicks, Poster

            self.poster = Poster(mover, self.counter.order, bind=capturing is not None, grant_wait_ms=grant_wait_ms,
                                 stage=stage.stage, core=self)
            self.counter.native = True  # (native batches: no condition wait or CPU wait on the scheduler)
            self.picks = getattr(self.poster, "pick_class", AtPicks) if at_pick else None  # (no PLAN waited for)
        # stage 0: rid -> first gate check that found its plan pending (-inf once it timed out and was counted)
        self.gate_t: Dict[str, float] = {}
        self.dev_pages: Dict[str, int] = {}  # rid -> pages already on this stage's device at the last match
        self.planned: Dict[str, tuple] = {}  # rid -> (plan, dev_pages, n) from the last lookup with a hit
        self.queued: Dict[str, tuple] = {}  # rid -> (plan, dev_pages, n, ids) for the next batch
        self.used = set()  # stage 0: rids whose plan was loaded once (its lease ends with that load)
        self.batches: Dict[int, list] = {}  # counter index -> rids loading in that batch
        self.stats = collections.Counter()
        # the load thread's (fixed keys: read elsewhere). ids_wait_us: until a batch's page ids are off the device
        # (behind the forwards already launched, with the fence); post_first_us: from then to its first layer's reads
        # out and sealed (what the forward's first wait is for); post_us: to all of them out. Timing on
        # (``new_event``): post_fence_us, from its first request's page ids off the device to its first layer out
        self.lstats = {"read_bytes": 0, "load_thread_errors": 0, "ids_wait_us": 0, "post_first_us": 0, "post_us": 0,
                       "post_fence_us": 0, "reads_ended": 0, "sources_cut": 0, "fatal": 0}
        if land_thread:  # (the landing thread's, fixed keys as well)
            self.lstats.update(land_batches=0, land_batches_failed=0, land_requests_failed=0, land_requests_moved=0)
        if self.poster is not None:  # (from a batch's start to its first layer out; jobs the poster held too long)
            self.lstats.update(start_first_us=0, native_stuck=0)
        if at_pick:  # (pick_wait_us: from the request's page ids off the device to its PLAN; within ids_wait_us)
            self.lstats.update(pick_waits=0, pick_wait_us=0, pick_failed=0)
        self.gstats = {}  # the pool thread's (fixed keys)
        if at_pick and self.poster is not None:  # (nativepost.AtPicks: what the poster did with PLANs after a start)
            self.lstats.update(grants_late=0, grant_expired=0, grant_wait_us=0)
            self.gstats.update(pick_granted=0, pick_short_late=0, pick_too_late=0)
        self.link_ns = self.link_calls = 0  # scheduler-thread time in the linker's load / start
        self.check = None  # ATRIUM_SGL_CHECKSUM: the stage's readcheck.ReadCheck (prefill.py)
        self.q = PostQueue() if self.poster is not None else queue.Queue()
        if self.poster is not None:
            self.poster.log_wake = self.q.wake
        #: the load worker's fatal state (a batch it could not cancel): no load is queued from then on (every request
        #: computes), a batch already queued fails at once, and the log says so
        self.failure: Optional[str] = None
        self.thread = None
        #: ATRIUM_SGL_P_LAND_THREAD: SGLang never calls ``finish``; the landing thread reports each batch once its
        #: group is quiet, and SGLang reads ``load_failed`` per request at its result. Its groups fail per request
        #: (``NotifyGroup`` ``nreq``): a failed read fails its own request only. ``wake``: (fd the thread blocks on,
        #: () -> a byte written to it): the hub's ``quiet_release``; without it the thread polls
        self.land, self.wake, self.land_poll_s = land_thread, wake, land_poll_s
        self.counter.quiet_wait = land_thread and watchdog is None  # (with the watchdog the pages wait instead)
        self.landq: collections.deque = collections.deque()  # batches handed to the load thread, in order
        self.rid_batch: Dict[str, tuple] = {}  # rid -> (the batch that loads it, its index there), until released
        self.fail_seen = set()  # rids whose failed load SGLang was told of
        #: ATRIUM_SGL_P_VOID_RECOMPUTE (with the landing thread): SGLang computes a request whose load failed again
        #: instead of failing it, and calls ``load_requeued``
        self.recompute = recompute
        #: ATRIUM_SGL_P_LOAD_WATCHDOG (``loadwatchdog``): a failed request's pages stay out of reuse until it is quiet
        self.watchdog, self.quarantine = watchdog, None if watchdog is None else LoadQuarantine(self.stats)
        self.land_stop, self.land_thread = False, None
        self.device = getattr(mover, "device", None)  # the rank's CUDA ordinal, current on the load and land threads
        if start_thread:
            self.thread = device_thread(self._run, self.device, "atrium-p-load")
            self.thread.start()
            if self.land:
                self.land_thread = device_thread(self._land_run, self.device, "atrium-p-land")
                self.land_thread.start()

    @property
    def lead(self) -> bool:
        return self.stage.stage == 0

    def _complain(self, key: str, msg: str, *args) -> None:
        """Counted; logged for the first 8 and then every 1024th (a divergence repeats on every pass)."""
        self.stats[key] += 1
        n = self.stats[key]
        if n <= 8 or n % 1024 == 0:
            log.error("ATRIUM_SGL P stage %d: " + msg + " (#%d)", self.stage.stage, *args, n)

    # ---- scheduler thread ----
    def gate(self, rid: str) -> bool:
        """May the scheduler admit ``rid`` in this pass? Stage 0: not while its plan is pending, at most
        admit_timeout_s (then it goes as a miss); the other stages replay stage 0's verdict for the same check."""
        self.stats["gate_checks"] += 1
        if self.lead:
            v = True
            t0 = self.gate_t.get(rid)
            state = self.rank.exec_plan_state(rid)
            if state == PENDING and t0 is None and self.wait_left > 0 and self.may_wait():
                state = self._wait_plan(rid)
            if state == PENDING:
                now = self.clock()
                if t0 is None:
                    t0 = self.gate_t[rid] = now
                v = now - t0 >= self.admit_timeout_s
                if v and t0 != _TIMED_OUT:
                    self.stats["gate_timeouts"] += 1
                    self._gate_waited(now - t0)
                    self.gate_t[rid] = _TIMED_OUT
            elif t0 is not None:
                if t0 != _TIMED_OUT:
                    self._gate_waited(self.clock() - t0)
                del self.gate_t[rid]
            self.relay.put(rid, "g", v)
        else:
            found, v = self.relay.take(rid, "g")
            if not found:
                self._complain("pp_missing_gate", "no stage-0 gate verdict for %s; admitting", rid)
                v = True
        if not v:
            self.stats["gate_held"] += 1
        return v

    def _wait_plan(self, rid: str) -> int:
        """Up to what is left of this pass's ``gate_wait_s`` for ``rid``'s plan (sleeps: the rank's pool thread needs
        the interpreter lock to take the plan in). Returns the plan's state after it."""
        t = time.perf_counter()
        end = t + self.wait_left
        state = PENDING
        while state == PENDING and time.perf_counter() < end:
            time.sleep(2e-4)
            state = self.rank.exec_plan_state(rid)
        dt = time.perf_counter() - t
        self.wait_left -= dt
        self.stats["gate_short_waits"] += 1
        self.stats["gate_short_wait_us"] += int(dt * 1e6)
        self.stats["gate_short_hits"] += state != PENDING
        return state

    def _gate_waited(self, dt: float) -> None:
        """A request the gate held is let through: from its first held check to now."""
        self.stats["gate_wait_us"] += round(dt * 1e6)
        self.stats["gate_waits"] += 1

    def note_match(self, rid: str, device_tokens: int) -> None:
        dev = self.dev_pages[rid] = device_tokens // self.stage.page_size
        self.stats["matches"] += 1
        self.stats["match_dev_pages"] += dev  # pages this server's own tree held (ATRIUM_SGL_P_RETAIN=1; else 0)

    rank_ready = None  # stage zero's optional executor tracker

    def advised_pages(self, q: int, dev: int, tail_pages: int) -> int:
        return max(0, min(q - dev, tail_pages)) if self.reads else 0

    def lookup(self, rid: str, tail_pages: int, window_pages: int = 0) -> int:
        """Restorable pages of the tail after the device prefix (identical on every stage). With ``groups``: q alone,
        when FA, the same-q window snapshot of the last min(``window_pages``, n) pages (what SGLang loads) and the
        device prefix's own window (the rest) cover it."""
        dev = self.dev_pages.pop(rid, 0)
        n, plan = 0, None
        if self.lead:
            probe = self.rank_ready is not None and self.relay.executor.ranking
            if rid in self.used:
                self.stats["lookup_reused"] += 1  # a re-queued request recomputes: its sources are no longer leased
            elif self.rank.exec_plan_state(rid) == READY:
                adv = self.at_pick and self.rank.exec_advice(rid)
                plan = None if adv else (self.rank.exec_peek_plan(rid) if probe else self.rank.exec_plan(rid))
                if adv:  # admitted at its pick: its ADVICE, nothing held; every stage reads what its PLAN grants
                    n = self.advised_pages(adv[0], dev, tail_pages)
                    plan = AtPick(adv[1]) if n else None
                elif plan is not None and self.reads:
                    n = max(0, min(int(plan.resume_pages) - dev, tail_pages))
                    m = covered(plan, dev, n)
                    if m < n:  # the pages past the first one no source covers are computed, not read
                        self.stats["plan_gap_cut"] += 1
                        self.stats["plan_gap_pages"] += n - m
                        n = m
                    if self.groups is not None and n and (dev + n != int(plan.resume_pages)
                                                          or plan.window(dev + n, min(window_pages, n)) is None):
                        n = 0  # (no snapshot ends short of q; never a partial window)
                        self.stats["window_cut"] += 1
                if n and self.watchdog is not None and self.watchdog.stuck():
                    n, plan = 0, None if adv else plan  # (no load posts while the notify thread is stuck: a miss)
                    self.stats["lookup_notify_stuck"] += 1
            if probe:
                return n
            # the plan goes to every stage even with nothing of it to read (the server's own tree covers it): a stage
            # reports a plan it holds at its release, and the lease ends with the last stage's report
            self.relay.put(rid, "l", (n, dev, plan))
        else:
            found, val = self.relay.take(rid, "l")
            if not found:
                self._complain("pp_missing_lookup", "no stage-0 lookup verdict for %s; no hit", rid)
            else:
                n, dev0, plan = val
                if dev0 != dev or n > tail_pages:
                    # stage 0 saw another device prefix / tail: the stages have diverged
                    self._complain("pp_lookup_mismatch", "%s stage-0 lookup dev=%d n=%d, here dev=%d tail=%d",
                                   rid, dev0, n, dev, tail_pages)
                if isinstance(plan, AtPick):
                    self.rank.exec_pick_alias(rid, plan.ref)
                elif plan is not None:
                    self.rank.exec_attach_plan(rid, plan)
        self.stats["lookups"] += 1
        if n:
            self.planned[rid] = (plan, dev, n) if self.groups is None else (plan, dev, n, min(window_pages, n))
            self.stats["lookup_hits"] += 1
            self.stats["lookup_hit_pages"] += n
        else:
            self.planned.pop(rid, None)
            if plan is not None:
                self.stats["lookup_covered"] += 1  # a plan with nothing to read past the device prefix
        return n

    def load(self, rid: str, slots, window_slots=None) -> bool:
        """Queue the read of ``rid``'s planned tail into ``slots`` (token slots SGLang took for it), and of its window
        into ``window_slots`` (with ``groups``: the window sub-pool's own). The answer depends on the replayed lookup
        and on stage 0's word at this point, so every stage answers alike."""
        p = self.planned.pop(rid, None)
        if p is None:
            self.stats["load_unplanned"] += 1
            return False
        if self.failure is not None:  # (the load worker's fatal state: the request computes)
            self.stats["load_after_fatal"] += 1
            return False
        plan, dev, n, *win = p
        ps = self.stage.page_size
        if len(slots) != n * ps:
            self._complain("load_len_mismatch", "%s: load of %d slots for %d planned pages", rid, len(slots), n)
            return False
        if win and (window_slots is None or len(window_slots) != win[0] * ps):
            self._complain("load_window_len_mismatch", "%s: window load of %s slots for %d planned pages", rid,
                           None if window_slots is None else len(window_slots), win[0])
            return False
        if isinstance(plan, AtPick):
            if self.lead:  # its ADMIT at this pick: the service answers every stage's load thread (_granted)
                self.rank.exec_pick(rid, dev + n)
            else:
                self.rank.exec_picked(plan.key)
            self.stats["pick_loads"] += 1
        elif not (plan := self._take(rid, plan)):
            return False
        if win and plan.window(dev + n, win[0]) is None:  # (no partial window: the request computes)
            self.used.add(rid)
            self.rank.exec_landed(rid, False)
            self.stats["load_window_missing"] += 1
            return False
        if self.poster is not None:  # (copied now on the scheduler's stream; its batch's copy word follows at start)
            if self.copies is None:  # (the checksum reads the ids again at the release: copies of their own)
                self.copies = BatchCopies(self.poster.ring if self.check is None else None)
            take = self.copies.take  # (a stage without window layers reads no window: no ids of it)
            ids = (take(slots, ps), *((take(window_slots, ps) if self.groups[1] else None,) if win else ()))
        else:
            ids = (page_ids(slots, ps, self.fence), *((page_ids(window_slots, ps, self.fence),) if win else ()))
        self.queued[rid] = (plan, dev, n, *ids)
        self.used.add(rid)
        self.stats["loads"] += 1
        self.stats["load_pages"] += n
        return True

    def _take(self, rid: str, plan):
        """The plan of ``rid`` the stage reads, as stage 0 took it at this load; None: none is read."""
        if self.lead:
            # only now is the plan the scheduler's: while the request waited (matched, not placed) the directory
            # could void it or point it at a moved copy. Every stage reads what stage 0 took here, or none does
            cur = self.rank.exec_take(rid)
            self.relay.put(rid, "t", False if cur is None else None if cur is plan else cur)
        else:
            found, cur = self.relay.take(rid, "t")
            if not found:
                self._complain("pp_missing_take", "no stage-0 word on the plan of %s at its load; not read", rid)
                cur = False
            cur = None if cur is False else plan if cur is None else cur
        if cur is None:
            self.stats["load_voided"] += 1
            return None
        if cur is not plan:
            self.stats["load_replanned"] += 1
        return bind_plan(self, rid, cur) if self.owner_boot else cur

    def start(self) -> int:
        if self.land:
            self.counter.collect()  # (``finish`` did it: SGLang no longer calls it)
        if not self.queued:
            return -1
        i = self.counter.update_producer(len(self.queued) if self.land else 0)
        if self.rank.epoch is not None and not self.land:  # (with the landing thread: per request, ReadChecks)
            self.counter.batches[i].epoch = EpochVerdict()
        if self.owner_boot:
            keep_sources(self.counter.batches[i].group,
                         (src for plan, *_ in self.queued.values() for src in (*plan.sources, *(plan.snaps or ()))))
        jobs, self.queued = self.queued, {}
        b = self.counter.batches[i]
        if self.counter.new_event is not None:
            self.counter.mark_start(b, self.fence)
        if self.land:
            b.refs, b.jobs = [(rid, self.rank.exec_landing(rid)) for rid in jobs], jobs
            for k, rid in enumerate(jobs):
                self.rid_batch[rid] = (b, k)
            if self.quarantine is not None:
                self.quarantine.started(b.group, jobs, self.stage.page_size)
            self.batches[i] = list(b.refs)
        else:
            self.batches[i] = list(jobs)
        if self.poster is not None:
            self.poster.start_batch(self, b, jobs)
        self.q.put((b, jobs))
        self.stats["load_batches"] += 1
        return i

    def _reads(self, jobs: dict, get, grant=None) -> list:
        """A batch's reads: (rid, source run, its destination page ids, *buffer keys) for each (request, source run)
        and window. ``get``: a request's page ids from its ``jobs`` entry; ``grant``: the plan of a request admitted
        at its pick (``AtPick``) from (rid, its ref, the pages its pick reads), None: that request reads nothing."""
        reads = []
        fa = () if self.groups is None else (self.groups[0],)  # (FA pages: the FA buffers only)
        try:
            for rid, (plan, dev, n, ids, *win) in jobs.items():
                dst = get(ids)
                if isinstance(plan, AtPick):
                    plan = grant(rid, plan.key, dev + n)
                    if plan is None:
                        continue  # (that request's read failed alone: its byte, no read of it)
                covered = 0
                for src in plan.sources:
                    lo, hi = max(src.a, dev), min(src.b, dev + n)
                    if lo >= hi:
                        continue
                    reads.append((rid, sub_source(src, lo, hi), dst[lo - dev: hi - dev], *fa))
                    covered += hi - lo
                if covered != n:
                    raise RuntimeError(f"{rid}: plan v{plan.version} sources cover {covered} of pages "
                                       f"[{dev}, {dev + n})")
                if win and self.groups[1]:  # (its snapshot checked at load; a stage without window layers reads none)
                    wdst = get(win[0])
                    reads.append((rid, plan.window(dev + n, len(wdst)), wdst, self.groups[1]))
            return reads
        except Exception as error:
            if not self.land or "rid" not in locals() or len(jobs[rid]) < 4:
                raise
            while reads and reads[-1][0] == rid:
                reads.pop()
            raise ReadPrepFailure(rid, reads) from error

    def finish(self, index: int) -> bool:
        t0 = time.perf_counter()
        b = self.counter.batches.get(index)
        try:
            ok = self.counter.finish(index)
        except RuntimeError:  # kept: no LANDED for its requests, their sources stay leased; the stage is in failure
            self.failure = self.failure or f"load batch {index} kept: its reads may still land"
            raise
        why = None
        if ok and b is not None and b.epoch is not None:
            ok = b.epoch.done.wait(self.counter.finish_timeout_s) and b.epoch.ok
            if not ok:
                why = "epoch"
                self.stats["epoch_rejected"] += 1
        self.stats["finish_wait_us"] += int((time.perf_counter() - t0) * 1e6)
        for rid in self.batches.pop(index, ()):
            if self.check is not None:
                self.check.landed[rid] = ok
            if why is None:
                self.rank.exec_landed(rid, ok)
            else:
                self.rank.exec_landed(rid, ok, why=why)
        if not ok:
            self.stats["load_batches_failed"] += 1
            log.error("ATRIUM_SGL P stage %d: load batch %d failed", self.stage.stage, index)
            if b is not None and b.group.state() == "deadline":
                self.q.put((b, None))  # its reads did not end: the load thread has the mover look at their sources
        return ok

    def load_failed(self, rid: str) -> bool:
        """ATRIUM_SGL_P_LAND_THREAD, scheduler thread, at the result of a batch ``rid`` is in (no wait: field reads):
        did its load fail on this stage? Its own byte in the group, or the batch's failure: the pollers mark a request
        before they store any flag after it, and claim a group's status before they store any flag of a failed group
        (the hub releases those at the group's quiet), so once the forward is past its waits the answer is final.
        Counted: failed_flag_seen and failed_load_pages (first time), chunk_discarded_after_fail (a later chunk's)."""
        e = self.rid_batch.get(rid)
        if e is None:
            return False
        b, k = e
        if not (b.error is not None or b.fatal_error is not None or b.group.req_failed(k)):
            return False
        if rid in self.fail_seen:
            self.stats["chunk_discarded_after_fail"] += 1
        else:
            self.fail_seen.add(rid)
            self.stats["failed_flag_seen"] += 1
            self.stats["failed_load_pages"] += b.jobs[rid][2]
        return True

    def load_requeued(self, rid: str) -> None:
        """ATRIUM_SGL_P_VOID_RECOMPUTE, scheduler thread: consensus voided ``rid`` after a load failed on any stage.
        Forget this stage's result, even if its own read succeeded; its landing thread still reports that read's
        outcome. Keep it ``used``, so stage 0 makes the new lookup a miss on every stage. Counted: load_requeued."""
        self.stats["load_requeued"] += 1
        self.rid_batch.pop(rid, None)
        self.fail_seen.discard(rid)
        if self.check is not None:
            self.check.requeued(rid)

    def cancel(self, rid: str) -> bool:
        job = self.queued.pop(rid, None)
        if job is None:
            return False
        if isinstance(job[0], AtPick):  # (its PLAN at the pick is reported unread, whenever it comes)
            self.rank.exec_pick_unread(job[0].key)
        self.stats["load_cancelled"] += 1
        return True

    def forget(self, rid: str) -> None:
        """The request is released on this stage."""
        self.gate_t.pop(rid, None)
        self.dev_pages.pop(rid, None)
        self.planned.pop(rid, None)
        self.used.discard(rid)
        self.relay.forget(rid)
        if self.land:
            self.rid_batch.pop(rid, None)
            self.fail_seen.discard(rid)
        if self.quarantine is not None:
            self.quarantine.forget(rid)

    def reset(self) -> None:
        """SGLang's linker reset: the batches in flight are given up (``LayerCounter.reset``) and every request they
        or the queue held is reported not landed (its lease ends), but only once its batch's reads are quiet. A batch
        whose reads may still land is kept with its requests (no LANDED: its sources stay leased) and the reset
        raises: its pages must not go back to the pool."""
        given, kept = self.counter.reset()
        rids = [rid for i in sorted(given) for rid in self.batches.pop(i, ())] + list(self.queued)
        for job in self.queued.values():
            if isinstance(job[0], AtPick):  # (reported not landed here: its PLAN at the pick, now or later, is dropped)
                self.rank.wait_pick(job[0].key, 0.0)
        self.queued.clear()
        for rid in rids:
            if isinstance(rid, tuple):  # (a started load's, ATRIUM_SGL_P_LAND_THREAD: its id resolved at the start)
                self.rank.exec_landed_ref(rid[1], False)
            else:
                self.rank.exec_landed(rid, False)
        self.stats["reset_landed_failed"] += len(rids)
        if kept:
            self.failure = self.failure or f"reset: load batches {kept} not quiet"
            raise RuntimeError(f"linker reset: the reads of load batches {kept} may still land; they are kept")

    def close(self) -> None:
        """Reset and stop workers; native checks also stop PLAN handoffs before releasing their fixed pool.
        A return means every read is quiet; a reset failure keeps unsafe batches and their leases until process exit."""
        try:
            self.reset()
        finally:
            consumer = False  # the load thread still runs: it owns the native queue's read end
            if self.thread is not None:
                self.q.put(None)
                self.thread.join(timeout=5)
                consumer = self.thread.is_alive()
                self.thread = self.thread if self.poster and self.poster.checks and consumer else None
            if self.land_thread is not None:
                self.land_stop = True
                if self.wake is not None:
                    self.wake[1]()
                self.land_thread.join(timeout=5)
                live = self.poster and self.poster.checks and self.land_thread.is_alive()
                self.land_thread = self.land_thread if live else None
            if self.poster is not None:
                unregister_scheduler(self.poster)
                if not consumer:
                    self.q.close()
        if self.poster is not None and self.poster.checks is not None:
            self.poster.checks.close_owner(self)

    # ---- load thread ----
    def run_batch(self, batch: _Batch, jobs) -> None:
        """One batch's reads: every (request, source run), all of this stage's buffers, posted layer by layer in the
        order the forward waits for them, then the group is armed. A failure cancels the group: the forward is
        released, finish() reports it. ``jobs`` None: a batch whose reads did not end by their deadline. The mover
        probes the sources they read and cuts the silent ones, so that the next read naming one is refused at once
        instead of hanging for another deadline (here: the thread that posts, not the scheduler's)."""
        group = batch.group
        if jobs is None:
            try:
                cut = self.mover.read_ended(group)
            except Exception:
                log.exception("ATRIUM_SGL P stage %d: probing the sources of a read that did not end",
                              self.stage.stage)
                return
            self.lstats["reads_ended"] += 1
            self.lstats["sources_cut"] += len(cut)
            if cut:
                log.error("ATRIUM_SGL P stage %d: a read did not end; cut off from %s", self.stage.stage, cut)
            return
        ns = time.perf_counter_ns
        t0, first = ns(), []
        timed, t_ids = self.counter.new_event is not None, []

        def step(posted: int) -> None:
            if posted and not first:
                first.append(ns())
            batch.step(posted)

        def get(ids):
            dst = ids.get()
            if timed and not t_ids:
                t_ids.append(ns())
            return dst

        if self.land:  # (its reads carry their request's index: a failed one fails that request only)
            group.req_of = {rid: k for k, rid in enumerate(jobs)}
        picks = ({j[0].key for j in jobs.values() if isinstance(j[0], AtPick)}
                 if self.at_pick and self.poster is None else set())

        def grant(rid, ref, n):
            picks.discard(ref)
            return self._granted(batch, group, rid, ref, n)

        try:
            if self.poster is not None:  # (the native poster posted it from its start, or its start cancelled it)
                if batch.ap is not None:  # (every batch of a native stage is ``native``; ``ap``: the poster took it)
                    try:
                        self.poster.end(self, batch)
                    finally:  # (a PLAN at the pick it went without is dropped when it comes)
                        for ref in batch.picks:
                            self.rank.drop_pick(ref)
                return
            try:
                reads = self._reads(jobs, get, grant)
            except ReadPrepFailure as error:
                reads = error.remainder(self, batch, jobs, get, grant, picks)
            if self.check is not None:
                self.check.planned(reads)
            t1 = ns()
            batch.step(0)
            self.lstats["read_bytes"] += load_batch(self.mover, reads, group, self.counter.order, step)
            group.arm()
            self.lstats["ids_wait_us"] += (t1 - t0) // 1000
            self.lstats["post_first_us"] += ((first[0] if first else ns()) - t1) // 1000
            self.lstats["post_us"] += (ns() - t1) // 1000
            if timed:
                self.lstats["post_fence_us"] += ((first[0] if first else ns()) - (t_ids[0] if t_ids else t1)) // 1000
        except Exception as e:
            log.exception("ATRIUM_SGL P stage %d: load batch failed", self.stage.stage)
            self.lstats["load_thread_errors"] += 1
            batch.error = repr(e)
            self._drop_picks(picks)
            try:
                group.cancel()
            except Exception as ce:  # noqa: BLE001 - the worker keeps the batch; nothing loads from now on
                batch.fatal_error = f"its group could not be cancelled: {ce!r}"
                self.failure = f"load batch not cancelled ({ce!r}) after {e!r}"
                self.lstats["fatal"] += 1
                log.critical("ATRIUM_SGL P stage %d: %s: reads of it may still run; this stage loads nothing from "
                             "now on (every request computes)", self.stage.stage, self.failure)
        finally:
            batch.armed.set()
            batch.note(batch.posted)
        if batch.epoch is not None:
            batch.epoch.run(self.mover, group, self.counter.finish_timeout_s)

    def _granted(self, batch, group, rid: str, ref: str, n: int):
        """Load thread: the plan this stage's PLAN grants request ``ref`` (``rid`` here) picked to read pages [0,
        ``n``). None when nothing came within the admit time-out or the grant is short of the pick (SGLang counts
        those pages as loaded): that request's read fails, alone in a group that fails per request (its byte; the
        landing thread), else with its batch (raises)."""
        t0 = time.perf_counter_ns()
        plan = self.rank.wait_pick(ref, self.admit_timeout_s)
        t1 = time.perf_counter_ns()
        if batch.pick_ns is None:
            batch.pick_ns = []
        batch.pick_ns.append((t0, t1))  # (the scheduler's wait for this batch's posting, attributed: LayerCounter)
        self.lstats["pick_wait_us"] += (t1 - t0) // 1000
        self.lstats["pick_waits"] += 1
        if plan is not None and plan.resume_pages >= n:
            return plan
        self.lstats["pick_failed"] += 1
        why = f"{ref}: granted {0 if plan is None else plan.resume_pages} of the {n} pages its pick reads"
        if not (self.land and group.nreq):
            raise RuntimeError(why)
        group.fail_req(group.req_of[rid])
        log.error("ATRIUM_SGL P stage %d: %s; its read fails", self.stage.stage, why)
        return None

    def _drop_picks(self, refs) -> None:
        """Load thread: the PLANs at the pick of a failed batch's requests that no load waited for are dropped, now
        or when they come (the batch's failure is their LANDED)."""
        for ref in refs:
            self.rank.wait_pick(ref, 0.0)

    def _run(self) -> None:
        while True:
            item = self.q.get()
            flush_logs()
            if item is None:
                return
            batch = item[0]
            if self.land and item[1] is not None:
                self.landq.append(batch)  # (before any of its reads: its group cannot be quiet before)
                if self.wake is not None:
                    self.wake[1]()
            if self.failure is not None:  # fatal: a batch queued before it fails at once, nothing is posted
                batch.error = f"the load worker failed: {self.failure}"
                if item[1] and self.poster is None:  # (a native batch's: its start or its end)
                    self._drop_picks(j[0].key for j in item[1].values() if isinstance(j[0], AtPick))
                if self.land:
                    batch.group.cancel()  # (nothing posted: quiet at once, the forward's waits released)
                if batch.ap is None or item[1] is None:
                    batch.armed.set()
                    batch.note(batch.posted)
                    continue  # (a native batch's job is waited for below: the poster stops at the cancel)
            try:
                self.run_batch(*item)
            except Exception as e:  # noqa: BLE001 - run_batch handles its own failures; anything else is fatal
                self.failure = f"load worker: {e!r}"
                self.lstats["fatal"] += 1
                log.critical("ATRIUM_SGL P stage %d: %s; this stage loads nothing from now on", self.stage.stage,
                             self.failure)
                if self.land:  # (no finish cancels it: closed, it can go quiet and release the forward)
                    batch.error = batch.error or self.failure
                    batch.group.cancel()
                batch.armed.set()
                batch.note(batch.posted)

    # ---- landing thread (ATRIUM_SGL_P_LAND_THREAD) ----
    def _land_run(self) -> None:
        """Reports each batch once its group is quiet (nothing writes its pages any more), in the order the groups
        go quiet; the scheduler thread reports nothing and waits for nothing. Sleeps in the hub's wake-up pipe (no
        interpreter lock held: a byte per quiet group, and per batch handed to the load thread); a group the Python
        poller follows moves only when polled, so then it polls."""
        fd = None if self.wake is None else self.wake[0]
        poller = select.poll()  # (not select.select: a process past FD_SETSIZE fds numbers the pipe past it)
        if fd is not None:
            poller.register(fd, select.POLLIN)
        pending = []
        while not self.land_stop:
            flush_logs()
            while self.landq:
                pending.append(self.landq.popleft())
            still = []
            for b in pending:
                g = b.group
                if g.polled:
                    g.state()
                if g.quiet or (self.quarantine is not None and g.expired):  # (its pages: quarantined until quiet)
                    try:
                        self._land(b)
                    except Exception:  # noqa: BLE001 - the thread goes on with the other batches
                        log.exception("ATRIUM_SGL P stage %d: reporting load batch %d", self.stage.stage, b.index)
                else:
                    still.append(b)
            pending = still
            if fd is None or any(b.group.polled for b in pending):
                time.sleep(self.land_poll_s)
                continue
            if poller.poll(50 if pending else None):
                try:
                    os.read(fd, 4096)
                except BlockingIOError:
                    pass  # (another reader of the process's pipe took the byte)

    def _land(self, b: _Batch) -> None:
        """Batch ``b``'s group is quiet: LANDED for each of its requests (true when every read of it landed), under
        the id resolved at its start. Claimed from ``batches``: a reset may have reported it already."""
        refs = self.batches.pop(b.index, None)
        self.counter.batches.pop(b.index, None)
        if refs is None:
            return
        g, state = b.group, b.group.state()
        whole = b.error is not None or b.fatal_error is not None
        failed = 0
        for k, (rid, ref) in enumerate(refs):
            ok = not (whole or g.req_failed(k))
            failed += not ok
            if self.check is not None:
                self.check.landed[rid] = ok
            if not ok and not whole and g.req_why(k) == REQ_MOVED:  # (its post-read check: a word moved)
                self.lstats["land_requests_moved"] += 1
                self.rank.exec_landed_ref(ref, ok, why="epoch")
            else:
                self.rank.exec_landed_ref(ref, ok)
        self.lstats["land_batches"] += 1
        if failed:
            self.lstats["land_batches_failed"] += 1
            self.lstats["land_requests_failed"] += failed
            log.error("ATRIUM_SGL P stage %d: load batch %d: %d of %d requests failed (%s) seq=%s requests=%s",
                      self.stage.stage, b.index, failed, len(refs), b.error or state, getattr(g, "seq", "?"),
                      {k: rid for k, (rid, _) in enumerate(refs) if whole or g.req_failed(k)})
            if state == "deadline":
                self.q.put((b, None))  # its reads did not end: the load thread has the mover look at their sources
