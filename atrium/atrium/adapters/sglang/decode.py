# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode hooks (SGLang's HookRegistry) for one decode rank: they only copy, enqueue and read; the keeper executes.

- ``Scheduler.__init__`` AFTER: build the PagePool / Keeper for this rank (``attach``), when a rank factory is given.
- ``DecodeTransferQueue.pop_transferred_with_outcomes`` AFTER: a request's prompt KV landed -> ``exec_received``
  (page ids read a step later from a pinned copy of its row).
- ``request_retirer.release_kv_cache`` (the name ``RequestRetirer`` calls) AROUND: a finished request protects its full
  pages before SGLang releases the row; ``exec_adopt`` decides a step later which of them Atrium keeps (the rest are
  freed then). So does a retracted one whose pages a plan reads under a pin (``exec_pinned``).
- ``Scheduler.process_input_requests`` BEFORE: the safe point; the keeper drains its snapshots and applies the drop
  orders ``exec_round`` returns, within a per-step budget.
- ``DecodePreallocQueue.pop_preallocated`` AFTER: requests still waiting for pages -> ``exec_deficit`` (at most every
  ``ATRIUM_D_DEFICIT_S``, 0.05 s), what SGLang's own preallocation rule lacks for them (``PREALLOC_RULE``,
  ``NEED_FORMS``). With ``ATRIUM_D_LOCAL_ROOM`` also ``DecodePreallocQueue._prealloc_reservation_fits`` AROUND:
  SGLang's own check of a request it is about to admit; when its budget falls short, offered pages are dropped in
  place for what the request lacks and the check runs again (``around_fits``).
- ``SchedulerPoolStatsObserver.session_held_tokens`` AFTER: plus the keeper's pages. SGLang's idle check
  (available + evictable + protected + session_held == total, strict by default) raises on pages nobody accounts
  for; held pages belong to no request and no tree, so they are reported here and the check stays exact.

Row mode only: the decode server must run with ``disable-radix-cache``. With the decode radix cache on the keeper stays
inert and SGLang behaves natively (logged once). ``ATRIUM_D_LOOP_STATS=1`` times the scheduler loop's sections (off by
default: the timing adds to every decode step; ``ATRIUM_D_LATE_US``, 500: an all_gather that waited less had this rank
last)."""
import atexit
import logging
import sys
import time
from typing import Callable, Optional

from .clashtrace import ClashTrace
from .exportepoch import WordZeros
from .keeper import Keeper
from .landlend import Lends
from .pagepool import PagePool
from .rank import request_ref
from .settings import DecodeSettings

__all__ = ["install", "attach", "keeper", "after_init", "before_process", "after_transferred", "around_release",
           "after_pop_preallocated", "around_fits", "after_session_held", "around_flush", "hook_stats",
           "loop_stats", "LOOP_TARGETS", "PREALLOC_RULE", "NEED_FORMS", "shortfall_tokens"]

logger = logging.getLogger("atrium.sglang.decode")

_K: Optional[Keeper] = None
_FACTORY: Optional[Callable] = None
_DEFICIT_S: Optional[float] = None
_ABANDON: Optional[Callable] = None
_PINNED: Optional[Callable] = None
_received: set = set()  # (rid, row): a landing whose KV arrived, until its request is released
_last_fc = 0.0
_fc_mode = ""  # which deficit count this SGLang tree gets ("ready" / "queue"), logged once per rank
_fc_short = False  # the last paced check reported a deficit (the next one that does not ends the episode)
#: scheduler-thread cost of the hook bodies: name -> [calls, ns] (written there only; the stats line reads them)
_HOOKS = {name: [0, 0] for name in ("process", "transferred", "release", "prealloc", "held")}
_ns = time.perf_counter_ns


def _tick(name: str, t0: int) -> None:
    h = _HOOKS[name]
    h[0] += 1
    h[1] += _ns() - t0


def hook_stats() -> dict:
    """{hook: (calls, ns)}: time spent in the decode hook bodies on the scheduler thread (SGLang's own function
    excluded)."""
    return {name: (h[0], h[1]) for name, h in _HOOKS.items()}


#: sections of the decode scheduler loop that are timed (ATRIUM_D_LOOP_STATS=1; by default none). A hook on a name
#: this SGLang does not have is logged by its registry and skipped.
_SCHED = "sglang.srt.managers.scheduler.Scheduler."
_MIXIN = "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin."
LOOP_TARGETS = {
    "recv": "sglang.srt.managers.scheduler_components.request_receiver.SchedulerRequestReceiver.recv_requests",
    "input": _SCHED + "process_input_requests",
    "queue": _MIXIN + "process_decode_queue",
    "prealloc": _MIXIN + "_preallocate_new_requests",
    "get": _MIXIN + "get_next_disagg_decode_batch_to_run",
    "gather": "sglang.srt.managers.scheduler_components.dp_attn.MLPSyncBatchInfo.all_gather",
    "run": _SCHED + "run_batch",
    "war": _SCHED + "_apply_war_barrier",
    "result": _SCHED + "process_batch_result",
}
_GATHER_EDGES_NS = tuple(int(x * 1e6) for x in (0.25, 0.5, 1, 2, 4, 8, 16, 32))
_cpu = time.thread_time_ns
#: per section: [calls, own wall ns, own thread-CPU ns, longest own wall ns since the last stats line]; "own" leaves
#: out the timed sections called inside it (the all_gather inside the batch selection, a prealloc inside the queue)
_LOOP = {name: [0, 0, 0, 0] for name in LOOP_TARGETS}
_INNER = [0, 0]  # wall / CPU ns of the timed sections that ended so far (what an enclosing section subtracts)
_SINCE = {name: 0 for name in LOOP_TARGETS if name != "gather"}  # own wall ns since the last all_gather returned
#: iterations (all_gather return to the next all_gather entry) by whether this rank then had to wait in the
#: all_gather: [iterations, ns between the two, {section: own ns}]. An attention-DP step starts when the last rank
#: arrives, so the iterations a rank did not wait after are the ones it was last in.
_ITER = {late: [0, 0, {name: 0 for name in _SINCE}] for late in (True, False)}
_GATHER = [0, [0] * (len(_GATHER_EDGES_NS) + 1)]  # when the last all_gather returned; its wait, by duration


def _timed(name: str, late_ns: int):
    seg = _LOOP[name]

    def around(orig, *args, **kwargs):
        i0, j0 = _INNER
        t0, c0 = _ns(), _cpu()
        try:
            return orig(*args, **kwargs)
        finally:
            t1 = _ns()
            dt, dc = t1 - t0, _cpu() - c0
            own, own_cpu = dt - (_INNER[0] - i0), dc - (_INNER[1] - j0)
            _INNER[0], _INNER[1] = i0 + dt, j0 + dc
            seg[0] += 1
            seg[1] += own
            seg[2] += own_cpu
            if own > seg[3]:
                seg[3] = own
            if name != "gather":
                _SINCE[name] += own
            else:
                if _GATHER[0] and _SINCE["run"]:  # (an iteration without a batch is an idle one: not counted)
                    it = _ITER[dt < late_ns]
                    it[0] += 1
                    it[1] += t0 - _GATHER[0]
                    for k, v in _SINCE.items():
                        it[2][k] += v
                for k in _SINCE:
                    _SINCE[k] = 0
                _GATHER[0] = t1
                h, i = _GATHER[1], 0
                while i < len(_GATHER_EDGES_NS) and dt >= _GATHER_EDGES_NS[i]:
                    i += 1
                h[i] += 1

    return around


def loop_stats() -> str:
    """The scheduler loop's sections for the stats line: per section calls / own wall us / own CPU us / longest us
    since the last line; the all_gather waits by duration; and the sections' time in the iterations after which this
    rank did not wait (it was the last to arrive) against the ones after which it did."""
    if not any(seg[0] for seg in _LOOP.values()):
        return ""
    out = []
    for name, seg in _LOOP.items():
        if seg[0]:
            out.append(f"seg_{name}={seg[0]}/{seg[1] // 1000}/{seg[2] // 1000}/{seg[3] // 1000}")
            seg[3] = 0
    out.append("gather_hist=" + ",".join(str(x) for x in _GATHER[1]))
    for late, tag in ((True, "last"), (False, "waited")):
        n, ns, segs = _ITER[late]
        out.append(f"{tag}_iters={n} {tag}_us={ns // 1000} "
                   + " ".join(f"{tag}_{k}={v // 1000}" for k, v in segs.items() if v))
    return " ".join(out)


def keeper() -> Optional[Keeper]:
    return _K


#: the hook targets the decode side needs (connector.install starts nothing on an SGLang that lacks one); the loop's
#: timing targets (LOOP_TARGETS) only lose a measurement
INIT = "sglang.srt.managers.scheduler.Scheduler.__init__"
PROCESS = "sglang.srt.managers.scheduler.Scheduler.process_input_requests"
TRANSFERRED = "sglang.srt.disaggregation.decode.DecodeTransferQueue.pop_transferred_with_outcomes"
# request_retirer imported release_kv_cache by name: patching mem_cache.common would never reach RequestRetirer.release
RELEASE = "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
PREALLOCATED = "sglang.srt.disaggregation.decode.DecodePreallocQueue.pop_preallocated"
#: ``ATRIUM_D_LOCAL_ROOM`` only: SGLang's fit check of each request it is about to admit, its budget by keyword (both
#: preallocation methods; older builds also a retracted request's resume and a host-staged request's move to the device)
FITS = "sglang.srt.disaggregation.decode.DecodePreallocQueue._prealloc_reservation_fits"
HELD = "sglang.srt.managers.scheduler_components.pool_stats_observer.SchedulerPoolStatsObserver.session_held_tokens"
FLUSH = "sglang.srt.managers.scheduler.Scheduler.flush_cache"
MEMORY_RELEASE = ("sglang.srt.managers.scheduler_components.weight_updater."
                  "SchedulerWeightUpdaterManager.release_memory_occupation")
REQUIRED_TARGETS = (INIT, PROCESS, TRANSFERRED, RELEASE, PREALLOCATED, HELD)
#: Leading parameters consumed by the release wrapper, or identifying the queue APIs whose result contracts the
#: hooks rely on. Later arguments and defaults belong to the engine.
SIGNATURES = {TRANSFERRED: ("self", "rids_to_check"),
              PREALLOCATED: ("self", "rids_to_check", "pp_good_rids", "pp_bad_rids"),
              FITS: ("self", "*", "full_allocatable_tokens"),
              RELEASE: ("req", "tree_cache"), FLUSH: ("self",), MEMORY_RELEASE: ("self", "recv_req")}
# Newer queues move requests into their destination; the hooks only observe the returned outcomes.
QUEUE_TARGETS = {TRANSFERRED: TRANSFERRED.replace(".pop_", ".move_"),
                 PREALLOCATED: PREALLOCATED.replace(".pop_", ".move_")}
SIGNATURES.update({QUEUE_TARGETS[TRANSFERRED]: ("self", "dst", "rids_to_check"),
                   QUEUE_TARGETS[PREALLOCATED]: ("self", "dst", "pp_good_rids", "pp_bad_rids")})
#: SGLang's own preallocation rule, called (not hooked) by the deficit count (``shortfall_tokens``): a request's need
#: (whole pages plus the decode reserve: ``NEED_FORMS``; the admission's floor) and the full pool's budget (free tokens
#: less every reserve the admission holds back), with their leading parameters. An SGLang without one runs without
#: atrium (connector.missing_targets): an estimate of its own let a request wait forever for pages no rank reported
#: missing.
_PREALLOC = "sglang.srt.disaggregation.decode.DecodePreallocQueue."
#: a request's need, (full tokens, its window part): ``_prealloc_required_tokens``, or on older builds
#: ``_prealloc_required`` (the windows by name); the full part is the same. ``install`` picks the one this SGLang has.
NEED_FORMS = {_PREALLOC + "_prealloc_required_tokens": ("self", "req"),
              _PREALLOC + "_prealloc_required": ("self", "req")}
PREALLOC_RULE = {
    _PREALLOC + "_required_admission_tokens": ("self", "req", "allocated_tokens", "prefix_len", "retractable_tokens"),
    _PREALLOC + "_allocatable_token_budgets": ("self", "retractable_tokens", "count_retracted"),
    _PREALLOC + "_hicache_pending_restore_tokens": ("self",),
}


def install(registry, hook_type, rank_factory: Optional[Callable] = None, init_hook: bool = True,
            resolve: Callable | None = None, export_epoch: bool = False,
            memory_release: Callable | None = None) -> None:
    """Register the decode hooks. ``rank_factory(scheduler) -> rank | None`` builds the rank in ``Scheduler.__init__``
    AFTER; without it (``init_hook=False``) the caller builds the rank and calls ``attach(scheduler, rank)``.
    ``export_epoch`` also guards cache flushes while the keeper owns pages."""
    global _FACTORY, _NEED
    _FACTORY = rank_factory
    new, old = NEED_FORMS
    _NEED = (_full_need_old if resolve is not None and not resolve(new, NEED_FORMS[new])
             and resolve(old, NEED_FORMS[old]) else _full_need)
    reg = registry.register
    if init_hook:
        reg(INIT, after_init, hook_type.AFTER)
    reg(PROCESS, before_process, hook_type.BEFORE)
    late_ns = DecodeSettings.read("late_ns")
    if DecodeSettings.read("loop_stats"):
        for name, target in LOOP_TARGETS.items():
            reg(target, _timed(name, late_ns), hook_type.AROUND)
    targets = {old: (new if resolve is not None and not resolve(old, SIGNATURES[old])
                     and resolve(new, SIGNATURES[new]) else old) for old, new in QUEUE_TARGETS.items()}
    reg(targets[TRANSFERRED], after_transferred, hook_type.AFTER)
    reg(RELEASE, around_release, hook_type.AROUND)
    reg(targets[PREALLOCATED], after_pop_preallocated, hook_type.AFTER)
    if DecodeSettings.read("local_room"):
        reg(FITS, around_fits, hook_type.AROUND)
    reg(HELD, after_session_held, hook_type.AFTER)
    if export_epoch:
        reg(FLUSH, around_flush, hook_type.AROUND)
        reg(MEMORY_RELEASE, memory_release, hook_type.AROUND)


def attach(scheduler, rank, budget_us: float = 200.0, max_orders: int = 64) -> Optional[Keeper]:
    """Build this rank's keeper. Inert (returns None) when the decode radix cache is on."""
    global _K, _ABANDON, _PINNED, _DEFICIT_S
    # (a pin and a retract each store, then read the other's field (rank.exec_pinned): in order only under the GIL)
    if hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled():
        raise RuntimeError("atrium decode: free-threaded CPython: the pin and retract handshake needs the GIL")
    if getattr(getattr(scheduler, "server_args", None), "disaggregation_decode_enable_offload_kvcache", False):
        # (its offload manager frees a finished request's row: some SGLang versions with free_kv_row, past
        # release_kv_cache, so a claimed page would go back with its word and its hold as they were)
        raise RuntimeError("atrium decode: --disaggregation-decode-enable-offload-kvcache is not supported: its "
                           "offload manager frees finished requests' pages, in some versions past the release hook")
    tree = scheduler.tree_cache
    if not getattr(tree, "disable", False):
        logger.warning("atrium decode: radix cache is on: keeper inert (row mode needs disable-radix-cache)")
        return None
    _DEFICIT_S = DecodeSettings.read("deficit_s")
    queue = getattr(scheduler, "disagg_decode_prealloc_queue", None)
    _K = Keeper(PagePool.from_scheduler(scheduler), rank, budget_us=budget_us, max_orders=max_orders,
                invalidate=rank.invalidate_exports if rank.epoch is not None else None,
                write_sources=rank.write_sources if rank.epoch is not None else None,
                write_version=rank.write_sources_version if rank.epoch is not None else None,
                gens=rank.epoch.holds if rank.epoch is not None else None,
                output_reserve=getattr(queue, "output_reserve", None),
                move_all=rank.epoch is not None and rank.slot_gens)
    if rank.epoch is not None:  # (read_at_pick page words: 0 at every free Atrium makes, PagePool.free)
        _K.pool.page_words = rank.epoch.pages
        if rank.epoch.pages is not None and DecodeSettings.read("word_zero_stats"):
            _K.zeros = rank.epoch.pages.zeros = rank.word_zeros = WordZeros(rank.epoch.pages.memory)
            atexit.register(_K.zeros.dump, rank.say)
    y = getattr(rank, "yields", None)
    if y is not None:  # d_yield: while engaged the allocator takes at-rest pages back itself and a deficit is counted,
        # not sent (rank._deficit): room made in its cache meets no demand beyond every resting page
        y.bind(_K)
        _K.yld = y
    lr = getattr(rank, "local", None)
    if lr is not None:  # (local room: the offered pages it drops on its own, localroom.py)
        lr.bind(_K)
    lander = getattr(rank, "lander", None)
    if lander is not None and DecodeSettings.read("land_adopt"):  # (its landings take held pages over: genland.py)
        # (page words: a page freed before its claim fails every read of it, whatever hold labelled it)
        if lr is not None and getattr(rank.epoch, "pages", None) is not None and _K.pool.window is None:
            lander.keeper = _K
            if DecodeSettings.read("land_lend"):  # (landings of the same held pages map them at once: landlend.py)
                rank.epoch.lent_refs = Lends(_K).refs
        else:
            rank.say(f"{DecodeSettings.variable('land_adopt')}=1 idle: it needs "
                     f"{DecodeSettings.variable('local_room')} on, page words (ATRIUM_SGL_READ_AT_PICK=1) and one "
                     "layer group")
    if DecodeSettings.read("land_lend") and _K.lends is None:
        rank.say(f"{DecodeSettings.variable('land_lend')}=1 idle: it needs {DecodeSettings.variable('land_adopt')} "
                 "engaged")
    if DecodeSettings.read("clash_trace"):  # (forensics: the rank's page events, said at a clash; clashtrace.py)
        _K.trace = rank.clash_trace = ClashTrace(len(_K.owner), rank.say)
    _ABANDON = rank.exec_abandon if hasattr(rank, "exec_abandon") else None
    _PINNED = rank.exec_pinned if hasattr(rank, "exec_pinned") else None
    if hasattr(rank, "hook_stats"):
        rank.hook_stats = hook_stats
        rank.loop_stats = loop_stats
        rank.keeper_stats = lambda k=_K: dict(k.stats.as_dict(), slow_frees=k.pool.slow_frees,
                                              slow_snaps=k.pool.slow_snaps, **(k.yld.view() if k.yld else {}),
                                              **(k.lr.view() if k.lr else {}))
    scheduler._atrium_keeper = _K
    logger.info("atrium decode keeper: %d pages of %d tokens, budget %.0f us / %d orders", _K.pool.num_pages,
                _K.pool.page_size, budget_us, max_orders)
    return _K


def after_init(result, self, *args, **kwargs):
    if _FACTORY is None:
        return None
    rank = _FACTORY(self)
    if rank is not None:
        attach(self, rank)
    return None


def before_process(self, *args, **kwargs):
    k = _K
    if k is not None:
        t0 = _ns()
        k.round()
        _tick("process", t0)
    return None


def after_transferred(result, self, *args, **kwargs):
    k = _K
    if k is None or not result:
        return None
    reqs = result[0]
    if not reqs:
        return None
    t0 = _ns()
    for req in reqs:
        prompt = req.origin_input_ids
        rid = request_ref(req)  # the id its prefill server admitted it under
        k.note_received(rid, prompt, req.kv.req_pool_idx, len(prompt))
        _received.add((rid, req.kv.req_pool_idx))
    _tick("transferred", t0)
    return None


def around_release(orig, req, tree_cache, *args, **kwargs):
    k = _K
    if k is None:
        return orig(req, tree_cache, *args, **kwargs)
    t0 = _ns()
    rid, row = request_ref(req), req.kv.req_pool_idx
    was_received = (rid, row) in _received  # (its own landing: another of the same rid may still decode)
    if was_received:
        _received.discard((rid, row))
    # An aborted request whose KV had landed is kept like a finished one: its prompt's KV is complete, and pages the
    # directory lists (a prefill server may hold a plan that reads them) must not go back to the allocator behind its
    # back. So is a retracted one whose pages a plan reads under a pin (exec_pinned): they go at the directory's order.
    keep = req.finished() and (was_received or type(req.finished_reason).__name__ != "FINISH_ABORT")
    if req.kv.holds_kv and (keep or was_received and _PINNED is not None and _PINNED(rid, row)):
        if k.protect_finished(req, rid):
            _tick("release", t0)
            return orig(req, tree_cache, *args, **kwargs)
    # retracted after its KV landed: the directory's copy is gone. Its "received" may not have drained yet (it drains
    # at the next safe point): then it is cancelled there and never claimed (SGLang frees its pages below)
    if was_received and not k.note_retracted(rid, row) and _ABANDON is not None:
        _ABANDON(rid, row)
    if k.lent and (rid, row) in k.lent:  # (land adopt: the pages its landing took over go through the keeper)
        k.lent_release(req.kv, (rid, row))
    _tick("release", t0)
    return orig(req, tree_cache, *args, **kwargs)


def around_flush(orig, self, *args, **kwargs):
    k = _K
    if k is not None and k.invalidate is not None and (k.outside_tokens() or k.pending()):
        k.stats.extra["flush_refused"] = k.stats.extra.get("flush_refused", 0) + 1
        logger.warning("atrium decode: cache not flushed while the keeper owns KV pages")
        return False
    return orig(self, *args, **kwargs)


def after_session_held(result, self, *args, **kwargs):
    k = _K
    if k is None:
        return None
    t0 = _ns()
    result += k.outside_tokens()
    _tick("held", t0)
    return result


def after_pop_preallocated(result, self, *args, **kwargs):
    _deficit(self)
    return None


def around_fits(orig, self, demand, *args, **kwargs):
    """``ATRIUM_D_LOCAL_ROOM``: SGLang's fit check of a request it is about to admit (``FITS``). When its budget falls
    short and the rank holds offered pages, the keeper drops them in place for what the request's full-attention demand
    lacks (localroom.py) and the check runs again with the budget they add: SGLang admits it in this step. Its own rule
    and numbers, once per request it tries; no queue walk. When the request fits, the hook adds only its own call."""
    if orig(self, demand, *args, **kwargs):
        return True
    k = _K
    lr = k.lr if k is not None else None
    if lr is None or not lr.units:
        return False
    t0 = _ns()
    budget = kwargs["full_allocatable_tokens"]
    short = getattr(demand, "full_tokens", demand) - budget  # (a KVDemand, or on older builds its full tokens)
    if short <= 0:  # (what it lacks is window or state room: the keeper holds full-attention pages only)
        return False
    ps = k.pool.page_size
    got = lr.take(-(-short // ps))
    _tick("prealloc", t0)
    if got <= 0:
        return False
    kwargs["full_allocatable_tokens"] = budget + got * ps
    return orig(self, demand, *args, **kwargs)


def _deficit(self):
    global _last_fc, _fc_mode, _fc_short
    k = _K
    if k is None or k.rank is None or not len(self.queue):
        return
    now = time.monotonic()
    if now - _last_fc < _DEFICIT_S:  # (the report's pace; the local room's take runs in SGLang's fit check)
        return
    _last_fc = now
    t0 = _ns()
    ready = []
    if hasattr(self.queue, "items"):
        # The queue also holds every request still queued at its prefill server (not waiting_for_input): those take
        # no page yet. Counted, they had ranks with most of their pool free report a deficit many times a second,
        # and the directory kept their at-rest pages flushed to host. What the rank lacks is what it could take now:
        # the next requests whose KV is ready, as many as it has free rows for.
        rows = min(int(self.req_to_token_pool.available_size()), 16)
        for i, dr in enumerate(self.queue.items()):
            if rows <= 0 or i >= 4096:
                break
            if dr.waiting_for_input:
                ready.append(dr.req)
                rows -= 1
    else:  # (a queue of the requests themselves)
        for i, req in enumerate(self.queue):
            if i >= 64:
                break
            ready.append(req)
    short = shortfall_tokens(self, ready) if ready else 0
    reported = False
    mode = "ready" if hasattr(self.queue, "items") else "queue"
    if mode != _fc_mode:
        _fc_mode = mode
        logger.info("atrium decode deficit count: %s (prealloc queue %s, %d entries; %d ready, short %d tokens, "
                    "free %d pages)", mode, type(self.queue).__name__, len(self.queue), len(ready), short,
                    k.pool.free_pages())
    if short > 0:
        pages = -(-short // k.pool.page_size)
        if k.lr is not None and k.lr.units:  # (offered pages SGLang's own checks left: dropped in place first)
            pages -= k.lr.take(pages)
        if pages > 0:
            k.stats.deficits += 1
            if not _fc_short:  # (an episode starts: what the keeper holds, and copies out, as it does)
                k.stats.deficit_start(getattr(k.rank, "moving_pages", 0))
            k.rank.exec_deficit(pages)
            reported = True
    _fc_short = reported
    _tick("prealloc", t0)


def _full_need(q, req) -> int:
    return q._prealloc_required_tokens(req)[0]


def _full_need_old(q, req) -> int:
    return q._prealloc_required(req)[0]


_NEED = _full_need  # (the form install found)


def shortfall_tokens(q, reqs) -> int:
    """The full-attention tokens SGLang's preallocation (``q``, its DecodePreallocQueue) lacks to admit ``reqs`` in
    order, by its own rule (``PREALLOC_RULE``, ``NEED_FORMS``) as ``pop_preallocated`` applies it with no decode
    prefix (row mode): request i fits when its admission need fits the budget less what the requests before it took
    (their pages and decode reserves, or each one's own output reserve when SGLang's is on); <= 0 when all fit. Exact
    for the first; for the next ones it can exceed SGLang's by a decode reserve each when the largest running request's
    headroom, not the reserves, bounds the budget (never below it). The window part of a request's need is not
    counted: the keeper holds full-attention pages only (pagepool.py)."""
    retractable = sum(len(r.origin_input_ids) + len(r.output_ids) for r in q.scheduler.running_batch.reqs)
    budget = (q._allocatable_token_budgets(retractable_tokens=retractable, count_retracted=True)
              - q._hicache_pending_restore_tokens())
    reserve = q.num_reserved_decode_tokens
    out = getattr(q, "output_reserve", None)  # (SGLANG_DISAGG_DECODE_OUTPUT_RESERVE=1, d_yield on or off: each
    # request's own reserve, as SGLang's _committed_required_tokens takes it)
    taken = need = 0
    for req in reqs:
        full = _NEED(q, req)
        need = max(need, taken + q._required_admission_tokens(req, full - reserve, 0, retractable))
        taken += full if out is None else full - reserve + out.reserve_of(req)
    return need - budget
