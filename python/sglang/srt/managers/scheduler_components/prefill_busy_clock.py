"""Busy time of a disaggregated prefill engine, excluding pauses and bootstrap-only waits."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Dict, Iterable, Iterator, Optional

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.runtime_context import (
    get_context,
    get_memory,
    get_parallel,
    get_schedule,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler


# Lists whose membership alone does not mean a PD prefill engine has prefill
# work: PD_BOOTSTRAP and PD_ROOM_WAITERS await a decode reservation before
# holding any prefill KV or running a forward; decode-only PD_* lists belong to
# the decode role; UOCR lists are checked by uocr_runtime.blocks_flush below
# (matching Scheduler.is_fully_idle); DEFERRED holds already-finished responses
# on the output rank only.
_NON_PREFILL_BUSY_LIST_KINDS = frozenset(
    {
        ListKind.PD_BOOTSTRAP,
        ListKind.PD_ROOM_WAITERS,
        ListKind.PD_PREALLOC,
        ListKind.PD_RETRACTED,
        ListKind.PD_HELD,
        ListKind.PD_RECEIVING,
        ListKind.PD_RELEASING,
        ListKind.PD_OFFLOADING,
        ListKind.UOCR_PARKED,
        ListKind.UOCR_RELEASED,
        ListKind.DEFERRED,
    }
)


def _is_health_check_req(req: object) -> bool:
    rid = getattr(req, "rid", None)
    return isinstance(rid, str) and is_health_check_generate_req(req)


def batch_has_pd_prefill_work(batch: Optional[ScheduleBatch]) -> bool:
    """Whether ``batch`` carries real prefill work on this rank."""
    if batch is None or not batch.reqs:
        return False
    is_empty = getattr(batch, "is_empty", None)
    if callable(is_empty) and is_empty():
        return False
    mode = getattr(batch, "forward_mode", None)
    is_idle = getattr(mode, "is_idle", None)
    if callable(is_idle) and is_idle():
        return False
    return any(not _is_health_check_req(req) for req in batch.reqs)


def _prefill_request_lists(scheduler: Scheduler) -> Dict[ListKind, Iterable[Req]]:
    if hasattr(scheduler, "grammar_manager"):
        return scheduler.request_lists()
    # Lightweight unit-test doubles built with Scheduler.__new__ may omit
    # collaborators unrelated to the path under test.
    lists: Dict[ListKind, Iterable[Req]] = {}
    for kind, attr in (
        (ListKind.WAITING, "waiting_queue"),
        (ListKind.CHUNKED, "chunked_reqs"),
        (ListKind.PREFILL_LAUNCHED, "prefill_launched_reqs"),
        (ListKind.DECODING, "running_reqs"),
        (ListKind.PD_SENDING, "disagg_prefill_transfer_queue"),
    ):
        reqs = getattr(scheduler, attr, None)
        if reqs is not None:
            lists[kind] = reqs
    for attr in ("hisparse_coordinator", "uocr_runtime"):
        component = getattr(scheduler, attr, None)
        if component is not None and hasattr(component, "request_lists"):
            lists.update(component.request_lists())
    return lists


def _is_reserved_bootstrap_req(
    req: object, reserved_rids: Optional[Iterable[object]]
) -> bool:
    return getattr(req, "pending_bootstrap", True) is False or (
        reserved_rids is not None and getattr(req, "rid", None) in reserved_rids
    )


_MISSING = object()


def _op_matches_ongoing_prefetch(op: object, info: object) -> bool:
    """Whether ``info`` in ``ongoing_prefetch`` still belongs to parked ``op``."""
    if info is None:
        return False
    op_attr = getattr(info, "operation", _MISSING)
    return op_attr is _MISSING or op_attr is op


def _has_active_pp_prefetch_ticket(tc: object) -> bool:
    """Whether a PP HiCache prefetch ticket still has storage query or read
    I/O in flight (excluding completed hits waiting solely on decode room)."""
    cc = getattr(tc, "cache_controller", None)
    if cc is None:
        return False
    has_active = getattr(cc, "has_active_pp_prefetch_tickets", None)
    if callable(has_active):
        active_flag = has_active()
        if isinstance(active_flag, bool):
            return active_flag
    # Fallback for minimal mock controllers that expose raw PP ticket dicts
    # without HybridCacheController.has_active_pp_prefetch_tickets().
    pp_states = getattr(cc, "pp_prefetch_states", None)
    pp_decisions = getattr(cc, "pp_prefetch_decisions", None)
    has_states = isinstance(pp_states, dict)
    has_decisions = isinstance(pp_decisions, dict)
    if not has_states and not has_decisions:
        return False
    if (not has_states or not pp_states) and (not has_decisions or not pp_decisions):
        return False

    def _any_active() -> bool:
        if has_states:
            for rid, state in reversed(pp_states.items()):
                if (
                    not (
                        isinstance(rid, str) and rid.startswith(HEALTH_CHECK_RID_PREFIX)
                    )
                    and not getattr(state, "consumed", False)
                    and (ready_event := getattr(state, "ready_event", None)) is not None
                    and not ready_event.is_set()
                ):
                    return True
        if has_decisions:
            for rid, decision in reversed(pp_decisions.items()):
                if (
                    not (
                        isinstance(rid, str) and rid.startswith(HEALTH_CHECK_RID_PREFIX)
                    )
                    and (not has_states or rid not in pp_states)
                    and getattr(decision, "name", None) == "TICKETED"
                ):
                    return True
        return False

    lock = getattr(cc, "pp_prefetch_state_lock", None)
    if lock is not None:
        with lock:
            return _any_active()
    return _any_active()


def _hicache_has_pd_prefill_busy_work(
    tc: object,
    lists: Dict[ListKind, Iterable[Req]],
    reserved_bootstrap_reqs: Optional[Iterable[object]],
) -> bool:
    # Stream-fenced write-back copies move out of ongoing_write_through into
    # _fenced_write_acks until their device finish_event completes.
    fenced_acks = getattr(tc, "_fenced_write_acks", None)
    if fenced_acks and any(not ack.finish_event.query() for ack in fenced_acks):
        return True

    # Pipeline-parallel HiCache storage prefetches register tickets in
    # cache_controller.pp_prefetch_states before entering ongoing_prefetch.
    if _has_active_pp_prefetch_ticket(tc):
        return True

    enable_storage = getattr(tc, "enable_storage", False)
    ctx = get_context()
    buffer_mode = (
        ctx.is_config_namespace_published("memory")
        and get_memory().hicache_host_memory_mode == "buffer_only"
    )
    bp = (
        getattr(tc, "buffer_pipeline", None)
        if (enable_storage and buffer_mode)
        else None
    )
    if bp is None:
        # Outside buffer_only mode (including custom registered hierarchical
        # cache backends with their own internal queues), delegate to the
        # cache's transfers_in_flight() contract when available.
        transfers_in_flight = getattr(tc, "transfers_in_flight", None)
        if callable(transfers_in_flight):
            return bool(transfers_in_flight())
        return bool(
            getattr(tc, "queued_backups", None)
            or getattr(tc, "ongoing_write_through", None)
            or getattr(tc, "ongoing_load_back", None)
            or (
                enable_storage
                and (
                    getattr(tc, "ongoing_backup", None)
                    or getattr(tc, "ongoing_prefetch", None)
                )
            )
        )

    if (
        getattr(tc, "queued_backups", None)
        or getattr(tc, "ongoing_write_through", None)
        or getattr(tc, "ongoing_load_back", None)
        or getattr(tc, "ongoing_backup", None)
    ):
        return True
    if bool(
        bp.ongoing_buffer_load_back
        or bp.pending_write_queue
        or bp.inflight_backup_node_ids
        or bp.ongoing_write_through
        or bp.ongoing_backup
    ):
        return True

    ongoing_prefetch = getattr(tc, "ongoing_prefetch", None)
    if not bp.pending_hit_allocs:
        return bool(ongoing_prefetch)

    bootstrap_reqs = lists.get(ListKind.PD_BOOTSTRAP)

    # Production UnifiedRadixCache + BufferModePipeline maintain exact O(1)
    # live-parked handle tracking at park/pop/ongoing_prefetch transitions.
    # Any non-health-check reserved PD_BOOTSTRAP request (_pending_false_rids
    # or _reserved_rids) has already returned True in has_pd_prefill_busy_work().
    has_active_buf = getattr(tc, "has_active_buffer_prefetch", None)
    if callable(has_active_buf):
        active_buf_flag = has_active_buf()
        if isinstance(active_buf_flag, bool):
            if active_buf_flag:
                return True
            if getattr(bootstrap_reqs, "_pending_false_rids", None) is not None:
                return False

    # Exact uncached fallback for minimal mock caches that do not expose
    # UnifiedRadixCache.has_active_buffer_prefetch(): match each parked
    # operation by identity against ongoing_prefetch without iterating
    # ongoing_prefetch (avoiding deleted-slot walks on drained dicts).
    parked_op_ids: Dict[object, int] = {}
    has_reserved_parked = False
    get_by_rid = getattr(bootstrap_reqs, "get_by_rid", None)
    use_rid_index = (
        callable(get_by_rid) and getattr(bootstrap_reqs, "_by_rid", None) is not None
    )
    for op in bp.pending_hit_allocs:
        handle = op.handle
        if ongoing_prefetch is not None:
            info = ongoing_prefetch.get(handle)
            if not _op_matches_ongoing_prefetch(op, info):
                # Stale/aborted or superseded by a newer active prefetch.
                continue
        parked_op_ids[handle] = id(op)
        if not has_reserved_parked and use_rid_index:
            rid = getattr(handle, "rid", None)
            if rid is not None:
                req = get_by_rid(rid)
                if (
                    req is not None
                    and getattr(req, "cache_request_handle", None) == handle
                    and not _is_health_check_req(req)
                    and _is_reserved_bootstrap_req(req, reserved_bootstrap_reqs)
                ):
                    has_reserved_parked = True
    if not has_reserved_parked and not use_rid_index and bootstrap_reqs:
        has_reserved_parked = any(
            not _is_health_check_req(req)
            and getattr(req, "cache_request_handle", None) in parked_op_ids
            and _is_reserved_bootstrap_req(req, reserved_bootstrap_reqs)
            for req in bootstrap_reqs
        )
    has_active_prefetch = bool(
        ongoing_prefetch and len(ongoing_prefetch) > len(parked_op_ids)
    )
    return has_reserved_parked or has_active_prefetch


def has_pd_prefill_busy_work(scheduler: Scheduler) -> bool:
    """Whether a PD prefill scheduler currently has non-bootstrap prefill work.

    Requests held only in ``PD_BOOTSTRAP`` / ``PD_ROOM_WAITERS`` while still
    awaiting a decode reservation (and any completed buffer-mode storage hits
    passively staged or parked for them) wait on a decode engine rather than
    on prefill work, so they do not advance ``total_prefill_busy_us``.
    """
    if batch_has_pd_prefill_work(getattr(scheduler, "running_batch", None)):
        return True
    ctx = get_context()
    if (
        ctx.is_config_namespace_published("schedule")
        and get_schedule().launches_before_result
    ):
        inflight_steps = getattr(scheduler, "inflight_steps", None)
        if inflight_steps and any(
            batch_has_pd_prefill_work(step.batch) for step in inflight_steps
        ):
            return True
    if get_parallel().pp_size > 1:
        running_mbs = getattr(scheduler, "running_mbs", None)
        if running_mbs and any(batch_has_pd_prefill_work(mb) for mb in running_mbs):
            return True
        mbs = getattr(scheduler, "mbs", None)
        if mbs and any(
            batch_has_pd_prefill_work(mb)
            and any(getattr(req, "inflight_steps", 1) > 0 for req in mb.reqs)
            for mb in mbs
            if mb is not None
        ):
            return True
    if getattr(scheduler, "dllm_config", None) is not None:
        if batch_has_pd_prefill_work(getattr(scheduler, "last_batch", None)):
            return True
        dllm_manager = getattr(scheduler, "dllm_manager", None)
        if dllm_manager is not None and any(
            not _is_health_check_req(req) for req in dllm_manager.waiting_queue
        ):
            return True

    lists = _prefill_request_lists(scheduler)
    busy_lists = lists.keys() - _NON_PREFILL_BUSY_LIST_KINDS
    for kind in busy_lists:
        reqs = lists.get(kind)
        if reqs and any(not _is_health_check_req(req) for req in reqs):
            return True

    # A request still in PD_BOOTSTRAP whose decode reservation was observed
    # during move_bootstrapped() while waiting on a prefill metadata buffer is
    # waiting on prefill rather than decode. Production PrefillBootstrapQueue
    # keeps _reserved_rids (and IndexedReqList._pending_false_rids) restricted
    # to live non-health-check members via on_leave, so truthiness is O(1).
    bootstrap_queue = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
    reserved_bootstrap_rids = getattr(bootstrap_queue, "_reserved_rids", None)
    bootstrap_reqs = lists.get(ListKind.PD_BOOTSTRAP)
    if bootstrap_reqs:
        if getattr(bootstrap_reqs, "_pending_false_rids", None):
            return True
        if reserved_bootstrap_rids:
            if getattr(bootstrap_reqs, "_by_rid", None) is not None and getattr(
                bootstrap_reqs, "_on_leave", None
            ) == getattr(bootstrap_queue, "_on_bootstrap_leave", _MISSING):
                return True
            if any(
                not _is_health_check_req(req)
                and getattr(req, "rid", None) in reserved_bootstrap_rids
                for req in bootstrap_reqs
            ):
                return True

    receiver = getattr(scheduler, "request_receiver", None)
    has_pending = getattr(receiver, "has_pending", None)
    if callable(has_pending) and has_pending() is True:
        return True

    uocr_runtime = getattr(scheduler, "uocr_runtime", None)
    if uocr_runtime is not None and uocr_runtime.blocks_flush(ignore_waiting=False):
        return True

    if getattr(scheduler, "enable_hierarchical_cache", False):
        tc = getattr(scheduler, "tree_cache", None)
        if tc is not None and _hicache_has_pd_prefill_busy_work(
            tc,
            lists,
            reserved_bootstrap_rids,
        ):
            return True
    elif getattr(scheduler, "enable_lmcache", False) or (
        ctx.is_config_namespace_published("memory")
        and (get_memory().enable_flexkv or get_memory().radix_cache_backend == "flexkv")
    ):
        has_pending_cache_ops = getattr(
            getattr(scheduler, "tree_cache", None),
            "has_pending_cache_operations",
            None,
        )
        if callable(has_pending_cache_ops) and has_pending_cache_ops() is True:
            return True

    if (
        getattr(scheduler, "enable_unified_cache_external_linker", False)
        and getattr(scheduler.tree_cache, "linker", None) is not None
    ):
        linker = scheduler.tree_cache.linker
        if (
            linker.prefetches
            or linker.pending_offloads
            or getattr(linker, "pending_publications", None)
        ):
            return True

    return False


def _observe_intake_clock(
    scheduler: object, clock: PrefillBusyClock, now_ns: int
) -> bool:
    """Observe monotonic time now_ns on clock; on rollback, flush any completed
    pre-rollback intake sync work, rebase _intake_recv_start_ns, and rebase the
    clock at now_ns (whether currently open or closed)."""
    open_ns = getattr(scheduler, "_intake_recv_start_ns", None)
    rolled_back = (open_ns is not None and now_ns < open_ns) or (
        clock._last_observed_ns is not None and now_ns < clock._last_observed_ns
    )
    if not rolled_back:
        clock._advance_to(now_ns)
        return False
    sync_ns = getattr(scheduler, "_intake_sync_work_ns", 0)
    if sync_ns > 0:
        prev_end_ns = getattr(scheduler, "_intake_sync_end_ns", None)
        if prev_end_ns is None:
            prev_end_ns = (
                clock._last_observed_ns
                if clock._last_observed_ns is not None
                else now_ns
            )
        clock.bank_closed_ns(sync_ns, prev_end_ns)
    scheduler._intake_sync_work_ns = 0
    scheduler._intake_sync_end_ns = None
    if open_ns is not None:
        scheduler._intake_recv_start_ns = now_ns
    clock._advance_to(now_ns)
    if clock._busy_since_ns is None:
        clock._last_close_ns = now_ns
    else:
        clock._busy_since_ns = now_ns
    return True


@contextmanager
def track_pd_prefill_sync_work(
    scheduler: object, req: Optional[object] = None
) -> Iterator[None]:
    """Count a synchronous prefill-side operation (e.g., an external-cache or
    storage lookup that may return a miss before enqueueing into PD_BOOTSTRAP)
    at its execution boundary on a PD prefill engine."""
    if getattr(
        scheduler, "disaggregation_mode", None
    ) != DisaggregationMode.PREFILL or (req is not None and _is_health_check_req(req)):
        yield
        return
    get_clock = getattr(scheduler, "_get_prefill_busy_clock", None)
    if get_clock is None:
        yield
        return
    clock = get_clock()
    if clock._paused:
        yield
        return
    was_open = clock._busy_since_ns is not None
    start_ns = time.monotonic_ns()
    _observe_intake_clock(scheduler, clock, start_ns)
    if not was_open:
        if has_pd_prefill_busy_work(scheduler):
            # Earlier inputs in the same intake pass already created qualifying
            # work (e.g. GRAMMAR): preserve their intake start timestamp before
            # running this lookup, then observe post-check time so a rollback
            # during the pre-lookup check rebases the open span before yield.
            scheduler._intake_sync_work_ns = 0
            scheduler._intake_sync_end_ns = None
            clock._mark_busy(
                getattr(scheduler, "_intake_recv_start_ns", None), start_ns
            )
            _observe_intake_clock(scheduler, clock, time.monotonic_ns())
            was_open = True
        else:
            # Re-sample start_ns right before yield so pre-lookup checks are
            # not charged, observing it so any rollback between the two entry
            # samples or during yield is detected against the latest timestamp.
            start_ns = time.monotonic_ns()
            _observe_intake_clock(scheduler, clock, start_ns)
    try:
        yield
    finally:
        if clock._paused:
            pass
        elif was_open:
            # Observe post-lookup time so an open clock banks the lookup span
            # immediately (including after a pre-lookup rollback rebase).
            _observe_intake_clock(scheduler, clock, time.monotonic_ns())
        elif clock._busy_since_ns is None:
            end_ns = time.monotonic_ns()
            if _observe_intake_clock(scheduler, clock, end_ns) or (end_ns < start_ns):
                start_ns = end_ns
            open_ns = getattr(scheduler, "_intake_recv_start_ns", None)
            if has_pd_prefill_busy_work(scheduler):
                # Qualifying work survived the lookup (e.g. active prefetch):
                # credit from intake start (clamped against prior control
                # fences by _mark_busy) so the receive interval is preserved,
                # and drop any deferred miss duration already covered by it.
                scheduler._intake_sync_work_ns = 0
                scheduler._intake_sync_end_ns = None
                event_ns = start_ns if open_ns is None else min(open_ns, start_ns)
                clock._mark_busy(event_ns, end_ns)
                _observe_intake_clock(scheduler, clock, time.monotonic_ns())
            elif open_ns is not None:
                # Inside ingest_requests(), defer banking miss durations until
                # the pass (or next control fence) finishes so a later hit or
                # GRAMMAR request in the same pass still credits recv_start_ns
                # without moving _last_close_ns forward prematurely.
                if end_ns > start_ns:
                    scheduler._intake_sync_work_ns = getattr(
                        scheduler, "_intake_sync_work_ns", 0
                    ) + (end_ns - start_ns)
                    scheduler._intake_sync_end_ns = end_ns
                _observe_intake_clock(scheduler, clock, time.monotonic_ns())
            else:
                # Direct call outside ingest_requests(): bank only [start_ns, end_ns]
                # captured before the predicate walk.
                clock.bank_closed_ns(max(0, end_ns - start_ns), end_ns)
                _observe_intake_clock(scheduler, clock, time.monotonic_ns())


class PrefillBusyClock:
    """Wall time while a PD prefill engine has prefill work, excluding pauses.

    Observed at scheduler state-transition boundaries (intake receive/lookup/
    control-fence/sync, bootstrap admission polls, step launch/result,
    transfer-queue drain, idle/pause/resume/flush/memory-occupation/role-switch,
    and metric reads). Monotonicity and post-rollback rebasing are guaranteed at
    those transition boundaries without sampling between unrelated internal
    statements inside an already-open span.
    """

    def __init__(self) -> None:
        self._total_ns = 0
        self._busy_since_ns: Optional[int] = None
        self._last_close_ns = 0
        self._last_observed_ns: Optional[int] = None
        self._paused = False

    @property
    def is_open_or_paused(self) -> bool:
        """Whether a busy span is already open or the engine is paused."""
        return self._busy_since_ns is not None or self._paused

    def _now_ns(self) -> int:
        return time.monotonic_ns()

    def _advance_to(self, now_ns: int) -> bool:
        """Bank open-span progress up to now_ns, rebasing across a clock rollback.

        Returns True iff monotonic time moved backward relative to the prior
        observation on this clock.
        """
        clock_rolled_back = (
            self._last_observed_ns is not None and now_ns < self._last_observed_ns
        )
        self._last_observed_ns = now_ns
        if clock_rolled_back:
            self._last_close_ns = now_ns
        if self._busy_since_ns is None:
            return clock_rolled_back
        if clock_rolled_back:
            # Monotonic time moved backward while the span stayed open (e.g.
            # CRIU restore): keep banked time and count post-restore time from now_ns.
            self._busy_since_ns = now_ns
        elif now_ns >= self._busy_since_ns:
            self._total_ns += now_ns - self._busy_since_ns
            self._busy_since_ns = now_ns
        return clock_rolled_back

    def mark_busy(self, event_ns: Optional[int] = None) -> None:
        """Open a busy span at event_ns (default now) unless open or paused."""
        self._mark_busy(event_ns, self._now_ns())

    def _mark_busy(self, event_ns: Optional[int], now_ns: int) -> None:
        """Open a busy span at event_ns, advancing/rebasing against now_ns first."""
        self._advance_to(now_ns)
        if self._busy_since_ns is None and not self._paused:
            if event_ns is None or event_ns > now_ns:
                start_ns = now_ns
            else:
                # A backdated receive start never reopens time already closed.
                start_ns = min(max(event_ns, self._last_close_ns), now_ns)
            # Bank the already-observed [start_ns, now_ns] interval immediately
            # so a subsequent monotonic clock rollback cannot drop it.
            self._total_ns += now_ns - start_ns
            self._busy_since_ns = now_ns

    def mark_idle(self) -> int:
        """Close the open busy span now and return that time."""
        now_ns = self._now_ns()
        self._mark_idle(now_ns)
        return now_ns

    def _mark_idle(self, now_ns: int) -> None:
        """Close the open busy span at now_ns."""
        self._advance_to(now_ns)
        self._busy_since_ns = None
        # Follow the clock, also when a CRIU restore moved it back.
        self._last_close_ns = now_ns

    def bank_closed_ns(self, duration_ns: int, end_ns: int) -> None:
        """Bank a completed closed-clock duration at end_ns without opening."""
        self._advance_to(end_ns)
        if self._busy_since_ns is None and not self._paused:
            if duration_ns > 0:
                self._total_ns += duration_ns
            self._last_close_ns = end_ns

    def pause(self) -> int:
        """Close the open span now and ignore busy marks until resume."""
        now_ns = self._now_ns()
        self._pause(now_ns)
        return now_ns

    def _pause(self, now_ns: int) -> None:
        """Close the open span and ignore busy marks until resume."""
        self._mark_idle(now_ns)
        self._paused = True

    def resume(self, *, busy: bool = True) -> int:
        """Accept busy marks again and reopen now only when prefill work exists."""
        now_ns = self._now_ns()
        self._resume(now_ns, busy=busy)
        return now_ns

    def _resume(self, now_ns: int, *, busy: bool = True) -> None:
        """Accept busy marks again and reopen at now_ns only when busy."""
        self._advance_to(now_ns)
        self._paused = False
        self._last_close_ns = now_ns
        if busy:
            self._mark_busy(now_ns, now_ns)

    def restart(self, total_us: int) -> None:
        """Drop the counted time and continue from total_us now, keeping any pause."""
        self._restart(total_us, self._now_ns())

    def _restart(self, total_us: int, now_ns: int) -> None:
        """Drop the counted time and continue from total_us, keeping any pause."""
        self._total_ns = total_us * 1000
        self._busy_since_ns = None
        self._last_close_ns = now_ns
        self._last_observed_ns = now_ns

    def read_us(self) -> int:
        """Busy microseconds so far, including the open span up to now."""
        return self._read_us(self._now_ns())

    def _read_us(self, now_ns: int) -> int:
        """Busy microseconds so far, including the open span up to now_ns."""
        self._advance_to(now_ns)
        return self._total_ns // 1000
