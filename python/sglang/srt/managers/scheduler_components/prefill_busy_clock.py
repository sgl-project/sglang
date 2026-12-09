"""Busy time of a disaggregated prefill engine, excluding pauses and bootstrap-only waits."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Dict, Iterable, Optional

from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.runtime_context import get_memory, get_parallel, get_schedule

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler


# Lists whose membership alone does not mean a PD prefill engine has prefill
# work: PD_BOOTSTRAP and PD_ROOM_WAITERS await a decode reservation before
# holding any prefill KV or running a forward; decode-only PD_* lists belong to
# the decode role; DLLM and UOCR lists are checked by dedicated predicates below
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
        ListKind.DLLM,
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


def has_pd_prefill_busy_work(scheduler: Scheduler) -> bool:
    """Whether a PD prefill scheduler currently has non-bootstrap prefill work.

    Requests held only in ``PD_BOOTSTRAP`` / ``PD_ROOM_WAITERS`` (and any
    completed buffer-mode storage hits passively staged or parked for them)
    wait on a decode engine to reserve room rather than on prefill work, so
    they do not advance ``total_prefill_busy_us``.
    """
    if batch_has_pd_prefill_work(getattr(scheduler, "running_batch", None)):
        return True
    if get_schedule().launches_before_result:
        result_queue = getattr(scheduler, "result_queue", None)
        if result_queue and any(
            batch_has_pd_prefill_work(batch) for batch, _ in result_queue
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
            req.kv.holds_kv for req in dllm_manager.waiting_queue
        ):
            return True

    lists = _prefill_request_lists(scheduler)
    busy_lists = lists.keys() - _NON_PREFILL_BUSY_LIST_KINDS
    for kind in busy_lists:
        reqs = lists.get(kind)
        if reqs and any(not _is_health_check_req(req) for req in reqs):
            return True

    receiver = getattr(scheduler, "request_receiver", None)
    has_pending = getattr(receiver, "has_pending", None)
    if callable(has_pending) and has_pending() is True:
        return True

    uocr_runtime = getattr(scheduler, "uocr_runtime", None)
    if uocr_runtime is not None and uocr_runtime.blocks_flush(ignore_waiting=False):
        return True

    if getattr(scheduler, "enable_hierarchical_cache", False):
        tc = scheduler.tree_cache
        if len(tc.ongoing_write_through) > 0 or len(tc.ongoing_load_back) > 0:
            return True
        # Stream-fenced write-back copies move out of ongoing_write_through into
        # _fenced_write_acks until their device finish_event completes.
        fenced_acks = getattr(tc, "_fenced_write_acks", None)
        if fenced_acks and any(not ack.finish_event.query() for ack in fenced_acks):
            return True
        if getattr(tc, "enable_storage", False):
            if len(tc.ongoing_backup) > 0:
                return True
            buffer_mode = get_memory().hicache_host_memory_mode == "buffer_only"
            bp = getattr(tc, "buffer_pipeline", None) if buffer_mode else None
            if tc.ongoing_prefetch:
                if bp is not None and bp.pending_hit_allocs:
                    # In buffer_only mode, completed L3 hit queries whose host
                    # bounce allocation is deferred stay registered in
                    # ongoing_prefetch while sitting in pending_hit_allocs.
                    parked_handles = {op.handle for op in bp.pending_hit_allocs}
                    if tc.ongoing_prefetch.keys() - parked_handles:
                        return True
                else:
                    return True
            if bp is not None and bool(
                bp.ongoing_buffer_load_back
                or bp.pending_write_queue
                or bp.inflight_backup_node_ids
                or bp.ongoing_write_through
                or bp.ongoing_backup
            ):
                return True
    elif getattr(scheduler, "enable_lmcache", False):
        if scheduler.tree_cache.has_pending_cache_operations():
            return True

    if (
        getattr(scheduler, "enable_unified_cache_external_linker", False)
        and getattr(scheduler.tree_cache, "linker", None) is not None
    ):
        linker = scheduler.tree_cache.linker
        if linker.prefetches or linker.pending_offloads:
            return True

    return False


class PrefillBusyClock:
    """Wall time while a PD prefill engine has prefill work, excluding pauses."""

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

    def _advance_to(self, now_ns: int) -> None:
        """Bank open-span progress up to now_ns, rebasing across a clock rollback."""
        clock_rolled_back = (
            self._last_observed_ns is not None and now_ns < self._last_observed_ns
        )
        self._last_observed_ns = now_ns
        if clock_rolled_back:
            self._last_close_ns = now_ns
        if self._busy_since_ns is None:
            return
        if now_ns >= self._busy_since_ns:
            self._total_ns += now_ns - self._busy_since_ns
            self._busy_since_ns = now_ns
        elif clock_rolled_back:
            # Monotonic time moved backward while the span stayed open (e.g.
            # CRIU restore): keep banked time and count post-restore time from now_ns.
            self._busy_since_ns = now_ns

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
                start_ns = max(event_ns, self._last_close_ns)
            self._busy_since_ns = start_ns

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

    def pause(self) -> None:
        """Close the open span now and ignore busy marks until resume."""
        self._pause(self._now_ns())

    def _pause(self, now_ns: int) -> None:
        """Close the open span and ignore busy marks until resume."""
        self._mark_idle(now_ns)
        self._paused = True

    def resume(self, *, busy: bool = True) -> None:
        """Accept busy marks again and reopen now only when prefill work exists."""
        self._resume(self._now_ns(), busy=busy)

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
