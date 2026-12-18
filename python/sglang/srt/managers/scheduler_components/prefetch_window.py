"""Bound L3 reads without changing the scheduler's candidate order."""

from __future__ import annotations

import math
from itertools import islice
from typing import TYPE_CHECKING, Callable, Iterable

import msgspec
import torch

from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome
from sglang.srt.mem_cache.capacity import create_prefill_budget

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.scheduler_components.request_list import IndexedReqList
    from sglang.srt.mem_cache.base_prefix_cache import (
        CacheRequestHandle,
        DecLockRefParams,
        TreeLock,
    )
    from sglang.srt.mem_cache.prefill_budget import PrefillBudget
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache


class _Read(msgspec.Struct):
    end: int
    start: Callable[[Req], None]
    waiting_for_write: bool = False


class _Reservation(msgspec.Struct):
    end: int
    host_tokens: int
    device_lock: TreeLock | None = None
    host_lock: tuple[NodeId, DecLockRefParams] | None = None


class _Demand(msgspec.Struct):
    """One candidate's projected charges before issuing its read."""

    length: int
    hit_end: int
    device_tokens: int
    host_tokens: int
    output_tokens: int
    state_slots: int
    request_rows: int

    def fits(self, budget: PrefillBudget, *, page_size: int) -> bool:
        fits, _ = budget.check_prefill(
            total_tokens=budget.ceil_paged_tokens(self.device_tokens)
            + page_size
            + self.output_tokens,
            extend_input_len=self.device_tokens,
            max_new_tokens=self.output_tokens,
            input_tokens=self.length,
            chunk_limit=None,
            state_slots=self.state_slots,
            request_rows=self.request_rows,
        )
        return fits

    def reserve(self, budget: PrefillBudget, *, direct_read: bool) -> None:
        # Direct reads have already allocated their destination pages.
        remaining = (
            max(0, self.length - self.hit_end) if direct_read else self.device_tokens
        )
        budget.reserve(
            remaining,
            self.output_tokens,
            state_slots=self.state_slots,
            request_rows=self.request_rows,
        )


class PrefetchWindow:
    """Lookup results are hints. Only issued reads own pins and a window slot."""

    def __init__(
        self,
        cache: UnifiedRadixCache,
        waiting_queue: IndexedReqList,
        prefetch: Callable[[Req], None],
    ):
        self.cache = cache
        self.waiting_queue = waiting_queue
        self.prefetch = prefetch
        # None means the previous attempt yielded and needs a fresh lookup.
        self.pending: dict[CacheRequestHandle, _Read | None] = {}
        self.active: dict[CacheRequestHandle, _Reservation] = {}
        self._blocked: CacheRequestHandle | None = None
        self._draining: set[CacheRequestHandle] = set()

    def offer(
        self, request: CacheRequestHandle, end: int, start: Callable[[Req], None]
    ) -> None:
        self.pending[request] = _Read(end=end, start=start)

    def protect_device(self, request: CacheRequestHandle, node: NodeId) -> None:
        self.active[request].device_lock = self.cache.lock(node)

    def protect_host(self, request: CacheRequestHandle, node: NodeId) -> None:
        receipt = self.cache.inc_host_lock_ref(node).to_dec_params()
        self.active[request].host_lock = (node, receipt)

    def release(self, request: CacheRequestHandle) -> None:
        self._draining.discard(request)
        if request == self._blocked:
            self._blocked = None
        self.pending.pop(request, None)
        held = self.active.pop(request, None)
        if held is not None:
            self.cache.unlock(held.device_lock)
            if held.host_lock is not None:
                self.cache.dec_host_lock_ref(*held.host_lock)

    def reset(self) -> None:
        self._blocked = None
        self._draining.clear()
        self.pending.clear()
        for handle in tuple(self.active):
            self.release(handle)

    def _withdraw(self, request: CacheRequestHandle) -> None:
        self.cache.finish(request, CacheRequestOutcome.ABORT)

    def yield_capacity(self, blocked: Req | None = None) -> bool:
        """Withdraw one read behind the blocked request in current queue order."""
        if not self.active:
            return False
        # Read issue order may no longer match the scheduler's waiting queue.
        for req in reversed(self.waiting_queue):
            if req is blocked:
                break
            handle = req.cache_request_handle
            if handle not in self.active:
                continue
            self._withdraw(handle)
            # A cancelled Direct Linker writer keeps its pages until the
            # completion poll releases the old handle on every rank.
            if self.cache.has_ongoing_prefetch(handle):
                self._draining.add(handle)
            req.advance_cache_request_handle()
            req.staged_prefetch_plan = None
            req.storage_prefetch_last_match_len = None
            req.storage_hit_length = 0
            req.storage_hit_start = None
            req.host_hit_is_storage = False
            self.pending[req.cache_request_handle] = None
            return True
        return False

    def retry_admission(self, head: Req) -> bool:
        """Give the rejected head first use of the capacity it reclaimed."""
        if self._draining or self.yield_capacity(blocked=head):
            self._blocked = head.cache_request_handle
            return True
        return False

    def deferred(self, request: CacheRequestHandle) -> bool:
        # Waiting for a window slot must not start the backend I/O timeout.
        plan = self.pending.get(request)
        if plan is None:
            return request in self.pending
        return (
            not plan.waiting_for_write
            and self.cache.prefetch_stop_policy != "best_effort"
        )

    def _project_budget(self, running: list[Req], *, ratio: float) -> PrefillBudget:
        # A private projection: never spend admission slots or load back KV.
        budget = create_prefill_budget(
            self.cache.token_to_kv_pool_allocator, self.cache
        )
        decode = [
            max(
                self.cache.page_size,
                math.ceil(PrefillAdder.running_decode_reserve(r, ratio)),
            )
            for r in running
        ]
        budget.total_offset += sum(decode)
        budget.reserve_running_windows(running, max_new_tokens=decode)
        return budget

    def _estimate_demand(
        self, req: Req, *, plan: _Read | None, budget: PrefillBudget, direct: bool
    ) -> _Demand | None:
        handle = req.cache_request_handle
        held = self.active.get(handle)
        if plan is not None:
            req.init_next_round_input(self.cache, cow_mamba=False)
        elif held is None and (
            self.cache.has_ongoing_prefetch(handle)
            or req.prefix_len
            or req.host_hit_length
        ):
            # An earlier lookup or unpinned match must keep its turn.
            return None

        length = len(req.origin_input_ids) + len(req.output_ids)
        resident = req.prefix_len + req.host_hit_length
        hit = plan or held
        end = max(resident, hit.end) if hit else resident
        # Host hits save compute but still need device destinations.
        device = max(req.prefix_len, held.end) if direct and held else req.prefix_len
        return _Demand(
            length=length,
            hit_end=end,
            device_tokens=max(0, length - device),
            host_tokens=0 if direct else end - resident,
            output_tokens=int(PrefillAdder.running_decode_reserve(req, 1.0)),
            state_slots=budget.request_state_slots(req),
            request_rows=budget.request_rows(req),
        )

    def _make_progress(self, head: Req, plan: _Read, running: list[Req]) -> None:
        if not self._draining and self.yield_capacity(blocked=head):
            return
        if running:
            return
        # No running request can free space for the first candidate.
        if self._draining or self.cache.has_pending_device_release():
            # Let the normal admission timeout bound the wait for a write ACK.
            plan.waiting_for_write = True
        else:
            self._withdraw(head.cache_request_handle)

    def _start_read(self, req: Req, *, plan: _Read, demand: _Demand) -> bool:
        handle = req.cache_request_handle
        del self.pending[handle]
        self.active[handle] = _Reservation(
            end=demand.hit_end, host_tokens=demand.host_tokens
        )
        # The backend can synchronously release or re-offer a changed prefix.
        plan.start(req)
        return handle in self.active

    def advance(
        self,
        candidates: Iterable[Req],
        *,
        limit: int,
        tokens: int,
        running: list[Req],
        ratio: float,
    ) -> None:
        if len(self.active) >= limit:
            # A priority change may put a new head ahead of a full window.
            head = next(iter(candidates), None)
            if head is not None and head.cache_request_handle in self.pending:
                self.yield_capacity(blocked=head)
            return

        budget = self._project_budget(running, ratio=ratio)
        host_limit = self.cache.prefetch_host_capacity()
        direct = host_limit is None
        host_left = (host_limit or 0) - sum(h.host_tokens for h in self.active.values())

        for index, req in enumerate(islice(candidates, limit)):
            if tokens <= 0 or not self.pending or len(self.active) >= limit:
                break
            handle = req.cache_request_handle
            # Actual admission can be tighter than our projection. Do not
            # re-pin the tail ahead of the head that just freed those pages.
            if handle == self._blocked and handle not in self.pending:
                break
            plan = self.pending.get(handle)
            if plan is None and handle in self.pending:
                del self.pending[handle]
                self.prefetch(req)
                plan = self.pending.get(handle)
                if plan is None:
                    # A miss or asynchronous lookup has no read to price yet.
                    break
            demand = self._estimate_demand(req, plan=plan, budget=budget, direct=direct)
            if demand is None:
                break
            tokens -= max(1, demand.length - demand.hit_end)
            if plan is None:
                demand.reserve(budget, direct_read=False)
                continue
            if host_limit is not None and demand.host_tokens > host_limit:
                self._withdraw(handle)
                break

            # Price only newly protected pages. Keep the prefix pinned until
            # the backend has acquired its own lock or declined the read.
            lock = self.cache.lock(req.last_node)
            try:
                fits = demand.fits(budget, page_size=self.cache.page_size)
                if direct:
                    # Free device capacity can differ across ranks. Even a
                    # rank that cannot fit must vote before its peers enter
                    # the linker's allocation collective.
                    ready = torch.tensor(fits, dtype=torch.int)
                    self.cache._all_reduce_attn_groups(
                        ready, torch.distributed.ReduceOp.MIN
                    )
                    fits = bool(ready.item())
                if not fits or demand.host_tokens > host_left:
                    if index == 0:
                        self._make_progress(req, plan, running)
                    break
                if not self._start_read(req, plan=plan, demand=demand):
                    break
                host_left -= demand.host_tokens
            finally:
                self.cache.unlock(lock)
            demand.reserve(budget, direct_read=direct)
