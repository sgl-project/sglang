"""Write a request's multimodal features to /dev/shm under a byte budget.

A segment's pages stay allocated until every scheduler rank drops its mapping,
which happens when the request finishes or is aborted. The tokenizer learns that
from the request's terminal output, so a lease taken here is held on the
request's state until then.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from http import HTTPStatus
from typing import Callable, Optional, Sequence

from sglang.srt.managers.mm_utils import (
    plan_shm_feature_bytes,
    refresh_cached_shm_refs,
    shm_feature_writes,
    try_wrap_shm,
    wrap_cached_shm_features,
    wrap_shm_features,
)
from sglang.srt.multimodal.transport.paired_shm_cache import (
    SharedShmBudgetLeaseHandle,
    ShmFeatureSenderCache,
)
from sglang.srt.utils.process import available_cpu_count

logger = logging.getLogger(__name__)

_SHM_DIR = "/dev/shm"
# Below this, the tmpfs size is the bound, as on Docker's 64 MiB default. Arbitrary.
_MIN_AUTO_SHM_BYTES = 1 << 30
# Room left for other /dev/shm users (NCCL, other servers). Arbitrary.
_AUTO_SHM_FRACTION = 0.5
# Measured on a 2-socket EPYC: fanning nine 9.44 MiB segments out to 8 threads
# writes them 3.2x faster than one; 4 threads, 2.4x.
_MAX_WRITE_THREADS = 8
# Small multi-segment requests (up to 4 segments and under 64 MiB, e.g. four
# 1280x720 images = 41.6 MiB) still pwrite in parallel on the pool, but wait
# synchronously so saturated closed-loop workloads (c32) do not reorder
# dispatches or stack extra preprocessed tensors in tokenizer RssAnon.
_ASYNC_WRITE_MIN_SEGMENTS = 5
_ASYNC_WRITE_MIN_BYTES = 64 << 20
_WAIT_LOG_INTERVAL_S = 60.0


class ShmBudgetRejectedError(Exception):
    """Raised when waiting for SHM budget exceeds queue limits or waiting timeout."""

    def __init__(
        self,
        message: str,
        *,
        status_code: HTTPStatus = HTTPStatus.SERVICE_UNAVAILABLE,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class _PendingHandlesGate:
    """Thread-safe handle recorder that immediately unlinks late writes after close.

    CPython's ThreadPoolExecutor.submit() enqueues the work item before spawning
    a worker thread; if thread creation fails (e.g. PID limit), an existing
    worker can still pick up that untracked work item after cleanup runs.
    Closing this gate before cleanup guarantees any late handle unlinks itself.
    """

    __slots__ = ("_lock", "_closed", "_handles")

    def __init__(self, handles: list) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._handles = handles

    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def add_or_unlink(self, pointer) -> bool:
        with self._lock:
            if not self._closed:
                self._handles.append(pointer)
                return True
        pointer.close_and_unlink()
        return False

    def close(self) -> None:
        with self._lock:
            self._closed = True


def _write_one_segment(
    tensor,
    *,
    precomputed_hash,
    gate: _PendingHandlesGate,
):
    if gate.is_closed():
        return None
    pointer = try_wrap_shm(
        tensor,
        precomputed_hash=precomputed_hash,
        pending_handles=None,
        use_pwrite=True,
    )
    if pointer is not None and not gate.add_or_unlink(pointer):
        return None
    return pointer


def resolve_shm_budget_bytes(
    *, requested_mb: int, tokenizer_worker_num: int
) -> Optional[int]:
    """This tokenizer worker's share of the budget; None means unbounded."""
    if requested_mb < 0:
        return None
    if requested_mb > 0:
        total = requested_mb << 20
    else:
        try:
            stat = os.statvfs(_SHM_DIR)
        except OSError:
            return None
        shm_bytes = stat.f_blocks * stat.f_frsize
        if shm_bytes < _MIN_AUTO_SHM_BYTES:
            return None
        total = int(shm_bytes * _AUTO_SHM_FRACTION)
    return max(1, total // max(1, tokenizer_worker_num))


def _describe_shm_size() -> str:
    try:
        stat = os.statvfs(_SHM_DIR)
    except OSError:
        return "unavailable"
    return f"{stat.f_blocks * stat.f_frsize / (1 << 30):.1f} GiB"


class ShmBudgetLease:
    """Bytes a request holds in /dev/shm; ``release`` is idempotent."""

    __slots__ = ("_budget", "nbytes", "_shared")

    def __init__(
        self,
        budget: Optional[ShmByteBudget],
        nbytes: int,
        shared: tuple[SharedShmBudgetLeaseHandle, ...] = (),
    ) -> None:
        self._budget = budget if nbytes > 0 else None
        self.nbytes = nbytes
        self._shared = shared

    def split(self, nbytes: int) -> ShmBudgetLease:
        assert self._budget is not None and 0 < nbytes <= self.nbytes
        budget = self._budget
        self.nbytes -= nbytes
        if self.nbytes == 0:
            self._budget = None
        return ShmBudgetLease(budget, nbytes)

    def trim_to(self, target_bytes: int) -> None:
        assert 0 <= target_bytes <= self.nbytes
        excess = self.nbytes - target_bytes
        if excess == 0:
            return
        budget, self.nbytes = self._budget, target_bytes
        if target_bytes == 0:
            self._budget = None
        if budget is not None:
            budget._release(excess)

    def absorb(self, other: ShmBudgetLease) -> None:
        assert other._budget is not None and not other._shared
        assert self._budget is None or self._budget is other._budget
        self._budget, self.nbytes = other._budget, self.nbytes + other.nbytes
        other._budget, other.nbytes = None, 0

    def attach_shared(self, handles: tuple[SharedShmBudgetLeaseHandle, ...]) -> None:
        self._shared = self._shared + handles if self._shared else handles

    def release(self, *, threadsafe: bool = False) -> None:
        budget, nbytes, self._budget, self.nbytes = self._budget, self.nbytes, None, 0
        shared, self._shared = self._shared, ()
        if budget is not None and nbytes > 0:
            if threadsafe:
                budget._release_threadsafe(nbytes)
            else:
                budget._release(nbytes)
        for handle in shared:
            handle.release(threadsafe=threadsafe)

    def __del__(self):
        # Backstop for a state dropped on a path that never released it;
        # the finalizer may run on any thread.
        self.release(threadsafe=True)


class _BudgetWaiter:
    __slots__ = (
        "rids",
        "nbytes",
        "future",
        "priority",
        "enqueued_at",
        "request_count",
    )

    def __init__(
        self,
        *,
        rids: frozenset[str],
        nbytes: int,
        future: asyncio.Future[bool],
        priority: int,
        enqueued_at: float,
        request_count: int,
    ) -> None:
        self.rids = rids
        self.nbytes = nbytes
        self.future = future
        self.priority = priority
        self.enqueued_at = enqueued_at
        self.request_count = request_count


class ShmByteBudget:
    """A byte-weighted FIFO semaphore on the event loop.

    A request larger than the whole budget is admitted once nothing else is
    held, so it runs alone and admission never deadlocks.
    """

    def __init__(self, capacity_bytes: int) -> None:
        self.capacity_bytes = capacity_bytes
        self.held_bytes = 0
        self._waiters: deque[_BudgetWaiter] = deque()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._last_wait_log = float("-inf")

    def live_waiter_count(self) -> int:
        return sum(w.request_count for w in self._waiters if not w.future.done())

    def try_acquire(self, nbytes: int) -> Optional[ShmBudgetLease]:
        if not self._waiters and self._fits(nbytes):
            self.held_bytes += nbytes
            return ShmBudgetLease(self, nbytes)
        return None

    def try_acquire_batch(
        self, sizes: Sequence[int]
    ) -> Optional[list[Optional[ShmBudgetLease]]]:
        total = sum(sizes)
        if total == 0:
            return [None for _ in sizes]
        if not self._waiters and self._fits(total):
            self.held_bytes += total
            return [ShmBudgetLease(self, s) if s > 0 else None for s in sizes]
        return None

    async def acquire(
        self,
        nbytes: int,
        *,
        rid: Optional[str] = None,
        max_queued: Optional[int] = None,
        existing_queued: int = 0,
        priority: int = 0,
        enable_priority_scheduling: bool = False,
        schedule_low_priority_values_first: bool = False,
        timeout_s: Optional[float] = None,
        on_wait_start: Optional[Callable[[], None]] = None,
        on_wait_end: Optional[Callable[[bool], None]] = None,
    ) -> Optional[ShmBudgetLease]:
        self._loop = asyncio.get_running_loop()
        if not self._waiters and self._fits(nbytes):
            self.held_bytes += nbytes
            return ShmBudgetLease(self, nbytes)
        admitted = await self._enqueue_and_wait(
            nbytes,
            rids=frozenset((rid,)) if rid is not None else frozenset(),
            request_count=1,
            max_queued=max_queued,
            existing_queued=existing_queued,
            priority=priority,
            enable_priority_scheduling=enable_priority_scheduling,
            schedule_low_priority_values_first=schedule_low_priority_values_first,
            timeout_s=timeout_s,
            on_wait_start=on_wait_start,
            on_wait_end=on_wait_end,
        )
        if not admitted:
            return None
        return ShmBudgetLease(self, nbytes)

    async def acquire_batch(
        self,
        sizes: Sequence[int],
        *,
        rids: Sequence[str] = (),
        max_queued: Optional[int] = None,
        existing_queued: int = 0,
        priority: int = 0,
        enable_priority_scheduling: bool = False,
        schedule_low_priority_values_first: bool = False,
        timeout_s: Optional[float] = None,
        on_wait_start: Optional[Callable[[], None]] = None,
        on_wait_end: Optional[Callable[[bool], None]] = None,
    ) -> Optional[list[Optional[ShmBudgetLease]]]:
        """Acquire bytes for a whole batch atomically and split into per-item leases."""
        self._loop = asyncio.get_running_loop()
        total = sum(sizes)
        if total == 0:
            return [None for _ in sizes]
        if not self._waiters and self._fits(total):
            self.held_bytes += total
            return [ShmBudgetLease(self, s) if s > 0 else None for s in sizes]
        admitted = await self._enqueue_and_wait(
            total,
            rids=frozenset(rids),
            request_count=max(1, len(sizes)),
            max_queued=max_queued,
            existing_queued=existing_queued,
            priority=priority,
            enable_priority_scheduling=enable_priority_scheduling,
            schedule_low_priority_values_first=schedule_low_priority_values_first,
            timeout_s=timeout_s,
            on_wait_start=on_wait_start,
            on_wait_end=on_wait_end,
        )
        if not admitted:
            return None
        return [ShmBudgetLease(self, s) if s > 0 else None for s in sizes]

    async def _enqueue_and_wait(
        self,
        nbytes: int,
        *,
        rids: frozenset[str],
        request_count: int,
        max_queued: Optional[int],
        existing_queued: int,
        priority: int,
        enable_priority_scheduling: bool,
        schedule_low_priority_values_first: bool,
        timeout_s: Optional[float],
        on_wait_start: Optional[Callable[[], None]],
        on_wait_end: Optional[Callable[[bool], None]],
    ) -> bool:
        assert self._loop is not None
        self._prune_done_waiters()
        if max_queued is not None:
            live_waiters = self.live_waiter_count()
            if existing_queued + live_waiters + request_count > max_queued:
                evicted = False
                if (
                    enable_priority_scheduling
                    and request_count == 1
                    and live_waiters > 0
                    and existing_queued + live_waiters <= max_queued
                ):
                    direction = 1 if schedule_low_priority_values_first else -1
                    candidates = [
                        w
                        for w in self._waiters
                        if not w.future.done() and w.request_count == 1
                    ]
                    if candidates:
                        candidate = max(
                            candidates,
                            key=lambda w: (direction * w.priority, w.enqueued_at),
                        )
                        if direction * priority < direction * candidate.priority:
                            self._waiters.remove(candidate)
                            candidate.future.set_exception(
                                ShmBudgetRejectedError(
                                    "The request is aborted by a higher priority request."
                                )
                            )
                            evicted = True
                if not evicted:
                    raise ShmBudgetRejectedError("The request queue is full.")

        self._log_wait(nbytes)
        waiter: asyncio.Future[bool] = self._loop.create_future()
        entry = _BudgetWaiter(
            rids=rids,
            nbytes=nbytes,
            future=waiter,
            priority=priority,
            enqueued_at=time.monotonic(),
            request_count=request_count,
        )
        self._waiters.append(entry)
        admitted = False
        try:
            if on_wait_start is not None:
                on_wait_start()
            if timeout_s is not None and timeout_s > 0:
                admitted = await asyncio.wait_for(waiter, timeout=timeout_s)
            else:
                admitted = await waiter
        except asyncio.TimeoutError:
            self._cleanup_waiter(entry)
            raise ShmBudgetRejectedError("Request waiting timeout reached.") from None
        except BaseException:
            self._cleanup_waiter(entry)
            raise
        finally:
            if on_wait_end is not None:
                on_wait_end(admitted)
        return admitted

    def _cleanup_waiter(self, entry: _BudgetWaiter) -> None:
        waiter = entry.future
        if (
            waiter.done()
            and not waiter.cancelled()
            and waiter.exception() is None
            and waiter.result() is True
        ):
            # Admitted, then cancelled or timed out before resuming.
            self._release(entry.nbytes)
        else:
            # A release, eviction, or abort may already have dropped the entry.
            if entry in self._waiters:
                self._waiters.remove(entry)
            self._admit_waiters()

    def _prune_done_waiters(self) -> None:
        while self._waiters and self._waiters[0].future.done():
            self._waiters.popleft()

    def cancel_waiters(self, rids: set[str]) -> int:
        """Wake queued waiters covered by ``rids`` without admitting them, then admit peers."""
        if not self._waiters or not rids:
            return 0
        cancelled = 0
        remaining: deque[_BudgetWaiter] = deque()
        while self._waiters:
            entry = self._waiters.popleft()
            if entry.rids and entry.rids.issubset(rids):
                if not entry.future.done():
                    entry.future.set_result(False)
                cancelled += 1
            else:
                remaining.append(entry)
        self._waiters = remaining
        if cancelled:
            self._admit_waiters()
        return cancelled

    def _fits(self, nbytes: int) -> bool:
        return self.held_bytes == 0 or self.held_bytes + nbytes <= self.capacity_bytes

    def _release(self, nbytes: int) -> None:
        self.held_bytes -= nbytes
        self._admit_waiters()

    def _release_threadsafe(self, nbytes: int) -> None:
        loop = self._loop
        try:
            if loop is not None and not loop.is_closed():
                loop.call_soon_threadsafe(self._release, nbytes)
        except RuntimeError:
            pass  # The loop closed at shutdown.

    def _admit_waiters(self) -> None:
        while self._waiters:
            entry = self._waiters[0]
            if entry.future.done():
                self._waiters.popleft()
                continue
            if not self._fits(entry.nbytes):
                return
            self._waiters.popleft()
            self.held_bytes += entry.nbytes
            entry.future.set_result(True)

    def _log_wait(self, nbytes: int) -> None:
        now = time.monotonic()
        if now - self._last_wait_log < _WAIT_LOG_INTERVAL_S:
            return
        self._last_wait_log = now
        logger.warning(
            "Multimodal features (%.1f MiB) wait for the /dev/shm budget: "
            "%.1f of %.1f MiB held by unfinished requests. Raise "
            "--mm-feature-shm-budget-mb or the /dev/shm size to admit more.",
            nbytes / (1 << 20),
            self.held_bytes / (1 << 20),
            self.capacity_bytes / (1 << 20),
        )


class ShmFeatureWriter:
    """Writes features under the budget, a request's segments in parallel."""

    @classmethod
    def from_config(
        cls, *, requested_mb: int, tokenizer_worker_num: int
    ) -> Optional[ShmFeatureWriter]:
        """None without a budget: features are then written on the event loop,
        whose stall is the only bound on what waits for /dev/shm."""
        budget_bytes = resolve_shm_budget_bytes(
            requested_mb=requested_mb, tokenizer_worker_num=tokenizer_worker_num
        )
        if budget_bytes is None:
            logger.info(
                "Multimodal /dev/shm feature budget: off, features are written on "
                "the event loop (--mm-feature-shm-budget-mb %d, /dev/shm %s).",
                requested_mb,
                _describe_shm_size(),
            )
            return None
        logger.info(
            "Multimodal /dev/shm feature budget: %.0f MiB per tokenizer worker "
            "(--mm-feature-shm-budget-mb %d, /dev/shm %s, %d tokenizer workers).",
            budget_bytes / (1 << 20),
            requested_mb,
            _describe_shm_size(),
            tokenizer_worker_num,
        )
        return cls(budget_bytes=budget_bytes)

    def __init__(self, *, budget_bytes: int) -> None:
        self.budget = ShmByteBudget(budget_bytes)
        self._executor = self._new_executor()
        self._has_worker = False
        self._closed = False

    @staticmethod
    def _new_executor() -> ThreadPoolExecutor:
        return ThreadPoolExecutor(
            max_workers=max(1, min(_MAX_WRITE_THREADS, available_cpu_count() // 2)),
            thread_name_prefix="sglang-mm-shm",
        )

    def shutdown(self) -> None:
        self._closed = True
        self._executor.shutdown(wait=False)

    async def acquire_batch(
        self,
        objs: Sequence,
        *,
        rids: Sequence[str] = (),
        shm_cache_sender: Optional[ShmFeatureSenderCache] = None,
        shm_cache_generations: Optional[Sequence[Optional[int]]] = None,
        block_on_budget: bool = True,
        max_queued: Optional[int] = None,
        existing_queued: int = 0,
        priority: int = 0,
        enable_priority_scheduling: bool = False,
        schedule_low_priority_values_first: bool = False,
        timeout_s: Optional[float] = None,
        on_wait_start: Optional[Callable[[], None]] = None,
        on_wait_end: Optional[Callable[[bool], None]] = None,
    ) -> tuple[Optional[list[Optional[ShmBudgetLease]]], bool]:
        """Reserve SHM budget for ``objs`` before entering a guarded batch region.

        Returns ``(leases, force_inline)``. When ``block_on_budget`` is False
        and the batch does not fit immediately, returns ``(None, True)`` so the
        caller falls back to inline feature transport without blocking.
        """
        assumed_promoted: dict[bytes, int] = {}
        assumed_seen: set[bytes] = set()
        gens = shm_cache_generations
        sizes = [
            plan_shm_feature_bytes(
                obj,
                shm_cache_sender=shm_cache_sender,
                shm_cache_generation=gens[i] if gens is not None else None,
                assumed_promoted=assumed_promoted,
                assumed_seen=assumed_seen,
            )
            for i, obj in enumerate(objs)
        ]
        if not block_on_budget:
            leases = self.budget.try_acquire_batch(sizes)
            if leases is None:
                return None, True
            return leases, False
        leases = await self.budget.acquire_batch(
            sizes,
            rids=rids,
            max_queued=max_queued,
            existing_queued=existing_queued,
            priority=priority,
            enable_priority_scheduling=enable_priority_scheduling,
            schedule_low_priority_values_first=schedule_low_priority_values_first,
            timeout_s=timeout_s,
            on_wait_start=on_wait_start,
            on_wait_end=on_wait_end,
        )
        return leases, False

    def _finalize_lease(
        self, lease: Optional[ShmBudgetLease], handles: list[SharedShmBudgetLeaseHandle]
    ) -> Optional[ShmBudgetLease]:
        if lease is not None and lease.nbytes > 0:
            if handles:
                lease.attach_shared(tuple(handles))
            return lease
        return ShmBudgetLease(None, 0, shared=tuple(handles)) if handles else None

    async def write(
        self,
        obj,
        *,
        pending_handles: list,
        shm_cache_sender: Optional[ShmFeatureSenderCache] = None,
        shm_cache_leases: Optional[list] = None,
        shm_cache_generation: Optional[int] = None,
        rid: Optional[str] = None,
        is_aborted: Optional[Callable[[], bool]] = None,
        preacquired_lease: Optional[ShmBudgetLease] = None,
        block_on_budget: bool = True,
        force_inline: bool = False,
        max_queued: Optional[int] = None,
        existing_queued: int = 0,
        priority: int = 0,
        enable_priority_scheduling: bool = False,
        schedule_low_priority_values_first: bool = False,
        timeout_s: Optional[float] = None,
        on_wait_start: Optional[Callable[[], None]] = None,
        on_wait_end: Optional[Callable[[bool], None]] = None,
    ) -> Optional[ShmBudgetLease]:
        """Wrap ``obj``'s features; the caller owns the returned lease.

        Segments created here are in ``pending_handles``, also on failure.
        """
        if is_aborted is not None and is_aborted():
            if preacquired_lease is not None:
                preacquired_lease.release()
            return None

        budget_handles: list[SharedShmBudgetLeaseHandle] = []
        lease_start = len(shm_cache_leases) if shm_cache_leases is not None else 0
        lease: Optional[ShmBudgetLease] = preacquired_lease
        inline_fallback = force_inline
        if inline_fallback and lease is not None:
            lease.release()
            lease = None

        # 1. reserve ShmByteBudget before mutating obj, pinning cache entries, or
        # assigning sequence numbers; revalidate after any await in case a flush
        # or eviction invalidated a warm hit while waiting
        can_block = block_on_budget and preacquired_lease is None
        deadline = (
            time.monotonic() + timeout_s if (timeout_s and timeout_s > 0) else None
        )
        replan_attempts = 0
        while not inline_fallback:
            needed = plan_shm_feature_bytes(
                obj,
                shm_cache_sender=None if replan_attempts >= 2 else shm_cache_sender,
                shm_cache_generation=shm_cache_generation,
            )
            if needed == 0:
                if lease is not None:
                    lease.release()
                    lease = None
                break
            held = lease.nbytes if lease is not None else 0
            if held >= needed:
                assert lease is not None
                lease.trim_to(needed)
                break
            if lease is not None:
                if (extra := self.budget.try_acquire(needed - held)) is not None:
                    lease.absorb(extra)
                    break
                lease.release()
                lease = None
            if not can_block:
                lease = self.budget.try_acquire(needed)
                inline_fallback = lease is None
                break
            wait_timeout = None
            if deadline is not None:
                wait_timeout = deadline - time.monotonic()
                if wait_timeout <= 0:
                    raise ShmBudgetRejectedError("Request waiting timeout reached.")
            lease = await self.budget.acquire(
                needed,
                rid=rid,
                max_queued=max_queued,
                existing_queued=existing_queued,
                priority=priority,
                enable_priority_scheduling=enable_priority_scheduling,
                schedule_low_priority_values_first=schedule_low_priority_values_first,
                timeout_s=wait_timeout,
                on_wait_start=on_wait_start,
                on_wait_end=on_wait_end,
            )
            if lease is None:
                return None
            if is_aborted is not None and is_aborted():
                lease.release()
                return None
            if shm_cache_sender is None:
                break
            replan_attempts += 1

        # 2. commit cached refs, then write remaining one-shot segments (using
        # off-loop parallel pwrite for multi-segment misses)
        has_cache = shm_cache_sender is not None and shm_cache_leases is not None
        try:
            if has_cache:
                can_promo = not inline_fallback and bool(lease and lease.nbytes > 0)
                b_lease = lease if lease is not None else ShmBudgetLease(None, 0)
                wrap_cached_shm_features(
                    obj,
                    shm_cache_sender=shm_cache_sender,
                    shm_cache_leases=shm_cache_leases,
                    shm_cache_generation=shm_cache_generation,
                    allow_promote=can_promo,
                    budget_lease=b_lease,
                    budget_handles=budget_handles,
                )
            if inline_fallback:
                wrap_shm_features(obj, force_inline=True)
                return self._finalize_lease(None, budget_handles)
            writes = shm_feature_writes(obj)
            rem = sum(t.numel() * t.element_size() for t, _ in writes)
            held = lease.nbytes if lease is not None else 0
            if rem < held and lease is not None:
                lease.trim_to(rem)
                if lease.nbytes == 0:
                    lease = None
            elif rem > held:
                extra = self.budget.try_acquire(rem - held)
                if extra is not None:
                    lease = extra if lease is None else (lease.absorb(extra) or lease)
                else:
                    if lease is not None:
                        lease.release()
                    wrap_shm_features(obj, force_inline=True)
                    return self._finalize_lease(None, budget_handles)
            if len(writes) <= 1:
                # Measured on Qwen3-VL-8B: one image per request at c32 served
                # 7% fewer requests per second with the segment on a thread.
                wrap_shm_features(obj, pending_handles=pending_handles)
            elif (
                len(writes) < _ASYNC_WRITE_MIN_SEGMENTS and rem < _ASYNC_WRITE_MIN_BYTES
            ):
                written = self._write_on_threads_sync(writes, pending_handles)
                wrap_shm_features(obj, written=iter(written))
            else:
                written = await self._write_on_threads(writes, pending_handles)
                if has_cache and len(shm_cache_leases) > lease_start:
                    refresh_cached_shm_refs(obj, shm_cache_sender)
                wrap_shm_features(obj, written=iter(written))
        except BaseException:
            if lease is not None:
                lease.release()
            for handle in budget_handles:
                handle.release()
            if shm_cache_leases is not None:
                while len(shm_cache_leases) > lease_start:
                    shm_cache_leases.pop().release()
            raise
        return self._finalize_lease(lease, budget_handles)

    def _submit_contiguous(
        self, writes, gate: _PendingHandlesGate
    ) -> tuple[list[Future], Optional[BaseException]]:
        # Torch work stays on this thread: on another, it starts an OpenMP pool.
        # Materialize all contiguous views before submitting so an error on a
        # later tensor cannot leave earlier threads creating segments after the
        # caller's cleanup runs.
        contiguous = [
            (tensor.contiguous(), precomputed_hash)
            for tensor, precomputed_hash in writes
        ]
        jobs: list[Future] = []
        submit_error: Optional[BaseException] = None
        try:
            for tensor, precomputed_hash in contiguous:
                jobs.append(
                    self._executor.submit(
                        _write_one_segment,
                        tensor,
                        precomputed_hash=precomputed_hash,
                        gate=gate,
                    )
                )
                self._has_worker = True
        except BaseException as exc:
            # submit enqueues before starting the first worker. Without one,
            # the queued item would retain its tensor after we return the
            # budget. Once a worker exists it can drain late items via the
            # gate, and cancelling the whole queue would affect other requests.
            if not self._has_worker and not self._closed:
                self._executor.shutdown(wait=False, cancel_futures=True)
                self._executor = self._new_executor()
            submit_error = exc
            for job in jobs:
                job.cancel()
        return jobs, submit_error

    def _write_on_threads_sync(self, writes, pending_handles: list) -> list:
        gate = _PendingHandlesGate(pending_handles)
        try:
            jobs, submit_error = self._submit_contiguous(writes, gate)
            if not jobs:
                if submit_error is not None:
                    raise submit_error
                return []
            if submit_error is not None:
                for job in jobs:
                    try:
                        job.result()
                    except BaseException:
                        pass
                raise submit_error
            results = []
            first_error: Optional[BaseException] = None
            for job in jobs:
                try:
                    results.append(job.result())
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
            if first_error is not None:
                raise first_error
            return results
        finally:
            gate.close()

    async def _write_on_threads(self, writes, pending_handles: list) -> list:
        gate = _PendingHandlesGate(pending_handles)
        try:
            jobs, submit_error = self._submit_contiguous(writes, gate)
            if not jobs:
                if submit_error is not None:
                    raise submit_error
                return []
            done = asyncio.gather(
                *(asyncio.wrap_future(job) for job in jobs), return_exceptions=True
            )
            cancelled = False
            while not done.done():
                try:
                    await asyncio.shield(done)
                except asyncio.CancelledError:
                    # A started job cannot be stopped; its segment must exist in
                    # pending_handles before the caller cleans up.
                    cancelled = True
                    for job in jobs:
                        job.cancel()
            results = done.result()
            if submit_error is not None:
                raise submit_error
            if cancelled:
                raise asyncio.CancelledError
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            return results
        finally:
            gate.close()
