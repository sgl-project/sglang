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
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional

from sglang.srt.managers.mm_utils import (
    shm_feature_writes,
    try_wrap_shm,
    wrap_shm_features,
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
_WAIT_LOG_INTERVAL_S = 60.0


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

    __slots__ = ("_budget", "nbytes")

    def __init__(self, budget: ShmByteBudget, nbytes: int) -> None:
        self._budget = budget
        self.nbytes = nbytes

    def release(self) -> None:
        budget, self._budget = self._budget, None
        if budget is not None:
            budget._release(self.nbytes)

    def __del__(self):
        # Backstop for a state dropped on a path that never released it;
        # the finalizer may run on any thread.
        budget, self._budget = self._budget, None
        if budget is not None:
            budget._release_threadsafe(self.nbytes)


class ShmByteBudget:
    """A byte-weighted FIFO semaphore on the event loop.

    A request larger than the whole budget is admitted once nothing else is
    held, so it runs alone and admission never deadlocks.
    """

    def __init__(self, capacity_bytes: int) -> None:
        self.capacity_bytes = capacity_bytes
        self.held_bytes = 0
        self._waiters: deque[tuple[int, asyncio.Future]] = deque()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._last_wait_log = float("-inf")

    async def acquire(self, nbytes: int) -> ShmBudgetLease:
        self._loop = asyncio.get_running_loop()
        if not self._waiters and self._fits(nbytes):
            self.held_bytes += nbytes
            return ShmBudgetLease(self, nbytes)
        self._log_wait(nbytes)
        waiter = self._loop.create_future()
        entry = (nbytes, waiter)
        self._waiters.append(entry)
        try:
            await waiter
        except BaseException:
            if waiter.done() and not waiter.cancelled():
                # Admitted, then cancelled before resuming.
                self._release(nbytes)
            else:
                # A release may already have dropped the cancelled entry.
                if entry in self._waiters:
                    self._waiters.remove(entry)
                self._admit_waiters()
            raise
        return ShmBudgetLease(self, nbytes)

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
            nbytes, waiter = self._waiters[0]
            if waiter.done():
                self._waiters.popleft()
                continue
            if not self._fits(nbytes):
                return
            self._waiters.popleft()
            self.held_bytes += nbytes
            waiter.set_result(None)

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
    """Writes features under the budget, on threads unless the request is alone."""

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
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, min(_MAX_WRITE_THREADS, available_cpu_count() // 2)),
            thread_name_prefix="sglang-mm-shm",
        )

    async def write(
        self, obj, *, pending_handles: list, alone: bool
    ) -> Optional[ShmBudgetLease]:
        """Wrap ``obj``'s features; the caller owns the returned lease.

        Segments created here are in ``pending_handles``, also on failure.
        """
        writes = shm_feature_writes(obj)
        if not writes:
            wrap_shm_features(obj, pending_handles=pending_handles)
            return None
        lease = await self.budget.acquire(
            sum(t.numel() * t.element_size() for t, _ in writes)
        )
        try:
            if alone and len(writes) == 1:
                # Nothing else waits on the loop, and a thread hop would only
                # add a cold worker's start to this request.
                wrap_shm_features(obj, pending_handles=pending_handles)
            else:
                written = await self._write_on_threads(writes, pending_handles)
                wrap_shm_features(obj, written=iter(written))
        except BaseException:
            lease.release()
            raise
        return lease

    async def _write_on_threads(self, writes, pending_handles: list) -> list:
        # Torch work stays on this thread: on another, it starts an OpenMP pool.
        jobs: list[Future] = [
            self._executor.submit(
                try_wrap_shm,
                tensor.contiguous(),
                precomputed_hash=precomputed_hash,
                pending_handles=pending_handles,
                use_pwrite=True,
            )
            for tensor, precomputed_hash in writes
        ]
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
        if cancelled:
            raise asyncio.CancelledError
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return results
