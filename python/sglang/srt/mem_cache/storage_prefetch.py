from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Optional

import msgspec

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
    from sglang.srt.mem_cache.radix_cache import RadixKey


@dataclass
class _StoragePrefetchRetry:
    immediate: bool
    storage_hit_end: Optional[int] = None
    due_step: Optional[int] = None
    rate_limited: bool = False
    requested_tokens: int = 0
    handle: Optional[CacheRequestHandle] = None


class StoragePrefetchRetries:
    """New L3 attempts only (parked IO and retained staging retry at their owner);
    step deadlines keep TP ranks in lockstep, retries follow queue order, and a
    request past its re-issue budget is admitted with what the device holds."""

    def __init__(self):
        self._pending: dict[str, _StoragePrefetchRetry] = {}
        self._step = 0

    def poll_miss(self, req_id: str, storage_hit_end: Optional[int] = None) -> None:
        self._pending[req_id] = _StoragePrefetchRetry(False, storage_hit_end)

    def refetch(self, req_id: str, storage_hit_end: Optional[int] = None) -> None:
        self._pending[req_id] = _StoragePrefetchRetry(True, storage_hit_end)

    def poll_rate_limited(
        self,
        req_id: str,
        storage_hit_end: Optional[int] = None,
        requested_tokens: int = 0,
        handle: Optional[CacheRequestHandle] = None,
    ) -> None:
        # Never queried L3 yet; must not be cancelled at queue head or bypassed
        # as "prefetch ready" while waiting for a prefetch quota slot.
        self._pending[req_id] = _StoragePrefetchRetry(
            True,
            storage_hit_end,
            rate_limited=True,
            requested_tokens=requested_tokens,
            handle=handle,
        )

    def is_rate_limited(self, req_id: str) -> bool:
        retry = self._pending.get(req_id)
        return retry is not None and retry.rate_limited

    def rate_limited_requested_tokens(self, req_id: str) -> int:
        retry = self._pending.get(req_id)
        return (
            retry.requested_tokens if (retry is not None and retry.rate_limited) else 0
        )

    def has_rate_limited(self) -> bool:
        return any(retry.rate_limited for retry in self._pending.values())

    def rate_limited_handles(self) -> list[CacheRequestHandle]:
        return [
            retry.handle
            for retry in self._pending.values()
            if retry.rate_limited and retry.handle is not None
        ]

    def pop_next_rate_limited(
        self,
        waiting_queue: list[Req],
        can_issue: Callable[[int], bool],
        attempted: Optional[set[str]] = None,
    ) -> Optional[tuple[Req, Optional[int]]]:
        if not waiting_queue or not self._pending:
            return None
        for req in waiting_queue:
            if attempted is not None and req.rid in attempted:
                continue
            retry = self._pending.get(req.rid)
            if retry is None or not retry.rate_limited:
                continue
            if not can_issue(retry.requested_tokens):
                return None
            self.cancel(req.rid)
            return (req, retry.storage_hit_end)
        return None

    def cancel(self, req_id: str) -> None:
        self._pending.pop(req_id, None)

    def clear(self) -> None:
        self._pending.clear()

    def pop_ready(
        self, waiting_queue: list[Req], interval: int, max_attempts: int
    ) -> list[tuple[Req, Optional[int]]]:
        self._step += 1
        if not waiting_queue or not self._pending:
            return []
        # A speculative miss must never delay the queue head.
        head_id = waiting_queue[0].rid
        head_retry = self._pending.get(head_id)
        if head_retry is not None and not head_retry.immediate:
            self.cancel(head_id)
        if not any(
            retry.due_step is None or retry.due_step <= self._step
            for retry in self._pending.values()
        ):
            return []

        ready = []
        for req in waiting_queue:
            retry = self._pending.get(req.rid)
            if retry is None or retry.rate_limited:
                continue
            if req.storage_prefetch_retry_attempts >= max_attempts:
                self.cancel(req.rid)
                continue
            if not retry.immediate:
                if interval <= 0:
                    self.cancel(req.rid)
                    continue
                if retry.due_step is None:
                    retry.due_step = self._step + interval
                if retry.due_step > self._step:
                    continue
            self.cancel(req.rid)
            ready.append((req, retry.storage_hit_end))
        return ready


class WindowLoadBackPlan(msgspec.Struct, frozen=True):
    """Logical coverage and the missing subranges that need new device rows."""

    start: int
    end: int
    missing_ranges: tuple[tuple[int, int], ...]

    @property
    def num_tokens(self) -> int:
        return sum(end - start for start, end in self.missing_ranges)


@dataclass(frozen=True)
class StagedPrefetchPlan:
    """One admission pass, computed before promoting the joint component match."""

    operation_id: int
    key: RadixKey
    device_prefix_len: int
    full_tokens: int
    windows: dict[ComponentType, WindowLoadBackPlan]
    mamba_slots: int = 0
    # Each window slot's sub-pool, the name its host hit goes by outside the tree.
    window_sub_pools: dict[ComponentType, str] = field(default_factory=dict)

    def window_tokens(self, component_type: ComponentType) -> int:
        window = self.windows.get(component_type)
        return window.num_tokens if window is not None else 0

    def window_host_hit_lengths(self) -> dict[str, int]:
        """Host hit tokens per window sub-pool."""
        return {
            self.window_sub_pools[ct]: window.num_tokens
            for ct, window in self.windows.items()
        }
