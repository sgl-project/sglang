"""Bound external cache prefetch to the front of the ranked admission queue."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import islice
from typing import TYPE_CHECKING

import torch

from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle, EvictParams
from sglang.srt.mem_cache.capacity import shares_memory
from sglang.srt.mem_cache.hicache_storage import PoolName

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )


class PrefetchWindow:
    def __init__(self, linker: UnifiedCacheLinkerWrapper, lookahead: int):
        self.linker = linker
        self.lookahead = lookahead
        self.extra_rows = 0
        self.room = -1

    def should_defer(self, *, queued: int, full: bool, no_token: bool) -> bool:
        return full or no_token or queued >= (self.lookahead or 2)

    def begin_pass(self, free_rows: int) -> None:
        # A locally released session row must not change which ranks enter
        # the prefetch collectives. Keep credit for rows freed later in the pass.
        cache = self.linker.cache
        room = -1
        allocator = cache.token_to_kv_pool_allocator
        if not shares_memory(allocator):
            pinned = (
                self.linker.cache_linker.pinned_slots(PoolName.KV) * cache.page_size
            )
            room = allocator.owner_available_size() + max(
                0, cache.full_evictable_size() - pinned
            )
        gate = torch.tensor([free_rows, room], dtype=torch.int64)
        cache._all_reduce_attn_groups(gate, torch.distributed.ReduceOp.MIN)
        rows, self.room = gate.tolist()
        self.extra_rows = free_rows - rows

    def peer_capacity(self) -> PeerCapacity | None:
        if self.linker.cache.has_pinned_device_slots:
            return PeerCapacity(self.linker)
        return None

    def sync_admission(self, no_token: bool, batch_full: bool) -> tuple[bool, bool]:
        stalled, full = self.linker._max_across_ranks(no_token, batch_full)
        return bool(stalled), bool(full)

    def _active(self) -> list[CacheRequestHandle]:
        # Discarded writes still occupy allocator slots until DMA completes,
        # but cannot publish and need no place in the window.
        return [
            handle
            for handle, state in self.linker.prefetches.items()
            if not state.discard
        ]

    def _advance_blocked(
        self, active: list[CacheRequestHandle], candidates: list[Req]
    ) -> None:
        policy = self.linker.cache.prefetch_stop_policy
        if policy == "timeout":
            stop = self.linker._expired_prefetches(active)
        elif policy == "best_effort":
            keep = {req.cache_request_handle for req in candidates}
            stop = [handle for handle in active if handle not in keep]
        else:
            return
        self.linker._stop_prefetches(stop)

    def dispatch(
        self, waiting: Iterable[Req], *, allocatable: int, no_token: bool, running: int
    ) -> None:
        # Automatic mode looks one request past the admission budget, but only
        # the head may retry while the previous pass was out of tokens.
        limit = self.lookahead or (1 if no_token else min(6, max(2, allocatable + 1)))
        candidates = list(islice(waiting, limit))
        if not any(req.external_prefetch_pending for req in candidates):
            return

        active = self._active()
        head = candidates[0]
        blocked = (
            head.external_prefetch_pending
            and 0 <= self.room < head.external_prefetch_min_hbm_tokens
        )
        if active and (len(active) >= limit or blocked):
            self._advance_blocked(active, candidates)
            active = self._active()
        if blocked:
            if not running and not active:
                # No decode or load can make room. Admit without this retry.
                head.external_prefetch_pending = False
                head.external_prefetch_min_hbm_tokens = 0
            return

        slots = limit - len(active)
        reserved = 0
        for index, req in enumerate(candidates):
            if slots <= 0:
                break
            if not req.external_prefetch_pending:
                continue
            handle = req.cache_request_handle
            if handle in self.linker.prefetches:
                # The same attempt's discarded write is still draining.
                continue
            estimate = max(
                req.external_prefetch_min_hbm_tokens, len(req.origin_input_ids)
            )
            if index and self.room >= 0 and reserved + estimate > self.room:
                break
            req.external_prefetch_pending = False
            req.external_prefetch_min_hbm_tokens = 0
            self.linker.prefetch(req)
            if handle in self.linker.rejected_tokens:
                break
            state = self.linker.prefetches.get(handle)
            if state is not None and not state.discard:
                slots -= 1
                reserved += estimate


class PeerCapacity:
    """Agree on asynchronous peer holds before pricing the first candidate."""

    def __init__(self, linker: UnifiedCacheLinkerWrapper):
        self.linker = linker
        cache = linker.cache
        allocator = cache.token_to_kv_pool_allocator
        backend = linker.cache_linker
        # Peer transfers support fixed FULL and optional Mamba pools. Freeze
        # asynchronous releases for this pass, but price tree locks live.
        free = allocator.owner_available_size()
        states = allocator.state_slots
        free_states = states.schedulable_available_size() if states is not None else 0
        neg_free, self.pinned, neg_states, self.pinned_states = (
            linker._max_across_ranks(
                -free,
                backend.pinned_slots(PoolName.KV) * cache.page_size,
                -free_states,
                backend.pinned_slots(PoolName.MAMBA) if states is not None else 0,
            )
        )
        self.free = -neg_free
        self.free_states = -neg_states

    def token_capacity(self, evictable: int) -> int:
        return self.free + max(0, evictable - self.pinned)

    def state_capacity(self) -> int:
        cache = self.linker.cache
        if cache.request_mamba_only:
            return self.free_states
        return self.free_states + max(
            0, cache.mamba_evictable_size() - self.pinned_states
        )

    def prepare_states(self, needed: int) -> bool:
        if needed <= self.free_states:
            return True
        cache = self.linker.cache
        cache.evict(EvictParams(mamba_num=needed - self.free_states))
        slots = cache.token_to_kv_pool_allocator.state_slots
        (free,) = self.linker._max_across_ranks(-slots.schedulable_available_size())
        self.free_states = -free
        return self.free_states >= needed
