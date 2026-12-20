"""Prefix matches made while building a prefill batch."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import Enum, auto
from typing import TYPE_CHECKING

import torch

from sglang.srt.mem_cache.capacity import shares_memory
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req, ReqKvInfo
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.prefill_budget import PrefillBudget


class PrefixMatchMode(Enum):
    PROBE = auto()  # Refresh the hit without staging a working copy.
    PREFILL = auto()
    PREFILL_DEFERRED_SLOT = auto()  # Stage the copy, bind its destination with the row.

    def match(
        self,
        req: Req,
        tree_cache: BasePrefixCache,
        token_ids: array,
        *,
        max_prefix_len: int | None,
    ) -> None:
        result = match_kv_cache(
            req,
            tree_cache,
            token_ids,
            cow_mamba=self is not PrefixMatchMode.PROBE and tree_cache.supports_mamba(),
            defer_cow_slot=self is PrefixMatchMode.PREFILL_DEFERRED_SLOT,
            max_prefix_len=max_prefix_len,
        )
        # Starting a new round also resets hints a ranking probe can leave intact.
        req.mamba_branching_seqlen = result.mamba_branching_seqlen
        if result.cache_protected_len is None:
            req.kv.protect_prefix(req.prefix_len)


class PrefillMatcher:
    """Keep provisional resources only for requests admitted during this scan."""

    def __init__(
        self,
        *,
        tree_cache: BasePrefixCache,
        allocator: BaseTokenToKVPoolAllocator,
        budget: PrefillBudget,
        queue_size: int,
    ):
        self._cache = tree_cache
        self._allocator = allocator
        self._state_slots = allocator.state_slots
        # Admission prices a deferred destination before taking it.
        self._mode = (
            PrefixMatchMode.PREFILL_DEFERRED_SLOT
            if budget.has_state_slots or shares_memory(allocator)
            else PrefixMatchMode.PREFILL
        )
        self._group = (
            self._state_slots if self._mode is PrefixMatchMode.PREFILL else None
        )
        self._queue_size = queue_size

    def __enter__(self) -> PrefillMatcher:
        if self._group is not None:
            self._group.alloc_group_begin(self._queue_size)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._group is not None:
            self._group.alloc_group_end()

    @contextmanager
    def match(self, req: Req) -> Iterator[Callable[[], None]]:
        """Keep the match on admission. All other exits release its provisional state."""
        previous_kv = req.kv if self._state_slots is not None else None
        had_state_slot = previous_kv is not None and previous_kv.holds_mamba
        retained = False

        def keep_match() -> None:
            nonlocal retained
            retained = True

        try:
            req.init_next_round_input(self._cache, match_mode=self._mode)
            yield keep_match
        finally:
            if not retained and previous_kv is not None:
                self._discard(req, previous_kv, had_state_slot)

    def _discard(self, req: Req, kv: ReqKvInfo, had_state_slot: bool) -> None:
        if req.kv is not kv:
            return
        # On retry the request may already hold the session's record at entry.
        session = getattr(self._cache, "session", None)
        if session is not None and session.borrowed_slot(req) is not None:
            return
        kv.mamba_cow_src_index = None
        kv.mamba_needs_clear = False
        if kv.holds_mamba and not had_state_slot:
            kv_storage_of(
                self._cache.req_to_token_pool, self._allocator
            ).release_state_slot(req)


def needs_host_load_back(req: Req) -> bool:
    return (
        req.host_hit_length > 0
        or req.mamba_host_hit_length > 0
        or any(req.window_host_hit_lengths.values())
    )


def take_pending_state_init(
    reqs: list[Req],
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None:
    """Consume copy sources, bound destinations and clear targets for the forward stream."""
    if not any(req.kv.holds_mamba for req in reqs):
        return None
    sources, destinations, clears = [], [], []
    for req in reqs:
        kv = req.kv
        if kv.mamba_cow_src_index is not None:
            sources.append(kv.mamba_cow_src_index)
            destinations.append(kv.mamba_pool_idx.unsqueeze(0))
            kv.mamba_cow_src_index = None
            kv.mamba_needs_clear = False
        elif kv.mamba_needs_clear:
            clears.append(kv.mamba_pool_idx.unsqueeze(0))
            kv.mamba_needs_clear = False
    return (
        torch.cat(sources) if sources else None,
        torch.cat(destinations) if destinations else None,
        torch.cat(clears) if clears else None,
    )
