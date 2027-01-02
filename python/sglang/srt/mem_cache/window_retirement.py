"""Retire rows only after the last reader and pending prefix publication."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocation import retire_window
from sglang.srt.mem_cache.allocator.swa import is_swa_req_ring
from sglang.srt.mem_cache.kv.alloc.demand import (
    WindowRetirement,
    window_retire_interval,
    window_retirement,
    windows_retire_by_forward,
)
from sglang.srt.runtime_context import get_schedule

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


def protect_prefill_windows(
    reqs, *, prefill_aware: bool, use_prompt_len: bool = False
) -> None:
    if prefill_aware:
        for req in reqs:
            req.kv.shield_window_prefill(
                len(req.origin_input_ids) if use_prompt_len else req.extend_end
            )


def _window_eviction_trigger(
    tree_cache, forward_iter: int | None, eviction_interval: int
):
    """The pool reserves one eviction interval of slack per window.
    Use token progress so a request cannot miss every eviction pass."""
    # On Aiter MegaMoE DSV4, token gating synchronizes pressure across DP
    # ranks and can cause repeated retractions at high concurrency.
    if windows_retire_by_forward():
        due_this_forward = (forward_iter or 0) % eviction_interval == 0
        return (lambda req: due_this_forward), 1
    windows = tree_cache.window_lengths()
    return (
        lambda req: any(
            req.seqlen - 1 - window
            >= req.kv.get_evicted_seqlen(sub_pool) + eviction_interval
            for sub_pool, window in windows
        )
    ), eviction_interval


def retire_batch_windows(batch: ScheduleBatch) -> None:
    tree_cache = batch.tree_cache
    if not tree_cache.supports_swa():
        return
    allocator = batch.token_to_kv_pool_allocator
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator

    if (
        getattr(type(allocator), "free_group_begin", None)
        is SWATokenToKVPoolAllocator.free_group_begin
    ):
        allocator.free_group_begin(defer_swa_mapping=True)
    else:
        allocator.free_group_begin()
    try:
        if batch.forward_mode.is_decode():
            _retire_decode_windows(batch)
        elif batch.forward_mode.is_extend():
            _retire_prefill_windows(batch)
    finally:
        allocator.free_group_end()


def _retire_decode_windows(batch: ScheduleBatch) -> None:
    cache = batch.tree_cache
    retain_window = cache.swa_retain_window
    several_windows = len(cache.window_sub_pools()) > 1
    release_leaf_lock = envs.SGLANG_OPT_RELEASE_PREFILL_SWA.get() and hasattr(
        cache, "release_swa_prefix_lock"
    )
    due, interval = _window_eviction_trigger(
        cache, batch.forward_iter, window_retire_interval()
    )
    for req in batch.reqs:
        # The first decode may overlap the previous prefill's publication.
        if req.decode_batch_idx >= 1 and req.kv.holds_kv and due(req):
            retire_window(req, req.seqlen - 1, cache, eviction_interval=interval)

        # With several windows the cache checks each lock's own frontier.
        if release_leaf_lock and (
            several_windows or req.decode_batch_idx >= retain_window
        ):
            cache.release_swa_prefix_lock(req)


def _private_prefill_frontier(
    req: Req, prefix_len: int, retirement: WindowRetirement
) -> int | None:
    """Where an unshared prefill's rows retire to once its chunk from
    ``prefix_len`` is next, or None while its first chunk may still run."""
    if retirement.prefill_waits_for_result and req.extend_batch_idx < 2:
        return None
    return prefix_len - retirement.prefill_retire_lag


def retire_window_before_chunk(req: Req, tree_cache: BasePrefixCache) -> None:
    """Retire a chunked prefill's window rows before its next chunk is sized.

    Admission sizes a continuing chunk from the window's free rows, but
    `retire_batch_windows` runs only once that chunk is placed: a pool sized
    for the chunks in flight plus one window then cuts the chunk short, and a
    smaller pool never places it. Both retire to the same frontier."""
    if (
        not tree_cache.supports_swa()
        or tree_cache.supports_prefix_sharing()
        or not req.kv.holds_kv
    ):
        return
    allocator = tree_cache.token_to_kv_pool_allocator
    if is_swa_req_ring(allocator):
        # A ring's chunks are not sized from the free rows.
        return
    frontier = _private_prefill_frontier(
        req, req.prefix_len, window_retirement(shares_prefixes=False)
    )
    if frontier is None:
        return
    allocator.free_group_begin()
    try:
        retire_window(req, frontier, tree_cache)
    finally:
        allocator.free_group_end()


def _retire_prefill_windows(batch: ScheduleBatch) -> None:
    cache = batch.tree_cache
    shared = cache.supports_prefix_sharing()
    retirement = window_retirement(shares_prefixes=shared)
    for i, req in enumerate(batch.reqs):
        if shared:
            # A streaming turn extends its own row. Plain shared chunks
            # still need their rows for publication until decode starts.
            if not (
                req.kv.holds_kv and req.session is not None and req.session.streaming
            ):
                continue
            chunk = get_schedule().chunked_prefill_size or 0
            lag = max(chunk, 0) if retirement.prefill_waits_for_result else 0
            frontier = batch.prefix_lens[i] - lag
        else:
            frontier = _private_prefill_frontier(req, batch.prefix_lens[i], retirement)
            if frontier is None:
                continue
        retire_window(req, frontier, cache)
