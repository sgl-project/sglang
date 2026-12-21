"""Retire rows only after the last reader and pending prefix publication."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocation import retire_window
from sglang.srt.mem_cache.kv.alloc.demand import (
    window_retire_interval,
    window_retirement,
    windows_retire_by_forward,
)
from sglang.srt.runtime_context import get_schedule

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch


def protect_prefill_windows(reqs, *, prefill_aware: bool) -> None:
    if prefill_aware:
        for req in reqs:
            req.kv.shield_window_prefill(req.extend_end)


def _window_eviction_trigger(
    tree_cache, forward_iter: int | None, eviction_interval: int
):
    """Pick this forward's per-request window eviction trigger, and the
    interval each window then checks its own cursor against.

    Default: a window evicts only once >= eviction_interval tokens have
    slid out of it, amortizing eviction work while keeping each request's
    overshoot within the interval the pool budget reserves; every window
    gates on its own cursor. Gating on accumulated tokens rather than an
    iteration-counter phase cannot starve, because seqlen progress is
    monotonic per KV handle.

    Aiter MegaMoE DSV4 keeps the older forward-interval cadence instead:
    per-request token gating synchronizes SWA pressure across DP ranks and
    triggers a retraction / re-prefill storm at high concurrency.
    """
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
        else:
            if retirement.prefill_waits_for_result and req.extend_batch_idx < 2:
                continue
            lag = retirement.prefill_retire_lag
        retire_window(req, batch.prefix_lens[i] - lag, cache)
