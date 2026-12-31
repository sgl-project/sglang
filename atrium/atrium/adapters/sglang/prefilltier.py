# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The prefill-HBM tier's SGLang hooks (``ATRIUM_SGL_P_TIER=1``, ``prefill.py`` item 7, ``ptier.py``): parked pages
count in ``UnifiedRadixCache.evictable_size`` (``full_evictable_size`` for a pool with a window sub-pool) and go first
in its ``evict`` / ``evict_for_alloc`` (AROUND), pages a pull writes or a load reads in ``session_held_tokens``
(AFTER). ``evict_for_alloc`` takes the form this SGLang has: an EvictParams of what to evict, or a KVDemand of what an
allocation takes."""

import dataclasses
import time

from .prefill import agent

EVICTABLE = "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.evictable_size"
FULL_EVICTABLE = EVICTABLE.replace(".evictable_size", ".full_evictable_size")
EVICT = "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.evict"
EVICT_ALLOC = "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.evict_for_alloc"
HELD = "sglang.srt.managers.scheduler_components.pool_stats_observer.SchedulerPoolStatsObserver.session_held_tokens"
#: the targets of ATRIUM_SGL_P_TIER=1 alone
TIER_SIGNATURES = {EVICTABLE: ("self",), FULL_EVICTABLE: ("self",), EVICT: ("self", "params"),
                   EVICT_ALLOC: ("self", "params"), HELD: ("self",)}
#: ``evict_for_alloc`` of an SGLang whose allocations take a KVDemand (the public pin's), in place of an
#: EvictParams of what to evict: ``tier_signatures`` and ``register`` take the form this SGLang has
DEMAND = ("self", "demand")


def tier_signatures(resolve=None):
    """``TIER_SIGNATURES`` with ``evict_for_alloc`` in the form this SGLang has (``resolve``: connector.resolves)."""
    if resolve is not None and resolve(EVICT_ALLOC, DEMAND):
        return {**TIER_SIGNATURES, EVICT_ALLOC: DEMAND}
    return TIER_SIGNATURES


def around_evictable(orig, cache, *args, **kwargs):
    """``evictable_size``: plus the parked pages, on a pool without a window sub-pool (``around_full_evictable``)."""
    n = orig(cache, *args, **kwargs)
    a = agent()
    if a is not None and a.tier is not None and not a.full_credit and a.sched.tree_cache is cache:
        n += a.tier.evictable() * a.page_size
    return n


def around_full_evictable(orig, cache, *args, **kwargs):
    """``full_evictable_size``: plus the parked pages, on a pool with a window sub-pool, whose admission and idle
    check read the token sub-pool's credit here."""
    n = orig(cache, *args, **kwargs)
    a = agent()
    if a is not None and a.tier is not None and a.full_credit and a.sched.tree_cache is cache:
        n += a.tier.evictable() * a.page_size
    return n


def around_evict(orig, cache, params, *args, **kwargs):
    """``evict`` and ``evict_for_alloc``: parked pages first, SGLang's tree for the rest of the need."""
    a = agent()
    t = a.tier if a is not None and a.sched.tree_cache is cache else None
    if t is None or not t.evicts():
        return orig(cache, params, *args, **kwargs)
    t0 = time.perf_counter_ns()
    freed = t.evict(params.num_tokens)
    t1 = time.perf_counter_ns()
    out = orig(cache, dataclasses.replace(params, num_tokens=max(0, params.num_tokens - freed)), *args, **kwargs)
    _timed(t, t0, t1)
    out.num_tokens_evicted += freed
    return out


def around_evict_demand(orig, cache, demand, *args, **kwargs):
    """``evict_for_alloc`` of a KVDemand, what an allocation takes (SGLang evicts each sub-pool's shortfall): parked
    pages, token pages only, first for the token sub-pool's shortfall; SGLang then gets the same demand and evicts its
    tree for what is still short, windows, state slots and request rows included."""
    a = agent()
    t = a.tier if a is not None and a.sched.tree_cache is cache else None
    if t is None or not t.evicts():
        return orig(cache, demand, *args, **kwargs)
    t0 = time.perf_counter_ns()
    freed = t.evict(max(0, demand.full_tokens - t.pool.free_pages() * a.page_size))
    t1 = time.perf_counter_ns()
    out = orig(cache, demand, *args, **kwargs)
    _timed(t, t0, t1)
    out.num_tokens_evicted += freed
    return out


def _timed(t, t0, t1):
    # the tier's reclaim (tier_evict_ns) and SGLang's own evict for the rest (tier_evict_rest_ns), per evict call
    st = t.stats
    st["tier_evict_ns"] += t1 - t0
    st["tier_evict_rest_ns"] += time.perf_counter_ns() - t1
    st["tier_evict_calls"] += 1


def after_session_held(result, observer, *args, **kwargs):
    a = agent()
    if a is None or a.tier is None or observer.tree_cache is not a.sched.tree_cache:
        return None
    return result + a.tier.held() * a.page_size


def register(HookRegistry, HookType, resolve=None):
    """The tier's targets (``prefill.register``, with the tier on); ``resolve`` (connector.resolves) picks the
    ``evict_for_alloc`` form."""
    HookRegistry.register(EVICTABLE, around_evictable, HookType.AROUND)
    HookRegistry.register(FULL_EVICTABLE, around_full_evictable, HookType.AROUND)
    HookRegistry.register(EVICT, around_evict, HookType.AROUND)
    demand = tier_signatures(resolve)[EVICT_ALLOC] == DEMAND
    HookRegistry.register(EVICT_ALLOC, around_evict_demand if demand else around_evict, HookType.AROUND)
    HookRegistry.register(HELD, after_session_held, HookType.AFTER)
