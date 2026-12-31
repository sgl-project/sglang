# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Startup joins for the native chain and the engine's same-layout page handover."""

import functools

from . import caps as C
from .settings import PrefillSettings
from .tierstate import TierNotifyGroup, tier_stats

HANDOVER = "unified_cache_linker.local_handover.paged_full.v1"


def native_selected(chain, rank):
    native, pick = PrefillSettings.read("native_post"), (
        PrefillSettings.read("grant_at_pick") or getattr(rank, "grant_at_pick", False))
    if pick:
        C.require_tier_pick(True, chain=chain, native=native)
    if native:
        C.require_native_post(True, chain=chain, pick=pick)
    return native


def tier_groups(h, nlayers, deadline, chain, native):
    """The tier's batch group factories over the notify hub ``h`` (prefill._notify_groups): the scheduler's, and its
    pull and fetch threads' on the hub's background slab."""
    group = TierNotifyGroup
    if native:
        from .chainchecks import NativeChainGroup as group
    elif chain:
        from .chainnotify import ChainNotifyGroup as group, configure

        configure(h)
    return (lambda nreq=0: group(nlayers, deadline, nreq=nreq, hub=h),
            lambda nreq=0: group(nlayers, deadline, nreq=nreq, hub=h._background or h, background=True))


def require_handover(engine):
    if (getattr(engine, "local_handover_capability", None) != HANDOVER
            or not hasattr(engine.UnifiedCacheLinker, "local_tier_claimer")):
        raise ValueError(f"native chain tier requires engine capability {HANDOVER}")


def select(rank, tier, engine):
    """PrefillAgent's start with the tier on: (chain, native chain, the engine API: ``engine`` unless None)."""
    chain = PrefillSettings.read("tier_chain") or getattr(tier, "chain", False)
    native = native_selected(chain, rank)
    if engine is None:
        from .connector import prefill_chain_engine, prefill_engine

        engine = (prefill_chain_engine if native else prefill_engine)()
    if native:
        require_handover(engine)
    return chain, native, engine


def require_chain(engine, cache):
    """ATRIUM_SGL_P_TIER_CHAIN's startup requirements of the process and its engine."""
    if not PrefillSettings.read("land_thread") or PrefillSettings.read("retain"):
        raise RuntimeError("ATRIUM_SGL_P_TIER_CHAIN requires P_LAND_THREAD=1 and P_RETAIN=0")
    C.require_chain_reads(engine.parallel())
    needed = ("finishes_itself", "recomputes_failed_loads", "load_requeued")
    if not all(hasattr(engine.UnifiedCacheLinker, name) for name in needed):
        raise RuntimeError("ATRIUM_SGL_P_TIER_CHAIN requires the engine's per-request void/requeue API "
                           "(finishes_itself, recomputes_failed_loads, load_requeued)")
    if not callable(getattr(cache, "checkpoint", None)):
        raise RuntimeError("ATRIUM_SGL_P_TIER_CHAIN requires native checkpoint(req, up_to=...)")


def require_own_pools(sched) -> None:
    """The tier's startup requirement of SGLang's allocator: sub-pools that own their memory. The tier frees and credits
    parked pages as token-pool pages; an allocator whose sub-pools share one memory (its ChainAllocator,
    --enable-unified-memory) prices an allocation's window, state and request-row parts from that memory too, so a
    parked page credited as room could be one nothing frees. Engines whose allocators predate the declaration
    (``pools_share_memory``) build that allocator exactly with the flag."""
    if getattr(sched.token_to_kv_pool_allocator, "pools_share_memory", sched.enable_unified_memory):
        raise RuntimeError("ATRIUM_SGL_P_TIER requires an allocator whose sub-pools own their memory, not one memory "
                           "shared among them (SGLang's ChainAllocator, --enable-unified-memory)")


def tier_core(agent, tier, engine, stage, chain, native, make_group):
    from .linker import LinkerCore
    from .ptier import TierCore, make_tier
    from .tierpool import TierPagePool

    require_own_pools(agent.sched)
    if chain:
        require_chain(engine, agent.sched.tree_cache)
    if tier is None and make_group is not None:
        tier = make_tier(agent.rank, TierPagePool.from_scheduler(agent.sched), agent.mover)
    if tier is None:
        return tier, LinkerCore
    core = functools.partial(getattr(tier, "core_type", TierCore), tier=tier)
    agent.stats = tier_stats.__get__(agent)
    if native:
        from .chaincore import NativeTierCore

        # (read_at_pick: every stage binds its ADVICE's prepared plan at its pick, chainpick.AdvisedPicks)
        early = stage > 0 and PrefillSettings.read("grant_early") or agent.rank.slot_gens
        if getattr(agent.rank, "tier_lead_claim", False):  # (ATRIUM_SGL_P_LEAD_PICK_READ: every stage)
            from .leadclaim import LeadTierCore as NativeTierCore
        core = functools.partial(NativeTierCore, tier=tier, torch=engine.torch, early=early)
        agent.stats = native_tier_stats.__get__(agent)
    return tier, core


def native_tier_stats(self):
    result = tier_stats(self)
    result.update(self.sched.tree_cache.linker.local_handover.stats)
    return result
