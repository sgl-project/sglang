from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.device_pool_info import (
    IndexKeyBufferInfo,
    MambaStateBufferInfo,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    MHATokenToKVPool,
    MiniMaxSparseKVPool,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.pool_host.base import (
    host_memory_budget_from_plain_hugetlb,
    host_memory_budget_plain_hugetlb,
    host_memory_budget_scope,
    ranks_per_host,
)
from sglang.srt.mem_cache.pool_host.common import (
    get_allocator_class_from_storage,
    get_allocator_type,
)
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.runtime_context import get_context, get_memory, get_parallel
from sglang.srt.utils import is_gfx95_supported

if TYPE_CHECKING:
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.hicache_draft_plan import HiCacheDraftPlan

logger = logging.getLogger(__name__)

# Page rounding, allocator metadata and staging buffers are outside the device
# byte counts the ratio is derived from.
_ALLOCATION_SLACK_FRACTION = 0.05

# Leaf pools; a pool wrapping sub-pool views is sized by its views.
_SIZEABLE_POOLS = (
    MHATokenToKVPool,
    MLATokenToKVPool,
    MiniMaxSparseKVPool,
)


def _sub_pool_views(pool) -> list:
    """The token KV views a pool wraps; empty for a pool that is its own view."""
    router = pool.layer_router
    views = [router.view(sub_pool.name) for sub_pool in router.sub_pools()]
    return [] if len(views) == 1 and views[0] is pool else views


def _pool_bytes(pool) -> int:
    views = _sub_pool_views(pool)
    if views:
        return sum(_pool_bytes(view) for view in views)
    return _leaf_bytes(pool)


def _leaf_bytes(pool) -> int:
    sizes = getattr(pool, "host_capacity_bytes", None)
    if sizes is None:
        sizes = pool.get_kv_size_bytes()
    return sum(sizes) if isinstance(sizes, tuple) else sizes


def _sidecar_bytes(target, draft) -> int:
    # A sidecar has one host slot per target slot, however few slots the draft has.
    return _pool_bytes(draft) * target.size // draft.size


def _draft_bytes(target, draft) -> int:
    router = draft.layer_router
    if router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is None and not isinstance(
        draft, DeepSeekV4TokenToKVPool
    ):
        return _sidecar_bytes(target, draft)
    # Match sidecar construction: SWA layers follow target SWA slots, and a
    # hybrid draft's full-attention layers follow target full slots.
    target_swa = (
        target.layer_router.view(IdSpaceKind.SLIDING_WINDOW)
        if target.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None
        else target.swa_kv_pool
    )
    total = _sidecar_bytes(target_swa, draft.swa_kv_pool)
    if not isinstance(draft, DeepSeekV4TokenToKVPool) and router.routes_to(
        IdSpaceKind.FULL
    ):
        total += _sidecar_bytes(target, router.view(IdSpaceKind.FULL))
    return total


def _full_kv_and_draft_bytes(pool, drafts) -> int:
    """Full-attention device KV bytes plus packed full-attention draft layers."""
    router = pool.layer_router
    if router.sub_pool(IdSpaceKind.FULL) is not None:
        full_pool = router.view(IdSpaceKind.FULL)
        full_bytes = _leaf_bytes(full_pool)
    else:
        full_pool = pool
        full_bytes = _pool_bytes(pool)
    for draft in drafts:
        draft_router = draft.layer_router
        if draft_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is None and not isinstance(
            draft, DeepSeekV4TokenToKVPool
        ):
            full_bytes += _sidecar_bytes(full_pool, draft)
        elif not isinstance(draft, DeepSeekV4TokenToKVPool) and draft_router.routes_to(
            IdSpaceKind.FULL
        ):
            full_bytes += _sidecar_bytes(full_pool, draft_router.view(IdSpaceKind.FULL))
    return full_bytes


def _state_pool_bytes(state_pool, *, mamba_dtype: str = "auto", drafts=()) -> int:
    # Pools with a slot count mirror checkpoint rows, not verify scratch.
    if isinstance(getattr(state_pool, "size", None), int):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
            _mamba_checkpoint_bytes,
        )

        return _mamba_checkpoint_bytes(state_pool, drafts, mamba_dtype=mamba_dtype)
    # A byte-only estimate can still be adjusted for the host storage dtype.
    total = _leaf_bytes(state_pool)
    if mamba_dtype == "int8":
        infos = state_pool.get_device_pool_infos()
        if (
            len(infos) == 1
            and infos[0].pool_name == PoolName.MAMBA
            and isinstance(infos[0].buffer_info, MambaStateBufferInfo)
        ):
            total = round(
                total * MambaPoolHost.int8_host_size_ratio(infos[0].buffer_info)
            )
    return total


def _estimate_hicache_bytes_components(
    params: CacheInitParams,
    draft_plan: HiCacheDraftPlan | None,
    *,
    mamba_dtype: str = "auto",
    include_state: bool = True,
) -> tuple[int, int]:
    """Return ``(scalable_bytes, fixed_bytes)`` for HiCache auto-sizing.

    ``scalable_bytes`` scales linearly with ``hicache_ratio``; ``fixed_bytes``
    is a ratio-independent host reservation (e.g. gfx950
    ``SGLANG_HICACHE_MAMBA_HOST_RATIO``).
    """
    # Every token KV view the pool routes to, and the recurrent state beside it.
    pool = params.token_to_kv_pool_allocator.get_kvcache()
    if not (isinstance(pool, _SIZEABLE_POOLS) or _sub_pool_views(pool)):
        raise ValueError(
            f"HiCache auto-sizing does not support {type(pool).__name__}; "
            "set --hicache-ratio or --hicache-size explicitly."
        )
    scalable = _pool_bytes(pool)
    # Index-key sidecars the hybrid pool owns beside its KV (SDSA, QSA) mirror
    # one host slot per KV slot, and the views above do not count them.
    if isinstance(pool, HybridLinearKVPool):
        scalable += sum(
            buffer.nbytes
            for info in pool.get_device_pool_infos()
            if isinstance(info.buffer_info, IndexKeyBufferInfo)
            for buffer in info.buffer_info.buffers
        )
    drafts = params.mtp_draft_device_pools
    if draft_plan is not None and draft_plan.mode == "sidecar":
        drafts = draft_plan.device_pools
    scalable += sum(_draft_bytes(pool, draft) for draft in drafts)
    fixed = 0
    if include_state and params.req_to_token_pool.holds_state_slots:
        from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
            _effective_hicache_mamba_ratio,
            _should_sync_hicache_mamba_pp,
            _sync_pp_byte_totals,
        )

        state_pool = params.token_to_kv_pool_allocator.state.pool
        state_bytes = _state_pool_bytes(
            state_pool,
            drafts=getattr(params, "mtp_draft_mamba_pools", ()),
            mamba_dtype=mamba_dtype,
        )
        if not get_context().is_config_namespace_published("memory"):
            return scalable + state_bytes, fixed
        sync_pp = _should_sync_hicache_mamba_pp()
        full_bytes = (
            _full_kv_and_draft_bytes(pool, params.mtp_draft_device_pools)
            if sync_pp
            else 0
        )
        total_full, total_mamba = (
            _sync_pp_byte_totals(full_bytes, state_bytes)
            if sync_pp
            else (full_bytes, state_bytes)
        )
        mamba_ratio = _effective_hicache_mamba_ratio(ratio_mode=True)
        if mamba_ratio is not None:
            if total_full > 0 and total_mamba > 0:
                scalable += int(state_bytes * (total_full * mamba_ratio / total_mamba))
            else:
                scalable += state_bytes
        elif (
            is_gfx95_supported()
            and (env_ratio := envs.SGLANG_HICACHE_MAMBA_HOST_RATIO.get()) is not None
        ):
            fixed += int(state_bytes * env_ratio)
        else:
            scalable += state_bytes
    return scalable, fixed


def _estimate_hicache_bytes(
    params: CacheInitParams,
    draft_plan: HiCacheDraftPlan | None,
    *,
    mamba_dtype: str = "auto",
    include_state: bool = True,
) -> int:
    """Host bytes at ratio 1.0, including ratio-independent reservations."""
    scalable, fixed = _estimate_hicache_bytes_components(
        params, draft_plan, mamba_dtype=mamba_dtype, include_state=include_state
    )
    return scalable + fixed


@contextmanager
def auto_size_hicache(
    params: CacheInitParams, draft_plan: HiCacheDraftPlan | None, *, enabled: bool
):
    """Reduce the default HiCache ratio until this machine's host pools fit.

    Resolution nulls the fraction for an explicit --hicache-ratio/--hicache-size.
    """
    if not enabled:
        yield
        return
    memory = get_memory()
    fraction = memory.hicache_host_memory_fraction
    kvcache_device = getattr(
        params.token_to_kv_pool_allocator.get_kvcache(), "device", None
    )
    allocator = get_allocator_class_from_storage(get_allocator_type())
    if fraction is None:
        budget = host_memory_budget_plain_hugetlb(allocator, kvcache_device)
        # Every local rank samples before any rank pins, or a rank sampling late
        # sees its siblings' pools as used and fails the preflight.
        if torch.distributed.is_initialized():
            torch.distributed.barrier(group=get_parallel().world_group.cpu_group)
        with host_memory_budget_scope(budget):
            yield
        return
    requested = memory.hicache_ratio
    mamba_budget = (memory.hicache_mamba_size or 0) * 10**9
    scalable_bytes, fixed_bytes = _estimate_hicache_bytes_components(
        params,
        draft_plan,
        mamba_dtype=memory.hicache_mamba_dtype,
        include_state=not mamba_budget,
    )
    plain_budget, hugetlb_budget = host_memory_budget_plain_hugetlb(
        allocator, kvcache_device, auto_size=True
    )
    budget = int(
        host_memory_budget_from_plain_hugetlb(
            plain_budget, hugetlb_budget, allocator, kvcache_device
        )
        * fraction
    )
    available_for_scalable = (
        (budget - mamba_budget) * (1 - _ALLOCATION_SLACK_FRACTION) - fixed_bytes
    )
    # A PP stage with only a fixed Mamba pool must not limit the others.
    ratio = (
        min(requested, available_for_scalable / scalable_bytes)
        if scalable_bytes > 0
        else (requested if available_for_scalable > 0 else 0.0)
    )
    # One collective before any pool is built: PP stages own different pool
    # counts, so a per-pool collective could deadlock.
    if torch.distributed.is_initialized():
        value = torch.tensor([ratio], dtype=torch.float64)
        torch.distributed.all_reduce(
            value,
            op=torch.distributed.ReduceOp.MIN,
            group=get_parallel().world_group.cpu_group,
        )
        ratio = value.item()
    if ratio <= 0:
        raise ValueError(
            "No host memory is left for HiCache after the 10 GiB reserve and "
            "--hicache-mamba-size; "
            "set --hicache-ratio or --hicache-size explicitly."
        )
    get_context().override("hicache.auto_size", hicache_ratio=ratio)
    logger.info(
        "HiCache auto-sizing: ratio %.3f -> %.3f; %.1f GiB host memory per rank "
        "(fraction %.2f, %d ranks on this host), host pools %.1f GiB.",
        requested,
        ratio,
        budget / 1024**3,
        fraction,
        ranks_per_host(),
        (scalable_bytes * ratio + fixed_bytes + mamba_budget) / 1024**3,
    )
    with host_memory_budget_scope(
        (int(plain_budget * fraction), int(hugetlb_budget * fraction))
    ):
        yield
