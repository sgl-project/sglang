from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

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
from sglang.srt.mem_cache.pool_host.mha import (
    MHATokenToKVPoolHost,
    get_mha_host_pool_cls,
)
from sglang.srt.mem_cache.pool_host.rocm_budget import reserve_draft_sidecars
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


def _draft_sidecars(target, draft) -> list[tuple]:
    """(target view, draft view) of each host pool a sidecar draft gets: one slot
    per host slot of the target view."""
    router = draft.layer_router
    if router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is None and not isinstance(
        draft, DeepSeekV4TokenToKVPool
    ):
        return [(target, draft)]
    # Match sidecar construction: SWA layers follow target SWA slots, and a
    # hybrid draft's full-attention layers follow target full slots.
    target_swa = (
        target.layer_router.view(IdSpaceKind.SLIDING_WINDOW)
        if target.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None
        else target.swa_kv_pool
    )
    sidecars = [(target_swa, draft.swa_kv_pool)]
    if not isinstance(draft, DeepSeekV4TokenToKVPool) and router.routes_to(
        IdSpaceKind.FULL
    ):
        sidecars.append((target, router.view(IdSpaceKind.FULL)))
    return sidecars


def _draft_bytes(target, draft) -> int:
    return sum(_sidecar_bytes(*views) for views in _draft_sidecars(target, draft))


def _is_one_host_mapping(pool) -> bool:
    """Whether the pool's host copy is a single mapping: plain MHA. Others map K and
    V, scales or index keys separately, up to three mappings."""
    if not isinstance(pool, MHATokenToKVPool):
        return False
    (info, *_) = pool.get_device_pool_infos()
    return get_mha_host_pool_cls(info.buffer_info) is MHATokenToKVPoolHost


def _draft_sidecar_mapping_lengths(
    params: CacheInitParams, draft_plan: HiCacheDraftPlan | None
) -> list[int]:
    """Host mappings of the sidecar draft at the current ratio, never fewer bytes
    than its host pools will map. Only for a target with recurrent state: its
    Mamba host pool is built before the draft's."""
    if (
        draft_plan is None
        or draft_plan.mode != "sidecar"
        or not params.req_to_token_pool.holds_state_slots
    ):
        return []
    target = params.token_to_kv_pool_allocator.get_kvcache()
    lengths = []
    for pool in draft_plan.device_pools:
        for target_view, draft_view in _draft_sidecars(target, pool):
            # The target's host pool and a window draft's each add up to one page.
            slots = int(target_view.size * get_memory().hicache_ratio)
            slots += 2 * params.page_size
            lengths.append(-(-_pool_bytes(draft_view) * slots // draft_view.size))
            if not _is_one_host_mapping(draft_view):
                # Every mapping rounds up to whole hugepages by itself, which adds at
                # most one page for each of the other two.
                lengths += [1, 1]
    return lengths


@contextmanager
def _host_pool_scope(
    budget: tuple[int, int],
    params: CacheInitParams,
    draft_plan: HiCacheDraftPlan | None,
):
    """The budget all host pools of this rank are booked against. On gfx950 the Mamba
    pool shrinks to fit, so it is told what the draft built after it needs."""
    lengths = (
        _draft_sidecar_mapping_lengths(params, draft_plan)
        if is_gfx95_supported()
        else []
    )
    with host_memory_budget_scope(budget), reserve_draft_sidecars(lengths):
        yield


def _state_pool_bytes(state_pool, *, mamba_dtype: str = "auto") -> int:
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


def _estimate_hicache_bytes(
    params: CacheInitParams,
    draft_plan: HiCacheDraftPlan | None,
    *,
    mamba_dtype: str = "auto",
    include_state: bool = True,
) -> int:
    """Host bytes at ratio 1.0 that scale with the HiCache ratio."""
    # Every token KV view the pool routes to, and the recurrent state beside it.
    pool = params.token_to_kv_pool_allocator.get_kvcache()
    if not (isinstance(pool, _SIZEABLE_POOLS) or _sub_pool_views(pool)):
        raise ValueError(
            f"HiCache auto-sizing does not support {type(pool).__name__}; "
            "set --hicache-ratio or --hicache-size explicitly."
        )
    total = _pool_bytes(pool)
    # Index-key sidecars the hybrid pool owns beside its KV (SDSA, QSA) mirror
    # one host slot per KV slot, and the views above do not count them.
    if isinstance(pool, HybridLinearKVPool):
        total += sum(
            buffer.nbytes
            for info in pool.get_device_pool_infos()
            if isinstance(info.buffer_info, IndexKeyBufferInfo)
            for buffer in info.buffer_info.buffers
        )
    if include_state and params.req_to_token_pool.holds_state_slots:
        total += _state_pool_bytes(
            params.token_to_kv_pool_allocator.state.pool,
            mamba_dtype=mamba_dtype,
        )
    drafts = params.mtp_draft_device_pools
    if draft_plan is not None and draft_plan.mode == "sidecar":
        drafts = draft_plan.device_pools
    return total + sum(_draft_bytes(pool, draft) for draft in drafts)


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
        with _host_pool_scope(budget, params, draft_plan):
            yield
        return
    requested = memory.hicache_ratio
    fixed_bytes = (memory.hicache_mamba_size or 0) * 10**9
    device_bytes = _estimate_hicache_bytes(
        params,
        draft_plan,
        mamba_dtype=memory.hicache_mamba_dtype,
        include_state=not fixed_bytes,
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
    kv_budget = (budget - fixed_bytes) * (1 - _ALLOCATION_SLACK_FRACTION)
    # A PP stage with only Mamba layers has no KV bytes and must not limit the others.
    ratio = min(requested, kv_budget / max(device_bytes, 1))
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
        (fixed_bytes + device_bytes * ratio) / 1024**3,
    )
    with _host_pool_scope(
        (int(plain_budget * fraction), int(hugetlb_budget * fraction)),
        params,
        draft_plan,
    ):
        yield
