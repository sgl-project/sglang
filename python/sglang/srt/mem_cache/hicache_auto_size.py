from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from sglang.srt.distributed.communication_op import all_reduce_launch_ranks
from sglang.srt.mem_cache.common import (
    decode_retraction_max_tokens,
    retraction_needs_rebootstrap,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.device_pool_info import (
    IndexKeyBufferInfo,
    MambaStateBufferInfo,
    MHABufferInfo,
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
    HICACHE_HOST_MEMORY_RESERVE_BYTES,
    host_memory_budget_from_plain_hugetlb,
    host_memory_budget_plain_hugetlb,
    host_memory_budget_scope,
    host_memory_preflight,
    ranks_per_host,
)
from sglang.srt.mem_cache.pool_host.common import (
    get_allocator_class_from_storage,
    get_allocator_type,
)
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.mha import mha_host_mapping_lengths
from sglang.srt.runtime_context import get_context, get_memory, get_parallel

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
    if params.req_to_token_pool.holds_state_slots:
        total += _state_pool_bytes(
            params.token_to_kv_pool_allocator.state.pool,
            mamba_dtype=mamba_dtype,
        )
    drafts = params.mtp_draft_device_pools
    if draft_plan is not None and draft_plan.mode == "sidecar":
        drafts = draft_plan.device_pools
    return total + sum(_draft_bytes(pool, draft) for draft in drafts)


def _leaf_capacity_tokens(pool) -> int:
    return pool.size if pool.host_capacity_tokens is None else pool.host_capacity_tokens


def _leaf_host_pages(pool, ratio: float, page_size: int) -> int | None:
    """Host page count matching ``HostKVCache`` page rounding + padding page.

    Returns ``None`` when the pool would hold zero usable pages beyond the
    reserved padding page.
    """
    capacity = _leaf_capacity_tokens(pool)
    usable_pages = int(capacity * ratio) // page_size
    if capacity <= 0 or usable_pages < 1:
        return None
    return usable_pages + 1


def _scale_bytes(bytes_1x: int, capacity: int, host_tokens: int) -> int:
    return (bytes_1x * host_tokens + capacity - 1) // capacity


def _leaf_mapping_lengths(
    pool,
    *,
    page_num: int,
    page_size: int,
    draft_layer_num: int = 0,
) -> list[int]:
    info = pool.get_device_pool_infos()[0].buffer_info
    if isinstance(info, MHABufferInfo):
        return mha_host_mapping_lengths(
            info,
            page_num=page_num,
            page_size=page_size,
            draft_layer_num=draft_layer_num,
        )
    host_tokens = page_num * page_size
    return [_scale_bytes(_leaf_bytes(pool), _leaf_capacity_tokens(pool), host_tokens)]


def _projected_pool_mappings(
    pool,
    ratio: float,
    page_size: int,
    *,
    packed_draft_pools: tuple = (),
) -> list[list[int]] | None:
    router = pool.layer_router
    sub_pools = router.sub_pools()
    views = (
        [router.view(sub_pool.name) for sub_pool in sub_pools]
        if not (len(sub_pools) == 1 and router.view(sub_pools[0].name) is pool)
        else []
    )
    if not views:
        page_num = _leaf_host_pages(pool, ratio, page_size)
        if page_num is None:
            return None
        return [
            _leaf_mapping_lengths(
                pool,
                page_num=page_num,
                page_size=page_size,
                draft_layer_num=len(packed_draft_pools),
            )
        ]

    per_pool: list[list[int]] = []
    for sub_pool, view in zip(sub_pools, views, strict=True):
        page_num = _leaf_host_pages(view, ratio, page_size)
        if page_num is None:
            return None
        draft_layer_num = (
            len(packed_draft_pools)
            if sub_pool.name == IdSpaceKind.SLIDING_WINDOW
            else 0
        )
        per_pool.append(
            _leaf_mapping_lengths(
                view,
                page_num=page_num,
                page_size=page_size,
                draft_layer_num=draft_layer_num,
            )
        )
    return per_pool


def _projected_sidecar_draft_mappings(
    target, draft, ratio: float, page_size: int
) -> list[list[int]] | None:
    router = draft.layer_router
    target_has_swa = (
        target.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None
    )
    if router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is None and not isinstance(
        draft, DeepSeekV4TokenToKVPool
    ):
        target_view = (
            target.layer_router.view(IdSpaceKind.FULL) if target_has_swa else target
        )
        page_num = _leaf_host_pages(target_view, ratio, page_size)
        if page_num is None:
            return None
        return [_leaf_mapping_lengths(draft, page_num=page_num, page_size=page_size)]

    target_swa = (
        target.layer_router.view(IdSpaceKind.SLIDING_WINDOW)
        if target_has_swa
        else target.swa_kv_pool
    )
    swa_page_num = _leaf_host_pages(target_swa, ratio, page_size)
    if swa_page_num is None:
        return None
    per_pool = [
        _leaf_mapping_lengths(
            draft.swa_kv_pool, page_num=swa_page_num, page_size=page_size
        )
    ]
    if not isinstance(draft, DeepSeekV4TokenToKVPool) and router.routes_to(
        IdSpaceKind.FULL
    ):
        target_full = (
            target.layer_router.view(IdSpaceKind.FULL) if target_has_swa else target
        )
        full_page_num = _leaf_host_pages(target_full, ratio, page_size)
        if full_page_num is None:
            return None
        per_pool.append(
            _leaf_mapping_lengths(
                router.view(IdSpaceKind.FULL),
                page_num=full_page_num,
                page_size=page_size,
            )
        )
    return per_pool


def _projected_retraction_pool_mappings(
    params: CacheInitParams,
    draft_plan: HiCacheDraftPlan | None,
    ratio: float,
) -> list[list[int]] | None:
    pool = params.token_to_kv_pool_allocator.get_kvcache()
    per_pool = _projected_pool_mappings(
        pool,
        ratio,
        params.page_size,
        packed_draft_pools=params.mtp_draft_device_pools,
    )
    if per_pool is None:
        return None
    if draft_plan is not None and draft_plan.mode == "sidecar":
        for draft in draft_plan.device_pools:
            draft_mappings = _projected_sidecar_draft_mappings(
                pool, draft, ratio, params.page_size
            )
            if draft_mappings is None:
                return None
            per_pool.extend(draft_mappings)
    return per_pool


def _projected_hicache_fits(
    per_pool_mappings: list[list[int]] | None,
    *,
    plain_budget: int,
    hugetlb_budget: int,
    fraction: float,
    allocator,
    device,
) -> bool:
    if per_pool_mappings is None:
        return False
    # Simulate sequential per-pool booking inside a fresh temporary budget scope
    # so plain RAM, hugetlb rounding, and multi-pool depletion match construction.
    with host_memory_budget_scope(
        (int(plain_budget * fraction), int(hugetlb_budget * fraction))
    ):
        for lengths in per_pool_mappings:
            preflight = host_memory_preflight(lengths, allocator, device, book=True)
            if preflight.allocation_bytes > preflight.available_bytes:
                return False
    return True


def _pool_cpu_retraction_bytes(pool, max_tokens: int) -> int:
    views = _sub_pool_views(pool) or [pool]
    total = 0
    for view in views:
        capacity = _leaf_capacity_tokens(view)
        bytes_1x = _leaf_bytes(view)
        if capacity > 0 and bytes_1x > 0:
            total += _scale_bytes(bytes_1x, capacity, min(max_tokens, capacity))
    if isinstance(pool, HybridLinearKVPool) and pool.size > 0:
        index_bytes = sum(
            buffer.nbytes
            for info in pool.get_device_pool_infos()
            if isinstance(info.buffer_info, IndexKeyBufferInfo)
            for buffer in info.buffer_info.buffers
        )
        if index_bytes > 0:
            total += _scale_bytes(index_bytes, pool.size, min(max_tokens, pool.size))
    return total


def min_cpu_retraction_bytes(req_pool, allocator, kv_cache) -> int:
    """Minimum plain host bytes to back up one max-length retracted request.

    Returns 0 for allocators whose retraction path recomputes/reboots rather
    than taking a CPU KV snapshot (e.g. DeepSeek-V4, HiSparse, unified memory).
    """
    if get_memory().enable_unified_memory or retraction_needs_rebootstrap(allocator):
        return 0
    max_tokens = decode_retraction_max_tokens(req_pool, kv_cache)
    total = _pool_cpu_retraction_bytes(kv_cache, max_tokens)
    if req_pool.holds_state_slots:
        state_pool = allocator.state.pool
        state_bytes = _leaf_bytes(state_pool)
        if state_pool.size > 0 and state_bytes > 0:
            total += _scale_bytes(state_bytes, state_pool.size, 1)
    for draft_pool, owns_state in zip(
        allocator.cpu_retraction_draft_pools,
        allocator.cpu_retraction_draft_owns_state,
        strict=True,
    ):
        total += _pool_cpu_retraction_bytes(draft_pool, max_tokens)
        if owns_state:
            draft_state = draft_pool.mamba_pool
            draft_state_bytes = _leaf_bytes(draft_state)
            if draft_state.size > 0 and draft_state_bytes > 0:
                total += _scale_bytes(draft_state_bytes, draft_state.size, 1)
    return total


def agree_auto_size_host_pool_retraction(
    kv_cache,
    *,
    supports_host_pool: bool,
    requested_ratio: float,
    page_size: int,
    min_cpu_retraction_bytes_required: int,
) -> tuple[bool, bool, bool, bool]:
    """Agree across all launch ranks on auto-sized decode retraction eligibility.

    Every rank in an eligible decode launch must enter this collective
    unconditionally (even if its local PP stage holds a pool that does not
    support ``host_pool``) so mixed PP stages cannot deadlock or diverge.

    Returns ``(all_support_host_pool, all_host_pool_fit, all_cpu_fit, all_readable)``.
    """
    kvcache_device = kv_cache.device
    allocator = get_allocator_class_from_storage(get_allocator_type())
    fraction = get_memory().hicache_host_memory_fraction
    assert fraction is not None
    budget_readable = True
    try:
        plain_budget, hugetlb_budget = host_memory_budget_plain_hugetlb(
            allocator, kvcache_device, auto_size=True
        )
    except RuntimeError:
        plain_budget = hugetlb_budget = 0
        raw_budget = 0
        budget_readable = False
    else:
        raw_budget = host_memory_budget_from_plain_hugetlb(
            plain_budget, hugetlb_budget, allocator, kvcache_device
        )

    budget = int(raw_budget * fraction)
    if not budget_readable or budget <= 0:
        has_host_pool_budget = False
    elif not supports_host_pool:
        has_host_pool_budget = True
    else:
        device_bytes = _pool_bytes(kv_cache)
        if device_bytes <= 0:
            has_host_pool_budget = False
        else:
            ratio = min(
                requested_ratio,
                budget * (1 - _ALLOCATION_SLACK_FRACTION) / device_bytes,
            )
            per_pool_mappings = (
                _projected_pool_mappings(kv_cache, ratio, page_size)
                if ratio > 0
                else None
            )
            has_host_pool_budget = _projected_hicache_fits(
                per_pool_mappings,
                plain_budget=plain_budget,
                hugetlb_budget=hugetlb_budget,
                fraction=fraction,
                allocator=allocator,
                device=kvcache_device,
            )

    # Every rank independently checks cpu_tensor plain-RAM feasibility so a
    # mixed-PP launch cannot fall back to cpu_tensor when a host_pool-capable
    # stage fits a small host_pool but lacks RAM for a full cpu_tensor snapshot.
    if min_cpu_retraction_bytes_required <= 0:
        has_cpu_budget = True
    else:
        has_cpu_budget = (
            budget_readable
            and int(plain_budget * fraction) >= min_cpu_retraction_bytes_required
        )

    (
        agreed_support,
        agreed_host_pool,
        agreed_cpu,
        agreed_readable,
    ) = all_reduce_launch_ranks(
        [
            int(supports_host_pool),
            int(has_host_pool_budget),
            int(has_cpu_budget),
            int(budget_readable),
        ],
        op=torch.distributed.ReduceOp.MIN,
    )
    return (
        bool(agreed_support),
        bool(agreed_host_pool),
        bool(agreed_cpu),
        bool(agreed_readable),
    )


def recheck_auto_cpu_retraction_budget(req_pool, allocator, kv_cache) -> str:
    """Re-verify cpu_tensor plain-RAM headroom once draft pools are registered.

    If draft KV/state pools or host-memory pressure since initial backend
    resolution leave insufficient plain RAM for one max-length retraction
    snapshot on any launch rank, degrade uniformly to ``none``.
    """
    min_bytes = min_cpu_retraction_bytes(req_pool, allocator, kv_cache)
    if min_bytes <= 0:
        fits, budget_readable = True, True
    else:
        fraction = get_memory().hicache_host_memory_fraction
        assert fraction is not None
        host_allocator = get_allocator_class_from_storage(get_allocator_type())
        try:
            plain_budget, _ = host_memory_budget_plain_hugetlb(
                host_allocator, kv_cache.device, auto_size=True
            )
        except RuntimeError:
            fits, budget_readable = False, False
        else:
            fits = int(plain_budget * fraction) >= min_bytes
            budget_readable = True

    agreed_fits, agreed_readable = all_reduce_launch_ranks(
        [int(fits), int(budget_readable)],
        op=torch.distributed.ReduceOp.MIN,
    )
    if agreed_fits:
        return "cpu_tensor"
    if not agreed_readable:
        logger.warning(
            "Cannot determine cgroup host memory headroom while checking "
            "auto-selected decode retraction cpu_tensor backup; falling back to "
            "--disaggregation-decode-retraction-backup none."
        )
    else:
        logger.warning(
            "Not enough host memory is left for auto-selected decode "
            "retraction cpu_tensor backup (including draft pools) after the "
            "%.1f GiB reserve; falling back to "
            "--disaggregation-decode-retraction-backup none.",
            HICACHE_HOST_MEMORY_RESERVE_BYTES / 1024**3,
        )
    allocator.cpu_retraction_draft_pools = ()
    allocator.cpu_retraction_draft_owns_state = ()
    get_context().override(
        "hicache.auto_size",
        disaggregation_decode_retraction_backup="none",
    )
    return "none"


@contextmanager
def auto_size_hicache(
    params: CacheInitParams,
    draft_plan: HiCacheDraftPlan | None,
    *,
    enabled: bool,
    allow_retraction_fallback: bool = False,
):
    """Reduce the default HiCache ratio until this machine's host pools fit.

    Resolution nulls the fraction for an explicit --hicache-ratio/--hicache-size.
    When ``allow_retraction_fallback`` is True (auto-selected decode retraction
    ``host_pool`` with HiCache disabled), an exhausted or unreadable host budget
    degrades uniformly across all ranks to ``none`` instead of failing startup.
    """
    if not enabled:
        yield
        return
    memory = get_memory()
    fraction = memory.hicache_host_memory_fraction
    kvcache_device = params.token_to_kv_pool_allocator.get_kvcache().device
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
    device_bytes = _estimate_hicache_bytes(
        params, draft_plan, mamba_dtype=memory.hicache_mamba_dtype
    )
    budget_error: RuntimeError | None = None
    try:
        plain_budget, hugetlb_budget = host_memory_budget_plain_hugetlb(
            allocator, kvcache_device, auto_size=True
        )
    except RuntimeError as exc:
        budget_error = exc
        plain_budget = hugetlb_budget = 0
        raw_budget = 0
    else:
        raw_budget = host_memory_budget_from_plain_hugetlb(
            plain_budget, hugetlb_budget, allocator, kvcache_device
        )

    (all_readable,) = all_reduce_launch_ranks(
        [0 if budget_error is not None else 1],
        op=torch.distributed.ReduceOp.MIN,
    )
    if not all_readable:
        if allow_retraction_fallback:
            logger.warning(
                "Cannot determine cgroup host memory headroom while sizing "
                "auto-selected decode retraction host_pool; falling back to "
                "--disaggregation-decode-retraction-backup none."
            )
            get_context().override(
                "hicache.auto_size",
                disaggregation_decode_retraction_backup="none",
            )
            yield
            return
        if budget_error is not None:
            raise budget_error
        raise RuntimeError(
            "Cannot automatically size HiCache host memory on a peer rank; "
            "set --hicache-size explicitly."
        )

    budget = int(raw_budget * fraction)
    ratio = min(requested, budget * (1 - _ALLOCATION_SLACK_FRACTION) / device_bytes)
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

    if allow_retraction_fallback:
        local_fits = ratio > 0 and _projected_hicache_fits(
            _projected_retraction_pool_mappings(params, draft_plan, ratio),
            plain_budget=plain_budget,
            hugetlb_budget=hugetlb_budget,
            fraction=fraction,
            allocator=allocator,
            device=kvcache_device,
        )
        (fits,) = all_reduce_launch_ranks(
            [int(local_fits)],
            op=torch.distributed.ReduceOp.MIN,
        )
        if not fits:
            logger.warning(
                "Not enough host memory is left while sizing auto-selected "
                "decode retraction host_pool after the %.1f GiB reserve; "
                "falling back to --disaggregation-decode-retraction-backup none.",
                HICACHE_HOST_MEMORY_RESERVE_BYTES / 1024**3,
            )
            get_context().override(
                "hicache.auto_size",
                disaggregation_decode_retraction_backup="none",
            )
            yield
            return
    elif ratio <= 0:
        raise ValueError(
            f"No host memory is left for HiCache after the "
            f"{HICACHE_HOST_MEMORY_RESERVE_BYTES / 1024**3:.1f} GiB reserve; "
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
        device_bytes * ratio / 1024**3,
    )
    with host_memory_budget_scope(
        (int(plain_budget * fraction), int(hugetlb_budget * fraction))
    ):
        yield
