from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from sglang.srt.distributed.communication_op import all_reduce_launch_ranks
from sglang.srt.layers.dcp.layout import dsa_shards_index_k
from sglang.srt.mem_cache.common import (
    decode_retraction_max_tokens,
    decode_retraction_strategy,
)
from sglang.srt.mem_cache.decode_prealloc import binds_window_tails
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.device_pool_info import (
    IndexKeyBufferInfo,
    IndexKeyLayout,
    MambaStateBufferInfo,
    MHABufferInfo,
    MLABufferInfo,
    MLASplitBuffers,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator
from sglang.srt.mem_cache.kv.alloc.demand import window_retirement
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.memory.snapshot import _copies_fixed_shape
from sglang.srt.mem_cache.kv.storage import window_tail_len
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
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
    get_storage_page_align,
)
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.mha import mha_host_mapping_lengths
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
)
from sglang.srt.utils.common import ceil_align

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
) -> list[int] | None:
    infos = pool.get_device_pool_infos()
    kv_info = next(
        (info.buffer_info for info in infos if info.pool_name == PoolName.KV),
        infos[0].buffer_info if infos else None,
    )
    if isinstance(kv_info, MHABufferInfo):
        lengths = mha_host_mapping_lengths(
            kv_info,
            page_num=page_num,
            page_size=page_size,
            draft_layer_num=draft_layer_num,
        )
        return lengths or None
    if isinstance(kv_info, MLABufferInfo):
        layer_num = len(kv_info.layer_indices) + draft_layer_num
        if layer_num <= 0:
            return None
        host_tokens = page_num * page_size
        align = get_storage_page_align(
            get_memory().hicache_mem_layout, get_allocator_type()
        )
        page_bytes = (
            page_size * kv_info.kv_cache_dim * kv_info.dtype.itemsize * layer_num
        )
        page_stride_bytes = ceil_align(page_bytes, align)
        if page_stride_bytes != page_bytes:
            return [page_num * page_stride_bytes]
        if isinstance(
            kv_info.buffers, MLASplitBuffers
        ) and get_memory().hicache_mem_layout in (
            "page_first_kv_split",
            "layer_first_kv_split",
        ):
            native = kv_info.buffers
            v_dtype = (
                native.v.dtype
                if (
                    kv_info.dtype == torch.float8_e4m3fn
                    and not kv_info.packed_fp8
                    and native.v is not None
                    and native.v.dtype == torch.bfloat16
                )
                else kv_info.dtype
            )
            k_width = native.k_width if kv_info.packed_fp8 else kv_info.kv_lora_rank
            lengths = [
                host_tokens * layer_num * k_width * kv_info.dtype.itemsize,
                host_tokens * layer_num * kv_info.qk_rope_head_dim * v_dtype.itemsize,
            ]
            if native.index_k is not None:
                lengths.append(
                    page_num
                    * native.index_k.shape[2]
                    * len(native.index_layer_indices)
                    * native.index_width
                    * native.index_k.dtype.itemsize
                )
            if native.index_scales is not None:
                lengths.append(
                    page_num
                    * native.index_scales.shape[2]
                    * len(native.index_layer_indices)
                    * native.index_scales.dtype.itemsize
                )
            return lengths
        return [page_num * page_stride_bytes]
    host_tokens = page_num * page_size
    capacity = _leaf_capacity_tokens(pool)
    if capacity <= 0:
        return None
    return [_scale_bytes(_leaf_bytes(pool), capacity, host_tokens)]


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
        lengths = _leaf_mapping_lengths(
            pool,
            page_num=page_num,
            page_size=page_size,
            draft_layer_num=len(packed_draft_pools),
        )
        if lengths is None:
            return None
        per_pool = [lengths]
        _append_indexer_sidecar_mappings(
            per_pool, (pool,), page_num=page_num, page_size=page_size
        )
        return per_pool

    mtp_full = tuple(
        p.full_kv_pool for p in packed_draft_pools if p.full_kv_pool.layer_num
    )
    mtp_swa = tuple(
        p.swa_kv_pool
        for p in packed_draft_pools
        if p.swa_kv_pool.layer_num and not p.swa_uses_full_indices
    )
    mtp_swa_full = tuple(
        p.swa_kv_pool
        for p in packed_draft_pools
        if p.swa_kv_pool.layer_num and p.swa_uses_full_indices
    )

    per_pool: list[list[int]] = []
    full_page_num: int | None = None
    for sub_pool, view in zip(sub_pools, views, strict=True):
        page_num = _leaf_host_pages(view, ratio, page_size)
        if page_num is None:
            return None
        if sub_pool.name == IdSpaceKind.FULL:
            full_page_num = page_num
            draft_layer_num = len(mtp_full)
        elif sub_pool.name == IdSpaceKind.SLIDING_WINDOW:
            draft_layer_num = len(mtp_swa)
        else:
            draft_layer_num = 0
        lengths = _leaf_mapping_lengths(
            view,
            page_num=page_num,
            page_size=page_size,
            draft_layer_num=draft_layer_num,
        )
        if lengths is None:
            return None
        per_pool.append(lengths)

    if mtp_swa_full:
        if full_page_num is None:
            return None
        first, *rest = mtp_swa_full
        # Matches hybrid_pool_assembler._draft_swa_entry(), which sizes the
        # separate DRAFT_SWA host pool from kv_host_pool.size / first.size
        # (+1 padding page).
        draft_swa_pages = (
            int(first.size * (full_page_num * page_size / first.size)) // page_size + 1
        )
        lengths = _leaf_mapping_lengths(
            first,
            page_num=draft_swa_pages,
            page_size=page_size,
            draft_layer_num=len(rest),
        )
        if lengths is None:
            return None
        per_pool.append(lengths)
    return per_pool


def _indexer_sidecar_mapping_lengths(
    buffer_info: IndexKeyBufferInfo,
    *,
    page_num: int,
    page_size: int,
) -> list[int]:
    """Host mapping lengths matching QSA/SDSA/DSA indexer host pool builders."""
    if buffer_info.key_layout is IndexKeyLayout.KEY_ROWS:
        n_layers = len(buffer_info.buffers)
        if n_layers <= 0:
            return []
        per_layer_bytes = page_num * buffer_info.page_bytes
        if get_memory().hicache_mem_layout == "layer_first":
            return [per_layer_bytes] * n_layers
        return [n_layers * per_layer_bytes]
    non_empty = [buf for buf in buffer_info.buffers if buf.shape[0] > 0]
    if not non_empty:
        return []
    parallel = get_parallel()
    dcp_size = parallel.attn_dcp_size if parallel.dcp_enabled else 1
    num_host_pages = (
        page_num if (dcp_size == 1 or dsa_shards_index_k()) else page_num * dcp_size
    )
    # Matches DSAIndexerPoolHost._initialize_host_buffers() / get_mapping_lengths().
    indexer_size = num_host_pages * page_size
    indexer_page_num = (indexer_size + page_size + 1) // page_size
    indexer_page_stride_size = (
        buffer_info.kernel_page_bytes // buffer_info.page_size
    ) * page_size
    storage_pages_per_key = 1 if (dcp_size == 1 or dsa_shards_index_k()) else dcp_size
    align = (
        get_storage_page_align(get_memory().hicache_mem_layout, get_allocator_type())
        if storage_pages_per_key == 1
        else 1
    )
    page_bytes = len(non_empty) * indexer_page_stride_size
    return [indexer_page_num * ceil_align(page_bytes, align)]


def _append_indexer_sidecar_mappings(
    per_pool: list[list[int]],
    sources: tuple,
    *,
    page_num: int,
    page_size: int,
) -> None:
    seen_sidecars: set[tuple[PoolName, tuple[int, ...]]] = set()
    for src in sources:
        for info in src.get_device_pool_infos():
            binfo = info.buffer_info
            if not isinstance(binfo, IndexKeyBufferInfo):
                continue
            key = (info.pool_name, tuple(buf.data_ptr() for buf in binfo.buffers))
            if key in seen_sidecars:
                continue
            seen_sidecars.add(key)
            sidecar_lengths = _indexer_sidecar_mapping_lengths(
                binfo, page_num=page_num, page_size=page_size
            )
            if sidecar_lengths:
                per_pool.append(sidecar_lengths)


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
        inner = router.wrapped_view()
        kv_pool = inner if inner is not None else draft
        if getattr(kv_pool, "layer_num", 1) == 0:
            return []
        target_view = (
            target.layer_router.view(IdSpaceKind.FULL) if target_has_swa else target
        )
        page_num = _leaf_host_pages(target_view, ratio, page_size)
        if page_num is None:
            return None
        lengths = _leaf_mapping_lengths(kv_pool, page_num=page_num, page_size=page_size)
        if lengths is None:
            return None
        per_pool = [lengths]
        info_sources = (draft, kv_pool) if kv_pool is not draft else (draft,)
        _append_indexer_sidecar_mappings(
            per_pool, info_sources, page_num=page_num, page_size=page_size
        )
        return per_pool

    target_swa = (
        target.layer_router.view(IdSpaceKind.SLIDING_WINDOW)
        if target_has_swa
        else target.swa_kv_pool
    )
    swa_page_num = _leaf_host_pages(target_swa, ratio, page_size)
    if swa_page_num is None:
        return None
    per_pool: list[list[int]] = []
    draft_swa = (
        draft if getattr(draft, "follows_target_swa_ids", False) else draft.swa_kv_pool
    )
    if draft_swa is not None and getattr(draft_swa, "layer_num", 1) > 0:
        lengths = _leaf_mapping_lengths(
            draft_swa, page_num=swa_page_num, page_size=page_size
        )
        if lengths is None:
            return None
        per_pool.append(lengths)
    if not isinstance(draft, DeepSeekV4TokenToKVPool) and router.routes_to(
        IdSpaceKind.FULL
    ):
        draft_full = router.view(IdSpaceKind.FULL)
        if getattr(draft_full, "layer_num", 1) > 0:
            target_full = (
                target.layer_router.view(IdSpaceKind.FULL) if target_has_swa else target
            )
            full_page_num = _leaf_host_pages(target_full, ratio, page_size)
            if full_page_num is None:
                return None
            lengths = _leaf_mapping_lengths(
                draft_full,
                page_num=full_page_num,
                page_size=page_size,
            )
            if lengths is None:
                return None
            per_pool.append(lengths)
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


def _kv_dcp_span(pool) -> int:
    """Logical-to-physical row stride under DCP (1 when replicated or off)."""
    inner = pool.layer_router.wrapped_view()
    target = inner if inner is not None else pool
    return max(1, int(getattr(target, "_write_loc_dcp_span", 1)))


def _cpu_retraction_max_tokens(req_pool, kv_cache) -> int:
    """Maximum logical token rows backed up for one retracted request."""
    dcp_span = _kv_dcp_span(kv_cache)
    if kv_cache.size > 0:
        if dcp_span > 1:
            return ceil_align(
                min(req_pool.row_width - 1, kv_cache.size * dcp_span),
                kv_cache.page_size * dcp_span,
            )
        return decode_retraction_max_tokens(req_pool, kv_cache)
    if kv_cache.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None:
        swa_view = kv_cache.layer_router.view(IdSpaceKind.SLIDING_WINDOW)
        if swa_view.size > 0:
            return ceil_align(
                min(req_pool.row_width - 1, swa_view.size * dcp_span),
                kv_cache.page_size * dcp_span,
            )
    return 0


def _retained_window_rows(
    max_tokens: int,
    window: int | None,
    page_size: int,
    retirement,
) -> int:
    if window is None or window <= 0 or retirement is None:
        return max_tokens
    kept = max(
        retirement.kept_bound(
            window,
            page_size,
            ahead=retirement.decode_retire_lag,
            checkpoint_interval=0,
        ),
        window_tail_len(
            max_tokens,
            window,
            page_size,
            keep_insert_boundary=True,
        ),
    )
    return min(max_tokens, kept)


def _has_token_rows(buffers, capacity: int) -> bool:
    return isinstance(buffers, (list, tuple)) and all(
        buf is not None and (buf.shape[0] == 0 or buf.shape[0] >= capacity)
        for buf in buffers
    )


def _tensor_row_bytes(buffers, rows: int) -> int:
    if buffers is None or rows <= 0:
        return 0
    if isinstance(buffers, torch.Tensor):
        buffers = (buffers,)
    total = 0
    for buf in buffers:
        if buf is not None and buf.shape[0] > 0:
            total += (buf.nbytes // buf.shape[0]) * min(rows, buf.shape[0])
    return total


def _view_cpu_retraction_bytes(view, logical_tokens: int) -> int:
    capacity = _leaf_capacity_tokens(view)
    if capacity <= 0 or logical_tokens <= 0:
        return 0
    dcp_span = max(1, int(getattr(view, "_write_loc_dcp_span", 1)))
    copy_tokens = min((logical_tokens + dcp_span - 1) // dcp_span, capacity)

    if isinstance(view, DSATokenToKVPool):
        # DSA copies: (1) DCP-sharded KV rows, (2) page-indexed index-K (+ FP4
        # scales) using sharded or replicated rows per dsa_shards_index_k(),
        # (3) per-request compress tail and IndexPoolRing / RequestTailCache.
        kv_bytes = _tensor_row_bytes(view.kv_buffer, copy_tokens)

        idx_span = dcp_span if dsa_shards_index_k() else 1
        idx_tokens = (logical_tokens + idx_span - 1) // idx_span
        idx_pages = ceil_align(idx_tokens, view.page_size) // view.page_size
        index_bytes = _tensor_row_bytes(view.index_k_with_scale_buffer, idx_pages)
        if view.index_k_fp4:
            index_bytes += _tensor_row_bytes(
                view.index_key_cache.scale_buffer, idx_pages
            )

        dsa_request_bytes = 0
        ring = view._indexpool_ring
        if ring is not None:
            if hasattr(ring, "request_row_buf_infos"):
                dsa_request_bytes += sum(ring.request_row_buf_infos()[2])
            else:
                # RequestTailCache.qsa_pending_state_entries() returns
                # (ptrs, lens, item_lens, layer_ids).
                dsa_request_bytes += sum(ring.qsa_pending_state_entries()[2])
        if getattr(view, "kpool_use_compress", False):
            for tail_k, tail_score in zip(
                view._compress_tail_k, view._compress_tail_score
            ):
                if tail_k.shape[0] > 0:
                    dsa_request_bytes += tail_k[0].nbytes + tail_score[0].nbytes
        return kv_bytes + index_bytes + dsa_request_bytes

    if isinstance(view, MHATokenToKVPool) and hasattr(view, "_chunk_copy_npu_to_cpu"):
        # NPUMHATokenToKVPool stores 5D/paged buffers and flattens each layer to
        # (-1, head_num, head_dim) inside get_cpu_copy().
        k_layers = [
            view.k_buffer[i].view(-1, view.head_num, view.head_dim)
            for i in range(view.layer_num)
        ]
        v_layers = [
            view.v_buffer[i].view(-1, view.head_num, view.head_dim)
            for i in range(view.layer_num)
        ]
        return _tensor_row_bytes(k_layers, copy_tokens) + _tensor_row_bytes(
            v_layers, copy_tokens
        )

    if isinstance(view, MLATokenToKVPool) and hasattr(
        view, "_get_kv_cache_layer_buffers"
    ):
        # NPUMLATokenToKVPool / NPUDSATokenToKVPool store paged/5D buffers and
        # copy flattened KV, index-K (+ scales), and optional compress tails.
        kv_rows = (
            logical_tokens if getattr(view, "is_draft_worker", False) else copy_tokens
        )
        total = 0
        for local_layer_id in range(view.layer_num):
            total += _tensor_row_bytes(
                view._get_kv_cache_layer_buffers(local_layer_id), kv_rows
            )
        index_kpool = max(1, int(getattr(view, "index_kpool", 1)))
        idx_logical = ceil_align(logical_tokens, index_kpool) // index_kpool
        idx_rows = (
            (idx_logical + dcp_span - 1) // dcp_span
            if getattr(view, "shard_index_k", False)
            else idx_logical
        )
        for local_layer_id in range(view.layer_num):
            total += _tensor_row_bytes(
                view._get_index_cache_layer_buffers(local_layer_id), idx_rows
            )
        if getattr(view, "kpool_use_compress", False):
            total += sum(
                row.nbytes for row in view._kpool_tail_rows(0) if row is not None
            )
        return total

    if (
        isinstance(view, MHATokenToKVPool)
        and _has_token_rows(getattr(view, "k_buffer", None), capacity)
        and _has_token_rows(getattr(view, "v_buffer", None), capacity)
        and (
            getattr(view, "mxfp8_sf_interleaved", False)
            or getattr(view, "k_scale_buffer", None) is None
            or _has_token_rows(view.k_scale_buffer, capacity)
        )
    ):
        # get_cpu_copy() copies K/V rows and per-token scales, never padding
        # rows or dq_k/dq_v dequantization workspaces.
        token_bytes = _tensor_row_bytes(view.k_buffer, copy_tokens) + _tensor_row_bytes(
            view.v_buffer, copy_tokens
        )
        if getattr(view, "mxfp8_sf_interleaved", False):
            # _read_sf_interleaved() gathers per-token UE8M0 scales out of the
            # page-interleaved [num_pages, head, ...] scale buffers.
            for name in ("k_scale_buffer", "v_scale_buffer"):
                for buf in getattr(view, name, None) or ():
                    if buf is not None and buf.shape[0] > 0:
                        total_tokens = buf.shape[0] * view.page_size
                        token_bytes += (buf.nbytes // total_tokens) * min(
                            copy_tokens, total_tokens
                        )
        else:
            token_bytes += _tensor_row_bytes(
                getattr(view, "k_scale_buffer", None), copy_tokens
            ) + _tensor_row_bytes(getattr(view, "v_scale_buffer", None), copy_tokens)
        return token_bytes

    if isinstance(view, MLATokenToKVPool) and _has_token_rows(
        getattr(view, "kv_buffer", None), capacity
    ):
        return _tensor_row_bytes(view.kv_buffer, copy_tokens)

    bytes_1x = _leaf_bytes(view)
    return _scale_bytes(bytes_1x, capacity, copy_tokens) if bytes_1x > 0 else 0


def _mamba_single_slot_cpu_bytes(state_pool) -> int:
    """Plain host bytes for one state slot copied by ``MambaPool.get_cpu_copy()``."""
    mamba_cache = getattr(state_pool, "mamba_cache", None)
    if mamba_cache is not None:
        total = sum(
            conv.nbytes // conv.shape[1]
            for conv in mamba_cache.conv
            if conv.shape[1] > 0
        )
        temporal = mamba_cache.temporal
        if temporal.shape[1] > 0:
            total += temporal.nbytes // temporal.shape[1]
        for sibling in getattr(state_pool, "_slot_siblings", ()):
            for _, buf, _, _ in sibling.iter_transfer_state_entries():
                if buf.shape[0] > 0:
                    total += buf[0].nbytes
        return total
    state_bytes = _leaf_bytes(state_pool)
    if state_pool.size > 0 and state_bytes > 0:
        return _scale_bytes(state_bytes, state_pool.size, 1)
    return 0


def _pool_cpu_retraction_bytes(
    pool,
    max_tokens: int,
    *,
    tail_bound: bool = False,
    window_length: int | None = None,
    retirement=None,
) -> int:
    router = pool.layer_router
    sub_pools = router.sub_pools()
    views = (
        [(sp, router.view(sp.name)) for sp in sub_pools]
        if not (len(sub_pools) == 1 and router.view(sub_pools[0].name) is pool)
        else [(None, pool)]
    )
    total = 0
    has_swa = False
    for sub_pool, view in views:
        if sub_pool is not None and sub_pool.name == IdSpaceKind.SLIDING_WINDOW:
            has_swa = True
            tokens = (
                _retained_window_rows(
                    max_tokens, window_length, pool.page_size, retirement
                )
                if tail_bound
                else max_tokens
            )
        else:
            tokens = max_tokens
        total += _view_cpu_retraction_bytes(view, tokens)
    if has_swa and max_tokens > 0:
        # SWAKVPool.get_cpu_copy() also keeps bool swa_mask on CPU (1 B/token).
        total += max_tokens
    return total


def _chain_allocator_cpu_retraction_bytes(
    req_pool,
    allocator: ChainAllocator,
    kv_cache,
    *,
    sliding_window_size: int | None = None,
) -> int:
    """Minimum plain host bytes copied by ``ChainAllocator.get_cpu_copy()``."""
    max_tokens = _cpu_retraction_max_tokens(req_pool, kv_cache)
    arena = allocator.arena
    has_windows = bool(allocator.window_allocators)
    tail_bound = (
        has_windows
        and binds_window_tails(kv_cache, allocator)
        and not get_disagg().disaggregation_decode_enable_radix_cache
    )
    windows = allocator._ceiling_windows(sliding_window_size) if tail_bound else {}
    retirement = window_retirement(shares_prefixes=False) if tail_bound else None
    # Synchronized snapshot stores int64 positions.cpu() alongside each copied row.
    pos_bytes_per_row = (
        8
        if torch.device(allocator.device).type != "cuda"
        or not _copies_fixed_shape(allocator)
        else 0
    )

    total = 0
    for band in allocator.members:
        name = band.sub_pool_name
        arena_band = arena.band(name)
        row_bytes = arena_band.entry_bytes + pos_bytes_per_row
        if name == allocator.roles.state:
            if req_pool.holds_state_slots:
                total += row_bytes
            continue
        if name in allocator.roles.requests:
            total += row_bytes
            continue
        band_cap = max(0, arena.num_entries(name) - arena.first_entry(name))
        if band.max_live_tokens is not None:
            band_cap = min(band_cap, band.max_live_tokens)
        if tail_bound and name in allocator.window_allocators:
            rows = _retained_window_rows(
                max_tokens, windows.get(name), band.page_size, retirement
            )
        else:
            rows = max_tokens
        if arena_band.copies_whole_units:
            rows = ceil_align(rows, band.page_size)
        rows = min(rows, band_cap)
        total += rows * row_bytes
    return total


def _static_retained_window_length(allocator, fallback: int | None) -> int | None:
    storage = getattr(allocator, "storage", None) or allocator.__dict__.get(
        "_static_kv_storage"
    )
    if storage is not None:
        retention = getattr(storage, "_window_retention", None)
        if retention:
            return max(retention.values())
        if hasattr(storage, "_retained_lengths"):
            retained = storage._retained_lengths()
            if retained:
                return max(retained.values())
    return fallback


def min_cpu_retraction_bytes(
    req_pool,
    allocator,
    kv_cache,
    *,
    sliding_window_size: int | None = None,
) -> int:
    """Minimum plain host bytes to back up one max-length retracted request.

    Returns 0 for allocators whose retraction path aborts or recomputes/reboots
    rather than taking a CPU KV snapshot (e.g. DeepSeek-V4, HiSparse, or
    non-backed state pools).
    """
    if decode_retraction_strategy(allocator, "cpu_tensor") != "snapshot":
        return 0
    if isinstance(allocator, ChainAllocator):
        return _chain_allocator_cpu_retraction_bytes(
            req_pool,
            allocator,
            kv_cache,
            sliding_window_size=sliding_window_size,
        )
    max_tokens = _cpu_retraction_max_tokens(req_pool, kv_cache)
    has_swa = kv_cache.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None
    tail_bound = (
        has_swa
        and binds_window_tails(kv_cache, allocator)
        and not get_disagg().disaggregation_decode_enable_radix_cache
    )
    window_length = (
        _static_retained_window_length(allocator, sliding_window_size)
        if tail_bound
        else None
    )
    retirement = window_retirement(shares_prefixes=False) if tail_bound else None

    total = _pool_cpu_retraction_bytes(
        kv_cache,
        max_tokens,
        tail_bound=tail_bound,
        window_length=window_length,
        retirement=retirement,
    )
    if req_pool.holds_state_slots:
        total += _mamba_single_slot_cpu_bytes(allocator.state.pool)
    for draft_pool, owns_state in zip(
        allocator.cpu_retraction_draft_pools,
        allocator.cpu_retraction_draft_owns_state,
        strict=True,
    ):
        draft_tail_bound = (
            tail_bound
            and draft_pool.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None
            and not getattr(draft_pool, "swa_uses_full_indices", False)
        )
        total += _pool_cpu_retraction_bytes(
            draft_pool,
            max_tokens,
            tail_bound=draft_tail_bound,
            window_length=window_length if draft_tail_bound else None,
            retirement=retirement if draft_tail_bound else None,
        )
        if owns_state:
            total += _mamba_single_slot_cpu_bytes(draft_pool.mamba_pool)
    return total


def _min_launch_rank_float(value: float) -> float:
    """Minimum ``value`` across all launch ranks (identity for a single rank)."""
    if get_parallel().launch_world_size == 1 or get_exec().moe.is_ep_offset_joiner:
        return value
    reduced = torch.tensor([value], dtype=torch.float64)
    torch.distributed.all_reduce(
        reduced,
        op=torch.distributed.ReduceOp.MIN,
        group=get_parallel().world_group.cpu_group,
    )
    return reduced.item()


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
    if not budget_readable or budget <= 0 or not supports_host_pool:
        local_ratio = 0.0
    else:
        device_bytes = _pool_bytes(kv_cache)
        local_ratio = (
            min(
                requested_ratio,
                budget * (1 - _ALLOCATION_SLACK_FRACTION) / device_bytes,
            )
            if device_bytes > 0
            else 0.0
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

    agreed_support, agreed_cpu, agreed_readable = all_reduce_launch_ranks(
        [
            int(supports_host_pool),
            int(has_cpu_budget),
            int(budget_readable),
        ],
        op=torch.distributed.ReduceOp.MIN,
    )
    if agreed_support and agreed_readable:
        # Agree on the shared MIN ratio first so a rank with slightly more
        # budget does not reject host_pool on its higher local rounded page
        # count when the agreed MIN ratio fits on every rank.
        agreed_ratio = _min_launch_rank_float(local_ratio)
        per_pool_mappings = (
            _projected_pool_mappings(kv_cache, agreed_ratio, page_size)
            if agreed_ratio > 0
            else None
        )
        local_host_pool_fits = _projected_hicache_fits(
            per_pool_mappings,
            plain_budget=plain_budget,
            hugetlb_budget=hugetlb_budget,
            fraction=fraction,
            allocator=allocator,
            device=kvcache_device,
        )
        (agreed_host_pool,) = all_reduce_launch_ranks(
            [int(local_host_pool_fits)],
            op=torch.distributed.ReduceOp.MIN,
        )
    else:
        agreed_host_pool = 0
    return (
        bool(agreed_support),
        bool(agreed_host_pool),
        bool(agreed_cpu),
        bool(agreed_readable),
    )


def recheck_auto_cpu_retraction_budget(
    req_pool,
    allocator,
    kv_cache,
    *,
    sliding_window_size: int | None = None,
) -> str:
    """Re-verify cpu_tensor plain-RAM headroom once draft pools and window
    retentions are bound.

    If draft KV/state pools, widened window retentions, or host-memory pressure
    since initial backend resolution leave insufficient plain RAM for one
    max-length retraction snapshot on any launch rank, degrade uniformly to
    ``none``.
    """
    min_bytes = min_cpu_retraction_bytes(
        req_pool,
        allocator,
        kv_cache,
        sliding_window_size=sliding_window_size,
    )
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
