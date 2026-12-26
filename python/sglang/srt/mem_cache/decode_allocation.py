"""Back the destination of a decode-side KV transfer."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, Optional

import torch

from sglang.srt.mem_cache.allocator.swa import is_swa_req_ring
from sglang.srt.mem_cache.base_prefix_cache import window_sub_pool_of
from sglang.srt.mem_cache.capacity import shares_memory
from sglang.srt.mem_cache.common import RetractionBackup, page_align_floor
from sglang.srt.mem_cache.decode_prealloc import DecodePreallocator, pre_alloc_fill_len
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv_cache_builder import decode_retraction_max_tokens
from sglang.srt.runtime_context import get_disagg
from sglang.srt.utils import ceil_align
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.kv.storage import KVStorage
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage

logger = logging.getLogger(__name__)


def allocate_decode_receive(
    memory: DecodePreallocator,
    req: Req,
    *,
    prefix_indices: Optional[torch.Tensor],
    prefix_len: int,
    total_prefix_len: int,
) -> torch.Tensor:
    """Charge from resident L1 but leave the restore span for loadback.
    Return peer destinations, which can differ from the logical KV row.
    """
    req_pool_indices = memory.storage().acquire([req])
    assert req_pool_indices is not None, (
        "req_pool_indices is full! There is a bug in memory estimation."
    )

    fill_len = pre_alloc_fill_len(req)
    req.kv.commit_prealloc(fill_len)

    if prefix_len > 0:
        memory.requests.write(
            (req.kv.req_pool_idx, slice(0, prefix_len)), prefix_indices
        )

    # TODO(retraction): when retraction is implemented with radix cache
    # awareness, a retracted request should re-match the tree here
    # instead of re-allocating from scratch. See move_resumed.
    delta_len = fill_len - total_prefix_len
    required_alloc_tokens = memory.alloc_tokens(
        fill_len=fill_len, prefix_len=prefix_len
    )

    allocator = memory.allocator
    uses_swa_tail = memory.bind_window_tails
    window_tails = memory.window_tails(fill_len)
    swa_pages_charged = (
        uses_swa_tail and not is_swa_req_ring(allocator) and memory.hisparse is None
    )
    shared = shares_memory(allocator)
    # Admission includes evictable pages; allocation needs free pages.
    # Every admission path has already reclaimed what it credited, so this
    # is a safety net for a shortfall that appeared since, e.g. state taken
    # from a shared memory. Each path reclaims and logs at most once here.
    if get_disagg().disaggregation_decode_enable_radix_cache:
        if swa_pages_charged or shared:
            # Reclaims the take's whole demand: the window, then the full side.
            reclaim_error = memory.reclaim(
                memory.demand(
                    req,
                    ceil_align(required_alloc_tokens, allocator.page_size),
                    reserved=False,
                ),
                req.rid,
            )
            if reclaim_error is not None:
                logger.warning("%s", reclaim_error)
        elif memory.full_available() < required_alloc_tokens:
            result = memory.tree_cache.evict_for_alloc(
                KVDemand(full_tokens=required_alloc_tokens)
            )
            if memory.full_available() < required_alloc_tokens:
                logger.warning(
                    f"Eviction insufficient: needed {required_alloc_tokens} tokens, "
                    f"available {memory.full_available()} "
                    f"after evicting {result.num_tokens_evicted} tokens. "
                    f"evictable_size={memory.full_evictable()}, "
                    f"protected_size={memory.full_protected()}, "
                    f"fill_len={fill_len}, prefix_len={prefix_len}, "
                    f"total_prefix_len={total_prefix_len}, delta_len={delta_len}, "
                    f"page_size={allocator.page_size}, "
                    f"req={req.rid}"
                )

    if memory.hisparse is not None:
        # HiSparse is incompatible with decode-side L1 radix cache. Keep
        # this path on the upstream full-allocation semantics.
        assert prefix_len == 0

        # Direct-to-host path: only allocate logical indices (no hisparse
        # device indices) and allocate host indices for RDMA destination.
        coordinator = memory.hisparse
        kv_loc = alloc_for_decode_prealloc_hisparse(
            allocator,
            req=req,
            fill_len=fill_len,
            uses_swa_tail=uses_swa_tail,
            # HiSparse pools keep one window.
            swa_tail_len=next(iter(window_tails.values()), fill_len),
        )
        # Allocate host indices for the RDMA transfer target.
        host_indices = coordinator.mem_pool_host.alloc_paged_token_slots(
            coordinator.req_to_host_pool,
            coordinator.req_to_host_pool_allocated_len,
            req.kv.req_pool_idx,
            0,
            coordinator.host_token_len(fill_len),
        )
    else:
        kv_loc = alloc_for_decode_prealloc(
            memory.storage(),
            allocator,
            tree_cache=memory.tree_cache,
            req=req,
            fill_len=fill_len,
            delta_len=delta_len,
            prefix_len=prefix_len,
            total_prefix_len=total_prefix_len,
            prefix_indices=prefix_indices,
            uses_swa_tail=uses_swa_tail,
            window_tails=window_tails,
            req_to_token_pool=memory.requests,
        )
    assert kv_loc is not None, (
        f"KV cache is full! Bug in memory estimation. "
        f"available={memory.full_available()}, "
        f"evictable={memory.full_evictable()}, "
        f"protected={memory.full_protected()}, "
        f"required_alloc={required_alloc_tokens}, delta={delta_len}, "
        f"fill={fill_len}, prefix={prefix_len}, total_prefix={total_prefix_len}, "
        f"window_available={memory.window_available_sizes() if swa_pages_charged else -1}, "
        f"window_evictable={memory.window_evictable_sizes() if swa_pages_charged else -1}, "
        f"window_tails={window_tails}, "
        f"page_size={allocator.page_size}, "
        f"req={req.rid}"
    )

    memory.requests.write(
        (
            req.kv.req_pool_idx,
            slice(total_prefix_len, total_prefix_len + len(kv_loc)),
        ),
        kv_loc,
    )

    return host_indices if memory.hisparse is not None else kv_loc


def alloc_for_decode_prealloc_hisparse(
    allocator: BaseTokenToKVPoolAllocator,
    *,
    req: Req,
    fill_len: int,
    uses_swa_tail: bool,
    swa_tail_len: int,
) -> torch.Tensor:
    req.kv.allocate_prealloc(fill_len)
    device = allocator.device
    prefix_lens = async_h2d([0], dtype=torch.int64, device=device)
    prefix_lens_cpu = torch.tensor([0], dtype=torch.int64)
    seq_lens = async_h2d([fill_len], dtype=torch.int64, device=device)
    seq_lens_cpu = torch.tensor([fill_len], dtype=torch.int64)
    last_loc = async_h2d([-1], dtype=torch.int64, device=device)
    if uses_swa_tail:
        kv_loc = allocator.alloc_extend_swa_tail(
            prefix_lens=prefix_lens,
            prefix_lens_cpu=prefix_lens_cpu,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            last_loc=last_loc,
            extend_num_tokens=fill_len,
            swa_tail_len=swa_tail_len,
        )
        swa_evicted_seqlen = fill_len - swa_tail_len
        assert swa_evicted_seqlen >= 0 and swa_evicted_seqlen % allocator.page_size == 0
        req.kv.set_evicted_seqlen(window_sub_pool_of(allocator), swa_evicted_seqlen)
    else:
        kv_loc = allocator.alloc_logical_only(
            prefix_lens=prefix_lens,
            prefix_lens_cpu=prefix_lens_cpu,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            last_loc=last_loc,
            extend_num_tokens=fill_len,
        )
    return kv_loc


def _evicted_by_caller(num_tokens: int) -> None:
    """Admission and the post-acquire capacity check already made room."""


def alloc_for_decode_prealloc(
    storage: KVStorage | StaticKVStorage,
    allocator: BaseTokenToKVPoolAllocator,
    *,
    req: Req,
    fill_len: int,
    delta_len: int,
    prefix_len: int,
    total_prefix_len: int,
    prefix_indices: Optional[torch.Tensor],
    uses_swa_tail: bool,
    window_tails: Dict[str, int],
    req_to_token_pool: Optional[ReqToTokenPool] = None,
    tree_cache=None,
) -> torch.Tensor:
    """``window_tails`` maps each window pool to its live tail, the only part of
    the new pages it binds with ``uses_swa_tail``; ``tree_cache`` is the step's."""
    req.kv.allocate_prealloc(fill_len)
    if allocator.page_size == 1:
        return storage.take_tokens(
            delta_len, make_room=_evicted_by_caller, receive=True
        )
    device = allocator.device
    last_loc = (
        prefix_indices[-1:].to(dtype=torch.int64, device=device)
        if prefix_len > 0
        else async_h2d([-1], dtype=torch.int64, device=device)
    )
    if hasattr(allocator, "c128_attn_allocator"):
        # NPU DeepSeek-V4 pre-allocates its c4/c128 pages with the tokens.
        return _alloc_for_decode_prealloc_dsv4(
            allocator,
            req=req,
            fill_len=fill_len,
            delta_len=delta_len,
            total_prefix_len=total_prefix_len,
            last_loc=last_loc,
            uses_swa_tail=uses_swa_tail,
            # The NPU pool keeps one window.
            swa_tail_len=next(iter(window_tails.values()), fill_len),
            req_to_token_pool=req_to_token_pool,
        )
    kv_loc = storage.take_extend(
        rows=None,
        prefix_lens=async_h2d([total_prefix_len], dtype=torch.int64, device=device),
        prefix_lens_cpu=torch.tensor([total_prefix_len], dtype=torch.int64),
        seq_lens=async_h2d([fill_len], dtype=torch.int64, device=device),
        seq_lens_cpu=torch.tensor([fill_len], dtype=torch.int64),
        last_loc=last_loc,
        num_tokens=delta_len,
        make_room=_evicted_by_caller,
        # Full-attention layers reuse prefix KV; window layers allocate only
        # the live tail of their own window.
        window_tails=window_tails if uses_swa_tail else None,
        tree_cache=tree_cache,
        # The rows a peer's KV lands in: the receive writes them first.
        receive=True,
    )
    if uses_swa_tail and kv_loc is not None:
        for name, tail in window_tails.items():
            evicted_seqlen = fill_len - tail
            assert evicted_seqlen >= 0 and evicted_seqlen % allocator.page_size == 0
            req.kv.set_evicted_seqlen(name, evicted_seqlen)
    return kv_loc


def _alloc_for_decode_prealloc_dsv4(
    allocator: BaseTokenToKVPoolAllocator,
    *,
    req: Req,
    fill_len: int,
    delta_len: int,
    total_prefix_len: int,
    last_loc: torch.Tensor,
    uses_swa_tail: bool,
    swa_tail_len: int,
    req_to_token_pool: Optional[ReqToTokenPool],
) -> torch.Tensor:
    assert req_to_token_pool is not None
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
        dsv4_prealloc_kwargs,
        dsv4_unwrap_prealloc,
    )

    device = allocator.device
    extra_kwargs = dsv4_prealloc_kwargs(
        allocator,
        req,
        fill_len,
        req_to_token_pool,
        device=device,
    )
    if uses_swa_tail:
        kv_loc = allocator.alloc_extend_swa_tail(
            prefix_lens=async_h2d([total_prefix_len], dtype=torch.int64, device=device),
            prefix_lens_cpu=torch.tensor([total_prefix_len], dtype=torch.int64),
            seq_lens=async_h2d([fill_len], dtype=torch.int64, device=device),
            seq_lens_cpu=torch.tensor([fill_len], dtype=torch.int64),
            last_loc=last_loc,
            extend_num_tokens=delta_len,
            swa_tail_len=swa_tail_len,
            **extra_kwargs,
        )
        swa_evicted_seqlen = fill_len - swa_tail_len
        assert swa_evicted_seqlen >= 0 and swa_evicted_seqlen % allocator.page_size == 0
        req.kv.set_evicted_seqlen(window_sub_pool_of(allocator), swa_evicted_seqlen)
    else:
        kv_loc = allocator.alloc_extend(
            prefix_lens=async_h2d([total_prefix_len], dtype=torch.int64, device=device),
            prefix_lens_cpu=torch.tensor([total_prefix_len], dtype=torch.int64),
            seq_lens=async_h2d([fill_len], dtype=torch.int64, device=device),
            seq_lens_cpu=torch.tensor([fill_len], dtype=torch.int64),
            last_loc=last_loc,
            extend_num_tokens=delta_len,
            **extra_kwargs,
        )
    return dsv4_unwrap_prealloc(
        kv_loc, req_to_token_pool, req, total_prefix_len, fill_len
    )


def host_receive_reserve(
    requests,
    device_pool,
    host_pool,
    page_size: int,
    *,
    window: Optional[int] = None,
    name=None,
) -> int:
    """Leave enough host space for one full retraction alongside a receive."""
    reserved = decode_retraction_max_tokens(requests, device_pool)
    if window is not None:
        reserved = min(reserved, ceil_align(window + page_size - 1, page_size))
    if host_pool.logical_size < reserved + page_size:
        label = "Host pool" if window is None else f"Window host pool {name!r}"
        raise ValueError(
            f"{label} must hold a retraction and a receive page; "
            "increase --hicache-size or --hicache-ratio"
        )
    return reserved


def allocate_host_receive(
    *, tree_cache, full_pool, full_reserve: int, window_entries, seq_len: int
) -> Optional[RetractionBackup]:
    """Allocate a full host destination and its windows in wire order.
    Sidecars alias these allocations and always follow the window transfers.
    """
    page_size = full_pool.page_size
    num_tokens = ceil_align(seq_len, page_size)
    required_tokens = num_tokens + full_reserve
    # Each window receives the tail its own length keeps, as its prefill
    # sends it: the transfer pairs pages by position.
    window_num_tokens = {
        name: num_tokens - page_align_floor(max(0, seq_len - window), page_size)
        for name, _, _, window in window_entries
    }
    shared_requests = _shared_receive_requests(
        full_pool, full_reserve, window_entries, num_tokens, window_num_tokens
    )
    if not tree_cache.disable:
        evict_tokens = required_tokens - full_pool.available_size()
        if shared_requests is not None:
            # Windows draw on the same free bytes as full KV.
            evict_tokens = max(
                evict_tokens,
                full_pool.shared_allocation_domain.tokens_to_free(
                    full_pool.pool_label, [*shared_requests[0], *shared_requests[1]]
                ),
            )
        if evict_tokens > 0:
            tree_cache.evict_host(evict_tokens)
    if full_pool.available_size() < required_tokens:
        return None
    for name, host_pool, reserved, _ in window_entries:
        required = window_num_tokens[name] + reserved
        if host_pool.available_size() < required:
            entry = tree_cache.host_pool_group.get_entry(name)
            if entry.host_evict_fn is not None:
                entry.host_evict_fn(required - host_pool.available_size())
        if host_pool.available_size() < required:
            return None
    if (
        shared_requests is not None
        and not full_pool.shared_allocation_domain.can_fit_many_then(*shared_requests)
    ):
        return None
    host_indices = full_pool.alloc(num_tokens)
    if host_indices is None:
        return None
    indices_by_pool = {PoolName.KV: host_indices}
    transfers = []
    for name, host_pool, _, _ in window_entries:
        window_host_indices = host_pool.alloc(window_num_tokens[name])
        if window_host_indices is None:
            full_pool.free(host_indices)
            for transfer in transfers:
                tree_cache.host_pool_group.free(
                    transfer.host_indices, pool=transfer.name
                )
            return None
        indices_by_pool[name] = window_host_indices
        transfers.append(PoolTransfer(name=name, host_indices=window_host_indices))
    return RetractionBackup(
        host_indices=host_indices,
        pool_transfers=transfers
        + [
            PoolTransfer(
                name=spec.pool_name,
                host_indices=indices_by_pool[spec.indices_from_pool],
                indices_from_pool=spec.indices_from_pool,
                hit_policy=spec.hit_policy,
            )
            for spec in tree_cache.sidecar_pool_specs
            if num_tokens
        ]
        or None,
    )


def _shared_receive_requests(
    full_pool,
    full_reserve: int,
    window_entries,
    num_tokens: int,
    window_num_tokens: Dict[str, int],
) -> Optional[tuple[list[tuple[str, int]], list[tuple[str, int]]]]:
    """The receive and the retraction reserves it must keep, per shared pool.

    Per-pool checks can count the same free bytes twice. In a shared
    allocation, price the entire receive followed by every reserve.
    None when the full pool does not share its allocation.
    """
    domain = full_pool.shared_allocation_domain
    if domain is None:
        return None
    receive = [(full_pool.pool_label, num_tokens)]
    reserve = [(full_pool.pool_label, full_reserve)]
    for name, host_pool, reserved, _ in window_entries:
        if host_pool.shared_allocation_domain is domain:
            receive.append((host_pool.pool_label, window_num_tokens[name]))
            reserve.append((host_pool.pool_label, reserved))
    return receive, reserve
