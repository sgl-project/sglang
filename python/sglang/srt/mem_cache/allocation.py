from __future__ import annotations

import logging
from collections import defaultdict
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.memory.allocator import append_in_page, batch_scan_width
from sglang.kernels.ops.memory.common import (
    get_last_loc_triton,
    get_last_loc_triton_safe,
    get_last_loc_triton_safe_i32,
    write_req_to_token_pool_triton,
)
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
    maybe_write_dsv4_decode,
    maybe_write_dsv4_extend,
)
from sglang.srt.hardware_backend.npu.ring_swa import extend_locs as ring_extend_locs
from sglang.srt.hardware_backend.npu.ring_swa import (
    ring_regions_of,
    ring_write_slots,
)
from sglang.srt.layers.cp.base import get_cp_strategy, is_cp_sharded_padded
from sglang.srt.layers.cp.utils import (
    _ceil_group_count,
    from_cp_sharded_expanded_indices,
    get_cp_sharded_padded_allocation_lengths,
    get_cp_sharded_padded_allocation_size,
    get_cp_sharded_padded_cache_transfer_indices,
)
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.capacity import capacity_decision
from sglang.srt.mem_cache.common import (
    available_and_evictable_str,
    evict_from_tree_cache,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.requests import RequestTable
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import (
    attention_backends,
    get_parallel,
    get_schedule,
)
from sglang.srt.utils import (
    is_cpu,
    is_cuda,
    is_hip,
    is_npu,
    is_xpu,
    support_triton,
)
from sglang.srt.utils.device import is_pin_memory_available

_is_hip = is_hip()
_is_npu = is_npu()
_is_cuda = is_cuda()
_is_xpu = is_xpu()
_is_cpu = is_cpu()

if _is_cpu:
    from sgl_kernel import assign_req_to_token_pool_cpu

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.kv.state_storage import StateStorage
    from sglang.srt.mem_cache.kv.storage import KVStorage
    from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage

logger = logging.getLogger(__name__)

_EMPTY_PREFIX = torch.empty((0,), dtype=torch.int64)
# Held prefixes up to this many read their tails one by one; above it they are
# read in one batched gather, which costs a pinned host tensor and an H2D copy.
_HELD_LAST_LOC_MAX_PER_ROW = 4


def write_cache_indices(
    out_cache_loc: torch.Tensor,
    req_pool_indices_tensor: torch.Tensor,
    req_pool_indices_cpu: torch.Tensor,
    prefix_lens_tensor: torch.Tensor,
    prefix_lens_cpu: torch.Tensor,
    seq_lens_tensor: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    extend_lens_tensor: torch.Tensor,
    extend_lens_cpu: torch.Tensor,
    prefix_tensors: list[torch.Tensor],
    req_to_token_pool: ReqToTokenPool,
    prefix_in_place: list[bool],
):
    # Both paths run one step per request in req_pool_indices; a short list
    # would have the kernel read past the pointer buffer.
    num_reqs = req_pool_indices_cpu.shape[0]
    if not len(prefix_tensors) == len(prefix_in_place) == num_reqs:
        raise ValueError(
            f"write_cache_indices: {len(prefix_tensors)=} and "
            f"{len(prefix_in_place)=} must both equal the {num_reqs} requests"
        )
    # This writer's one caller is `alloc_for_extend`, so the prefill half
    # decides; the fallback below pays several `.item()` syncs per request.
    prefill_backend, _ = attention_backends()
    if support_triton(prefill_backend):
        pointers = []
        for t, in_place in zip(prefix_tensors, prefix_in_place):
            if in_place:
                # The row already holds this prefix; a null pointer skips it.
                pointers.append(0)
                continue
            # The kernel loads a prefix it copies through an int64 pointer.
            if t.dtype != torch.int64:
                raise TypeError(
                    f"write_cache_indices: a prefix to copy must be int64, got {t.dtype}"
                )
            pointers.append(t.data_ptr())
        prefix_pointers = torch.tensor(
            pointers,
            dtype=torch.uint64,
            pin_memory=is_pin_memory_available(req_to_token_pool.device),
        ).to(req_to_token_pool.device, non_blocking=True)
        # TODO: some tensors can be reused for ForwardBatchInfo (e.g., extend_lens, cumsum_start)
        write_req_to_token_pool_triton[(req_pool_indices_tensor.shape[0],)](
            req_to_token_pool.req_to_token,
            req_pool_indices_tensor,
            prefix_pointers,
            prefix_lens_tensor,
            seq_lens_tensor,
            extend_lens_tensor,
            out_cache_loc,
            req_to_token_pool.req_to_token.shape[1],
        )
    else:
        pt = 0
        for i in range(req_pool_indices_cpu.shape[0]):
            req_idx = req_pool_indices_cpu[i].item()
            prefix_len = prefix_lens_cpu[i].item()
            seq_len = seq_lens_cpu[i].item()
            extend_len = extend_lens_cpu[i].item()

            if not prefix_in_place[i]:
                req_to_token_pool.write(
                    (req_idx, slice(0, prefix_len)),
                    prefix_tensors[i],
                )
            req_to_token_pool.write(
                (req_idx, slice(prefix_len, seq_len)),
                out_cache_loc[pt : pt + extend_len],
            )
            pt += extend_len


def last_loc_uses_triton_dispatch() -> bool:
    """Whether the last_loc computation may be done with a Triton kernel.

    The `ascend` and `torch_native` backends have no Triton runtime, so both
    last_loc call sites -- `get_last_loc` (extend) and the paged branch of
    `alloc_for_decode` -- must stay in torch for them. Shared rather than
    duplicated so the two cannot drift apart on backend support.

    Note this is deliberately *not* `support_triton()`: that helper excludes
    `intel_amx` but not `ascend`, which is the backend that matters here.
    """
    prefill_backend, decode_backend = attention_backends()
    return prefill_backend not in ("ascend", "torch_native") and decode_backend not in (
        "ascend",
        "torch_native",
    )


def get_last_loc(
    req_to_token: torch.Tensor,
    req_pool_indices_tensor: torch.Tensor,
    prefix_lens_tensor: torch.Tensor,
) -> torch.Tensor:
    if req_to_token.device.type == "cpu":
        return get_last_loc_torch(
            req_to_token, req_pool_indices_tensor, prefix_lens_tensor
        )

    uses_triton_dispatch = last_loc_uses_triton_dispatch()

    if (_is_hip or _is_npu) and uses_triton_dispatch:
        # HIP and NPU DSV4: the legacy get_last_loc_triton kernel emits a
        # mixed-width int32->int64 store that Triton mis-compiles on HIP,
        # producing out-of-range last_loc values under EAGLE +
        # page_size>1 (e.g. with aiter unified attention or the triton
        # attention backend), and can fault in the equivalent NPU DSV4
        # allocation path. Route those paths through the variant whose
        # in-kernel result remains int32 and is promoted only after launch.
        # Other hardware/backends keep the original dispatcher below.
        return get_last_loc_triton_safe(
            req_to_token, req_pool_indices_tensor, prefix_lens_tensor
        )

    if uses_triton_dispatch:
        impl = get_last_loc_triton
    else:
        impl = get_last_loc_torch

    return impl(req_to_token, req_pool_indices_tensor, prefix_lens_tensor)


def get_last_loc_torch(
    req_to_token: torch.Tensor,
    req_pool_indices_tensor: torch.Tensor,
    prefix_lens_tensor: torch.Tensor,
) -> torch.Tensor:
    return torch.where(
        prefix_lens_tensor > 0,
        req_to_token[req_pool_indices_tensor, prefix_lens_tensor - 1],
        torch.full_like(prefix_lens_tensor, -1),
    )


def _storage(tree_cache: BasePrefixCache) -> KVStorage | StaticKVStorage:
    """The storage the tree's pools present to a request's lifecycle."""
    return kv_storage_of(
        tree_cache.req_to_token_pool, tree_cache.token_to_kv_pool_allocator
    )


def retire_window(
    req: Req, frontier: int, tree_cache: BasePrefixCache, *, eviction_interval: int = 1
) -> None:
    """Retire the window rows of a running request behind ``frontier``,
    keeping what the prefix tree still needs of the window."""
    storage = _storage(tree_cache)
    for sub_pool, window, floor in tree_cache.window_retention(req):
        storage.advance(
            req,
            frontier,
            window=window,
            retain_floor=floor,
            shares_prefixes=tree_cache.supports_prefix_sharing(),
            eviction_interval=eviction_interval,
            window_sub_pool=sub_pool,
            reprefill_tail_tokens=tree_cache.window_reprefill_tail_tokens(req),
        )


def _room_in(tree_cache: BasePrefixCache):
    """Evict from the tree until a take of ``num_tokens`` can be served."""
    return lambda num_tokens: evict_from_tree_cache(tree_cache, num_tokens)


def alloc_token_slots(
    tree_cache: BasePrefixCache,
    num_tokens: int,
):
    out_cache_loc = _storage(tree_cache).take_tokens(
        num_tokens, make_room=_room_in(tree_cache)
    )

    if out_cache_loc is None:
        error_msg = (
            f"Out of memory. Try to lower your batch size.\n"
            f"Try to allocate {num_tokens} tokens.\n"
            f"{available_and_evictable_str(tree_cache)}"
        )
        logger.error(error_msg)
        if tree_cache is not None:
            tree_cache.pretty_print()
        raise RuntimeError(error_msg)

    return out_cache_loc


def alloc_paged_token_slots_extend(
    tree_cache: BasePrefixCache,
    prefix_lens: torch.Tensor,
    prefix_lens_cpu: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    last_loc: torch.Tensor,
    extend_num_tokens: int,
    req_pool_indices: Optional[torch.Tensor] = None,
    batch=None,
):
    out_cache_loc = _storage(tree_cache).take_extend(
        rows=req_pool_indices,
        prefix_lens=prefix_lens,
        prefix_lens_cpu=prefix_lens_cpu,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens_cpu,
        last_loc=last_loc,
        num_tokens=extend_num_tokens,
        make_room=_room_in(tree_cache),
        tree_cache=tree_cache,
        batch=batch,
    )

    if out_cache_loc is None:
        error_msg = (
            f"Prefill out of memory. Try to lower your batch size.\n"
            f"Try to allocate {extend_num_tokens} tokens.\n"
            f"{available_and_evictable_str(tree_cache)}"
        )
        logger.error(error_msg)
        if tree_cache is not None:
            tree_cache.pretty_print()
        raise RuntimeError(error_msg)

    return out_cache_loc


@capacity_decision
def ensure_mamba_capacity(
    req_to_token_pool: ReqToTokenPool,
    state: Optional[StateStorage],
    reqs: list[Req],
    tree_cache: BasePrefixCache | None,
) -> bool:
    """Reclaim the Mamba slots needed before binding any request rows."""
    if not req_to_token_pool.holds_state_slots:
        return True

    needed = sum(state.pending_request_slots(req_to_token_pool, req) for req in reqs)
    supports_mamba = tree_cache is not None and tree_cache.supports_mamba()
    if req_to_token_pool.binds_row_units and supports_mamba:
        # The rows these requests bind take request units from the same bytes,
        # before the state slots: reclaim for both at once.
        rows = sum(req.kv.req_pool_idx is None for req in reqs)
        chain = tree_cache.token_to_kv_pool_allocator
        demand = KVDemand(state_slots=needed, request_rows=rows).completed(
            chain.window_pool_names()
        )
        if chain.ensure_capacity(demand):
            return True
        tree_cache.evict_for_alloc(demand)
        return chain.ensure_capacity(demand)

    # Byte-coordinated for the shared allocator; plain free slots otherwise.
    allocator = state.slots
    tree_holds_mamba = supports_mamba and not tree_cache.request_mamba_only
    if allocator.slots_fit(needed):
        return True
    if tree_holds_mamba:
        tree_cache.evict_for_alloc(KVDemand(state_slots=needed))
    return allocator.slots_fit(needed)


@capacity_decision
def alloc_tracking_slots(
    storage: KVStorage | StaticKVStorage,
    state: StateStorage,
    candidates: list[tuple[Req, int]],
    tree_cache: BasePrefixCache | None,
) -> list[bool]:
    """Give each (req, position) candidate a lazy tracking slot; one bool each.

    A shortfall evicts cached states from the tree once; a candidate that still
    gets no slot is False, and its boundary writes no snapshot.
    """
    short = bool(candidates) and (
        envs.SGLANG_TEST_MAMBA_LAZY_POOL_FULL.get()
        or not state.slots.slots_fit(len(candidates))
    )
    if short and tree_cache is not None and tree_cache.supports_mamba():
        # A demand is what the allocation takes in all, not its shortfall:
        # the cache reclaims what is missing of it.
        tree_cache.evict_for_alloc(KVDemand(state_slots=len(candidates)))
    return [storage.take_tracking_slot(req, pos) for req, pos in candidates]


def alloc_req_slots(
    storage: KVStorage | StaticKVStorage,
    state: Optional[StateStorage],
    reqs: list[Req],
    tree_cache: BasePrefixCache | None,
) -> list[int]:
    """Allocate request slots from the pool.

    Fail-loud: raises ``RuntimeError`` if the pool can't satisfy the batch. An
    alloc failure here means the admission budget (``PrefillAdder``) was wrong
    and should surface rather than be masked.
    """
    num_reqs = len(reqs)
    # Keep combined serving's existing behavior: try cache eviction, then let
    # the pool allocate. A failed precheck need not mean allocation will fail.
    ensure_mamba_capacity(storage.requests, state, reqs, tree_cache)
    req_pool_indices = storage.acquire(reqs)
    if req_pool_indices is None:
        raise RuntimeError(
            "alloc_req_slots runs out of memory. "
            "Please set a smaller number for `--max-running-requests`. "
            f"{storage.requests.available_size()=}, {num_reqs=}, "
        )
    return req_pool_indices


def _alloc_page_size(batch: ScheduleBatch) -> int:
    # DCP swaps in an allocator whose page_size is the configured page_size *
    # dcp_size, so it can be > 1 even when tree_cache.page_size is 1; branch on
    # the real allocator's page_size there. Elsewhere the two are equal --
    # including under KV sharding, which widens the index space but keeps the
    # allocator page at the physical page.
    if (_is_hip or _is_cuda or _is_xpu or _is_npu) and get_parallel().dcp_enabled:
        return batch.tree_cache.token_to_kv_pool_allocator.page_size
    return batch.tree_cache.page_size


def _prefix_kv_indices(batch: ScheduleBatch, req: Req) -> tuple[torch.Tensor, bool]:
    """Return ``(indices, in_place)`` for req's prefix.

    A request holding its row (a later chunk, a borrowed session record)
    already has its prefix there: ``in_place`` is True and ``indices`` is a view
    of the row (req_to_token's int32), which the writer skips, instead of an
    O(prefix) copy per step. A new request reads its match off the tree as int64
    (``in_place`` False), which the writer copies into the row.

    The view stays valid until ``write_cache_indices``: nothing in
    ``alloc_for_extend`` writes ``[row, :prefix_len]`` of a held row (row
    allocation skips held rows, eviction frees tree slots, not request rows,
    and SWA eviction runs before this call).
    """
    if req.kv.holds_kv:
        row = batch.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        return row[: req.prefix_len], True
    if req.prefix_len == 0:
        return _EMPTY_PREFIX, False
    return batch.tree_cache.prefix_device_indices(req), False


def _prefix_last_locs(
    batch: ScheduleBatch,
    prefix_tensors: list[torch.Tensor],
    prefix_in_place: list[bool],
) -> list[torch.Tensor]:
    """Each request's last prefix KV index as a 1-element int64 tensor, -1 if
    it has no prefix. In-place prefixes (int32 views of held rows) are promoted
    to int64, the dtype their copies had: per row for a few held rows, in one
    gather above ``_HELD_LAST_LOC_MAX_PER_ROW``."""
    device = batch.device
    held = [
        i
        for i, (t, in_place) in enumerate(zip(prefix_tensors, prefix_in_place))
        if in_place and len(t) > 0
    ]
    held_last = {}
    if len(held) > _HELD_LAST_LOC_MAX_PER_ROW:
        rows_cols = torch.tensor(
            [
                [batch.reqs[i].kv.req_pool_idx for i in held],
                [len(prefix_tensors[i]) - 1 for i in held],
            ],
            dtype=torch.int64,
            pin_memory=is_pin_memory_available(device),
        ).to(device, non_blocking=True)
        req_to_token = batch.req_to_token_pool.req_to_token
        gathered = req_to_token[rows_cols[0], rows_cols[1]].to(torch.int64)
        held_last = {i: gathered[j : j + 1] for j, i in enumerate(held)}
    no_prefix = None
    last_locs = []
    for i, (t, in_place) in enumerate(zip(prefix_tensors, prefix_in_place)):
        if len(t) == 0:
            if no_prefix is None:
                no_prefix = torch.full((1,), -1, dtype=torch.int64, device=device)
            last_locs.append(no_prefix)
        elif not in_place:
            last_locs.append(t[-1:])
        elif held_last:
            last_locs.append(held_last[i])
        else:
            last_locs.append(t[-1:].to(torch.int64))
    return last_locs


def reuses_block_kv(req: Req) -> bool:
    """Only an incomplete denoising block can reuse the in-place prefix row."""
    return bool(req.dllm_incomplete_ids) and req.kv.holds_kv


def _ring_window(batch: ScheduleBatch) -> Optional[int]:
    """Sliding window when per-request prompt+ring regions are in play."""
    regions = ring_regions_of(batch.token_to_kv_pool_allocator)
    return None if regions is None else regions.window


def _ring_regions(allocator):
    """The pool-wide run allocator, created once by the KV configurator."""
    regions = ring_regions_of(allocator)
    if regions is None:
        raise RuntimeError(
            "ring SWA is enabled but no KV region allocator was installed; "
            "check that --uocr-ring-swa reached the memory pool configurator"
        )
    return regions


def _ring_bases(batch: ScheduleBatch, req_pool_indices) -> torch.Tensor:
    """Region base per request: allocate for a fresh prompt, otherwise reuse."""
    regions = _ring_regions(batch.token_to_kv_pool_allocator)
    if batch.req_to_token_pool is None:
        raise RuntimeError("ring SWA needs the request page table")
    bases = []
    fresh = []
    try:
        for row, req, prefix_len, seq_len in zip(
            req_pool_indices.tolist(),
            batch.reqs,
            batch.prefix_lens,
            batch.seq_lens_cpu.tolist(),
        ):
            prompt_len = len(req.origin_input_ids)
            if prefix_len == 0:
                if seq_len > prompt_len + regions.window:
                    raise RuntimeError(
                        "ring SWA does not support re-prefilling generated tokens"
                    )
                base = regions.alloc(prompt_len)
                if base is None:
                    raise RuntimeError(
                        f"ring SWA out of KV regions: need "
                        f"{regions.pages_for(prompt_len)} pages for a "
                        f"{prompt_len}-token prompt"
                    )
                regions.base_by_row[row] = base
                fresh.append(base)
                bases.append(base)
            else:
                bases.append(int(batch.req_to_token_pool.req_to_token[row, 0]))
    except Exception:
        for base in fresh:
            regions.free_run(base)
        raise
    return torch.tensor(bases, dtype=torch.int64, device=batch.device)


def alloc_for_extend(
    batch: ScheduleBatch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Allocate KV cache for extend batch and write to req_to_token_pool.

    Returns ``(out_cache_loc, req_pool_indices_device, req_pool_indices_cpu)``
    (the last is the host/CPU mirror). ``alloc_req_slots`` raises ``RuntimeError``
    if the pool can't satisfy the batch (fail-loud — see its docstring).
    """
    # free out-of-window swa tokens
    ring_window = _ring_window(batch)
    if ring_window is None:
        batch.maybe_evict_swa()

    prefixes = [_prefix_kv_indices(batch, r) for r in batch.reqs]
    prefix_tensors = [t for t, _ in prefixes]
    prefix_in_place = [in_place for _, in_place in prefixes]

    reuse_kv = None
    if batch.is_dllm():
        reuse_kv = [reuses_block_kv(req) for req in batch.reqs]

    # Create tensors for allocation
    pin_memory = is_pin_memory_available(batch.device)
    prefix_lens_cpu = torch.tensor(
        batch.prefix_lens, dtype=torch.int64, pin_memory=pin_memory
    )
    extend_lens_cpu = torch.tensor(
        batch.extend_lens, dtype=torch.int64, pin_memory=pin_memory
    )
    prefix_lens_device = prefix_lens_cpu.to(batch.device, non_blocking=True)
    extend_lens_device = extend_lens_cpu.to(batch.device, non_blocking=True)

    storage = kv_storage_of(batch.req_to_token_pool, batch.token_to_kv_pool_allocator)
    # Allocate req slots (raises RuntimeError if the pool is exhausted)
    req_pool_indices = alloc_req_slots(
        storage,
        batch.token_to_kv_pool_allocator.state,
        batch.reqs,
        batch.tree_cache,
    )
    req_pool_indices_cpu = torch.tensor(
        req_pool_indices, dtype=torch.int64, pin_memory=pin_memory
    )
    req_pool_indices_device = req_pool_indices_cpu.to(batch.device, non_blocking=True)

    # Admission already charged HiSparse scratch; allocate it with the request
    # slot so subsequent scheduling sees the remaining physical capacity.
    if batch.hisparse_coordinator is not None:
        batch.hisparse_coordinator.allocate_spec_scratch(req_pool_indices)

    # Allocate KV cache (throws exception on failure)
    alloc_page_size = _alloc_page_size(batch)
    if ring_window is not None:
        if reuse_kv is not None and any(reuse_kv):
            raise RuntimeError("ring SWA does not support KV reuse")
        out_cache_loc = ring_extend_locs(
            bases=_ring_bases(batch, req_pool_indices_device),
            prefix_lens=prefix_lens_device,
            seq_lens=batch.seq_lens,
            device=batch.device,
        )
    elif reuse_kv is not None and any(reuse_kv):
        out_cache_loc = _alloc_extend_loc_with_kv_reuse(
            batch,
            reuse_kv,
            prefix_tensors,
            req_pool_indices_cpu,
            prefix_lens_cpu,
            extend_lens_cpu,
            req_pool_indices_device,
            alloc_page_size,
            prefix_in_place=prefix_in_place,
        )
    elif alloc_page_size == 1:
        alloc_extend_num_tokens = batch.extend_num_tokens
        if is_cp_sharded_padded():
            alloc_extend_num_tokens = get_cp_sharded_padded_allocation_size(
                alloc_extend_num_tokens,
                prefix_lens=prefix_lens_cpu,
                extend_lens=extend_lens_cpu,
            )
        out_cache_loc = alloc_token_slots(batch.tree_cache, alloc_extend_num_tokens)
    else:
        # Paged allocation - build last_loc
        last_loc = _prefix_last_locs(batch, prefix_tensors, prefix_in_place)
        # Capacity views are separate from the logical lengths written below.
        alloc_prefix_lens = prefix_lens_device
        alloc_prefix_lens_cpu = prefix_lens_cpu
        alloc_seq_lens = batch.seq_lens
        alloc_seq_lens_cpu = batch.seq_lens_cpu
        alloc_extend_num_tokens = batch.extend_num_tokens
        if is_cp_sharded_padded():
            # Allocator continuation uses the last physical row, preserving -1.
            page_size = get_schedule().page_size
            last_loc = [
                torch.where(
                    value > 0,
                    (
                        get_cp_sharded_padded_cache_transfer_indices(value) // page_size
                        + 1
                    )
                    * page_size
                    - 1,
                    value,
                )
                for value in last_loc
            ]
            alloc_prefix_lens = get_cp_sharded_padded_allocation_lengths(
                alloc_prefix_lens
            )
            alloc_prefix_lens_cpu = get_cp_sharded_padded_allocation_lengths(
                alloc_prefix_lens_cpu
            )
            alloc_seq_lens = get_cp_sharded_padded_allocation_lengths(alloc_seq_lens)
            alloc_seq_lens_cpu = get_cp_sharded_padded_allocation_lengths(
                alloc_seq_lens_cpu
            )
            alloc_extend_num_tokens = int(
                (alloc_seq_lens_cpu - alloc_prefix_lens_cpu).sum()
            )
        out_cache_loc = alloc_paged_token_slots_extend(
            tree_cache=batch.tree_cache,
            prefix_lens=alloc_prefix_lens,
            prefix_lens_cpu=alloc_prefix_lens_cpu,
            seq_lens=alloc_seq_lens,
            seq_lens_cpu=alloc_seq_lens_cpu,
            last_loc=torch.cat(last_loc),
            extend_num_tokens=alloc_extend_num_tokens,
            req_pool_indices=req_pool_indices_device,
            batch=batch,
        )

    # Write to req_to_token_pool. Until the row lengths below record them, the
    # taken slots are this call's to give back if a step here fails.
    physical_out_cache_loc = out_cache_loc
    try:
        if is_cp_sharded_padded() and ring_window is None:
            # The request table and caller need cache ids.
            strategy = get_cp_strategy()
            page_size = get_schedule().page_size
            c = strategy.cp_size
            group_size = c * page_size
            prefixes = prefix_lens_cpu.tolist()
            lengths = (prefix_lens_cpu + extend_lens_cpu).tolist()
            outputs = []
            offset = 0
            # Reuse the old prefix tail, then project only freshly allocated pages.
            for indices, prefix, length in zip(prefix_tensors, prefixes, lengths):
                start = _ceil_group_count(prefix, group_size) * group_size
                end = _ceil_group_count(length, group_size) * group_size
                old_tail = min(length, start) - prefix
                if old_tail:
                    outputs.append(
                        indices[-1].to(
                            device=out_cache_loc.device, dtype=out_cache_loc.dtype
                        )
                        + torch.arange(
                            1,
                            old_tail + 1,
                            device=out_cache_loc.device,
                            dtype=out_cache_loc.dtype,
                        )
                    )
                local_count = (end - start) // c
                if local_count:
                    outputs.append(
                        from_cp_sharded_expanded_indices(
                            out_cache_loc[offset : offset + local_count]
                        )[: length - start].to(out_cache_loc.dtype)
                    )
                offset += local_count
            out_cache_loc = (
                torch.cat(outputs) if outputs else out_cache_loc.new_empty((0,))
            )
        write_cache_indices(
            out_cache_loc,
            req_pool_indices_device,
            req_pool_indices_cpu,
            prefix_lens_device,
            prefix_lens_cpu,
            batch.seq_lens,
            batch.seq_lens_cpu,
            extend_lens_device,
            extend_lens_cpu,
            prefix_tensors,
            batch.req_to_token_pool,
            prefix_in_place,
        )
        batch.req_to_token_pool.alloc_aux_to_lengths(
            req_pool_indices_cpu=req_pool_indices_cpu,
            target_seq_lens_cpu=batch.seq_lens_cpu,
        )

        # DSV4-NPU hook: no-op on non-DSV4 paths.
        if _is_npu:
            maybe_write_dsv4_extend(
                batch,
                req_pool_indices_cpu,
                prefix_lens_cpu,
                batch.seq_lens_cpu,
            )
    except Exception:
        storage.free_tokens(physical_out_cache_loc)
        raise

    for req, seq_len in zip(batch.reqs, batch.seq_lens_cpu.tolist()):
        req.kv.set_row_len(seq_len)
        batch.tree_cache.maybe_hand_to_session(req)

    return out_cache_loc, req_pool_indices_device, req_pool_indices_cpu


def _alloc_extend_loc_with_kv_reuse(
    batch: ScheduleBatch,
    reuse_kv: list[bool],
    prefix_tensors: list[torch.Tensor],
    req_pool_indices_cpu: torch.Tensor,
    prefix_lens_cpu: torch.Tensor,
    extend_lens_cpu: torch.Tensor,
    req_pool_indices_device: torch.Tensor,
    alloc_page_size: int,
    *,
    prefix_in_place: Optional[list[bool]] = None,
) -> torch.Tensor:
    # None: no prefix is an in-place view of a held row.
    if prefix_in_place is None:
        prefix_in_place = [False] * len(prefix_tensors)
    device = batch.device
    req_to_token = batch.req_to_token_pool.req_to_token

    for i, req in enumerate(batch.reqs):
        if not reuse_kv[i]:
            continue
        prefix_len = int(prefix_lens_cpu[i])
        extend_len = int(extend_lens_cpu[i])
        retained_len = len(req.dllm_incomplete_ids)
        if extend_len != retained_len:
            raise RuntimeError("dLLM FDFO retained KV must be reused as a full block.")
        if prefix_len + extend_len > req.kv.kv_allocated_len:
            raise RuntimeError("dLLM FDFO retained KV is missing.")

    alloc_extend_lens = [
        0 if reuse_kv[i] else int(extend_lens_cpu[i]) for i in range(len(reuse_kv))
    ]
    alloc_extend_num_tokens = sum(alloc_extend_lens)

    fresh_slots = None
    if alloc_extend_num_tokens > 0:
        if alloc_page_size == 1:
            fresh_slots = alloc_token_slots(batch.tree_cache, alloc_extend_num_tokens)
        else:
            alloc_seq_lens_cpu = torch.tensor(
                [
                    (
                        int(prefix_lens_cpu[i])
                        if reuse_kv[i]
                        else int(batch.seq_lens_cpu[i])
                    )
                    for i in range(len(reuse_kv))
                ],
                dtype=torch.int64,
            )
            last_loc = _prefix_last_locs(batch, prefix_tensors, prefix_in_place)
            fresh_slots = alloc_paged_token_slots_extend(
                tree_cache=batch.tree_cache,
                prefix_lens=prefix_lens_cpu.to(device, non_blocking=True),
                prefix_lens_cpu=prefix_lens_cpu,
                seq_lens=alloc_seq_lens_cpu.to(device, non_blocking=True),
                seq_lens_cpu=alloc_seq_lens_cpu,
                last_loc=torch.cat(last_loc),
                extend_num_tokens=alloc_extend_num_tokens,
                req_pool_indices=req_pool_indices_device,
                batch=batch,
            )

    reuse_dtype = fresh_slots.dtype if fresh_slots is not None else torch.int64
    parts: list[torch.Tensor] = []
    fresh_ptr = 0
    for i in range(len(reuse_kv)):
        prefix_len = int(prefix_lens_cpu[i])
        extend_len = int(extend_lens_cpu[i])
        if reuse_kv[i]:
            req_idx = int(req_pool_indices_cpu[i])
            parts.append(
                req_to_token[req_idx, prefix_len : prefix_len + extend_len].to(
                    reuse_dtype
                )
            )
        else:
            parts.append(fresh_slots[fresh_ptr : fresh_ptr + extend_len])
            fresh_ptr += extend_len

    return torch.cat(parts)


def alloc_paged_token_slots_decode(
    tree_cache: BasePrefixCache,
    seq_lens: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    last_loc: torch.Tensor,
    token_per_req: int = 1,
    req_pool_indices: Optional[torch.Tensor] = None,
    batch=None,
    req_to_token_write: Optional[tuple] = None,
) -> torch.Tensor:
    """Allocate paged KV cache for decode batch."""
    out_cache_loc = _storage(tree_cache).take_decode(
        rows=req_pool_indices,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens_cpu,
        last_loc=last_loc,
        make_room=_room_in(tree_cache),
        req_to_token_write=req_to_token_write,
        tree_cache=tree_cache,
        batch=batch,
    )

    if out_cache_loc is None:
        error_msg = (
            f"Decode out of memory. Try to lower your batch size.\n"
            f"Try to allocate {len(seq_lens) * token_per_req} tokens.\n"
            f"{available_and_evictable_str(tree_cache)}"
        )
        logger.error(error_msg)
        if tree_cache is not None:
            tree_cache.pretty_print()
        raise RuntimeError(error_msg)

    return out_cache_loc


def alloc_for_decode_default(batch: ScheduleBatch, token_per_req: int) -> torch.Tensor:
    """
    Allocate KV cache for decode batch and write to req_to_token_pool.

    Returns:
        out_cache_loc: allocated cache locations
    """

    ring_window = _ring_window(batch)
    if ring_window is None:
        batch.maybe_evict_swa()

    seq_lens_gpu = batch.seq_lens
    bs = seq_lens_gpu.shape[0]

    page_size = _alloc_page_size(batch)
    fused_write = False
    if ring_window is not None:
        # Position of the new token is the length before the increment.
        if token_per_req != 1:
            raise RuntimeError("ring SWA decode supports one token per request")
        bases = batch.req_to_token_pool.req_to_token[batch.req_pool_indices, 0].to(
            torch.int64
        )
        prompt_lens = torch.tensor(
            [len(req.origin_input_ids) for req in batch.reqs],
            dtype=torch.int64,
            device=seq_lens_gpu.device,
        )
        # Store the physical ring slot, not the unbounded base + position, so
        # row values (and frees) stay inside the request's own region.
        out_cache_loc = ring_write_slots(
            cache_loc=bases + seq_lens_gpu,
            region_base=bases,
            prompt_lens=prompt_lens,
            window=ring_window,
        )
        # ring_write_slots never builds `seq_lens + 1`, so there is nothing to
        # hand over and the consumer falls back to its own add.
        seq_lens_next = None
    elif page_size == 1:
        # Non-paged allocation
        out_cache_loc = alloc_token_slots(batch.tree_cache, bs * token_per_req)
        # No seq_lens_next is materialised on this branch; see the stash below.
        seq_lens_next = None
    elif (
        _is_cuda
        and token_per_req == 1
        and not batch.model_config.is_encoder_decoder
        and type(batch.req_to_token_pool) is RequestTable
        and batch.tree_cache.token_to_kv_pool_allocator.stage_capacity is None
        and not get_parallel().dcp_enabled
        and not (batch.seq_lens_cpu % page_size == 0).any().item()
    ):
        # No new virtual page or window binding. Auxiliary slots and logical
        # ownership still advance in the common tail below.
        out_cache_loc = append_in_page(
            batch.req_to_token_pool.req_to_token, batch.req_pool_indices, seq_lens_gpu
        )
        fused_write = True
        # append_in_page never builds `seq_lens + 1`, so there is nothing to hand
        # over and the consumer falls back to its own add, as on the branch above.
        seq_lens_next = None
    else:
        # Paged allocation
        fused_write = (
            token_per_req == 1
            and not batch.model_config.is_encoder_decoder
            and type(batch.req_to_token_pool).write is ReqToTokenPool.write
            and batch.tree_cache.token_to_kv_pool_allocator.supports_fused_decode_write
        )
        if fused_write:
            # alloc_decode reads last_loc from req_to_token in its own launch.
            last_loc = None
        elif (
            not batch.model_config.is_encoder_decoder
            and batch.req_to_token_pool.req_to_token.device.type != "cpu"
            and last_loc_uses_triton_dispatch()
        ):
            # One fused Triton launch replaces the equivalent torch expression
            # `req_to_token[req_pool_indices, seq_lens_gpu - 1]`, which costs two
            # launches: an elementwise `sub` on a [bs] tensor and an advanced-index
            # gather. Decode runs this per step on bs-sized (e.g. 16) tensors where
            # kernel-launch overhead dominates the arithmetic entirely, so halving
            # the launch count here is the whole point.
            #
            # The _i32 variant is deliberate: plain indexing returns req_to_token's
            # own dtype (int32, memory_pool.py ReqToTokenPool.__init__), and the
            # consumer `alloc_decode_kernel` reads last_loc through a bare
            # `tl.load`, so staying in int32 reproduces today's numerics exactly
            # and avoids paying a promotion kernel that would undo the saving.
            #
            # Guarded, because Triton is not implied by taking this branch. The
            # generic paged allocator does launch `alloc_decode_kernel` below
            # (allocator/paged.py), but the NPU allocator's `alloc_decode`
            # (hardware_backend/npu/allocator_npu.py) is pure torch, so `ascend`
            # reaches here with no Triton runtime. The predicate is the one
            # `get_last_loc` already applies to the identical computation on the
            # extend side, plus its host-table check: an external platform may
            # keep req_to_token on the host, where no Triton kernel can read it.
            #
            # Encoder-decoder is excluded too: its row holds encoder KV first, so
            # the last token sits at `encoder_lens + seq_lens - 1`, while this
            # helper indexes `seq_lens - 1`. That case takes the branch below.
            last_loc = get_last_loc_triton_safe_i32(
                batch.req_to_token_pool.req_to_token,
                batch.req_pool_indices,
                seq_lens_gpu,
            )
        else:
            last_loc = batch.req_to_token_pool.req_to_token[
                batch.req_pool_indices,
                (
                    batch.encoder_lens + seq_lens_gpu - 1
                    if batch.model_config.is_encoder_decoder
                    else seq_lens_gpu - 1
                ),
            ]
        seq_lens_next = seq_lens_gpu + token_per_req
        seq_lens_next_cpu = batch.seq_lens_cpu + token_per_req
        if batch.model_config.is_encoder_decoder:
            # Row layout is [0:encoder_len) encoder KV + [encoder_len:...) decoder KV;
            # page boundaries must be computed on full row positions.
            seq_lens_next = seq_lens_next + batch.encoder_lens
            seq_lens_next_cpu = seq_lens_next_cpu + torch.tensor(
                batch.encoder_lens_cpu, dtype=torch.int64
            )
        out_cache_loc = alloc_paged_token_slots_decode(
            tree_cache=batch.tree_cache,
            seq_lens=seq_lens_next,
            seq_lens_cpu=seq_lens_next_cpu,
            last_loc=last_loc,
            token_per_req=token_per_req,
            req_pool_indices=batch.req_pool_indices,
            batch=batch,
            req_to_token_write=(
                (batch.req_to_token_pool.req_to_token, batch.req_pool_indices)
                if fused_write
                else None
            ),
        )

    # Write to req_to_token_pool (alloc_decode already did when fused_write)
    if not fused_write:
        if batch.model_config.is_encoder_decoder:
            locs = batch.encoder_lens + seq_lens_gpu
        else:
            # Deliberately NOT a clone. `write` is an `index_put_`, which only ever
            # READS its index tensor, and every `self.seq_lens` update in
            # managers/schedule_batch.py rebinds a fresh tensor rather than mutating
            # (its out-of-place `self.seq_lens = self.seq_lens + 1` is itself
            # documented there as avoiding races with overlap-queued refs). Aliasing
            # is therefore safe and saves one [bs] copy_ launch per decode step.
            #
            # Relies on the repo rule that ScheduleBatch fields are rebound,
            # never mutated in place (.claude/rules/
            # schedule-batch-out-of-place-mutation.md); an in-place
            # `seq_lens.add_(...)` anywhere would break this aliasing.
            locs = seq_lens_gpu

        batch.req_to_token_pool.write(
            (batch.req_pool_indices, locs), out_cache_loc.to(torch.int32)
        )

    # DSV4-NPU hook: no-op on non-DSV4 paths.
    if _is_npu:
        maybe_write_dsv4_decode(
            batch,
            batch.req_pool_indices_cpu,
            batch.seq_lens_cpu + token_per_req,
            token_per_req,
        )

    try:
        batch.req_to_token_pool.alloc_aux_to_lengths(
            req_pool_indices_cpu=batch.req_pool_indices_cpu,
            target_seq_lens_cpu=batch.seq_lens_cpu + token_per_req,
        )
    except Exception:
        _storage(batch.tree_cache).free_tokens(out_cache_loc)
        raise

    # Hand the already-computed `seq_lens + token_per_req` to the caller rather
    # than making it recompute the same [bs] add. Safe to reuse as batch state:
    # it is a freshly allocated tensor (aliasing nothing), and no alloc_decode
    # implementation writes to the seq_lens argument it was passed. Checked
    # against every implementation in the tree, which fall into two kinds: the
    # Triton ones only `tl.load` from it (allocator/paged.py alloc_decode_kernel),
    # and the torch ones only derive new tensors from it (the NPU allocator's
    # `(seq_lens % page_size == 1)`); the remainder delegate to one of those.
    #
    # Published only after the aux-length allocation above has committed, so the
    # field never describes slots that the failure path just freed.
    #
    # The hand-off contract is specifically "seq_lens advanced by one token",
    # which is what the sole consumer (ScheduleBatch.prepare_for_decode) then
    # adopts as the new batch.seq_lens. Publishing None for any other
    # token_per_req, and for the page_size == 1 branch that never builds the
    # tensor, makes that consumer fall back to its own add instead of silently
    # adopting a wrong sequence length -- which would corrupt attention.
    #
    # Encoder-decoder publishes None for the same reason: the paged branch
    # re-bases seq_lens_next onto full row positions by adding encoder_lens, so
    # it no longer means "seq_lens advanced by one token".
    batch.seq_lens_next = (
        seq_lens_next
        if token_per_req == 1 and not batch.model_config.is_encoder_decoder
        else None
    )

    for req in batch.reqs:
        req.kv.allocate_decode(token_per_req)

    return out_cache_loc


@triton.jit
def assign_req_to_token_pool(
    req_pool_indices,
    req_to_token,
    start_offset,
    end_offset,
    out_cache_loc,
    pool_len: tl.constexpr,
    bs_upper: tl.constexpr,
):
    BLOCK_SIZE: tl.constexpr = 32
    pid = tl.program_id(axis=0)
    kv_start = tl.load(start_offset + pid)
    kv_end = tl.load(end_offset + pid)
    token_pool = req_to_token + tl.load(req_pool_indices + pid) * pool_len

    length_offset = tl.arange(0, bs_upper)
    start = tl.load(start_offset + length_offset, mask=length_offset < pid, other=0)
    end = tl.load(end_offset + length_offset, mask=length_offset < pid, other=0)
    out_offset = tl.sum(end - start, axis=0)

    out_cache_ptr = out_cache_loc + out_offset

    save_offset = tl.arange(0, BLOCK_SIZE) + kv_start
    load_offset = tl.arange(0, BLOCK_SIZE)

    num_loop = tl.cdiv(kv_end - kv_start, BLOCK_SIZE)
    for _ in range(num_loop):
        mask = save_offset < kv_end
        data = tl.load(out_cache_ptr + load_offset, mask=mask)
        tl.store(token_pool + save_offset, data, mask=mask)
        save_offset += BLOCK_SIZE
        load_offset += BLOCK_SIZE


ALLOC_FOR_DECODE_FUNCS = defaultdict(lambda: alloc_for_decode_default)


def alloc_for_decode(batch: ScheduleBatch, token_per_req: int) -> torch.Tensor:
    return ALLOC_FOR_DECODE_FUNCS[_device_type(batch)](batch, token_per_req)


def _device_type(batch: ScheduleBatch) -> str:
    return torch.device(batch.device).type


def _assign_req_to_token_pool_torch(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    start_offset: torch.Tensor,
    end_offset: torch.Tensor,
    out_cache_loc: torch.Tensor,
    batch_size: int,
):
    starts = start_offset.reshape(-1)[:batch_size].long()
    rows = req_pool_indices.reshape(-1)[:batch_size].long()
    lengths = end_offset.reshape(-1)[:batch_size].long() - starts
    if (lengths < 0).any():
        raise ValueError("Host KV index update has an end offset before its start.")
    total = int(lengths.sum())
    if total != out_cache_loc.numel():
        raise ValueError("Host KV index update does not match the allocated slots.")

    # Each request writes its slice of out_cache_loc to table[row, start:end].
    slot_offsets = lengths.cumsum(0) - lengths
    columns = (starts - slot_offsets).repeat_interleave(lengths, output_size=total)
    columns += torch.arange(total, device=req_to_token.device)
    rows = rows.repeat_interleave(lengths, output_size=total)
    req_to_token[rows, columns] = out_cache_loc.reshape(-1).to(req_to_token.dtype)


def assign_req_to_token_pool_func(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    start_offset: torch.Tensor,
    end_offset: torch.Tensor,
    out_cache_loc: torch.Tensor,
    batch_size: int,
):
    if _is_cpu:
        assign_req_to_token_pool_cpu(
            req_pool_indices,
            req_to_token,
            start_offset,
            end_offset,
            out_cache_loc,
            req_to_token.shape[1],
        )
        return
    if req_to_token.device.type == "cpu":
        # External platforms may keep the request table and its indices on the host.
        _assign_req_to_token_pool_torch(
            req_pool_indices,
            req_to_token,
            start_offset,
            end_offset,
            out_cache_loc,
            batch_size,
        )
        return
    assign_req_to_token_pool[(batch_size,)](
        req_pool_indices,
        req_to_token,
        start_offset,
        end_offset,
        out_cache_loc,
        req_to_token.shape[1],
        batch_scan_width(batch_size),
    )


def _alloc_paged_token_slots_extend_npu(*args, **kwargs):
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_allocator import (
        alloc_paged_token_slots_extend_npu,
    )

    return alloc_paged_token_slots_extend_npu(*args, **kwargs)


ALLOC_EXTEND_FUNCS = defaultdict(
    lambda: alloc_paged_token_slots_extend,
    {"npu": _alloc_paged_token_slots_extend_npu},
)


def alloc_for_spec_decode(
    tree_cache: BasePrefixCache,
    req_to_token_pool: ReqToTokenPool,
    *,
    reqs: list[Req],
    req_pool_indices: torch.Tensor,
    cur_kv_lens: torch.Tensor,
    cur_kv_lens_cpu: torch.Tensor,
    nxt_kv_lens: torch.Tensor,
    nxt_kv_lens_cpu: torch.Tensor,
    num_needed_tokens: int,
    batch: Optional[ScheduleBatch] = None,
) -> None:
    # Nothing clamps the write below to the row: an allocation past it lands in
    # the next request's row.
    nxt_kv_lens_list = nxt_kv_lens_cpu.tolist()
    req_to_token_row_width = req_to_token_pool.row_width
    max_nxt_kv_len = max(nxt_kv_lens_list, default=0)
    if max_nxt_kv_len > req_to_token_row_width:
        raise RuntimeError(
            f"Speculative decode allocation ({max_nxt_kv_len}) exceeds the "
            f"req_to_token row width ({req_to_token_row_width}); the row width "
            "(get_req_to_token_row_width) must cover the decode-ahead "
            "(get_decode_ahead) and its page rounding."
        )

    if num_needed_tokens > 0:
        if tree_cache.token_to_kv_pool_allocator.page_size == 1:
            out_cache_loc = alloc_token_slots(tree_cache, num_needed_tokens)
        else:
            last_loc = get_last_loc(
                req_to_token_pool.req_to_token, req_pool_indices, cur_kv_lens
            )
            allocator = tree_cache.token_to_kv_pool_allocator
            if batch is not None and batch.hisparse_coordinator is not None:
                # Spec decode reserves logical target slots here. Target verify
                # later binds those slots to HiSparse's extra page; allocating
                # target physical pages first both wastes memory and breaks the
                # physical paged allocator's last_loc chain after the reserve is
                # released. Draft KV has its own logical GPU-page mapping.
                evict_from_tree_cache(
                    tree_cache,
                    num_needed_tokens + len(nxt_kv_lens_cpu) * allocator.page_size,
                )
                out_cache_loc = allocator.alloc_logical_only(
                    cur_kv_lens,
                    cur_kv_lens_cpu,
                    nxt_kv_lens,
                    nxt_kv_lens_cpu,
                    last_loc,
                    num_needed_tokens,
                )
                if out_cache_loc is None:
                    raise RuntimeError(
                        "HiSparse spec decode failed to allocate logical KV slots."
                    )
            else:
                out_cache_loc = ALLOC_EXTEND_FUNCS[_device_type(batch)](
                    tree_cache,
                    cur_kv_lens,
                    cur_kv_lens_cpu,
                    nxt_kv_lens,
                    nxt_kv_lens_cpu,
                    last_loc,
                    num_needed_tokens,
                    req_pool_indices=req_pool_indices,
                    batch=batch,
                )
        # Updating req_to_token is a write to a shared tensor: it must not overlap
        # with the previous batch's forward, which also reads req_to_token.
        assign_req_to_token_pool_func(
            req_pool_indices,
            req_to_token_pool.req_to_token,
            cur_kv_lens,
            nxt_kv_lens,
            out_cache_loc,
            len(reqs),
        )

    for req, nxt_kv_len in zip(reqs, nxt_kv_lens_list, strict=True):
        req.kv.allocate_spec_decode(nxt_kv_len)
