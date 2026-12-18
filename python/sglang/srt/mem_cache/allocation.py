from __future__ import annotations

import logging
from collections import defaultdict
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.memory.allocator import batch_scan_width
from sglang.kernels.ops.memory.common import (
    get_last_loc_triton,
    get_last_loc_triton_safe,
    write_req_to_token_pool_triton,
)
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
    maybe_write_dsv4_decode,
    maybe_write_dsv4_extend,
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
from sglang.srt.mem_cache.host_indices import (
    context_parallel_mode,
    validate_host_index_mode,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import attention_backends, get_parallel, get_schedule
from sglang.srt.utils import (
    is_cpu,
    is_cuda,
    is_hip,
    is_npu,
    is_xpu,
    support_triton,
)
from sglang.srt.utils.device import async_h2d_tensor, is_pin_memory_available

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


def get_last_loc(
    req_to_token: torch.Tensor,
    req_pool_indices_tensor: torch.Tensor,
    prefix_lens_tensor: torch.Tensor,
) -> torch.Tensor:
    if req_to_token.device.type == "cpu":
        return get_last_loc_torch(
            req_to_token, req_pool_indices_tensor, prefix_lens_tensor
        )

    prefill_backend, decode_backend = attention_backends()
    uses_triton_dispatch = prefill_backend not in (
        "ascend",
        "torch_native",
    ) and decode_backend not in ("ascend", "torch_native")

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


def alloc_for_extend(
    batch: ScheduleBatch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Allocate KV cache for extend batch and write to req_to_token_pool.

    Returns ``(out_cache_loc, req_pool_indices_device, req_pool_indices_cpu)``
    (the last is the host/CPU mirror). ``alloc_req_slots`` raises ``RuntimeError``
    if the pool can't satisfy the batch (fail-loud — see its docstring).
    """
    if batch.req_to_token_pool.req_to_token_host is not None:
        return _alloc_for_extend_host(batch)
    # free out-of-window swa tokens
    batch.maybe_evict_swa()

    prefixes = [_prefix_kv_indices(batch, r) for r in batch.reqs]
    prefix_tensors = [t for t, _ in prefixes]
    prefix_in_place = [in_place for _, in_place in prefixes]

    reuse_kv = None
    if batch.is_dllm():
        reuse_kv = [
            in_place and bool(r.dllm_incomplete_ids)
            for r, in_place in zip(batch.reqs, prefix_in_place)
        ]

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
    if reuse_kv is not None and any(reuse_kv):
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

    # Write to req_to_token_pool
    if is_cp_sharded_padded():
        # Rollback owns physical rows; the request table and caller need cache ids.
        physical_out_cache_loc = out_cache_loc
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
        out_cache_loc = torch.cat(outputs) if outputs else out_cache_loc.new_empty((0,))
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
    try:
        batch.req_to_token_pool.alloc_aux_to_lengths(
            req_pool_indices_cpu=req_pool_indices_cpu,
            target_seq_lens_cpu=batch.seq_lens_cpu,
        )
    except Exception:
        if is_cp_sharded_padded():
            out_cache_loc = physical_out_cache_loc
        storage.free_tokens(out_cache_loc)
        raise

    # DSV4-NPU hook: no-op on non-DSV4 paths.
    if _is_npu:
        maybe_write_dsv4_extend(
            batch,
            req_pool_indices_cpu,
            prefix_lens_cpu,
            batch.seq_lens_cpu,
        )

    for req, seq_len in zip(batch.reqs, batch.seq_lens_cpu.tolist()):
        req.kv.set_row_len(seq_len)
        batch.tree_cache.maybe_hand_to_session(req)

    return out_cache_loc, req_pool_indices_device, req_pool_indices_cpu


def _reject_unsupported_host_batch(batch: ScheduleBatch) -> None:
    """Refuse modes host bookkeeping does not own, before any mutation."""
    tree_cache = batch.tree_cache
    if tree_cache is None or not tree_cache.supports_host_index_bookkeeping():
        raise NotImplementedError("host indices need a prefix cache that supports them")
    reason = context_parallel_mode()
    if reason is not None:
        raise NotImplementedError(f"host indices do not support {reason}")
    # Allocation, undo and frees count allocator pages; the tree may match and
    # retire whole multiples of them.
    tree_page = tree_cache.page_size
    if tree_page <= 0 or tree_page % batch.token_to_kv_pool_allocator.page_size:
        raise NotImplementedError(
            "host indices need a tree page that is a multiple of the allocator page"
        )
    if batch.model_config.is_encoder_decoder:
        raise NotImplementedError("host indices support decoder-only models")
    if getattr(batch, "hisparse_coordinator", None) is not None:
        raise NotImplementedError("host indices do not support HiSparse")


def _alloc_for_extend_host(
    batch: ScheduleBatch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``alloc_for_extend`` with host bookkeeping, as one transaction.

    Failures before or during publication free the new pages, restore the
    touched table cells and map entries, and release newly bound rows. A failed
    undo, or any failure after publication, latches the shared host state and
    releases nothing.
    """
    pool, allocator = batch.req_to_token_pool, batch.token_to_kv_pool_allocator
    validate_host_index_mode(allocator, pool)
    _reject_unsupported_host_batch(batch)
    if batch.is_dllm():
        raise NotImplementedError("host indices do not support DLLM KV reuse")
    if any(req.session is not None and req.session.streaming for req in batch.reqs):
        raise NotImplementedError("host indices do not support streaming sessions")
    page_size = allocator.page_size
    if not batch.reqs:
        device_empty = torch.empty((0,), dtype=torch.int64, device=batch.device)
        return device_empty, device_empty.clone(), torch.empty((0,), dtype=torch.int64)
    state = pool._host_index_state

    batch.maybe_evict_swa()

    prefix_tensors = [_host_prefix_indices(batch, req) for req in batch.reqs]
    prefix_lens_cpu = torch.tensor(batch.prefix_lens, dtype=torch.int64)
    extend_lens_cpu = torch.tensor(batch.extend_lens, dtype=torch.int64)
    seq_lens_cpu = batch.seq_lens_cpu
    unbound = [req for req in batch.reqs if not req.kv.holds_kv]
    rows = alloc_req_slots(
        kv_storage_of(pool, allocator), allocator.state, batch.reqs, batch.tree_cache
    )
    try:
        rows_cpu = torch.tensor(rows, dtype=torch.int64)
        rows_device = async_h2d_tensor(rows_cpu, batch.device)
        cells = _row_cells(rows_cpu, seq_lens_cpu)
        previous_cells = pool.req_to_token_host[cells].clone()
        last_loc = torch.cat(
            [t[-1:] if len(t) else torch.full((1,), -1) for t in prefix_tensors]
        )
        old_tails = torch.minimum(extend_lens_cpu, (-prefix_lens_cpu) % page_size)
        existing_locs = torch.repeat_interleave(last_loc, old_tails) + _local_offsets(
            old_tails, start=1
        )
        previous_mapping = (
            allocator.full_to_swa_index_mapping[existing_locs].clone()
            if allocator.has_window_pool
            else None
        )
        fresh = _local_offsets(extend_lens_cpu) >= torch.repeat_interleave(
            old_tails, extend_lens_cpu
        )
        out_cache_loc = alloc_paged_token_slots_extend(
            tree_cache=batch.tree_cache,
            prefix_lens=prefix_lens_cpu,
            prefix_lens_cpu=prefix_lens_cpu,
            seq_lens=seq_lens_cpu,
            seq_lens_cpu=seq_lens_cpu,
            last_loc=last_loc,
            extend_num_tokens=batch.extend_num_tokens,
            req_pool_indices=rows_device,
            batch=batch,
        )
        device_out_cache_loc = _publish_host_cells(
            pool,
            allocator,
            cells,
            previous_cells,
            out_cache_loc,
            fresh,
            existing_locs,
            previous_mapping,
            batch.device,
            prefixes=(prefix_tensors, extend_lens_cpu),
        )
    except BaseException:
        if state.failed:
            raise
        with state.mutation():
            bound = [req for req in unbound if req.kv.holds_kv]
            pool.free_rows([req.kv.req_pool_idx for req in bound])
            for req in bound:
                req.kv.req_pool_idx = None
        raise
    with state.mutation():
        for req, seq_len in zip(batch.reqs, seq_lens_cpu.tolist()):
            req.kv.set_row_len(seq_len)
            batch.tree_cache.maybe_hand_to_session(req)
    return device_out_cache_loc, rows_device, rows_cpu


def _host_prefix_indices(batch: ScheduleBatch, req: Req) -> torch.Tensor:
    if req.kv.holds_kv:
        row = batch.req_to_token_pool.req_to_token_host[req.kv.req_pool_idx]
        return row[: req.prefix_len].to(torch.int64)
    if req.prefix_len == 0:
        return _EMPTY_PREFIX
    indices = batch.tree_cache.prefix_device_indices(req)
    if indices.device.type != "cpu":
        raise RuntimeError("host indices need host prefix indices from the cache")
    return indices


def _local_offsets(counts: torch.Tensor, *, start: int = 0) -> torch.Tensor:
    """``cat(arange(start, start + n) for n in counts)``."""
    total = int(counts.sum())
    starts = torch.repeat_interleave(counts.cumsum(0) - counts, counts)
    return torch.arange(total) - starts + start


def _row_cells(
    rows: torch.Tensor, seq_lens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every cell ``[0, seq_len)`` of each row: the publication and undo set."""
    return torch.repeat_interleave(rows, seq_lens), _local_offsets(seq_lens)


def _row_values(
    prefixes: list[torch.Tensor], out_cache_loc: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """Each row's prefix slots followed by its new slots, row after row."""
    values = []
    for prefix, out in zip(prefixes, out_cache_loc.split(counts.tolist())):
        values += [prefix, out]
    return torch.cat(values)


def _publish_host_cells(
    pool: ReqToTokenPool,
    allocator,
    cells: tuple[torch.Tensor, torch.Tensor],
    previous_cells: torch.Tensor,
    out_cache_loc: torch.Tensor,
    fresh: torch.Tensor,
    existing_locs: torch.Tensor,
    previous_mapping: Optional[torch.Tensor],
    device,
    *,
    prefixes: Optional[tuple[list[torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    """Publish just-taken slots: write each row's prefix (``prefixes``, if
    given) and ``out_cache_loc`` to ``cells`` of both tables, and return the
    device copy of ``out_cache_loc``. Called right after the take: on any
    failure, undo the cells, the map entries of ``existing_locs`` and the
    ``fresh`` pages; a failed undo latches."""
    try:
        values = out_cache_loc
        if prefixes is not None:
            values = _row_values(prefixes[0], out_cache_loc, prefixes[1])
        staged = pool._stage_host_write(cells, values)
        device_out_cache_loc = async_h2d_tensor(out_cache_loc, device)
        pool._apply_host_write(*staged)
    except BaseException:

        def restore():
            allocator.free(out_cache_loc[fresh])
            if previous_mapping is not None:
                allocator.set_full_to_swa_mapping(existing_locs, previous_mapping)
            pool.write(cells, previous_cells)

        pool._host_index_state.undo(restore)
        raise
    return device_out_cache_loc


def _alloc_for_decode_host(batch: ScheduleBatch, token_per_req: int) -> torch.Tensor:
    pool, allocator = batch.req_to_token_pool, batch.token_to_kv_pool_allocator
    validate_host_index_mode(allocator, pool)
    _reject_unsupported_host_batch(batch)
    if token_per_req != 1:
        raise NotImplementedError("host indices support one-token decode steps")
    batch.maybe_evict_swa()
    rows, lengths = batch.req_pool_indices_cpu.clone(), batch.seq_lens_cpu.clone()
    if not rows.numel():
        return torch.empty((0,), dtype=torch.int64, device=batch.device)
    table = pool.req_to_token_host
    cells = (rows, lengths)
    previous_cells = table[cells].clone()
    last_loc = table[rows, lengths - 1].to(torch.int64)
    opens_page = lengths.remainder(allocator.page_size) == 0
    existing_locs = last_loc[~opens_page] + 1
    previous_mapping = (
        allocator.full_to_swa_index_mapping[existing_locs].clone()
        if allocator.has_window_pool
        else None
    )
    out_cache_loc = alloc_paged_token_slots_decode(
        tree_cache=batch.tree_cache,
        seq_lens=lengths + 1,
        seq_lens_cpu=lengths + 1,
        last_loc=last_loc,
        token_per_req=1,
        req_pool_indices=batch.req_pool_indices,
        batch=batch,
        req_to_token_write=None,
    )
    device_out_cache_loc = _publish_host_cells(
        pool,
        allocator,
        cells,
        previous_cells,
        out_cache_loc,
        opens_page,
        existing_locs,
        previous_mapping,
        batch.device,
    )
    with pool._host_index_state.mutation():
        for req in batch.reqs:
            req.kv.allocate_decode(1)
    return device_out_cache_loc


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

    if batch.req_to_token_pool.req_to_token_host is not None:
        return _alloc_for_decode_host(batch, token_per_req)
    batch.maybe_evict_swa()

    seq_lens_gpu = batch.seq_lens
    bs = seq_lens_gpu.shape[0]

    fused_write = False
    if _alloc_page_size(batch) == 1:
        # Non-paged allocation
        out_cache_loc = alloc_token_slots(batch.tree_cache, bs * token_per_req)
    else:
        # Paged allocation
        fused_write = (
            token_per_req == 1
            and not batch.model_config.is_encoder_decoder
            and type(batch.req_to_token_pool).write is ReqToTokenPool.write
            and batch.tree_cache.token_to_kv_pool_allocator.supports_fused_decode_write
        )
        last_loc = (
            None
            if fused_write
            else batch.req_to_token_pool.req_to_token[
                batch.req_pool_indices, seq_lens_gpu - 1
            ]
        )
        seq_lens_next = seq_lens_gpu + token_per_req
        out_cache_loc = alloc_paged_token_slots_decode(
            tree_cache=batch.tree_cache,
            seq_lens=seq_lens_next,
            seq_lens_cpu=batch.seq_lens_cpu + token_per_req,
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
            locs = seq_lens_gpu.clone()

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
    if batch.req_to_token_pool.req_to_token_host is not None:
        return _alloc_for_decode_host(batch, token_per_req)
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
    if req_to_token_pool.req_to_token_host is not None:
        raise NotImplementedError("host indices do not support speculative allocation")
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
