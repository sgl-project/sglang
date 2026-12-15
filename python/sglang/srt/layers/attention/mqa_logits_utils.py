"""Memory budget for the fp32 MQA-logits scratch of the DeepSeek sparse
attention indexers (DSA, DSV4, DSV4.1).

The indexer scores every query row against every key column into one fp32
logits matrix that no pool sized by mem_fraction_static accounts for. These
helpers bound that matrix and slice it by query rows.
"""

from __future__ import annotations

import re
import time
from typing import Callable, Dict, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_schedule
from sglang.srt.utils import get_device_module, is_hip, is_xpu
from sglang.srt.utils.common import ceil_div

MQA_LOGITS_BYTES_PER_ELEM = 4
MQA_LOGITS_STATIC_SKIP_ELEMS = 8_000_000
MQA_LOGITS_TOTAL_MEM_FRACTION = 0.3
# aiter's fp8_mqa_logits only compiles below 2 GiB of logits (buffer_store).
MQA_LOGITS_MAX_BYTES_ROCM = 2**31 - 1
# DeepGEMM pads the logits row stride to 1024 bytes, i.e. 256 fp32 columns.
MQA_LOGITS_ROW_ALIGN_ELEMS = 256
# A walk of the allocator's segments costs far more than mem_get_info, and the
# indexers ask for the budget once per layer, so one walk serves a forward.
MQA_LOGITS_CACHE_WALK_TTL_S = 0.1
# Expandable small segments map and unmap memory in 2 MiB pages; large ones in
# pages of the allocator's large_segment_size_mb, 20 MiB by default.
_EXPANDABLE_SMALL_PAGE_BYTES = 2 * 2**20
_EXPANDABLE_LARGE_PAGE_MB_DEFAULT = 20
_DEFAULT_MEMPOOL_ID = (0, 0)
# device -> (walk time, driver free bytes at the walk, reclaimable bytes)
_reclaimable_cache_by_device: Dict[int, Tuple[float, int, int]] = {}


def mqa_logits_free_mem_fraction() -> float:
    return envs.SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION.get()


def mqa_logits_needs_budget_check(*, num_rows: int, num_cols: int) -> bool:
    return num_rows * num_cols >= MQA_LOGITS_STATIC_SKIP_ELEMS


def mqa_logits_row_bytes(num_cols: int) -> int:
    aligned_cols = (
        ceil_div(num_cols, MQA_LOGITS_ROW_ALIGN_ELEMS) * MQA_LOGITS_ROW_ALIGN_ELEMS
    )
    return aligned_cols * MQA_LOGITS_BYTES_PER_ELEM


def mqa_logits_static_budget_bytes(*, device_index: int) -> int:
    """Budget from configuration alone (no device query); safe during graph capture."""
    total_mem = get_device_module().get_device_properties(device_index).total_memory
    total_mem_budget = int(total_mem * MQA_LOGITS_TOTAL_MEM_FRACTION)
    mem_fraction_static = get_schedule().mem_fraction_static
    if mem_fraction_static is None:
        budget = total_mem_budget
    else:
        static_free_mem = int(total_mem * max(0.0, 1.0 - mem_fraction_static))
        budget = min(
            int(static_free_mem * mqa_logits_free_mem_fraction()), total_mem_budget
        )
    return max(1, budget)


def _expandable_large_page_bytes() -> int:
    # The allocator's last settings string, parsed the way the allocator does:
    # spaces ignored, the last value of a key wins. Segments keep the page size
    # they were created with if the setting changes later.
    settings = re.sub(r"\s", "", torch._C._accelerator_getAllocatorSettings())
    values = re.findall(r"(?:^|,)large_segment_size_mb:(\d+)", settings)
    page_mb = int(values[-1]) if values else _EXPANDABLE_LARGE_PAGE_MB_DEFAULT
    return page_mb * 2**20


def _walk_reclaimable_cached_bytes(device_index: int) -> int:
    reclaimable = 0
    large_page = None
    for segment in torch.cuda.memory_snapshot(include_traces=False):
        if (
            segment["device"] != device_index
            or tuple(segment["segment_pool_id"]) != _DEFAULT_MEMPOOL_ID
        ):
            continue
        if not segment["is_expandable"]:
            if segment["active_size"] == 0:
                reclaimable += segment["total_size"]
            continue
        if segment["segment_type"] == "small":
            page = _EXPANDABLE_SMALL_PAGE_BYTES
        else:
            if large_page is None:
                large_page = _expandable_large_page_bytes()
            page = large_page
        for block in segment["blocks"]:
            if block["state"] == "inactive":
                # Pages start at the segment's own address.
                start = block["address"] - segment["address"]
                first_page = ceil_div(start, page) * page
                end_page = (start + block["size"]) // page * page
                reclaimable += max(0, end_page - first_page)
    return reclaimable


def mqa_logits_reclaimable_cached_bytes(*, device_index: int, free_bytes: int) -> int:
    """Bytes empty_cache() would return to the driver from the default pool:
    whole free segments, and the whole pages of free blocks in expandable
    segments. mem_get_info leaves out this cache although a new allocation
    can take it. Private pools (CUDA graphs, MemPool) do not count: eager
    allocations cannot use them and empty_cache keeps them. cudaMallocAsync
    keeps no segment table, so it counts nothing.

    One walk of the allocator is reused for MQA_LOGITS_CACHE_WALK_TTL_S. If
    the driver's free memory (`free_bytes` now) grew since that walk, the
    growth is taken to have left the cache, so it is not counted twice."""
    if torch.cuda.get_allocator_backend() != "native":
        return 0
    now = time.monotonic()
    cached = _reclaimable_cache_by_device.get(device_index)
    if cached is not None and now - cached[0] < MQA_LOGITS_CACHE_WALK_TTL_S:
        _, free_at_walk, reclaimable = cached
        return max(0, reclaimable - max(0, free_bytes - free_at_walk))
    reclaimable = _walk_reclaimable_cached_bytes(device_index)
    _reclaimable_cache_by_device[device_index] = (now, free_bytes, reclaimable)
    return reclaimable


def mqa_logits_budget_bytes(*, device_index: int, allow_sync: bool) -> int:
    """Static budget capped by current free memory, which counts the
    allocator's reclaimable cache whenever the driver's figure alone would cap
    the budget; mem_get_info syncs, so callers pass allow_sync=False under CUDA
    graph capture.

    Deterministic inference uses the static budget alone: free memory changes
    from run to run, so a budget capped by it would change how the indexers
    split the logits into row chunks, and with it the result."""
    budget = mqa_logits_static_budget_bytes(device_index=device_index)
    if (
        allow_sync
        and not is_xpu()
        and not get_exec().deterministic.enable_deterministic_inference
    ):
        free_mem, _ = torch.cuda.mem_get_info(device_index)
        free_fraction = mqa_logits_free_mem_fraction()
        if free_mem * free_fraction < budget:
            free_mem += mqa_logits_reclaimable_cached_bytes(
                device_index=device_index, free_bytes=free_mem
            )
        budget = min(int(free_mem * free_fraction), budget)
    if is_hip():
        budget = min(budget, MQA_LOGITS_MAX_BYTES_ROCM)
    return max(1, budget)


def mqa_logits_should_chunk(
    *,
    num_rows: int,
    num_cols: int,
    get_budget_bytes: Callable[[], int],
    rocm: bool,
) -> Tuple[bool, int]:
    """Whether a [num_rows, num_cols] fp32 logits matrix must be row-chunked.

    Returns (need_chunk, effective_budget_bytes). Matrices below
    MQA_LOGITS_STATIC_SKIP_ELEMS never chunk and the budget is not queried
    (it may synchronize the host), hence the callable. On ROCm the budget is
    also capped by aiter's logits ceiling.
    """
    if not mqa_logits_needs_budget_check(num_rows=num_rows, num_cols=num_cols):
        return False, 0
    budget_bytes = get_budget_bytes()
    if rocm:
        budget_bytes = min(budget_bytes, MQA_LOGITS_MAX_BYTES_ROCM)
    logits_bytes = num_rows * num_cols * MQA_LOGITS_BYTES_PER_ELEM
    return logits_bytes > budget_bytes, budget_bytes


def mqa_logits_rows_per_chunk(
    *, num_rows: int, row_bytes: int, budget_bytes: int
) -> Optional[int]:
    """Query rows per chunk so one logits chunk fits the budget; None if all rows fit."""
    if num_rows * row_bytes <= budget_bytes:
        return None
    rows = max(budget_bytes // max(row_bytes, 1), 1)
    return int(rows) if rows < num_rows else None
