"""Memory budget for the fp32 MQA-logits scratch of the DeepSeek sparse
attention indexers (DSA, DSV4, DSV4.1).

The indexer scores every query row against every key column into one fp32
logits matrix that no pool sized by mem_fraction_static accounts for. These
helpers bound that matrix and slice it by query rows.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Callable, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_schedule
from sglang.srt.utils import get_device_module, is_hip, is_xpu
from sglang.srt.utils.common import ceil_align, ceil_div

MQA_LOGITS_BYTES_PER_ELEM = 4
MQA_LOGITS_STATIC_SKIP_ELEMS = 8_000_000
MQA_LOGITS_TOTAL_MEM_FRACTION = 0.3
# aiter's fp8_mqa_logits only compiles below 2 GiB of logits (buffer_store).
MQA_LOGITS_MAX_BYTES_ROCM = 2**31 - 1
# DeepGEMM adds one 256-column block to the logits row and pads its stride to 1024 bytes, i.e. 256 fp32 columns.
MQA_LOGITS_ROW_ALIGN_ELEMS = 256
# DeepGEMM allocates a multiple of 4 rows.
MQA_LOGITS_ROWS_ALIGN = 4


def mqa_logits_free_mem_fraction() -> float:
    return envs.SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION.get()


def mqa_logits_needs_budget_check(*, num_rows: int, num_cols: int) -> bool:
    return num_rows * num_cols >= MQA_LOGITS_STATIC_SKIP_ELEMS


def mqa_logits_row_bytes(num_cols: int) -> int:
    aligned_cols = (
        ceil_div(num_cols, MQA_LOGITS_ROW_ALIGN_ELEMS) + 1
    ) * MQA_LOGITS_ROW_ALIGN_ELEMS
    return aligned_cols * MQA_LOGITS_BYTES_PER_ELEM


def mqa_logits_scratch_bytes() -> int:
    """Size of the logits pool's one block (0: no fixed budget)."""
    return max(0, envs.SGLANG_DSA_MQA_LOGITS_BUDGET_MB.get()) << 20


_logits_pool: Optional[torch.cuda.MemPool] = None


def mqa_logits_alloc_scope():
    """Allocations of the logits chunk alone. With a fixed budget they come from their own allocator pool: no other
    tensor splits its one block, so a chunk of any size up to the budget always fits it."""
    global _logits_pool
    if envs.SGLANG_DSA_MQA_LOGITS_BUDGET_MB.get() <= 0:
        return nullcontext()
    if _logits_pool is None:
        _logits_pool = torch.cuda.MemPool()
    return torch.cuda.use_mem_pool(_logits_pool)


def prewarm_mqa_logits_pool(stream: torch.cuda.Stream) -> None:
    """Take the pool's block at boot, on the stream the forwards allocate on."""
    nbytes = mqa_logits_scratch_bytes()
    if nbytes > 0:
        with torch.cuda.stream(stream), mqa_logits_alloc_scope():
            torch.empty(nbytes, dtype=torch.uint8, device="cuda")


def mqa_logits_share_of_peak(snapshot: dict) -> int:
    """How far the pool's live chunks raise the allocation peak of a recorded memory history."""
    segments = [
        range(seg["address"], seg["address"] + seg["total_size"])
        for seg in snapshot["segments"]
        if _logits_pool is not None and tuple(seg["segment_pool_id"]) == _logits_pool.id
    ]
    live = peak = others = others_peak = 0
    for event in snapshot["device_traces"][torch.cuda.current_device()]:
        if event["action"] not in ("alloc", "free_requested"):
            continue
        change = event["size"] if event["action"] == "alloc" else -event["size"]
        live += change
        if not any(event["addr"] in segment for segment in segments):
            others += change
        peak, others_peak = max(peak, live), max(others_peak, others)
    return peak - others_peak


def release_mqa_logits_pool() -> None:
    """A MemPool gives its blocks back to the driver only when it is destroyed."""
    global _logits_pool
    _logits_pool = None


def mqa_logits_static_budget_bytes(*, device_index: int) -> int:
    """Budget from configuration alone (no device query); safe during graph capture."""
    fixed_mb = envs.SGLANG_DSA_MQA_LOGITS_BUDGET_MB.get()
    if fixed_mb > 0:
        return fixed_mb << 20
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


def mqa_logits_budget_bytes(*, device_index: int, allow_sync: bool) -> int:
    """Static budget capped by current free memory; mem_get_info syncs, so
    callers pass allow_sync=False under CUDA graph capture."""
    budget = mqa_logits_static_budget_bytes(device_index=device_index)
    fixed = envs.SGLANG_DSA_MQA_LOGITS_BUDGET_MB.get() > 0
    if allow_sync and not fixed and not is_xpu():
        free_mem, _ = torch.cuda.mem_get_info(device_index)
        budget = min(int(free_mem * mqa_logits_free_mem_fraction()), budget)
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
    # As allocated, paddings included: the budget is a hard bound of the logits pool.
    logits_bytes = ceil_align(num_rows, MQA_LOGITS_ROWS_ALIGN) * mqa_logits_row_bytes(
        num_cols
    )
    return logits_bytes > budget_bytes, budget_bytes


def mqa_logits_rows_per_chunk(
    *, num_rows: int, row_bytes: int, budget_bytes: int
) -> Optional[int]:
    """Query rows per chunk so one logits chunk fits the budget; None if all rows fit."""
    if num_rows * row_bytes <= budget_bytes:
        return None
    rows = max(budget_bytes // max(row_bytes, 1), 1)
    return int(rows) if rows < num_rows else None
