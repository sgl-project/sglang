"""Memory budget for the fp32 MQA-logits scratch of the DeepSeek sparse
attention indexers (DSA, DSV4, DSV4.1).

The indexer scores every query row against every key column into one fp32
logits matrix that no pool sized by mem_fraction_static accounts for. These
helpers bound that matrix and slice it by query rows.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Dict, Iterator, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_schedule
from sglang.srt.utils import get_device_module, is_hip, is_xpu
from sglang.srt.utils.common import ceil_div

MQA_LOGITS_BYTES_PER_ELEM = 4
MQA_LOGITS_BF16_BYTES_PER_ELEM = 2
MQA_LOGITS_STATIC_SKIP_ELEMS = 8_000_000
MQA_LOGITS_TOTAL_MEM_FRACTION = 0.3
# aiter's fp8_mqa_logits only compiles below 2 GiB of logits (buffer_store).
MQA_LOGITS_MAX_BYTES_ROCM = 2**31 - 1
# DeepGEMM pads the logits row stride to 1024 bytes, i.e. 256 fp32 / 512 bf16 cols.
MQA_LOGITS_ROW_ALIGN_ELEMS = 256
MQA_LOGITS_MAX_INT32_ELEMS = (1 << 31) - 1
MQA_LOGITS_CAPTURE_MAX_BYTES = 1 << 30
MQA_LOGITS_STRIDE_ALIGN_BYTES = 1024
MQA_LOGITS_DEEPGEMM_BLOCK_KV = 384
MQA_LOGITS_SCRATCH_MAX_BYTES = 4 * (1 << 30)
MQA_LOGITS_SCRATCH_MIN_BYTES = 256 * (1 << 20)

_MQA_LOGITS_SCRATCH_POOLS: Dict[int, Tuple[object, int]] = {}


def mqa_logits_free_mem_fraction() -> float:
    return envs.SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION.get()


def mqa_logits_needs_budget_check(*, num_rows: int, num_cols: int) -> bool:
    return num_rows * num_cols >= MQA_LOGITS_STATIC_SKIP_ELEMS


def mqa_logits_row_bytes(num_cols: int) -> int:
    aligned_cols = (
        ceil_div(num_cols, MQA_LOGITS_ROW_ALIGN_ELEMS) * MQA_LOGITS_ROW_ALIGN_ELEMS
    )
    return aligned_cols * MQA_LOGITS_BYTES_PER_ELEM


def mqa_logits_max_rows_for_int32(num_cols: int) -> int:
    cols = ceil_div(num_cols, MQA_LOGITS_ROW_ALIGN_ELEMS) * MQA_LOGITS_ROW_ALIGN_ELEMS
    return max(1, MQA_LOGITS_MAX_INT32_ELEMS // max(cols, 1))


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


def mqa_logits_budget_bytes(*, device_index: int, allow_sync: bool) -> int:
    """Static budget capped by current free memory; mem_get_info syncs, so
    callers pass allow_sync=False under CUDA graph capture.

    Deterministic inference uses the static budget alone: free memory changes
    from run to run, so a budget capped by it would change how the indexers
    split the logits into row chunks, and with it the result."""
    budget = mqa_logits_static_budget_bytes(device_index=device_index)
    if (
        allow_sync
        and not is_xpu()
        and not get_exec().deterministic.enable_deterministic_inference
    ):
        free_mem, _ = get_device_module().mem_get_info(device_index)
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


def mqa_logits_paged_chunk_units(
    *,
    num_units: int,
    unit_rows: int,
    max_seq_len: int,
    get_budget_bytes,
    rocm: bool,
    max_units_per_call=None,
) -> Optional[int]:
    if num_units <= 0 or unit_rows <= 0 or max_seq_len <= 0:
        return None
    num_rows, row_bytes = num_units * unit_rows, mqa_logits_row_bytes(max_seq_len)
    max_u, max_r = num_units, mqa_logits_max_rows_for_int32(max_seq_len)
    if num_rows > max_r:
        max_u = min(max_u, max(1, max_r // unit_rows))
    if max_units_per_call is not None and num_units > max_units_per_call:
        max_u = min(max_u, max(1, max_units_per_call))
    if mqa_logits_needs_budget_check(num_rows=num_rows, num_cols=max_seq_len):
        b = get_budget_bytes()
        b = min(b, MQA_LOGITS_MAX_BYTES_ROCM) if rocm else b
        if num_rows * row_bytes > b:
            max_u = min(max_u, max(1, max(1, b // max(row_bytes, 1)) // unit_rows))
    return int(max_u) if max_u < num_units else None


def mqa_logits_aligned_row_bytes(
    num_cols: int, *, elem_bytes: int = MQA_LOGITS_BYTES_PER_ELEM
) -> int:
    sa = MQA_LOGITS_STRIDE_ALIGN_BYTES // elem_bytes
    return ceil_div(num_cols + MQA_LOGITS_DEEPGEMM_BLOCK_KV, sa) * sa * elem_bytes


def mqa_logits_alloc_bytes(
    *,
    num_rows: int,
    num_cols: int,
    elem_bytes: int = MQA_LOGITS_BYTES_PER_ELEM,
    block_q: int = 4,
) -> int:
    rb = mqa_logits_aligned_row_bytes(num_cols, elem_bytes=elem_bytes)
    return ceil_div(num_rows, block_q) * block_q * rb


def mqa_logits_aligned_rows_per_chunk(
    *,
    num_rows: int,
    num_cols: int,
    budget_bytes: int,
    elem_bytes: int = MQA_LOGITS_BYTES_PER_ELEM,
    block_q: int = 4,
    sm_count=None,
) -> int:
    rb = mqa_logits_aligned_row_bytes(num_cols, elem_bytes=elem_bytes)
    max_blocks = budget_bytes // max(rb * block_q, 1)
    if max_blocks < 1:
        return 1
    max_rows = min(num_rows, int(max_blocks * block_q))
    if sm_count and max_rows < num_rows and max_rows >= sm_count * block_q:
        return (max_rows // (sm_count * block_q)) * (sm_count * block_q)
    bal = ceil_div(ceil_div(num_rows, ceil_div(num_rows, max_rows)), block_q) * block_q
    return min(max_rows, bal)


@contextmanager
def mqa_logits_scratch_pool_ctx(
    device_index: int,
    *,
    alloc_bytes: int,
    cap_bytes: int,
    is_capture_mode: bool = False,
    min_bytes: int = MQA_LOGITS_SCRATCH_MIN_BYTES,
) -> Iterator[None]:
    cap = min(cap_bytes, MQA_LOGITS_SCRATCH_MAX_BYTES)
    ok = (
        0 < alloc_bytes <= cap
        and cap_bytes > 0
        and not is_capture_mode
        and torch.cuda.is_available()
        and hasattr(torch.cuda, "MemPool")
        and hasattr(torch.cuda, "use_mem_pool")
        and not torch.cuda.is_current_stream_capturing()
    )
    if not ok:
        yield
        return
    entry = _MQA_LOGITS_SCRATCH_POOLS.get(device_index)
    if entry is None:
        if min(alloc_bytes, cap) < min_bytes:
            yield
            return
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            slab = torch.empty(
                (cap,), dtype=torch.uint8, device=torch.device("cuda", device_index)
            )
            del slab
        _MQA_LOGITS_SCRATCH_POOLS[device_index] = (pool, cap)
    else:
        pool, pool_cap = entry
        if alloc_bytes > pool_cap:
            yield
            return
    with torch.cuda.use_mem_pool(pool):
        yield
