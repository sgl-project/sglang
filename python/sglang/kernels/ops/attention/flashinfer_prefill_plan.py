"""FlashInfer's FA2 batch-prefill plan, built on the device.

``BatchPrefillWithPagedKVCacheWrapper.plan`` reads the query and KV lengths back
to the host, computes how the kernel splits the work and uploads the tables.
Behind a running graph that read blocks until the graph has finished. For a
wrapper captured in a CUDA graph the layout of the tables is fixed, so one launch
can write the same tables from the device lengths.
"""

import torch
import triton
import triton.language as tl

# The tables follow PrefillPlanInfo and PrefillSplitQOKVIndptr in FlashInfer's
# scheduler.cuh. Add a version here only after comparing that file.
SUPPORTED_FLASHINFER_VERSIONS = frozenset({"0.7.7", "0.7.8"})


@triton.jit
def _ceil_div(a, b):
    return (a + b - 1) // b


@triton.jit
def _batch_prefill_plan_kernel(
    qo_indptr,
    kv_indptr,
    qo_indptr_out,
    kv_indptr_out,
    request_indices,
    qo_tile_indices,
    kv_tile_indices,
    block_valid_mask,
    merge_indptr,
    o_indptr,
    kv_chunk_size,
    batch_size,
    grid_size,
    split_budget,
    group_size,
    window_tokens,
    min_chunk: tl.constexpr,
    CTA_TILE_Q: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_BS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_GRID: tl.constexpr,
):
    req = tl.program_id(0)
    ids = tl.arange(0, BLOCK_BS)
    live = ids < batch_size
    qo_lo = tl.load(qo_indptr + ids, mask=live, other=0)
    qo_hi = tl.load(qo_indptr + ids + 1, mask=live, other=0)
    kv_lo = tl.load(kv_indptr + ids, mask=live, other=0)
    kv_hi = tl.load(kv_indptr + ids + 1, mask=live, other=0)
    rows = qo_hi - qo_lo
    tiles = _ceil_div(rows * group_size, CTA_TILE_Q)
    # What a query tile reads at most: the window and the tile.
    kv_len = tl.maximum(tl.minimum(kv_hi - kv_lo, window_tokens), 1)

    # PrefillBinarySearchKVChunkSize: the smallest chunk that fits the budget.
    low = batch_size * 0 + min_chunk
    high = tl.max(tl.where(live, kv_len, 1), axis=0)
    for _ in range(SEARCH_STEPS):
        mid = (low + high) // 2
        need = tl.sum(tl.where(live, tiles * _ceil_div(kv_len, mid), 0), axis=0)
        searching = low < high
        fits = need <= split_budget
        new_low = tl.where(searching & (~fits), mid + 1, low)
        high = tl.where(searching & fits, mid, high)
        low = new_low
    chunk = low

    chunks = _ceil_div(kv_len, chunk)
    blocks = tl.where(live, tiles * chunks, 0)
    partial = tl.where(live, rows * chunks, 0)
    before = ids < req
    here = ids == req
    first_block = tl.sum(tl.where(before, blocks, 0), axis=0)
    first_partial = tl.sum(tl.where(before, partial, 0), axis=0)
    my_blocks = tl.sum(tl.where(here, blocks, 0), axis=0)
    my_partial = tl.sum(tl.where(here, partial, 0), axis=0)
    my_chunks = tl.sum(tl.where(here, chunks, 0), axis=0)
    my_rows = tl.sum(tl.where(here, rows, 0), axis=0)
    my_first_row = tl.sum(tl.where(here, qo_lo, 0), axis=0)

    grid = tl.arange(0, BLOCK_GRID)
    # The planner refuses a batch that passes the grid; the search keeps to it.
    mine = (grid < my_blocks) & (first_block + grid < grid_size)
    tl.store(request_indices + first_block + grid, req, mask=mine)
    tl.store(qo_tile_indices + first_block + grid, grid // my_chunks, mask=mine)
    tl.store(kv_tile_indices + first_block + grid, grid % my_chunks, mask=mine)

    row = tl.arange(0, BLOCK_ROWS)
    tl.store(
        merge_indptr + my_first_row + row + 1,
        first_partial + (row + 1) * my_chunks,
        mask=row < my_rows,
    )
    tl.store(o_indptr + req + 1, first_partial + my_partial)
    if req == 0:
        tl.store(merge_indptr, 0)
        tl.store(o_indptr, 0)
        tl.store(kv_chunk_size, chunk)
        total = tl.sum(blocks, axis=0)
        tl.store(
            block_valid_mask + grid, (grid < total).to(tl.int8), mask=grid < grid_size
        )
        tl.store(qo_indptr_out + ids + 1, qo_hi, mask=live)
        tl.store(kv_indptr_out + ids + 1, kv_hi, mask=live)
        tl.store(qo_indptr_out, 0)
        tl.store(kv_indptr_out, 0)


def supports_batch_prefill_plan(
    plan_info, *, rows: int, group_size: int, num_kv_heads: int, num_sm: int
) -> bool:
    """Whether ``write_batch_prefill_plan`` can refill this captured plan of ``rows``
    query rows per request."""
    if plan_info is None or len(plan_info) != 15:
        return False
    grid_size, total_rows, _, cta_tile_q = (int(x) for x in plan_info[:4])
    enable_cuda_graph, split_kv = plan_info[13:15]
    if not enable_cuda_graph or not split_kv or total_rows % rows:
        return False
    tiles = total_rows // rows * -(-rows * group_size // cta_tile_q)
    return grid_size >= max(tiles, 2 * num_sm // num_kv_heads)


def write_batch_prefill_plan(
    *,
    plan_info,
    int_workspace: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    qo_indptr_out: torch.Tensor,
    kv_indptr_out: torch.Tensor,
    max_rows_per_request: int,
    group_size: int,
    num_kv_heads: int,
    num_sm: int,
    max_kv_len: int,
    window_left: int,
) -> None:
    """Write the tables of ``plan()`` for these lengths (page size 1) into
    ``int_workspace``, at the offsets of the captured ``plan_info``, and the two
    indptrs into the buffers the captured kernels read."""
    # PrefillPlanInfo::ToVector
    grid_size, total_rows, _, cta_tile_q = (int(x) for x in plan_info[:4])
    offsets = [int(x) for x in plan_info[4:10]]
    valid_offset, _, split_kv = (int(x) for x in plan_info[12:15])
    if not split_kv:
        raise ValueError("a device plan needs a capture that splits the KV")
    bs = qo_indptr.shape[0] - 1

    def table(offset, n):
        return int_workspace[offset : offset + 4 * n].view(torch.int32)

    requests, qo_tiles, kv_tiles, merge, o_indptr, chunk = (
        table(offset, n)
        for offset, n in zip(
            offsets, (grid_size, grid_size, grid_size, total_rows + 1, bs + 1, 1)
        )
    )
    if window_left >= 0:
        window_tokens = window_left + cta_tile_q
    else:
        window_tokens = max_kv_len
    _batch_prefill_plan_kernel[(bs,)](
        qo_indptr,
        kv_indptr,
        qo_indptr_out,
        kv_indptr_out,
        requests,
        qo_tiles,
        kv_tiles,
        int_workspace[valid_offset : valid_offset + grid_size].view(torch.int8),
        merge,
        o_indptr,
        chunk,
        bs,
        grid_size,
        2 * num_sm // num_kv_heads,
        group_size,
        window_tokens,
        min_chunk=128,
        CTA_TILE_Q=cta_tile_q,
        SEARCH_STEPS=max(max_kv_len, 1).bit_length() + 1,
        BLOCK_BS=triton.next_power_of_2(max(bs, 2)),
        BLOCK_ROWS=triton.next_power_of_2(max_rows_per_request),
        BLOCK_GRID=triton.next_power_of_2(grid_size),
        num_warps=4,
    )
