from itertools import accumulate
from typing import List, Optional

import torch
import triton
import triton.language as tl

_MAX_CUDA_GRID_Y = 65535


@triton.jit(do_not_specialize=["row_stride", "result_row_stride"])
def transform_index_page_table_dcp_kernel(
    page_table_ptr,
    result_ptr,
    counts_ptr,
    row_stride,
    result_row_stride,
    DCP_SIZE: tl.constexpr,
    DCP_RANK: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_TOPK)
    slots = tl.load(
        page_table_ptr + row * row_stride + offsets.to(tl.int64),
        mask=offsets < TOPK,
        other=-1,
    )
    owned = (slots >= 0) & (slots % DCP_SIZE == DCP_RANK)
    packed_offsets = tl.cumsum(owned.to(tl.int32), axis=0) - 1
    count = tl.sum(owned.to(tl.int32), axis=0)
    res_base = result_ptr + row * result_row_stride
    tl.store(res_base + packed_offsets.to(tl.int64), slots // DCP_SIZE, mask=owned)
    tl.store(
        res_base + (count + offsets).to(tl.int64),
        -1,
        mask=offsets < TOPK - count,
    )
    tl.store(counts_ptr + row, count)


def transform_index_page_table_dcp(
    page_table: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if page_table.ndim != 2:
        raise ValueError(f"Expected 2D page_table, got {page_table.ndim}D")
    if dcp_size <= 0:
        raise ValueError(f"dcp_size must be positive, got {dcp_size}")
    if not (0 <= dcp_rank < dcp_size):
        raise ValueError(f"dcp_rank must be in [0, {dcp_size}), got {dcp_rank}")
    num_rows, topk = page_table.shape
    result = torch.empty(
        (num_rows, topk), dtype=page_table.dtype, device=page_table.device
    )
    counts = torch.empty(num_rows, dtype=torch.int32, device=page_table.device)
    if num_rows == 0 or topk == 0:
        return result, counts.zero_()
    assert page_table.stride(1) == 1
    transform_index_page_table_dcp_kernel[(num_rows,)](
        page_table,
        result,
        counts,
        page_table.stride(0),
        result.stride(0),
        DCP_SIZE=dcp_size,
        DCP_RANK=dcp_rank,
        TOPK=topk,
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=4,
    )
    return result, counts


@triton.jit(do_not_specialize=["row_stride"])
def prepare_trtllm_nope_sparse_metadata_kernel(
    page_table_ptr: torch.Tensor,
    topk_lens_ptr: torch.Tensor,
    row_stride,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_TOPK)
    valid = offsets < TOPK
    indices = tl.load(
        page_table_ptr + row * row_stride + offsets.to(tl.int64),
        mask=valid,
        other=-1,
    )
    topk_len = tl.sum((valid & (indices >= 0)).to(tl.int32), axis=0)

    # TRTLLM-GEN's native H512 dynamic sparse kernel produces NaNs for an
    # empty row. CUDA-graph padding rows are never consumed, so point them at
    # a valid dummy token and run a one-element attention instead.
    is_empty = topk_len == 0
    tl.store(page_table_ptr + row * row_stride, 0, mask=is_empty)
    tl.store(topk_lens_ptr + row, tl.maximum(topk_len, 1))


def prepare_trtllm_nope_sparse_metadata(
    page_table: torch.Tensor,
) -> torch.Tensor:
    """Build per-query active top-k lengths for native H512 TRTLLM-GEN MLA.

    ``page_table`` must contain packed valid token locations followed by ``-1``
    padding. The tensor is only modified for fully empty CUDA-graph padding
    rows, whose first entry is replaced with the valid dummy token location 0.
    """
    assert page_table.ndim == 2
    assert page_table.dtype == torch.int32
    assert page_table.is_contiguous()
    num_rows, topk = page_table.shape
    topk_lens = torch.empty(num_rows, dtype=torch.int32, device=page_table.device)
    if num_rows == 0:
        return topk_lens
    if topk == 0:
        return topk_lens.fill_(1)
    block_topk = triton.next_power_of_2(topk)
    prepare_trtllm_nope_sparse_metadata_kernel[(num_rows,)](
        page_table,
        topk_lens,
        page_table.stride(0),
        TOPK=topk,
        BLOCK_TOPK=block_topk,
        num_warps=8,
    )
    return topk_lens


def _allocate_prefill_result(
    topk_indices: torch.Tensor,
    real_num_tokens: int,
    output_num_tokens: Optional[int],
) -> torch.Tensor:
    topk_num_tokens = topk_indices.shape[0]
    if output_num_tokens is None:
        output_num_tokens = topk_num_tokens

    assert real_num_tokens <= topk_num_tokens, (
        f"sum(extend_lens_cpu) ({real_num_tokens}) exceeds "
        f"topk_indices rows ({topk_num_tokens})"
    )
    assert topk_num_tokens <= output_num_tokens, (
        f"topk_indices rows ({topk_num_tokens}) exceeds "
        f"output_num_tokens ({output_num_tokens})"
    )

    result = torch.empty(
        (output_num_tokens, topk_indices.shape[1]),
        dtype=torch.int32,
        device=topk_indices.device,
    )
    if real_num_tokens < output_num_tokens:
        result[real_num_tokens:].fill_(-1)
    return result


@triton.jit(do_not_specialize=["page_table_row_stride", "page_table_width"])
def transform_index_page_table_decode_kernel(
    page_table_ptr: torch.Tensor,
    topk_indices_ptr: torch.Tensor,
    result_ptr: torch.Tensor,
    page_size: tl.constexpr,
    page_table_row_stride,
    page_table_width,
):
    TOPK: tl.constexpr = 2048
    req_id = tl.program_id(0).to(tl.int64)
    page_table_ptr = page_table_ptr + req_id * page_table_row_stride
    topk_indices_ptr = topk_indices_ptr + req_id * TOPK
    result_ptr = result_ptr + req_id * TOPK

    offset = tl.arange(0, TOPK)  # topk should be 2048
    loaded_topk_indices = tl.load(topk_indices_ptr + offset)
    mask = (loaded_topk_indices >= 0) & (loaded_topk_indices < page_table_width)
    loaded_kv_indices = tl.load(
        page_table_ptr + loaded_topk_indices.to(tl.int64), mask=mask, other=-1
    )
    tl.store(result_ptr + offset, loaded_kv_indices)


@triton.jit(
    do_not_specialize=[
        "page_table_row_stride",
        "page_table_col_stride",
        "page_table_width",
        "topk_indices_stride_0",
        "topk_indices_stride_1",
        "result_stride_0",
        "result_stride_1",
    ]
)
def transform_index_page_table_decode_tiled_kernel(
    page_table_ptr: torch.Tensor,
    topk_indices_ptr: torch.Tensor,
    result_ptr: torch.Tensor,
    page_table_row_stride,
    page_table_col_stride,
    page_table_width,
    topk_indices_stride_0,
    topk_indices_stride_1,
    result_stride_0,
    result_stride_1,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    """Width-generic form of the kernel above.

    The 2048 variant folds the row stride into a compile-time TOPK and covers a
    whole row with one unmasked `tl.arange`, which needs TOPK to be a power of
    two. k-pool widths are not: `index_topk + index_kpool - 1` is 2051 for
    GLM-5.3-Flash. Tile the row instead and carry the strides explicitly.
    """
    req_id = tl.program_id(0).to(tl.int64)
    topk_offsets = tl.program_id(1) * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    in_row = topk_offsets < TOPK
    topk_offsets_i64 = topk_offsets.to(tl.int64)

    loaded_topk_indices = tl.load(
        topk_indices_ptr
        + req_id * topk_indices_stride_0
        + topk_offsets_i64 * topk_indices_stride_1,
        mask=in_row,
        other=-1,
    )
    selected = (
        in_row & (loaded_topk_indices >= 0) & (loaded_topk_indices < page_table_width)
    )
    loaded_kv_indices = tl.load(
        page_table_ptr
        + req_id * page_table_row_stride
        + loaded_topk_indices.to(tl.int64) * page_table_col_stride,
        mask=selected,
        other=-1,
    )
    tl.store(
        result_ptr + req_id * result_stride_0 + topk_offsets_i64 * result_stride_1,
        loaded_kv_indices,
        mask=in_row,
    )


# Expanded EAGLE page tables are contiguous, so their row stride changes with
# the exact context length. Treating it as constexpr creates one cubin per
# observed length and grows the loaded-module set in long-lived processes.
@triton.jit(
    do_not_specialize=["page_table_stride_0", "page_table_width", "num_q_tiles"]
)
def transform_index_page_table_prefill_kernel(
    page_table_ptr: torch.Tensor,
    topk_indices_ptr: torch.Tensor,
    cu_seqlens_q_ptr: torch.Tensor,
    result_ptr: torch.Tensor,
    page_table_stride_0,
    page_table_stride_1: tl.constexpr,
    page_table_width,
    num_q_tiles,
    topk_indices_stride_0: tl.constexpr,
    topk_indices_stride_1: tl.constexpr,
    result_stride_0: tl.constexpr,
    result_stride_1: tl.constexpr,
    PAGE_TABLE_IS_EXPANDED: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    request_id = tl.program_id(0)
    topk_offsets = tl.program_id(2) * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    topk_offsets_i64 = topk_offsets.to(tl.int64)

    query_start = tl.load(cu_seqlens_q_ptr + request_id)
    query_end = tl.load(cu_seqlens_q_ptr + request_id + 1)
    q_stride = tl.num_programs(1)
    q_tile = tl.program_id(1)

    while q_tile < num_q_tiles:
        tile_start = query_start + q_tile * BLOCK_Q
        if tile_start < query_end:
            token_indices = tile_start + tl.arange(0, BLOCK_Q)
            mask = (token_indices[:, None] < query_end) & (topk_offsets[None, :] < TOPK)
            token_indices_i64 = token_indices.to(tl.int64)

            loaded_topk_indices = tl.load(
                topk_indices_ptr
                + token_indices_i64[:, None] * topk_indices_stride_0
                + topk_offsets_i64[None, :] * topk_indices_stride_1,
                mask=mask,
                other=-1,
            )
            valid_topk_mask = (
                mask
                & (loaded_topk_indices >= 0)
                & (loaded_topk_indices < page_table_width)
            )

            if PAGE_TABLE_IS_EXPANDED:
                page_table_rows_i64 = token_indices_i64
            else:
                page_table_rows_i64 = token_indices_i64 * 0 + request_id.to(tl.int64)
            loaded_kv_indices = tl.load(
                page_table_ptr
                + page_table_rows_i64[:, None] * page_table_stride_0
                + loaded_topk_indices.to(tl.int64) * page_table_stride_1,
                mask=valid_topk_mask,
                other=-1,
            )
            tl.store(
                result_ptr
                + token_indices_i64[:, None] * result_stride_0
                + topk_offsets_i64[None, :] * result_stride_1,
                loaded_kv_indices,
                mask=mask,
            )
        q_tile += q_stride


def transform_index_page_table_decode(
    page_table: torch.Tensor,
    topk_indices: torch.Tensor,
    result: Optional[torch.Tensor] = None,
    page_size: int = 1,
) -> torch.Tensor:
    """
    Transform the page table according to topk indices for sparse topk attention.
    Args:
        page_table: [qo_len, max_seqlen_k], the original page table
        topk_indices: [qo_len, topk], the topk indices for each query position
    Returns:
        transformed_page_table: [qo_len, topk], the transformed page table
        For out-of-bound indices in topk_indices, this should be filled with -1.
    """
    assert page_size == 1
    assert page_table.ndim == 2 and topk_indices.ndim == 2
    assert page_table.shape[0] == topk_indices.shape[0]
    qo_len = topk_indices.shape[0]
    topk = topk_indices.shape[1]
    if result is None:
        result = torch.empty(
            (qo_len, topk), dtype=torch.int32, device=topk_indices.device
        )
    else:
        assert result.shape == topk_indices.shape
    if qo_len == 0 or topk == 0:
        return result
    if (
        topk == 2048
        and topk_indices.is_contiguous()
        and result.is_contiguous()
        and page_table.stride(1) == 1
    ):
        # Keep the single-program path for the unpooled contiguous width, which
        # covers a whole row per program with no column masking.
        transform_index_page_table_decode_kernel[(qo_len,)](
            page_table,
            topk_indices,
            result,
            page_size,
            page_table_row_stride=page_table.stride(0),
            page_table_width=page_table.shape[1],
        )
        return result

    block_topk = 256
    transform_index_page_table_decode_tiled_kernel[
        (qo_len, triton.cdiv(topk, block_topk))
    ](
        page_table,
        topk_indices,
        result,
        page_table.stride(0),
        page_table.stride(1),
        page_table.shape[1],
        topk_indices.stride(0),
        topk_indices.stride(1),
        result.stride(0),
        result.stride(1),
        TOPK=topk,
        BLOCK_TOPK=block_topk,
        num_warps=4,
    )
    return result


def transform_index_page_table_prefill(
    page_table: torch.Tensor,
    topk_indices: torch.Tensor,
    extend_lens_cpu: List[int],
    page_size: int = 1,
    output_num_tokens: Optional[int] = None,
    page_table_is_expanded: bool = False,
    cu_seqlens_q: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert page_size == 1
    assert page_table.ndim == 2
    assert topk_indices.ndim == 2
    assert topk_indices.shape[1] > 0
    real_num_tokens = sum(extend_lens_cpu)
    result = _allocate_prefill_result(topk_indices, real_num_tokens, output_num_tokens)
    if real_num_tokens == 0:
        return result

    max_extend_len = max(extend_lens_cpu)
    block_q = 1 if max_extend_len == 1 else 2 if max_extend_len == 2 else 4
    block_topk = 256
    if cu_seqlens_q is None:
        cu_seqlens_q = torch.tensor(
            [0, *accumulate(extend_lens_cpu)],
            dtype=torch.int32,
            device=topk_indices.device,
        )
    num_q_tiles = triton.cdiv(max_extend_len, block_q)
    grid = (
        cu_seqlens_q.shape[0] - 1,
        min(num_q_tiles, _MAX_CUDA_GRID_Y),
        triton.cdiv(topk_indices.shape[1], block_topk),
    )
    transform_index_page_table_prefill_kernel[grid](
        page_table,
        topk_indices,
        cu_seqlens_q,
        result,
        page_table.stride(0),
        page_table.stride(1),
        page_table.shape[1],
        num_q_tiles,
        topk_indices.stride(0),
        topk_indices.stride(1),
        result.stride(0),
        result.stride(1),
        PAGE_TABLE_IS_EXPANDED=page_table_is_expanded,
        TOPK=topk_indices.shape[1],
        BLOCK_Q=block_q,
        BLOCK_TOPK=block_topk,
        num_warps=4,
    )
    return result
