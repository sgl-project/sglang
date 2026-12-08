"""DSA target-verify input pack: the sparse-attention page table and the FP8 query in one launch.

Replaces, bit for bit, the launches a PAGED target-verify layer issues before
TileLang sparse MLA on an FP8 latent cache:

  transform_index_page_table_prefill(page_table_is_expanded=True)   1 launch
  torch.cat((q_nope, q_rope)) of a query passed in two parts        1 launch
  pad the table with -1 to the 64-column index block                2 launches
  q.to(kv.dtype)                                                    1 launch

Coverage: a BF16 query in any dense layout (the absorbed query reaches
forward_extend as a rows-first view of a [heads, rows, dim] tensor), int32
tables of any width and stride, a one-byte destination dtype, and the
target-verify form of cu_seqlens_q (one step per live row). Anything else
stays on the launches above.
"""

import torch
import triton
import triton.language as tl

_BF16_PATTERNS = 1 << 16
_CAST_TABLES: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def bf16_cast_table(device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    """uint8[65536]: entry ``p`` is the byte of ``bf16(bits=p).to(dtype)``.

    The table is the device's own ``Tensor.to`` evaluated on every BF16 bit
    pattern, so a lookup reproduces that cast for any input, special values
    included. Built once per (device, dtype); call it outside CUDA-graph capture.

    A table rather than Triton's own BF16 -> FP8 store cast: on gfx950 that
    cast differs from ``Tensor.to`` on 30,639 of the 65,536 patterns. It
    saturates every |x| >= 466 and both infinities to +-448, where torch
    stores the NaN byte, and stores another NaN byte for the positive NaNs.
    """
    assert dtype.itemsize == 1, dtype
    # the device with its index, as tensors report it
    device = torch.empty(0, device=device).device
    table = _CAST_TABLES.get((device, dtype))
    if table is None:
        # int16 values in bit-pattern order: 0x0000..0x7FFF, then 0x8000..0xFFFF
        bits = torch.cat(
            (
                torch.arange(0, 1 << 15, dtype=torch.int16),
                torch.arange(-(1 << 15), 0, dtype=torch.int16),
            )
        ).to(device)
        table = bits.view(torch.bfloat16).to(dtype).view(torch.uint8)
        _CAST_TABLES[(device, dtype)] = table
    return table


# Batch size and context length do not add compiles: the query size, its row
# and head strides (the head stride of a heads-first query is rows * dim), the
# row count and the page-table row stride (the context length of an eager
# expanded table) are not specialized. As with
# transform_index_page_table_prefill_kernel, the top-k strides and each
# pointer's alignment still key the compile.
@triton.jit(
    do_not_specialize=[
        "q_numel",
        "q_stride_0",
        "q_stride_1",
        "num_live_steps",
        "page_table_stride_0",
    ]
)
def _dsa_verify_input_pack_kernel(
    q_bits_ptr,
    cast_table_ptr,
    q_out_ptr,
    topk_indices_ptr,
    page_table_ptr,
    cu_seqlens_q_ptr,
    result_ptr,
    q_numel,
    q_stride_0,
    q_stride_1,
    q_stride_2,
    num_live_steps,
    page_table_stride_0,
    page_table_stride_1: tl.constexpr,
    topk_indices_stride_0: tl.constexpr,
    topk_indices_stride_1: tl.constexpr,
    TOPK: tl.constexpr,
    PADDED_TOPK: tl.constexpr,
    TILES_PER_ROW: tl.constexpr,
    Q_HEADS: tl.constexpr,
    Q_DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    pid = tl.program_id(0)
    q_blocks = (q_numel + BLOCK_Q - 1) // BLOCK_Q
    if pid < q_blocks:
        # Query: look every BF16 bit pattern up in the cast table. elems index
        # the contiguous [rows, heads, dim] output; the source may be any view.
        elems = pid * BLOCK_Q + tl.arange(0, BLOCK_Q)
        in_q = elems < q_numel
        source = (
            (elems // (Q_HEADS * Q_DIM)) * q_stride_0
            + ((elems // Q_DIM) % Q_HEADS) * q_stride_1
            + (elems % Q_DIM) * q_stride_2
        )
        q_bits = tl.load(q_bits_ptr + source, mask=in_q, other=0)
        pattern = q_bits.to(tl.int32) & 0xFFFF
        q_byte = tl.load(cast_table_ptr + pattern, mask=in_q, other=0)
        tl.store(q_out_ptr + elems, q_byte, mask=in_q)
    else:
        # Page table: transform_index_page_table_prefill_kernel over an expanded
        # table (one page-table row per query row), then -1 up to PADDED_TOPK.
        # cu_seqlens_q is arange, so its last entry is the live row count.
        tile = pid - q_blocks
        row = tile // TILES_PER_ROW
        cols = (tile % TILES_PER_ROW) * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
        live_rows = tl.load(cu_seqlens_q_ptr + num_live_steps)
        live = (cols < TOPK) & (row < live_rows)
        logical = tl.load(
            topk_indices_ptr
            + row * topk_indices_stride_0
            + cols * topk_indices_stride_1,
            mask=live,
            other=-1,
        )
        selected = live & (logical >= 0)
        physical = tl.load(
            page_table_ptr + row * page_table_stride_0 + logical * page_table_stride_1,
            mask=selected,
            other=-1,
        )
        tl.store(
            result_ptr + row * PADDED_TOPK + cols, physical, mask=cols < PADDED_TOPK
        )


def dsa_verify_input_pack(
    q: torch.Tensor,
    topk_indices: torch.Tensor,
    page_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cast_table: torch.Tensor,
    fp8_dtype: torch.dtype,
    index_block: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The FP8 query and the padded physical page table of a target-verify layer.

    Args:
        q: bf16 [rows, heads, dim], contiguous or any dense view.
        topk_indices: int32 [rows, topk], logical token indices, -1 where unused.
        page_table: int32 [>= rows, context], expanded to one row per query row.
        cu_seqlens_q: contiguous int32 ``arange(live_rows + 1)``, the
            target-verify form with one step per live row, ``live_rows <= rows``.
            Only its last entry is read, on the device.
        cast_table: ``bf16_cast_table(q.device, fp8_dtype)``.
        index_block: the page table is -1 padded to a multiple of this width.

    Returns:
        ``q.to(fp8_dtype)`` and int32 [rows, ceil(topk / index_block) * index_block].
        Rows at or after ``live_rows`` are -1. For that ``cu_seqlens_q`` and
        ``sum(extend_lens) == live_rows`` the table equals
        ``transform_index_page_table_prefill(page_table, topk_indices,
        extend_lens, output_num_tokens=rows, page_table_is_expanded=True,
        cu_seqlens_q=cu_seqlens_q)`` followed by the -1 padding. For any other
        ``cu_seqlens_q`` the two differ: the transform walks every
        ``[cu[i], cu[i + 1])`` and leaves the rows it skips uninitialized.
    """
    assert q.dtype == torch.bfloat16 and q.ndim == 3
    assert topk_indices.dtype == torch.int32 and topk_indices.ndim == 2
    assert page_table.dtype == torch.int32 and page_table.ndim == 2
    assert cu_seqlens_q.dtype == torch.int32 and cu_seqlens_q.ndim == 1
    assert cu_seqlens_q.is_contiguous() and cu_seqlens_q.numel() >= 1
    assert cast_table.dtype == torch.uint8 and cast_table.numel() == _BF16_PATTERNS
    rows, topk = topk_indices.shape
    assert rows == q.shape[0] and topk > 0 and page_table.shape[0] >= rows
    # the kernel indexes the query's storage with int32 offsets
    q_span = sum(
        (size - 1) * stride for size, stride in zip(q.shape, q.stride(), strict=True)
    )
    assert q.numel() < 2**31 and q_span < 2**31

    padded_topk = triton.cdiv(topk, index_block) * index_block
    q_fp8 = torch.empty(q.shape, device=q.device, dtype=fp8_dtype)
    result = torch.empty((rows, padded_topk), device=q.device, dtype=torch.int32)
    if rows == 0:
        return q_fp8, result

    block_q, block_topk = 256, 256
    tiles_per_row = triton.cdiv(padded_topk, block_topk)
    grid = (triton.cdiv(q.numel(), block_q) + rows * tiles_per_row,)
    _dsa_verify_input_pack_kernel[grid](
        q.view(torch.int16),
        cast_table,
        q_fp8.view(torch.uint8),
        topk_indices,
        page_table,
        cu_seqlens_q,
        result,
        q.numel(),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        cu_seqlens_q.numel() - 1,
        page_table.stride(0),
        page_table.stride(1),
        topk_indices.stride(0),
        topk_indices.stride(1),
        TOPK=topk,
        PADDED_TOPK=padded_topk,
        TILES_PER_ROW=tiles_per_row,
        Q_HEADS=q.shape[1],
        Q_DIM=q.shape[2],
        BLOCK_Q=block_q,
        BLOCK_TOPK=block_topk,
        num_warps=2,
    )
    return q_fp8, result
