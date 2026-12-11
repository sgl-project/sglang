"""CUDA kernels and tensor transforms for simple QSA."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.utils import is_hip, is_npu

_is_npu = is_npu()


def average_pool_qsa_keys(key_groups: torch.Tensor) -> torch.Tensor:
    """FP32-average complete key groups shaped ``[groups, ratio, kv_heads, dim]``."""

    if key_groups.ndim != 4:
        raise ValueError(
            "QSA key groups must be [groups, ratio, kv_heads, head_dim], "
            f"got {key_groups.shape}"
        )
    return key_groups.float().mean(dim=1).to(key_groups.dtype)


def qsa_fast_topk(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Select compressed blocks with platform kernels or a Torch reference.

    Return int32 indices of shape [rows, topk], relative to each row's start.
    Valid indices precede any -1 padding.
    """

    lengths = (row_ends - row_starts).to(device=logits.device, dtype=torch.int32)
    starts = row_starts.to(device=logits.device, dtype=torch.int32)
    if _is_npu:
        from sgl_kernel_npu.operators.indexer import qsa_topk as fast_topk

        # Upstream supplies contiguous bounds and finite scores within each
        # valid interval. Unsupported metadata/errors must not silently fall back.
        return fast_topk(logits, lengths, topk, starts)

    if logits.is_cuda:
        if is_batch_invariant_mode_enabled() and not is_hip():
            from flashinfer import TopKTieBreak, top_k_ragged_transform

            return top_k_ragged_transform(
                logits,
                torch.zeros_like(starts),
                lengths,
                topk,
                deterministic=True,
                tie_break=TopKTieBreak.SMALL,
                dsa_graph_safe=True,
                row_starts=starts,
            )
        if topk == 512:
            # Prefer the JIT kernel: it ships with the sglang python package,
            # so top-k 512 works regardless of the installed sgl_kernel version.
            from sglang.kernels.ops.attention.fast_topk import fast_topk

            return fast_topk(logits, lengths, topk=512, row_starts=starts)

        from sgl_kernel import top_k as top_k_module

        supported_topk = getattr(top_k_module, "_FAST_TOPK_SUPPORTED_K", (2048,))
        if topk in supported_topk:
            return top_k_module.fast_topk_v2(
                logits, lengths, topk=topk, row_starts=starts
            )
        raise ValueError(
            f"QSA top-k {topk} is unsupported by sgl_kernel; "
            f"supported values are {supported_topk}"
        )

    # CPU/reference path mirrors the CUDA operator's fixed-width, relative output.
    output = torch.full(
        (logits.shape[0], topk),
        -1,
        dtype=torch.int32,
        device=logits.device,
    )
    for row in range(logits.shape[0]):
        start = int(starts[row])
        length = int(lengths[row])
        width = min(length, topk)
        if width:
            output[row, :width] = torch.topk(
                logits[row, start : start + length], width
            ).indices.to(torch.int32)
    return output


def torch_expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
) -> torch.Tensor:
    """Expand compressed block indices into fixed-width logical token indices."""

    block_topk = (token_topk + compress_ratio - 1) // compress_ratio
    final_topk = token_topk + compress_ratio - 1
    if block_indices.ndim != 2 or block_indices.shape[1] != block_topk:
        raise ValueError(
            f"expected block indices [M, {block_topk}], got "
            f"{tuple(block_indices.shape)}"
        )
    rows = block_indices.shape[0]
    if query_positions.numel() != rows or sequence_lengths.numel() != rows:
        raise ValueError("query positions and sequence lengths must match top-k rows")

    device = block_indices.device
    blocks = block_indices.long()
    offsets = torch.arange(compress_ratio, device=device, dtype=torch.long)
    expanded = blocks.unsqueeze(-1) * compress_ratio + offsets
    expanded = torch.where(
        blocks.unsqueeze(-1) >= 0, expanded, torch.full_like(expanded, -1)
    ).reshape(rows, block_topk * compress_ratio)
    expanded = expanded[:, :token_topk]

    query_positions = query_positions.to(device=device, dtype=torch.long)
    sequence_lengths = sequence_lengths.to(device=device, dtype=torch.long)
    expanded = torch.where(
        (expanded >= 0) & (expanded < sequence_lengths.unsqueeze(1)),
        expanded,
        torch.full_like(expanded, -1),
    )

    tail_offsets = torch.arange(compress_ratio - 1, device=device, dtype=torch.long)
    visible_tokens = query_positions + 1
    tail_start = (
        torch.div(visible_tokens, compress_ratio, rounding_mode="floor")
        * compress_ratio
    )
    tail_count = visible_tokens - tail_start
    tail = tail_start.unsqueeze(1) + tail_offsets.unsqueeze(0)
    tail_valid = (tail_offsets.unsqueeze(0) < tail_count.unsqueeze(1)) & (
        tail < sequence_lengths.unsqueeze(1)
    )
    tail = torch.where(tail_valid, tail, torch.full_like(tail, -1))

    result = torch.cat([expanded, tail], dim=1)
    # Keep all valid entries contiguous. This is required by the FA2 packing path.
    order = torch.arange(final_topk, device=device).unsqueeze(0).expand(rows, -1)
    sort_key = torch.where(result >= 0, order, order + final_topk)
    return result.gather(1, torch.argsort(sort_key, dim=1, stable=True)).to(torch.int32)


@triton.jit
def _expand_qsa_block_indices_kernel(
    block_indices,
    query_positions,
    sequence_lengths,
    output,
    block_stride: tl.constexpr,
    output_stride: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr,
    FINAL_TOPK: tl.constexpr,
    OUTPUT_BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, OUTPUT_BLOCK_SIZE)
    sequence_length = tl.load(sequence_lengths + row)

    source_block_cols = cols // COMPRESS_RATIO
    offsets = cols % COMPRESS_RATIO
    blocks = tl.load(
        block_indices + row * block_stride + source_block_cols,
        mask=(cols < TOKEN_TOPK) & (source_block_cols < BLOCK_TOPK),
        other=-1,
    )
    expanded = blocks * COMPRESS_RATIO + offsets
    expanded_valid = (
        (cols < TOKEN_TOPK)
        & (blocks >= 0)
        & (expanded >= 0)
        & (expanded < sequence_length)
    )

    valid_block_count = tl.sum(
        (
            (cols < BLOCK_TOPK)
            & (
                tl.load(
                    block_indices + row * block_stride + cols,
                    mask=cols < BLOCK_TOPK,
                    other=-1,
                )
                >= 0
            )
        ).to(tl.int32),
        axis=0,
    )
    valid_token_count = tl.minimum(valid_block_count * COMPRESS_RATIO, TOKEN_TOPK)

    query_position = tl.load(query_positions + row)
    visible_tokens = query_position + 1
    tail_start = (visible_tokens // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_offset = cols - valid_token_count
    tail_count = visible_tokens - tail_start
    tail = tail_start + tail_offset
    tail_valid = (
        (tail_offset >= 0)
        & (tail_offset < COMPRESS_RATIO - 1)
        & (tail_offset < tail_count)
        & (tail < sequence_length)
    )

    result = tl.where(
        expanded_valid & (cols < valid_token_count),
        expanded,
        tl.where(tail_valid, tail, -1),
    )
    tl.store(
        output + row * output_stride + cols,
        result,
        mask=cols < FINAL_TOPK,
    )


def triton_expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
) -> torch.Tensor:
    """CUDA fast path for fast_topk_v2 output (valid blocks precede -1 padding)."""
    rows, block_topk = block_indices.shape
    final_topk = token_topk + compress_ratio - 1
    output = torch.empty(
        (rows, final_topk), dtype=torch.int32, device=block_indices.device
    )
    if rows == 0:
        return output
    _expand_qsa_block_indices_kernel[(rows,)](
        block_indices,
        query_positions,
        sequence_lengths,
        output,
        block_indices.stride(0),
        output.stride(0),
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        TOKEN_TOPK=token_topk,
        FINAL_TOPK=final_topk,
        OUTPUT_BLOCK_SIZE=triton.next_power_of_2(final_topk),
        num_warps=8,
    )
    return output


@triton.jit
def _gather_qsa_compressed_keys_kernel(
    compressed,
    output,
    token_slot_table,
    cu_blocks,
    table_stride,
    total_blocks,
    RATIO: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    sequence = tl.program_id(1)
    start = tl.load(cu_blocks + sequence)
    count = tl.load(cu_blocks + sequence + 1) - start
    blocks = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    # The device offsets must agree with the host sizes; never write past them.
    valid = (blocks < count) & (start + blocks < total_blocks)
    # A block's compressed slot is its first token's slot // ratio: the
    # allocator is page-aligned, so the group is contiguous in one page.
    first = tl.load(
        token_slot_table + sequence.to(tl.int64) * table_stride + blocks * RATIO,
        mask=valid,
        other=0,
    ).to(tl.int64)
    cols = tl.arange(0, ROW)
    keys = tl.load(
        compressed + (first // RATIO)[:, None] * ROW + cols[None, :],
        mask=valid[:, None],
    )
    rows = (start + blocks).to(tl.int64)
    tl.store(output + rows[:, None] * ROW + cols[None, :], keys, mask=valid[:, None])


def gather_qsa_compressed_keys(
    compressed: torch.Tensor,
    token_slot_table: torch.Tensor,
    cu_blocks: torch.Tensor,
    total_blocks: int,
    max_blocks: int,
    compress_ratio: int,
) -> torch.Tensor:
    """Every sequence's complete compressed keys, packed in sequence order, in
    one launch: rows ``cu_blocks[i]:cu_blocks[i + 1]`` are sequence ``i``'s
    blocks. ``total_blocks``/``max_blocks`` are host ints."""
    heads, dim = compressed.shape[1:]
    output = compressed.new_empty((total_blocks, heads, dim))
    if total_blocks == 0:
        return output
    # Copy raw bytes: one kernel for every cache dtype (bf16 or FP8).
    row = heads * dim * compressed.element_size()
    assert compressed.is_contiguous() and row == triton.next_power_of_2(row)
    assert token_slot_table.stride(-1) == 1
    block_b = 64
    _gather_qsa_compressed_keys_kernel[
        (triton.cdiv(max_blocks, block_b), cu_blocks.shape[0] - 1)
    ](
        compressed.view(torch.uint8),
        output.view(torch.uint8),
        token_slot_table,
        cu_blocks,
        token_slot_table.stride(0),
        total_blocks,
        RATIO=compress_ratio,
        ROW=row,
        BLOCK_B=block_b,
        num_warps=4,
    )
    return output


def expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
) -> torch.Tensor:
    """Expand compressed blocks with platform kernels or the Torch fallback."""

    block_topk = (token_topk + compress_ratio - 1) // compress_ratio
    if block_indices.ndim != 2 or block_indices.shape[1] != block_topk:
        raise ValueError(
            f"expected block indices [M, {block_topk}], got "
            f"{tuple(block_indices.shape)}"
        )
    rows = block_indices.shape[0]
    if query_positions.numel() != rows or sequence_lengths.numel() != rows:
        raise ValueError("query positions and sequence lengths must match top-k rows")
    if _is_npu:
        from sgl_kernel_npu.operators.indexer import expand_qsa_blocks as expand_blocks

        # The package wrapper owns the model contract and its internal dispatch.
        # Unsupported metadata must not silently enter the generic reference.
        return expand_blocks(
            block_indices,
            query_positions,
            sequence_lengths,
            compress_ratio,
            token_topk,
        )
    if block_indices.is_cuda:
        # The Triton kernel loads positions/lengths as scalars, so any integer
        # dtype works; skip the int64 conversion copies.
        return triton_expand_qsa_block_indices(
            block_indices.contiguous(),
            query_positions.to(device=block_indices.device).contiguous(),
            sequence_lengths.to(device=block_indices.device).contiguous(),
            compress_ratio,
            token_topk,
        )
    return torch_expand_qsa_block_indices(
        block_indices,
        query_positions,
        sequence_lengths,
        compress_ratio,
        token_topk,
    )


def qsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_slots: torch.Tensor,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for sparse GQA over physical token slots."""

    if q.ndim != 3 or k_cache.ndim != 3 or v_cache.ndim != 3:
        raise ValueError("q, k_cache and v_cache must be rank-3 tensors")
    if token_slots.ndim != 2 or token_slots.shape[0] != q.shape[0]:
        raise ValueError(
            "token slots must be [query_tokens, selected_tokens], got "
            f"{token_slots.shape}"
        )
    if q.shape[-1] != k_cache.shape[-1] or q.shape[-1] != v_cache.shape[-1]:
        raise ValueError("Q/K/V head dimensions must match")
    if q.shape[1] % k_cache.shape[1] != 0:
        raise ValueError("query heads must be divisible by KV heads")
    return qsa_sparse_attention_reference(
        q, k_cache, v_cache, token_slots, softmax_scale
    )


def qsa_sparse_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_slots: torch.Tensor,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """Device-agnostic sparse GQA reference."""

    scale = softmax_scale or q.shape[-1] ** -0.5
    outputs = []
    repeats = q.shape[1] // k_cache.shape[1]
    for row in range(q.shape[0]):
        valid = token_slots[row] >= 0
        slots = token_slots[row, valid].long()
        if slots.numel() == 0:
            outputs.append(torch.zeros_like(q[row]))
            continue
        keys = k_cache.index_select(0, slots).repeat_interleave(repeats, dim=1)
        values = v_cache.index_select(0, slots).repeat_interleave(repeats, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), keys.float()) * scale
        probabilities = torch.softmax(scores, dim=-1)
        outputs.append(
            torch.einsum("hk,khd->hd", probabilities, values.float()).to(q.dtype)
        )
    return torch.stack(outputs)


@triton.jit
def _gather_rows_kernel(
    src_ptr,
    dst_ptr,
    idx_ptr,
    stride_row,
    row_elems,
    BLOCK_D: tl.constexpr,
):
    row_id = tl.program_id(0)
    col_block = tl.program_id(1)
    src_row = tl.load(idx_ptr + row_id).to(tl.int64)
    dst_row = row_id.to(tl.int64)
    offs = col_block * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < row_elems
    vals = tl.load(src_ptr + src_row * stride_row + offs, mask=mask)
    tl.store(dst_ptr + dst_row * stride_row + offs, vals, mask=mask)


@triton.jit
def _gather_rows_pair_kernel(
    src_a_ptr,
    src_b_ptr,
    dst_a_ptr,
    dst_b_ptr,
    idx_ptr,
    stride_row,
    row_elems,
    BLOCK_D: tl.constexpr,
):
    row_id = tl.program_id(0)
    col_block = tl.program_id(1)
    src_row = tl.load(idx_ptr + row_id).to(tl.int64)
    dst_row = row_id.to(tl.int64)
    offs = col_block * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < row_elems
    a_vals = tl.load(src_a_ptr + src_row * stride_row + offs, mask=mask)
    b_vals = tl.load(src_b_ptr + src_row * stride_row + offs, mask=mask)
    tl.store(dst_a_ptr + dst_row * stride_row + offs, a_vals, mask=mask)
    tl.store(dst_b_ptr + dst_row * stride_row + offs, b_vals, mask=mask)


@triton.jit
def _gather_qsa_decode_select_metadata_kernel(
    page_table_ptr,
    out_page_table_ptr,
    comp_len_ptr,
    out_comp_len_ptr,
    pos_ptr,
    out_pos_ptr,
    seq_len_ptr,
    out_seq_len_ptr,
    idx_ptr,
    pt_stride_row,
    out_pt_stride_row,
    num_cols,
    BLOCK_C: tl.constexpr,
):
    row_id = tl.program_id(0)
    col_block = tl.program_id(1)
    src_row = tl.load(idx_ptr + row_id).to(tl.int64)
    dst_row = row_id.to(tl.int64)
    if col_block == 0:
        tl.store(out_comp_len_ptr + dst_row, tl.load(comp_len_ptr + src_row))
        tl.store(out_pos_ptr + dst_row, tl.load(pos_ptr + src_row))
        tl.store(out_seq_len_ptr + dst_row, tl.load(seq_len_ptr + src_row))
    if num_cols > 0:
        offs = col_block * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs < num_cols
        vals = tl.load(page_table_ptr + src_row * pt_stride_row + offs, mask=mask)
        tl.store(
            out_page_table_ptr + dst_row * out_pt_stride_row + offs,
            vals,
            mask=mask,
        )


@triton.jit
def _gather_qsa_1d_metadata_kernel(
    a_ptr,
    out_a_ptr,
    b_ptr,
    out_b_ptr,
    c_ptr,
    out_c_ptr,
    idx_ptr,
    num_rows,
    HAS_B: tl.constexpr,
    HAS_C: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < num_rows
    src = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
    tl.store(out_a_ptr + offs, tl.load(a_ptr + src, mask=mask), mask=mask)
    if HAS_B:
        tl.store(out_b_ptr + offs, tl.load(b_ptr + src, mask=mask), mask=mask)
    if HAS_C:
        tl.store(out_c_ptr + offs, tl.load(c_ptr + src, mask=mask), mask=mask)


def gather_qsa_rows(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather rows along dim 0 with a single vectorized Triton kernel on CUDA."""
    num_rows = indices.numel()
    if (
        num_rows == 0
        or not x.is_cuda
        or not x.is_contiguous()
        or not indices.is_contiguous()
    ):
        return x.index_select(0, indices)
    row_elems = x[0].numel()
    if row_elems == 0:
        return x.index_select(0, indices)
    out = torch.empty((num_rows, *x.shape[1:]), dtype=x.dtype, device=x.device)
    block_d = min(1024, triton.next_power_of_2(max(row_elems, 128)))
    _gather_rows_kernel[(num_rows, triton.cdiv(row_elems, block_d))](
        x,
        out,
        indices,
        row_elems,
        row_elems,
        BLOCK_D=block_d,
    )
    return out


def gather_qsa_rows_pair(
    a: torch.Tensor, b: torch.Tensor, indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather matching-shape rows of ``(a, b)`` along dim 0 in one CUDA kernel."""
    num_rows = indices.numel()
    if (
        num_rows == 0
        or not a.is_cuda
        or not b.is_cuda
        or a.shape != b.shape
        or a.dtype != b.dtype
        or not a.is_contiguous()
        or not b.is_contiguous()
        or not indices.is_contiguous()
    ):
        return gather_qsa_rows(a, indices), gather_qsa_rows(b, indices)
    row_elems = a[0].numel()
    if row_elems == 0:
        return a.index_select(0, indices), b.index_select(0, indices)
    out_a = torch.empty((num_rows, *a.shape[1:]), dtype=a.dtype, device=a.device)
    out_b = torch.empty((num_rows, *b.shape[1:]), dtype=b.dtype, device=b.device)
    block_d = min(1024, triton.next_power_of_2(max(row_elems, 128)))
    _gather_rows_pair_kernel[(num_rows, triton.cdiv(row_elems, block_d))](
        a,
        b,
        out_a,
        out_b,
        indices,
        row_elems,
        row_elems,
        BLOCK_D=block_d,
    )
    return out_a, out_b


def gather_qsa_decode_select_metadata(
    page_table: torch.Tensor,
    compressed_lengths: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse the 4 indexer decode metadata row gathers into one Triton kernel."""
    num_rows = indices.numel()
    if (
        num_rows == 0
        or not page_table.is_cuda
        or page_table.ndim != 2
        or page_table.stride(1) != 1
        or not compressed_lengths.is_contiguous()
        or not logical_positions.is_contiguous()
        or not seq_lens.is_contiguous()
        or not indices.is_contiguous()
    ):
        return (
            page_table.index_select(0, indices),
            compressed_lengths.index_select(0, indices),
            logical_positions.index_select(0, indices),
            seq_lens.index_select(0, indices),
        )
    num_cols = page_table.shape[1]
    dev = page_table.device
    out_pt = torch.empty((num_rows, num_cols), dtype=page_table.dtype, device=dev)
    out_comp = torch.empty((num_rows,), dtype=compressed_lengths.dtype, device=dev)
    out_pos = torch.empty((num_rows,), dtype=logical_positions.dtype, device=dev)
    out_seq = torch.empty((num_rows,), dtype=seq_lens.dtype, device=dev)
    block_c = 256
    grid_cols = triton.cdiv(max(num_cols, 1), block_c)
    _gather_qsa_decode_select_metadata_kernel[(num_rows, grid_cols)](
        page_table,
        out_pt,
        compressed_lengths,
        out_comp,
        logical_positions,
        out_pos,
        seq_lens,
        out_seq,
        indices,
        page_table.stride(0),
        out_pt.stride(0),
        num_cols,
        BLOCK_C=block_c,
    )
    return out_pt, out_comp, out_pos, out_seq


def gather_qsa_1d_metadata(
    first: torch.Tensor,
    second: Optional[torch.Tensor],
    indices: torch.Tensor,
    third: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Gather up to three 1D metadata tensors along dim 0 in one Triton launch."""
    num_rows = indices.numel()
    can_fuse = (
        num_rows > 0
        and first.is_cuda
        and first.ndim == 1
        and first.is_contiguous()
        and indices.is_contiguous()
        and (
            second is None
            or (second.is_cuda and second.ndim == 1 and second.is_contiguous())
        )
        and (
            third is None
            or (third.is_cuda and third.ndim == 1 and third.is_contiguous())
        )
    )
    if not can_fuse:
        return (
            first.index_select(0, indices),
            second.index_select(0, indices) if second is not None else None,
            third.index_select(0, indices) if third is not None else None,
        )
    dev = first.device
    out_a = torch.empty((num_rows,), dtype=first.dtype, device=dev)
    out_b = (
        torch.empty((num_rows,), dtype=second.dtype, device=dev)
        if second is not None
        else None
    )
    out_c = (
        torch.empty((num_rows,), dtype=third.dtype, device=dev)
        if third is not None
        else None
    )
    block_m = 128
    _gather_qsa_1d_metadata_kernel[(triton.cdiv(num_rows, block_m),)](
        first,
        out_a,
        second if second is not None else first,
        out_b if out_b is not None else out_a,
        third if third is not None else first,
        out_c if out_c is not None else out_a,
        indices,
        num_rows,
        HAS_B=second is not None,
        HAS_C=third is not None,
        BLOCK_M=block_m,
    )
    return out_a, out_b, out_c


__all__ = [
    "average_pool_qsa_keys",
    "expand_qsa_block_indices",
    "gather_qsa_1d_metadata",
    "gather_qsa_compressed_keys",
    "gather_qsa_decode_select_metadata",
    "gather_qsa_rows",
    "gather_qsa_rows_pair",
    "torch_expand_qsa_block_indices",
    "triton_expand_qsa_block_indices",
    "qsa_fast_topk",
    "qsa_sparse_attention",
    "qsa_sparse_attention_reference",
]
