"""CUDA kernels and tensor transforms for simple QSA."""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import topk_unfused_v2
from sglang.srt.utils import is_cuda, is_hip, is_npu

_is_npu = is_npu()
_is_cuda = is_cuda()


def average_pool_qsa_keys(key_groups: torch.Tensor) -> torch.Tensor:
    """FP32-average complete key groups shaped ``[groups, ratio, kv_heads, dim]``."""

    if key_groups.ndim != 4:
        raise ValueError(
            "QSA key groups must be [groups, ratio, kv_heads, head_dim], "
            f"got {key_groups.shape}"
        )
    return key_groups.float().mean(dim=1).to(key_groups.dtype)


@functools.cache
def _hip_radix_topk_enabled() -> bool:
    if not is_hip() or not envs.SGLANG_QSA_HIP_RADIX_TOPK.get():
        return False
    try:
        from aiter.jit.utils.chip_info import get_gfx_runtime
        from aiter.ops.flydsl.topk.topk_per_row import (  # noqa: F401
            flydsl_radix_topk_one_block,
        )
    except ImportError:
        return False
    # Measured (and index-set checked against fast_topk) on gfx1250 only.
    return get_gfx_runtime() in ("gfx1250", "gfx1250-strict")


def _use_hip_radix_topk(logits: torch.Tensor, topk: int) -> bool:
    return (
        _hip_radix_topk_enabled()
        and logits.ndim == 2
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and topk <= logits.shape[1]
    )


@triton.jit
def _packed_row_offsets_kernel(starts, offsets, rows, row_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < rows
    start = tl.load(starts + row, mask=mask)
    tl.store(offsets + row, start + row * row_stride, mask=mask)


@triton.jit
def _rebase_topk_indices_kernel(
    indices, starts, TOPK: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < TOPK
    index = tl.load(indices + row * TOPK + cols, mask=mask)
    start = tl.load(starts + row)
    tl.store(
        indices + row * TOPK + cols,
        tl.where(index >= 0, index - start, index),
        mask=mask,
    )


def _hip_radix_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    starts: Optional[torch.Tensor],
    topk: int,
) -> torch.Tensor:
    """fast_topk's contract on aiter's FlyDSL one-block radix select: the same
    index set, valid indices first, -1 padding, rows of length <= topk written
    as 0..length-1 without reading their scores. Stable: among scores tied at
    the k-th value the smallest indices win (fast_topk keeps an arbitrary,
    run-dependent subset of them)."""
    from aiter.ops.flydsl.topk.topk_per_row import flydsl_radix_topk_one_block

    rows = logits.shape[0]
    indices = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
    if rows == 0:
        return indices
    lengths = lengths.contiguous()
    if starts is None:
        flydsl_radix_topk_one_block(
            logits, None, lengths, indices, None, rows, logits.stride(0), 1,
            topk, True, is_decode=True, next_n=1,
        )  # fmt: skip
        return indices
    starts = starts.contiguous()
    stride = logits.stride(0)
    if (rows - 1) * stride + logits.shape[1] < 2**31:
        # Packed rows: row r is read from flat element r * stride + starts[r] and
        # its indices come back relative to that element, as fast_topk's do.
        offsets = torch.empty_like(starts)
        _packed_row_offsets_kernel[(triton.cdiv(rows, 1024),)](
            starts, offsets, rows, stride, BLOCK=1024
        )
        flydsl_radix_topk_one_block(
            logits, offsets, lengths, indices, None, rows, stride, 1, topk, True,
            is_decode=True, next_n=1, packed_rows=True, plane_width=logits.shape[1],
        )  # fmt: skip
        return indices
    flydsl_radix_topk_one_block(
        logits, starts, starts + lengths, indices, None, rows, stride, 1, topk, True,
        is_decode=False,
    )  # fmt: skip
    # The prefill form returns column indices; fast_topk's are row-relative.
    _rebase_topk_indices_kernel[(rows,)](
        indices, starts, TOPK=topk, BLOCK=triton.next_power_of_2(topk), num_warps=4
    )
    return indices


def qsa_relative_topk_supported(logits: torch.Tensor, topk: int) -> bool:
    """Whether ``qsa_fast_topk`` takes these request-relative logits to the
    FlyDSL packed-row top-k, the launch ``qsa_relative_topk`` repeats."""
    return (
        topk == 512
        and _use_hip_radix_topk(logits, topk)
        and (logits.shape[0] - 1) * logits.stride(0) + logits.shape[1] < 2**31
    )


def qsa_relative_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    row_offsets: torch.Tensor,
    topk: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """``qsa_fast_topk(logits, zeros, lengths, topk)`` for request-relative
    logits (every row starts at column 0), written to ``out`` [rows, topk]:
    the same FlyDSL launch, given int32 ``lengths`` and ``row_offsets[r] = r *
    logits.stride(0)`` (int32) the caller keeps across row chunks."""
    from aiter.ops.flydsl.topk.topk_per_row import flydsl_radix_topk_one_block

    rows = logits.shape[0]
    if (
        lengths.shape != (rows,)
        or row_offsets.shape != (rows,)
        or lengths.dtype != torch.int32
        or row_offsets.dtype != torch.int32
        or not lengths.is_contiguous()
        or not row_offsets.is_contiguous()
        or out.dtype != torch.int32
        or out.shape != (rows, topk)
        or not out.is_contiguous()
    ):
        raise ValueError("qsa_relative_topk: unexpected lengths/offsets/out layout")
    if rows:
        flydsl_radix_topk_one_block(
            logits, row_offsets, lengths, out, None, rows, logits.stride(0), 1, topk,
            True, is_decode=True, next_n=1, packed_rows=True, plane_width=logits.shape[1],
        )  # fmt: skip
    return out


def qsa_decode_topk(
    logits: torch.Tensor, lengths: torch.Tensor, topk: int
) -> torch.Tensor:
    """qsa_fast_topk for rows that all start at column 0 (decode), on CUDA/HIP."""
    lengths = lengths.to(torch.int32)
    if _use_hip_radix_topk(logits, topk):
        return _hip_radix_topk(logits, lengths, None, topk)
    return topk_unfused_v2(logits, lengths, topk)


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
        if topk == 512 and _use_hip_radix_topk(logits, topk):
            return _hip_radix_topk(logits, lengths, starts, topk)
        # ROCm's AOT fast_topk_v2 only supports k=2048.
        if _is_cuda or topk == 512:
            return topk_unfused_v2(logits, lengths, topk, row_starts=starts)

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
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """CUDA fast path for fast_topk_v2 output (valid blocks precede -1 padding).
    ``out``: int32 [rows, token_topk + compress_ratio - 1] with unit column
    stride, e.g. rows of a larger output."""
    rows, block_topk = block_indices.shape
    final_topk = token_topk + compress_ratio - 1
    output = out
    if output is None:
        output = torch.empty(
            (rows, final_topk), dtype=torch.int32, device=block_indices.device
        )
    elif (
        output.dtype != torch.int32
        or output.shape != (rows, final_topk)
        or output.stride(1) != 1
    ):
        raise ValueError("triton_expand_qsa_block_indices: unexpected out layout")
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


# Both ints vary per batch; do not recompile on them.
@triton.jit(do_not_specialize=["table_stride", "total_blocks"])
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


__all__ = [
    "average_pool_qsa_keys",
    "expand_qsa_block_indices",
    "gather_qsa_compressed_keys",
    "torch_expand_qsa_block_indices",
    "triton_expand_qsa_block_indices",
    "qsa_decode_topk",
    "qsa_fast_topk",
    "qsa_sparse_attention",
    "qsa_sparse_attention_reference",
]
