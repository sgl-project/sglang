"""CUDA kernels and tensor transforms for simple QSA."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.utils import is_hip, is_npu, is_sm120

_is_npu = is_npu()
_DETERMINISTIC_TOPK_TILE_SCORES = 2 * 1024 * 1024
_STABLE_CUDA_TOPK = 512
# Bound the live-column scans in the CUDA path. This includes the page
# rounding of graph metadata for Qwen3.8's longest supported context.
_STABLE_CUDA_TOPK_MAX_WIDTH = 128 * 1024


def average_pool_qsa_keys(key_groups: torch.Tensor) -> torch.Tensor:
    """FP32-average complete key groups shaped ``[groups, ratio, kv_heads, dim]``."""

    if key_groups.ndim != 4:
        raise ValueError(
            "QSA key groups must be [groups, ratio, kv_heads, head_dim], "
            f"got {key_groups.shape}"
        )
    return key_groups.float().mean(dim=1).to(key_groups.dtype)


def _torch_deterministic_qsa_topk(
    logits: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Return selected relative indices in ascending order, with -1 padding."""
    rows, width = logits.shape
    if width <= topk:
        offsets = torch.arange(topk, dtype=torch.int32, device=logits.device)
        return torch.where(offsets < lengths[:, None], offsets, -1)

    output = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
    offsets = torch.arange(width, device=logits.device)
    # Bound sort workspace using static shape metadata so CUDA Graph replay
    # may use different lengths and starts without a host read.
    tile_rows = max(1, _DETERMINISTIC_TOPK_TILE_SCORES // width)
    for row in range(0, rows, tile_rows):
        tile = slice(row, row + tile_rows)
        tile_lengths = lengths[tile, None]
        # Gather in local-index order so every valid slot precedes padding,
        # including when a valid score is negative infinity.
        columns = (starts[tile, None] + offsets).clamp_max_(width - 1)
        scores = logits[tile].gather(1, columns)
        del columns
        scores.masked_fill_(offsets >= tile_lengths, -torch.inf)
        selected = scores.argsort(dim=-1, descending=True, stable=True)[:, :topk].to(
            torch.int32
        )
        del scores
        selected.masked_fill_(selected >= tile_lengths, width)
        selected = selected.sort(dim=-1).values
        output[tile].copy_(selected.masked_fill_(selected == width, -1))
    return output


def qsa_uses_stable_cuda_topk(topk: int) -> bool:
    # The SM120 512-entry fast path can choose different tied blocks.
    return topk == _STABLE_CUDA_TOPK and is_sm120()


def qsa_uses_fast_stable_cuda_topk(topk: int, width: int) -> bool:
    return width <= _STABLE_CUDA_TOPK_MAX_WIDTH and qsa_uses_stable_cuda_topk(topk)


@triton.jit
def _qsa_score_key(scores):
    # Monotone FP32 keys, with either sign of zero tied and NaNs last in
    # ascending order, matching Torch's stable sort.
    bits = scores.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    bits = tl.where(magnitude == 0, 0, bits)
    ordered = tl.where(bits & 0x80000000 != 0, ~bits, bits | 0x80000000)
    return tl.where(magnitude > 0x7F800000, 0xFFFFFFFF, ordered)


@triton.jit
def _exact_qsa_cutoff(scores, length, lanes, K: tl.constexpr, BLOCK: tl.constexpr):
    # Find the full FP32 rank against all live values when the JIT selector's
    # coarse-bin scratch discarded candidates. Each pass fixes one key byte.
    bins = tl.arange(0, 256)
    prefix = tl.full((), 0, tl.uint32)
    rank = K
    for shift in tl.static_range(24, -1, -8):
        hist = tl.full((256,), 0, tl.int32)
        for base in range(0, length, BLOCK):
            offsets = base + lanes
            live = offsets < length
            keys = _qsa_score_key(tl.load(scores + offsets, mask=live, other=0))
            active = live & ((keys >> shift >> 8) == (prefix >> shift >> 8))
            digit = ((keys >> shift) & 255).to(tl.int32)
            hist += tl.histogram(digit, 256, mask=active)
        above = tl.cumsum(hist, axis=0, reverse=True) - hist
        bucket = tl.max(tl.where(above + hist >= rank, bins, -1), axis=0)
        rank -= tl.sum(tl.where(bins == bucket, above, 0), axis=0)
        prefix |= bucket.to(tl.uint32) << shift
    return prefix, rank


@triton.jit
def _compact_qsa_tile(keys, live, offsets, cutoff, remaining_equal, output):
    equal = live & (keys == cutoff)
    equal_rank = tl.cumsum(equal.to(tl.int32), axis=0)
    keep = live & ((keys > cutoff) | (equal & (equal_rank <= remaining_equal)))
    count = tl.cumsum(keep.to(tl.int32), axis=0)
    tl.store(output + count - 1, offsets, mask=keep)
    return tl.sum(keep.to(tl.int32), axis=0), tl.sum(equal.to(tl.int32), axis=0)


@triton.jit
def _qsa_canonical_topk_kernel(
    Scores,
    Starts,
    Lengths,
    Indices,
    score_stride: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(Lengths + row)
    if length <= K:
        # The selector already initialized short rows with their relative IDs.
        return

    start = tl.load(Starts + row) if HAS_STARTS else 0
    scores = Scores + row.to(tl.int64) * score_stride + start
    output = Indices + row * K
    ids = tl.load(output + tl.arange(0, K))
    valid = (ids >= 0) & (ids < length)
    sampled = _qsa_score_key(tl.load(scores + ids, mask=valid, other=0))
    cutoff = tl.min(tl.where(valid, sampled, 0xFFFFFFFF), axis=0)
    # Finish all reads from the original selection before overwriting it.
    tl.debug_barrier()
    lanes = tl.arange(0, BLOCK)
    if length <= BLOCK:
        live = lanes < length
        keys = _qsa_score_key(tl.load(scores + lanes, mask=live, other=0))
        num_above = tl.sum((live & (keys > cutoff)).to(tl.int32), axis=0)
        num_equal = tl.sum((live & (keys == cutoff)).to(tl.int32), axis=0)
        remaining_equal = K - num_above
        if (remaining_equal <= 0) | (remaining_equal > num_equal):
            cutoff, remaining_equal = _exact_qsa_cutoff(scores, length, lanes, K, BLOCK)
        _compact_qsa_tile(keys, live, lanes, cutoff, remaining_equal, output)
        return

    num_above = 0
    num_equal = 0
    for base in range(0, length, BLOCK):
        offsets = base + lanes
        live = offsets < length
        keys = _qsa_score_key(tl.load(scores + offsets, mask=live, other=0))
        num_above += tl.sum((live & (keys > cutoff)).to(tl.int32), axis=0)
        num_equal += tl.sum((live & (keys == cutoff)).to(tl.int32), axis=0)
    remaining_equal = K - num_above
    if (remaining_equal <= 0) | (remaining_equal > num_equal):
        cutoff, remaining_equal = _exact_qsa_cutoff(scores, length, lanes, K, BLOCK)

    written = 0
    for base in range(0, length, BLOCK):
        offsets = base + lanes
        live = offsets < length
        keys = _qsa_score_key(tl.load(scores + offsets, mask=live, other=0))
        kept, equal = _compact_qsa_tile(
            keys, live, offsets, cutoff, remaining_equal, output + written
        )
        written += kept
        remaining_equal -= equal


def qsa_fast_stable_cuda_topk(
    logits: torch.Tensor, lengths: torch.Tensor, starts: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Canonical 512-block selection for unit-column-stride FP32 CUDA logits."""
    from sglang.kernels.ops.attention.fast_topk import fast_topk

    rows, width = logits.shape
    if rows == 0:
        return logits.new_empty((0, _STABLE_CUDA_TOPK), dtype=torch.int32)
    if width == 0:
        return logits.new_full((rows, _STABLE_CUDA_TOPK), -1, dtype=torch.int32)
    lengths = lengths.to(device=logits.device, dtype=torch.int32).contiguous()
    if starts is not None:
        starts = starts.to(device=logits.device, dtype=torch.int32).contiguous()
    indices = fast_topk(logits, lengths, topk=_STABLE_CUDA_TOPK, row_starts=starts)
    if width <= _STABLE_CUDA_TOPK:
        return indices

    _qsa_canonical_topk_kernel[(rows,)](
        logits,
        starts if starts is not None else lengths,
        lengths,
        indices,
        logits.stride(0),
        HAS_STARTS=starts is not None,
        K=_STABLE_CUDA_TOPK,
        BLOCK=triton.next_power_of_2(min(width, 2048)),
        num_warps=4,
    )
    return indices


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
        if qsa_uses_stable_cuda_topk(topk):
            if (
                qsa_uses_fast_stable_cuda_topk(topk, logits.shape[1])
                and logits.dtype == torch.float32
                and logits.stride(1) == 1
            ):
                return qsa_fast_stable_cuda_topk(logits, lengths, starts)
            return _torch_deterministic_qsa_topk(logits, starts, lengths, topk)
        if is_batch_invariant_mode_enabled() and not is_hip():
            from flashinfer import TopKTieBreak, top_k_ragged_transform

            try:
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
            except NotImplementedError:
                # FlashInfer rejects this before launch on devices such as
                # SM120, where FilteredTopK's shared memory exceeds capacity.
                return _torch_deterministic_qsa_topk(logits, starts, lengths, topk)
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


__all__ = [
    "average_pool_qsa_keys",
    "expand_qsa_block_indices",
    "gather_qsa_compressed_keys",
    "torch_expand_qsa_block_indices",
    "triton_expand_qsa_block_indices",
    "qsa_fast_topk",
    "qsa_sparse_attention",
    "qsa_sparse_attention_reference",
]
