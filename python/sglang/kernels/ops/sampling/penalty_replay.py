"""Triton kernels for flat penalty-count replay and packed bitset history."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_replays", "row_stride", "vocab_size"])
def _atomic_add_one_kernel(
    counts_ptr,
    row_indices_ptr,
    token_ids_ptr,
    num_replays,
    row_stride,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_replays
    rows = tl.load(row_indices_ptr + offs, mask=mask, other=0).to(tl.int64)
    toks = tl.load(token_ids_ptr + offs, mask=mask, other=0).to(tl.int64)
    valid = mask & (toks >= 0) & (toks < vocab_size)
    tl.atomic_add(counts_ptr + rows * row_stride + toks, 1, mask=valid)


@triton.jit(do_not_specialize=["num_replays", "bitset_stride", "vocab_size"])
def _atomic_set_bit_kernel(
    bitset_ptr,
    row_indices_ptr,
    token_ids_ptr,
    num_replays,
    bitset_stride,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_replays
    rows = tl.load(row_indices_ptr + offs, mask=mask, other=0).to(tl.int64)
    toks = tl.load(token_ids_ptr + offs, mask=mask, other=0).to(tl.int64)
    valid = mask & (toks >= 0) & (toks < vocab_size)
    word_idx = toks >> 5
    bit = tl.full((BLOCK_SIZE,), 1, dtype=tl.int32) << (toks & 31).to(tl.int32)
    tl.atomic_or(bitset_ptr + rows * bitset_stride + word_idx, bit, mask=valid)


@triton.jit
def _unpack_bitset_to_counts_kernel(
    bitset_ptr,
    counts_ptr,
    bitset_stride,
    counts_stride,
    vocab_size,
    BLOCK_WORDS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block_w = tl.program_id(1).to(tl.int64)
    w_offs = block_w * BLOCK_WORDS + tl.arange(0, BLOCK_WORDS)
    w_mask = w_offs < bitset_stride
    words = tl.load(bitset_ptr + row * bitset_stride + w_offs, mask=w_mask, other=0)
    bits = ((words[:, None] >> tl.arange(0, 32)[None, :]) & 1).to(tl.int32)
    v_offs = (block_w * BLOCK_WORDS * 32) + tl.arange(0, BLOCK_WORDS * 32)
    tl.store(
        counts_ptr + row * counts_stride + v_offs,
        bits.reshape(BLOCK_WORDS * 32),
        mask=v_offs < vocab_size,
    )


@triton.jit
def _pack_penalty_counts_kernel(counts, packed, vocab_size, words, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    word = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    bit = tl.arange(0, 32)
    col = word[:, None] * 32 + bit[None, :]
    values = tl.load(counts + row * vocab_size + col, col < vocab_size, other=0)
    bits = (values > 0).to(tl.int32) << bit[None, :]
    tl.store(packed + row * words + word, tl.sum(bits, axis=1), word < words)


def pack_penalty_counts(counts: torch.Tensor) -> torch.Tensor:
    rows, vocab_size = counts.shape
    words = triton.cdiv(vocab_size, 32)
    packed = counts.new_empty((rows, words))
    if rows and words:
        _pack_penalty_counts_kernel[(rows, triton.cdiv(words, 32))](
            counts, packed, vocab_size, words, BLOCK=32
        )
    return packed


def replay_penalty_counts_flat(
    counts: torch.Tensor,
    replay_indices: torch.Tensor,
    replay_tokens: torch.Tensor,
    vocab_size: int | None = None,
) -> None:
    """Increment counts[replay_indices[i], replay_tokens[i]] by 1 without allocating ones."""
    num_replays = replay_indices.numel()
    if num_replays == 0:
        return
    if vocab_size is None:
        vocab_size = counts.shape[1]
    block = 256
    _atomic_add_one_kernel[(triton.cdiv(num_replays, block),)](
        counts,
        replay_indices,
        replay_tokens,
        num_replays,
        counts.stride(0),
        vocab_size,
        BLOCK_SIZE=block,
        num_warps=4,
    )


@triton.jit
def _accumulate_bitset_kernel(
    bitset_ptr,
    lens_ptr,
    rows_ptr,
    indices_ptr,
    token_ids_ptr,
    vocab_size,
    bitset_stride,
    token_row_stride,
    token_col_stride,
    width: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    row = tl.load(rows_ptr + i).to(tl.int64)
    pidx = tl.load(indices_ptr + i).to(tl.int64)
    added = 0
    for k in range(width):
        tok = tl.load(token_ids_ptr + row * token_row_stride + k * token_col_stride).to(
            tl.int64
        )
        valid = (tok >= 0) & (tok < vocab_size)
        if valid:
            word_idx = tok >> 5
            bit = tl.full((), 1, dtype=tl.int32) << (tok & 31).to(tl.int32)
            tl.atomic_or(bitset_ptr + pidx * bitset_stride + word_idx, bit)
            added += 1
    if added > 0:
        tl.atomic_add(lens_ptr + pidx, added)


def accumulate_penalty_bitset(
    bitset: torch.Tensor,
    lens: torch.Tensor,
    rows: torch.Tensor,
    indices: torch.Tensor,
    token_ids: torch.Tensor,
    vocab_size: int,
) -> None:
    """Zero-sync atomic OR accumulate into packed int32 bitset and output lengths."""
    num_rows = rows.numel()
    if num_rows == 0 or token_ids.shape[1] == 0:
        return
    _accumulate_bitset_kernel[(num_rows,)](
        bitset,
        lens,
        rows,
        indices,
        token_ids,
        vocab_size,
        bitset.stride(0),
        token_ids.stride(0),
        token_ids.stride(1),
        width=token_ids.shape[1],
        num_warps=1,
    )


def set_penalty_bitset_bits(
    bitset: torch.Tensor,
    row_indices: torch.Tensor,
    token_ids: torch.Tensor,
    vocab_size: int | None = None,
) -> None:
    """Atomically set (row_indices[i], token_ids[i]) in packed int32 bitset."""
    num_items = row_indices.numel()
    if num_items == 0:
        return
    if vocab_size is None:
        vocab_size = bitset.shape[1] * 32
    block = 256
    _atomic_set_bit_kernel[(triton.cdiv(num_items, block),)](
        bitset,
        row_indices,
        token_ids,
        num_items,
        bitset.stride(0),
        vocab_size,
        BLOCK_SIZE=block,
        num_warps=4,
    )


@triton.jit
def _apply_bitset_penalties_kernel(
    logits_ptr,
    rows_ptr,
    penalty_indices_ptr,
    bitset_ptr,
    pres_ptr,
    rep_ptr,
    vocab_size,
    logits_row_stride,
    bitset_row_stride,
    HAS_PRES: tl.constexpr,
    HAS_REP: tl.constexpr,
    BLOCK_WORDS: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    block_w = tl.program_id(1).to(tl.int64)
    row = tl.load(rows_ptr + i).to(tl.int64)
    pidx = tl.load(penalty_indices_ptr + i).to(tl.int64)
    w_offs = block_w * BLOCK_WORDS + tl.arange(0, BLOCK_WORDS)
    w_mask = w_offs < bitset_row_stride
    words = tl.load(
        bitset_ptr + pidx * bitset_row_stride + w_offs, mask=w_mask, other=0
    )
    # Skip 1024-token blocks where no token has appeared yet.
    if tl.max((words != 0).to(tl.int32), axis=0) == 0:
        return
    present = ((words[:, None] >> tl.arange(0, 32)[None, :]) & 1) != 0
    present = present.reshape(BLOCK_WORDS * 32)
    v_offs = block_w * (BLOCK_WORDS * 32) + tl.arange(0, BLOCK_WORDS * 32)
    mask = v_offs < vocab_size
    lptrs = logits_ptr + row * logits_row_stride + v_offs
    x_orig = tl.load(lptrs, mask=mask, other=0.0)
    x = x_orig.to(tl.float32)
    if HAS_PRES:
        p = tl.load(pres_ptr + pidx).to(tl.float32)
        x = (x - present.to(tl.float32) * p).to(x_orig.dtype).to(tl.float32)
    if HAS_REP:
        r = tl.load(rep_ptr + pidx).to(tl.float32)
        scaled = tl.where(x < 0.0, x * r, x / r)
        x = tl.where(present, scaled, x)
    tl.store(lptrs, x.to(x_orig.dtype), mask=mask)


def apply_bitset_penalties(
    logits: torch.Tensor,
    rows: torch.Tensor,
    penalty_indices: torch.Tensor,
    bitset: torch.Tensor,
    presence: torch.Tensor | None,
    repetition: torch.Tensor | None,
) -> None:
    """Apply presence/repetition penalties in place directly from a packed int32 bitset."""
    num_penalized = rows.numel()
    if num_penalized == 0 or (presence is None and repetition is None):
        return
    block_words = 32
    grid = (num_penalized, triton.cdiv(bitset.shape[1], block_words))
    _apply_bitset_penalties_kernel[grid](
        logits,
        rows,
        penalty_indices,
        bitset,
        presence if presence is not None else bitset,
        repetition if repetition is not None else bitset,
        logits.shape[1],
        logits.stride(0),
        bitset.stride(0),
        HAS_PRES=presence is not None,
        HAS_REP=repetition is not None,
        BLOCK_WORDS=block_words,
        num_warps=4,
    )


def unpack_penalty_bitset(bitset: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Unpack a [rows, ceil(vocab/32)] int32 bitset into [rows, vocab] int32 counts (0/1)."""
    rows = bitset.shape[0]
    counts = torch.empty((rows, vocab_size), dtype=torch.int32, device=bitset.device)
    if rows == 0 or vocab_size == 0:
        return counts
    block_words = 32
    grid = (rows, triton.cdiv(bitset.shape[1], block_words))
    _unpack_bitset_to_counts_kernel[grid](
        bitset,
        counts,
        bitset.stride(0),
        counts.stride(0),
        vocab_size,
        BLOCK_WORDS=block_words,
        num_warps=4,
    )
    return counts
