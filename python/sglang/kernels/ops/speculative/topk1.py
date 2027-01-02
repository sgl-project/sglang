from __future__ import annotations

import torch
import triton
import triton.language as tl

_DRAFT_TOPK1_BLOCK = 8192
# A NaN logit's score in the draft top-1: below every finite logit, above the -inf of
# the masked vocabulary tail.
DRAFT_TOPK1_NAN_SCORE = tl.constexpr(-1e30)


@triton.jit
def _draft_topk1_partial_argmax_kernel(
    logits,
    partial_vals,
    partial_indices,
    logits_row_stride,
    vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # int64 row base: row * stride overflows int32 once bs * vocab reaches 2^31.
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    offsets = split * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < vocab_size
    vals = tl.load(
        logits + row * logits_row_stride + offsets,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    # Keep NaNs on valid lanes from selecting the masked tail.
    vals = tl.where(vals == vals, vals, DRAFT_TOPK1_NAN_SCORE)

    max_val = tl.max(vals, axis=0)
    local_index = tl.argmax(vals, axis=0)
    out_offset = row * num_splits + split
    tl.store(partial_vals + out_offset, max_val)
    tl.store(partial_indices + out_offset, split * BLOCK + local_index)


@triton.jit
def _draft_topk1_finalize_kernel(
    partial_vals,
    partial_indices,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    num_splits: tl.constexpr,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < num_splits
    vals = tl.load(
        partial_vals + row * num_splits + offsets,
        mask=mask,
        other=-float("inf"),
    )

    split = tl.argmax(vals, axis=0)
    index = tl.load(partial_indices + row * num_splits + split).to(tl.int64)
    _store_draft_token(
        row,
        index,
        topk_p,
        topk_index,
        positions,
        draft_tokens,
        draft_tokens_stride,
        draft_token_column,
        WRITE_DRAFT_TOKEN,
    )


@triton.jit
def _store_draft_token(
    row,
    index,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    WRITE_DRAFT_TOKEN: tl.constexpr,
):
    tl.store(topk_index + row, index)
    tl.store(topk_p + row, 1.0)
    if WRITE_DRAFT_TOKEN:
        tl.store(draft_tokens + row * draft_tokens_stride + draft_token_column, index)

    position = tl.load(positions + row)
    tl.store(positions + row, position + 1)


@triton.jit
def _draft_topk1_tokens_kernel(
    tokens,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    WRITE_DRAFT_TOKEN: tl.constexpr,
):
    row = tl.program_id(0)
    index = tl.load(tokens + row).to(tl.int64)
    _store_draft_token(
        row,
        index,
        topk_p,
        topk_index,
        positions,
        draft_tokens,
        draft_tokens_stride,
        draft_token_column,
        WRITE_DRAFT_TOKEN,
    )


def draft_topk1_postprocess(
    next_token_logits: torch.Tensor,
    positions: torch.Tensor,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
):
    """Argmax draft logits for topk=1 and advance positions.

    PyTorch eager argmax reduces each row with too little parallelism for the
    GLM/DSV4 vocab widths in CUDA graph replay. This split reduction exposes
    the vocab dimension across CTAs, then finalizes one token per row.

    If ``draft_tokens`` is given, the finalize kernel also stores the argmax
    into ``draft_tokens[:, draft_token_column]``, mutating the caller-owned
    buffer in place. ``topk_p`` is returned as constant 1.0: topk=1 drafting
    is greedy and the chain probabilities are unused downstream.
    """
    assert next_token_logits.ndim == 2
    assert next_token_logits.stride(1) == 1
    assert positions.ndim == 1
    assert positions.is_contiguous()
    assert positions.shape[0] == next_token_logits.shape[0]
    assert positions.device == next_token_logits.device
    write_draft_token = draft_tokens is not None
    if write_draft_token:
        assert draft_tokens.ndim == 2
        assert draft_tokens.dtype == torch.long
        assert draft_tokens.device == next_token_logits.device
        assert draft_tokens.shape[0] == next_token_logits.shape[0]
        assert draft_tokens.stride(1) == 1
        assert 0 <= draft_token_column < draft_tokens.shape[1]

    bs, vocab_size = next_token_logits.shape
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=next_token_logits.device)
    topk_index = torch.empty(
        (bs, 1), dtype=torch.int64, device=next_token_logits.device
    )
    if bs == 0:
        return topk_p, topk_index

    block = _DRAFT_TOPK1_BLOCK
    num_splits = triton.cdiv(vocab_size, block)
    partial_vals = torch.empty(
        (bs, num_splits), dtype=torch.float32, device=next_token_logits.device
    )
    partial_indices = torch.empty(
        (bs, num_splits), dtype=torch.int32, device=next_token_logits.device
    )

    _draft_topk1_partial_argmax_kernel[(bs, num_splits)](
        next_token_logits,
        partial_vals,
        partial_indices,
        next_token_logits.stride(0),
        vocab_size,
        num_splits,
        BLOCK=block,
        num_warps=8,
    )
    # Dummy operand for the disabled draft-token slot: the pointer must be
    # valid even though the kernel never dereferences it (gated off by
    # WRITE_DRAFT_TOKEN).
    _draft_topk1_finalize_kernel[(bs,)](
        partial_vals,
        partial_indices,
        topk_p,
        topk_index,
        positions,
        draft_tokens if write_draft_token else topk_index,
        draft_tokens.stride(0) if write_draft_token else 0,
        draft_token_column,
        num_splits,
        WRITE_DRAFT_TOKEN=write_draft_token,
        BLOCK=triton.next_power_of_2(num_splits),
        num_warps=1,
    )
    return topk_p, topk_index


def draft_topk1_finalize_tokens(
    tokens: torch.Tensor,
    positions: torch.Tensor,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
):
    """draft_topk1_postprocess's outputs and writes for top-1 tokens chosen elsewhere
    (for example from vocabulary shards): ``tokens`` [rows] int64 become topk_index,
    topk_p is 1.0, positions advance, and ``draft_tokens[:, draft_token_column]``
    takes them when given."""
    assert tokens.ndim == 1 and tokens.is_contiguous()
    assert positions.ndim == 1 and positions.is_contiguous()
    assert positions.shape[0] == tokens.shape[0]
    assert positions.device == tokens.device
    write_draft_token = draft_tokens is not None
    if write_draft_token:
        assert draft_tokens.ndim == 2
        assert draft_tokens.dtype == torch.long
        assert draft_tokens.device == tokens.device
        assert draft_tokens.shape[0] == tokens.shape[0]
        assert draft_tokens.stride(1) == 1
        assert 0 <= draft_token_column < draft_tokens.shape[1]
    bs = tokens.shape[0]
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=tokens.device)
    topk_index = torch.empty((bs, 1), dtype=torch.int64, device=tokens.device)
    if bs == 0:
        return topk_p, topk_index
    _draft_topk1_tokens_kernel[(bs,)](
        tokens,
        topk_p,
        topk_index,
        positions,
        draft_tokens if write_draft_token else topk_index,
        draft_tokens.stride(0) if write_draft_token else 0,
        draft_token_column,
        WRITE_DRAFT_TOKEN=write_draft_token,
        num_warps=1,
    )
    return topk_p, topk_index


def draft_topk1_argmax_only(next_token_logits: torch.Tensor):
    """Select top-k=1 without mutating caller-owned positions."""
    # The upstream finalizer always advances positions. Draft-extend has already
    # consumed its positions, so absorb that side effect in a discarded buffer.
    scratch_positions = torch.zeros(
        next_token_logits.shape[0],
        dtype=torch.long,
        device=next_token_logits.device,
    )
    return draft_topk1_postprocess(next_token_logits, scratch_positions)


@triton.jit
def _draft_topk1_commit_kernel(
    tokens_ptr,
    topk_p_ptr,
    topk_index_ptr,
    positions_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    draft_token_column,
    mrope_ptr,
    mrope_stride0,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    UPDATE_MROPE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tok = tl.load(tokens_ptr + row).to(tl.int64)
    tl.store(topk_index_ptr + row, tok)
    tl.store(topk_p_ptr + row, 1.0)
    if WRITE_DRAFT_TOKEN:
        tl.store(draft_tokens_ptr + row * draft_tokens_stride + draft_token_column, tok)
    pos = tl.load(positions_ptr + row)
    tl.store(positions_ptr + row, pos + 1)
    if UPDATE_MROPE:
        for d in tl.static_range(3):
            off = d * mrope_stride0 + row
            tl.store(mrope_ptr + off, tl.load(mrope_ptr + off) + 1)


def draft_topk1_commit_tokens(
    tokens: torch.Tensor,
    positions: torch.Tensor,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
    mrope_positions: torch.Tensor | None = None,
):
    bs = tokens.shape[0]
    assert tokens.ndim == 1 and tokens.is_contiguous()
    assert positions.shape == (bs,) and positions.is_contiguous()
    write_draft_token = draft_tokens is not None
    if write_draft_token:
        assert (
            draft_tokens.ndim == 2
            and draft_tokens.shape[0] == bs
            and draft_tokens.dtype == torch.long
            and draft_tokens.stride(1) == 1
            and 0 <= draft_token_column < draft_tokens.shape[1]
        )
    update_mrope = mrope_positions is not None
    if update_mrope:
        assert mrope_positions.shape == (3, bs) and mrope_positions.stride(1) == 1
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=tokens.device)
    topk_index = torch.empty((bs, 1), dtype=torch.int64, device=tokens.device)
    if bs == 0:
        return topk_p, topk_index

    _draft_topk1_commit_kernel[(bs,)](
        tokens,
        topk_p,
        topk_index,
        positions,
        draft_tokens if write_draft_token else topk_index,
        draft_tokens.stride(0) if write_draft_token else 0,
        draft_token_column,
        mrope_positions if update_mrope else positions,
        mrope_positions.stride(0) if update_mrope else 0,
        WRITE_DRAFT_TOKEN=write_draft_token,
        UPDATE_MROPE=update_mrope,
        num_warps=1,
    )
    return topk_p, topk_index
