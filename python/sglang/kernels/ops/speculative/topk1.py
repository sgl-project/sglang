from __future__ import annotations

import torch
import triton
import triton.language as tl

_DRAFT_TOPK1_BLOCK = 8192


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
    vals = tl.where(vals == vals, vals, -1e30)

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
    hot_token_id,
    draft_tokens_stride,
    draft_token_column,
    num_splits: tl.constexpr,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    MAP_HOT_TOKEN: tl.constexpr,
    UPDATE_POSITIONS: tl.constexpr,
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
    if MAP_HOT_TOKEN:
        index = tl.load(hot_token_id + index).to(tl.int64)
    tl.store(topk_index + row, index)
    tl.store(topk_p + row, 1.0)
    if WRITE_DRAFT_TOKEN:
        tl.store(draft_tokens + row * draft_tokens_stride + draft_token_column, index)

    if UPDATE_POSITIONS:
        position = tl.load(positions + row)
        tl.store(positions + row, position + 1)


def draft_topk1_postprocess(
    next_token_logits: torch.Tensor,
    positions: torch.Tensor | None = None,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
    hot_token_id: torch.Tensor | None = None,
):
    """Argmax draft logits for topk=1, optionally map via hot_token_id, and advance positions.

    PyTorch eager argmax reduces each row with too little parallelism for the
    GLM/DSV4 vocab widths in CUDA graph replay. This split reduction exposes
    the vocab dimension across CTAs, then finalizes one token per row.

    If ``hot_token_id`` is given, the finalize kernel maps each selected draft
    vocabulary index through ``hot_token_id[index]`` before storing ``topk_index``
    and ``draft_tokens[:, draft_token_column]``, avoiding a separate gather kernel
    and letting reduced-vocab EAGLE3/FR-Spec models stay on the direct chain path.

    If ``draft_tokens`` is given, the finalize kernel also stores the selected
    token into ``draft_tokens[:, draft_token_column]``, mutating the caller-owned
    buffer in place. ``topk_p`` is returned as constant 1.0: topk=1 drafting
    is greedy and the chain probabilities are unused downstream.

    If ``positions`` is None, position increment is skipped with no scratch allocation.
    """
    assert next_token_logits.ndim == 2
    assert next_token_logits.stride(1) == 1
    update_positions = positions is not None
    if update_positions:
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
    map_hot_token = hot_token_id is not None
    if map_hot_token:
        assert hot_token_id.ndim == 1
        assert hot_token_id.is_contiguous()
        assert hot_token_id.shape[0] == vocab_size
        assert hot_token_id.device == next_token_logits.device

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
    # Dummy operands for disabled slots: pointers must be valid even though the
    # kernel never dereferences them (gated off by constexpr flags).
    _draft_topk1_finalize_kernel[(bs,)](
        partial_vals,
        partial_indices,
        topk_p,
        topk_index,
        positions if update_positions else topk_index,
        draft_tokens if write_draft_token else topk_index,
        hot_token_id if map_hot_token else topk_index,
        draft_tokens.stride(0) if write_draft_token else 0,
        draft_token_column,
        num_splits,
        WRITE_DRAFT_TOKEN=write_draft_token,
        MAP_HOT_TOKEN=map_hot_token,
        UPDATE_POSITIONS=update_positions,
        BLOCK=triton.next_power_of_2(num_splits),
        num_warps=1,
    )
    return topk_p, topk_index


def draft_topk1_argmax_only(
    next_token_logits: torch.Tensor,
    hot_token_id: torch.Tensor | None = None,
):
    """Select top-k=1 without mutating caller-owned positions."""
    return draft_topk1_postprocess(
        next_token_logits,
        positions=None,
        hot_token_id=hot_token_id,
    )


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
