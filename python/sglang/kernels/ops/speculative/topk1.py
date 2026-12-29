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
def _finalize_draft_row(
    row,
    index,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    mrope_positions,
    mrope_stride,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    ADVANCE_POSITIONS: tl.constexpr,
    ADVANCE_MROPE: tl.constexpr,
):
    """Store a row's top-1 ``index`` (p = 1.0) and advance its positions."""
    tl.store(topk_index + row, index)
    tl.store(topk_p + row, 1.0)
    if WRITE_DRAFT_TOKEN:
        tl.store(draft_tokens + row * draft_tokens_stride + draft_token_column, index)
    if ADVANCE_POSITIONS:
        tl.store(positions + row, tl.load(positions + row) + 1)
    if ADVANCE_MROPE:
        for axis in tl.static_range(3):
            p = mrope_positions + axis * mrope_stride + row
            tl.store(p, tl.load(p) + 1)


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
    mrope_positions,
    mrope_stride,
    num_splits: tl.constexpr,
    ADVANCE_POSITIONS: tl.constexpr,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    ADVANCE_MROPE: tl.constexpr,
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
    _finalize_draft_row(
        row, index, topk_p, topk_index, positions, draft_tokens, draft_tokens_stride,
        draft_token_column, mrope_positions, mrope_stride, WRITE_DRAFT_TOKEN, ADVANCE_POSITIONS,
        ADVANCE_MROPE,
    )  # fmt: skip


def draft_topk1_postprocess(
    next_token_logits: torch.Tensor,
    positions: torch.Tensor | None,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
    mrope_positions: torch.Tensor | None = None,
):
    """Argmax draft logits for topk=1 and optionally advance positions.

    PyTorch eager argmax reduces each row with too little parallelism for the
    GLM/DSV4 vocab widths in CUDA graph replay. This split reduction exposes
    the vocab dimension across CTAs, then finalizes one token per row.

    If ``draft_tokens`` is given, the finalize kernel also stores the argmax
    into ``draft_tokens[:, draft_token_column]``, mutating the caller-owned
    buffer in place. ``topk_p`` is returned as constant 1.0: topk=1 drafting
    is greedy and the chain probabilities are unused downstream.

    If ``mrope_positions`` ([3, bs], unit-stride rows, not aliasing
    ``positions``) is given, the finalize kernel also advances it by one, as the
    caller's separate ``mrope_positions.add_(1)`` would.
    """
    assert next_token_logits.ndim == 2
    assert next_token_logits.stride(1) == 1
    if positions is not None:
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

    advance_mrope = mrope_positions is not None
    if advance_mrope:
        assert positions is not None
        assert mrope_positions.shape == (3, positions.shape[0])
        assert mrope_positions.stride(1) == 1
        assert mrope_positions.device == positions.device
        assert (
            mrope_positions.untyped_storage().data_ptr()
            != positions.untyped_storage().data_ptr()
        )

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
        positions if positions is not None else topk_index,
        draft_tokens if write_draft_token else topk_index,
        draft_tokens.stride(0) if write_draft_token else 0,
        draft_token_column,
        mrope_positions if advance_mrope else topk_index,
        mrope_positions.stride(0) if advance_mrope else 0,
        num_splits,
        ADVANCE_POSITIONS=positions is not None,
        WRITE_DRAFT_TOKEN=write_draft_token,
        ADVANCE_MROPE=advance_mrope,
        BLOCK=triton.next_power_of_2(num_splits),
        num_warps=1,
    )
    return topk_p, topk_index


@triton.jit
def _draft_topk1_finalize_keys_kernel(
    keys,
    stride_rank,
    stride_row,
    world,
    parts,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    mrope_positions,
    mrope_stride,
    KEY_FLOOR: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_P: tl.constexpr,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    ADVANCE_MROPE: tl.constexpr,
    ADVANCE_POSITIONS: tl.constexpr,
):
    # sharded_verify keys_to_tokens (max over ranks and parts of a row's keys;
    # the low word is 0xFFFFFFFF - token) fused with the topk1 finalize.
    row = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, BLOCK_R)[:, None]
    p = tl.arange(0, BLOCK_P)[None, :]
    k = tl.load(
        keys + row * stride_row + r * stride_rank + p,
        mask=(r < world) & (p < parts),
        other=KEY_FLOOR,
    )
    best = tl.max(tl.max(k, axis=1), axis=0)
    index = 4294967295 - (best & 4294967295)
    # All-zero keys (a graph-capture warmup gather writes zeros) decode to
    # 0xFFFFFFFF; keep the warmup's next draft step in vocabulary range.
    index = tl.where(index > 2147483647, 0, index)
    _finalize_draft_row(
        row, index, topk_p, topk_index, positions, draft_tokens, draft_tokens_stride,
        draft_token_column, mrope_positions, mrope_stride, WRITE_DRAFT_TOKEN, ADVANCE_POSITIONS,
        ADVANCE_MROPE,
    )  # fmt: skip


def draft_topk1_finalize_keys(
    gathered_keys: torch.Tensor,
    world: int,
    splits: int,
    positions: torch.Tensor | None,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
    mrope_positions: torch.Tensor | None = None,
):
    """Select and commit the best token across TP ranks. ``gathered_keys`` is
    the rank-major ``[world * rows * splits]`` int64 gather of every rank's
    shard_keys; one launch reduces them to tokens and finalizes. ``positions``
    None selects only (as draft_topk1_argmax_only)."""
    from sglang.srt.speculative.sharded_verify import _KEY_FLOOR

    bs = gathered_keys.numel() // (world * splits)
    device = gathered_keys.device
    advance_positions = positions is not None
    if advance_positions:
        assert positions.is_contiguous() and positions.shape[0] == bs
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=device)
    topk_index = torch.empty((bs, 1), dtype=torch.int64, device=device)
    if bs == 0:
        return topk_p, topk_index
    write_draft_token = draft_tokens is not None
    advance_mrope = mrope_positions is not None
    if advance_mrope:
        assert mrope_positions.shape == (3, bs) and mrope_positions.stride(1) == 1
    _draft_topk1_finalize_keys_kernel[(bs,)](
        gathered_keys,
        bs * splits,
        splits,
        world,
        splits,
        topk_p,
        topk_index,
        positions if advance_positions else topk_index,
        draft_tokens if write_draft_token else topk_index,
        draft_tokens.stride(0) if write_draft_token else 0,
        draft_token_column,
        mrope_positions if advance_mrope else topk_index,
        mrope_positions.stride(0) if advance_mrope else 0,
        KEY_FLOOR=_KEY_FLOOR,
        BLOCK_R=triton.next_power_of_2(world),
        BLOCK_P=triton.next_power_of_2(splits),
        WRITE_DRAFT_TOKEN=write_draft_token,
        ADVANCE_MROPE=advance_mrope,
        ADVANCE_POSITIONS=advance_positions,
        num_warps=1,
    )
    return topk_p, topk_index


def draft_topk1_argmax_only(next_token_logits: torch.Tensor):
    """Select top-k=1 without mutating caller-owned positions."""
    return draft_topk1_postprocess(next_token_logits, positions=None)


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
