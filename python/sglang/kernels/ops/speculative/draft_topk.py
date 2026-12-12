"""Top-k draft tokens and their softmax probabilities in one scan of the logits.

An EAGLE tree draft (topk > 1) scores every candidate over the whole vocabulary
after each step. ``softmax`` + ``torch.topk`` write and re-read a full
``[rows, vocab]`` probability matrix to keep ``k`` entries a row. Here a first
kernel reduces each ``BLOCK`` of a row to a *partial*: its ``k`` largest logits,
their token ids, its largest logit and ``sum(exp(logit - largest))``. A second
kernel picks the row's ``k`` largest among the partials' candidates and divides by
the row's sum.

The partials of a row are all a rank needs to contribute, so under tensor
parallelism each rank can scan its own vocabulary shard of the LM head and the
ranks exchange partials (``rows * splits * (2 k + 2)`` floats a rank) instead of
gathering ``[rows, vocab]`` logits: :func:`draft_topk_partials` on the shard, an
all-gather of the result by the caller, then :func:`draft_topk_finalize` with
``world`` ranks.

Contract: ``topk_index`` holds the ids of the ``k`` largest logits of each row in
descending order, ``topk_p`` their ``softmax`` probabilities (fp32). Equal logits
are returned lowest id first. A NaN logit is never selected and adds nothing to
the sum. Probabilities agree with ``torch.softmax`` to fp32 rounding (the sum is
taken partial by partial).

Coverage: 2-D logits with contiguous rows, any float dtype, ``2 <= k <= 8``, a
vocabulary below 2**24 tokens (ids travel as fp32). For ``k == 1`` use
``topk1.draft_topk1_postprocess``, which skips the sum.
``lilicorr.lilicorr_topk_lse`` computes the same top-k with a log-sum-exp in four
launches (tile scan, ``torch.topk`` and sort of the tile maxima, select) and only
for a power-of-two ``k``.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_DRAFT_TOPK_BLOCK = 8192
DRAFT_TOPK_MAX_K = 8


@triton.jit
def _draft_topk_partial_kernel(
    logits,
    partials,
    logits_row_stride,
    start,
    valid,
    vocab_size,
    num_splits: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # int64 row base: row * stride overflows int32 once rows * vocab reaches 2^31.
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    lanes = tl.arange(0, BLOCK)
    cols = split * BLOCK + lanes
    # columns [0, valid) of this rank's logits are token ids start + column
    mask = (cols < valid) & (start + cols < vocab_size)
    vals = tl.load(
        logits + row * logits_row_stride + cols,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    # A NaN is never selected and adds nothing to the sum.
    vals = tl.where(vals == vals, vals, -float("inf"))

    # a partial: K values, K token ids, the block's largest value, its sum
    out = partials + (row * num_splits + split) * (2 * K + 2)
    # one reduction gives the largest logit and, of equal ones, the lowest id
    block_max, best = tl.max(vals, axis=0, return_indices=True)
    # a block of -inf only: exp(-inf - 0) keeps its sum at zero
    shift = tl.where(block_max > -float("inf"), block_max, 0.0)
    tl.store(out + 2 * K, block_max)
    tl.store(out + 2 * K + 1, tl.sum(tl.exp(vals - shift), axis=0))

    value = block_max
    for j in tl.static_range(K):
        if j > 0:
            vals = tl.where(lanes == best, -float("inf"), vals)
            value, best = tl.max(vals, axis=0, return_indices=True)
        tl.store(out + j, value)
        tl.store(out + K + j, (start + split * BLOCK + best).to(tl.float32))


@triton.jit
def _draft_topk_finalize_kernel(
    partials,
    topk_p,
    topk_index,
    positions,
    stride_rank,
    num_splits: tl.constexpr,
    WORLD: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    SPLIT_BLOCK: tl.constexpr,
    ADVANCE_POSITIONS: tl.constexpr,
):
    row = tl.program_id(0)
    width = 2 * K + 2
    row_base = row * num_splits * width

    # the row's partials, rank by rank: token ids ascend with (rank, split)
    parts = tl.arange(0, SPLIT_BLOCK)
    part_mask = parts < WORLD * num_splits
    part_at = (
        row_base + (parts // num_splits) * stride_rank + (parts % num_splits) * width
    )
    block_max = tl.load(partials + part_at + 2 * K, mask=part_mask, other=-float("inf"))
    block_sum = tl.load(partials + part_at + 2 * K + 1, mask=part_mask, other=0.0)
    row_max = tl.max(block_max, axis=0)
    total = tl.sum(block_sum * tl.exp(block_max - row_max), axis=0)

    lanes = tl.arange(0, BLOCK)
    mask = lanes < WORLD * num_splits * K
    part = lanes // K
    at = (
        row_base
        + (part // num_splits) * stride_rank
        + (part % num_splits) * width
        + lanes % K
    )
    vals = tl.load(partials + at, mask=mask, other=-float("inf"))
    for j in tl.static_range(K):
        value, best = tl.max(vals, axis=0, return_indices=True)
        best_part = best // K
        index = tl.load(
            partials
            + row_base
            + (best_part // num_splits) * stride_rank
            + (best_part % num_splits) * width
            + K
            + best % K
        )
        tl.store(topk_index + row * K + j, index.to(tl.int64))
        tl.store(topk_p + row * K + j, tl.exp(value - row_max) / total)
        vals = tl.where(lanes == best, -float("inf"), vals)

    if ADVANCE_POSITIONS:
        tl.store(positions + row, tl.load(positions + row) + 1)


def draft_topk_partials(
    logits: torch.Tensor,
    topk: int,
    *,
    start: int = 0,
    valid: Optional[int] = None,
    vocab_size: Optional[int] = None,
) -> torch.Tensor:
    """``[rows, splits, 2 * topk + 2]`` fp32 partials of the logits (module
    docstring). ``logits`` may be one rank's vocabulary shard: its columns
    ``[0, valid)`` are the token ids ``start + column`` below ``vocab_size``. The
    number of splits depends only on the logits' width, which every rank shares."""
    assert logits.ndim == 2 and logits.stride(1) == 1
    assert 2 <= topk <= DRAFT_TOPK_MAX_K, topk
    rows, width = logits.shape
    valid = width if valid is None else valid
    vocab_size = start + valid if vocab_size is None else vocab_size
    assert vocab_size < 1 << 24, vocab_size
    num_splits = triton.cdiv(width, _DRAFT_TOPK_BLOCK)
    partials = torch.empty(
        (rows, num_splits, 2 * topk + 2), dtype=torch.float32, device=logits.device
    )
    if rows == 0:
        return partials
    _draft_topk_partial_kernel[(rows, num_splits)](
        logits,
        partials,
        logits.stride(0),
        start,
        valid,
        vocab_size,
        num_splits,
        K=topk,
        BLOCK=_DRAFT_TOPK_BLOCK,
        num_warps=8,
    )
    return partials


def draft_topk_finalize(
    partials: torch.Tensor,
    topk: int,
    positions: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(topk_p, topk_index)`` from ``[rows, splits, 2 * topk + 2]`` partials, or
    from ``[world, rows, splits, 2 * topk + 2]``: the partials of every rank's
    shard, in rank order. ``positions`` ([rows]), if given, is advanced by one."""
    assert partials.is_contiguous() and partials.dtype == torch.float32
    assert partials.shape[-1] == 2 * topk + 2
    world = partials.shape[0] if partials.ndim == 4 else 1
    rows, num_splits = partials.shape[-3], partials.shape[-2]
    device = partials.device
    advance = positions is not None
    if advance:
        assert positions.ndim == 1 and positions.is_contiguous()
        assert positions.shape[0] == rows and positions.device == device

    topk_p = torch.empty((rows, topk), dtype=torch.float32, device=device)
    topk_index = torch.empty((rows, topk), dtype=torch.int64, device=device)
    if rows == 0:
        return topk_p, topk_index
    _draft_topk_finalize_kernel[(rows,)](
        partials,
        topk_p,
        topk_index,
        # Dummy operand when positions are not advanced: never dereferenced.
        positions if advance else topk_index,
        rows * num_splits * (2 * topk + 2),
        num_splits,
        WORLD=world,
        K=topk,
        BLOCK=triton.next_power_of_2(world * num_splits * topk),
        SPLIT_BLOCK=triton.next_power_of_2(world * num_splits),
        ADVANCE_POSITIONS=advance,
        num_warps=1,
    )
    return topk_p, topk_index


def draft_topk_postprocess(
    next_token_logits: torch.Tensor,
    topk: int,
    positions: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(topk_p [rows, topk] fp32, topk_index [rows, topk] int64)`` of full-width
    draft logits, see the module docstring. ``positions`` ([rows]), if given, is
    advanced by one in place, as the draft step does after its top-k."""
    assert next_token_logits.shape[1] >= topk
    return draft_topk_finalize(
        draft_topk_partials(next_token_logits, topk), topk, positions
    )
