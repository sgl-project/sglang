"""Row-wise ``argmax(logprobs + gumbel)`` with noise hashed from (seed, position, column).

The noise needs FP64, but only the winner's block does: an FP32 pass bounds every
block's best score, and FP64 runs on the blocks within `_SCREEN_MARGIN` of the row's best.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.sampling.murmur_hash import hash_seed_position_column
from sglang.kernels.ops.speculative.row_argmax import (
    _argmax_pair,
    _medium_argmax_final_kernel,
)

_BLOCK_SIZE = 1024
# FP32 scores are off by under 1e-4 for |logprob| < 1000.
_SCREEN_MARGIN = tl.constexpr(1e-3)
_UINT32_MAX = tl.constexpr(4294967295.0)
_HASH_SPACING = tl.constexpr(2.0**-32)
_FP64_MAX = tl.constexpr(torch.finfo(torch.float64).max)
# -log(_FP64_MAX): the noise of hash 0, whose log is clamped to the FP64 range.
_MIN_GUMBEL = tl.constexpr(-709.782712893384)


@triton.jit
def _load_block(
    logprobs, seeds, positions, row, part, row_stride, vocab_size, BLOCK: tl.constexpr
):
    cols = part * BLOCK + tl.arange(0, BLOCK)
    mask = cols < vocab_size
    logprob = tl.load(
        logprobs + row * row_stride + cols, mask=mask, other=-float("inf")
    )
    seed = tl.load(seeds + row).to(tl.uint64)
    position = tl.load(positions + row).to(tl.uint32)
    hashed = hash_seed_position_column(seed, position, cols.to(tl.uint32))
    return logprob, hashed, tl.where(mask, cols, 0x7FFFFFFF)


@triton.jit
def _screen_kernel(
    logprobs,
    seeds,
    positions,
    block_bounds,
    row_stride,
    vocab_size,
    num_splits,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0).to(tl.int64), tl.program_id(1)
    logprob, hashed, _ = _load_block(
        logprobs, seeds, positions, row, part, row_stride, vocab_size, BLOCK
    )
    x = hashed.to(tl.float32) / _UINT32_MAX
    # Near x == 1, take 1 - x from the integer hash: FP32 x has lost those bits.
    y = (0xFFFFFFFF - hashed).to(tl.uint32).to(tl.float32) / _UINT32_MAX
    series = y * (1.0 + y * (1.0 / 2 + y * (1.0 / 3 + y * (1.0 / 4 + y / 5))))
    neg_log_x = tl.where(y < 0.0625, series, -tl.log(x))
    gumbel = -tl.log(tl.maximum(neg_log_x, _HASH_SPACING))
    score = logprob.to(tl.float32) + tl.where(hashed == 0, _MIN_GUMBEL, gumbel)
    # A NaN wins the argmax, so its block must reach the FP64 pass.
    score = tl.where(score != score, float("inf"), score)
    tl.store(block_bounds + row * num_splits + part, tl.max(score, axis=0))


@triton.jit
def _exact_kernel(
    logprobs,
    seeds,
    positions,
    block_bounds,
    block_scores,
    block_indices,
    row_stride,
    vocab_size,
    num_splits,
    BLOCK: tl.constexpr,
    SPLITS_BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0).to(tl.int64), tl.program_id(1)
    splits = tl.arange(0, SPLITS_BLOCK)
    bounds = tl.load(
        block_bounds + row * num_splits + splits,
        mask=splits < num_splits,
        other=-float("inf"),
    )
    threshold = tl.max(bounds, axis=0) - _SCREEN_MARGIN
    best_score = tl.full((), -float("inf"), tl.float64)
    best_index = tl.full((), 0x7FFFFFFF, tl.int32)
    if tl.load(block_bounds + row * num_splits + part) >= threshold:
        logprob, hashed, indices = _load_block(
            logprobs, seeds, positions, row, part, row_stride, vocab_size, BLOCK
        )
        log_x = tl.log(hashed.to(tl.float64) / _UINT32_MAX)
        # x == 1 would give +inf noise: cap it at the hash spacing.
        neg_log_x = -tl.minimum(tl.maximum(log_x, -_FP64_MAX), -_HASH_SPACING)
        score = logprob.to(tl.float64) - tl.log(neg_log_x)
        best_score, best_index = tl.reduce((score, indices), 0, _argmax_pair)
    tl.store(block_scores + row * num_splits + part, best_score)
    tl.store(block_indices + row * num_splits + part, best_index)


def seeded_multinomial(
    logprobs: torch.Tensor, seeds: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """[rows] int64 indices drawn from [rows, vocab] log-weights, one seed per row.

    CUDA; floating ``logprobs`` with unit column stride, contiguous 1D integer
    ``seeds`` and ``positions``. A NaN wins and ties take the lowest index, as in
    ``torch.argmax``.
    """
    assert logprobs.ndim == 2 and logprobs.stride(1) == 1
    rows, vocab_size = logprobs.shape
    num_splits = triton.cdiv(vocab_size, _BLOCK_SIZE)
    splits_block = triton.next_power_of_2(num_splits)
    device = logprobs.device
    block_bounds = torch.empty((rows, num_splits), dtype=torch.float32, device=device)
    block_scores = torch.empty((rows, num_splits), dtype=torch.float64, device=device)
    block_indices = torch.empty((rows, num_splits), dtype=torch.int32, device=device)
    out = torch.empty(rows, dtype=torch.int64, device=device)
    if rows == 0:
        return out
    grid = (rows, num_splits)
    _screen_kernel[grid](
        logprobs,
        seeds,
        positions,
        block_bounds,
        logprobs.stride(0),
        vocab_size,
        num_splits,
        BLOCK=_BLOCK_SIZE,
    )
    _exact_kernel[grid](
        logprobs,
        seeds,
        positions,
        block_bounds,
        block_scores,
        block_indices,
        logprobs.stride(0),
        vocab_size,
        num_splits,
        BLOCK=_BLOCK_SIZE,
        SPLITS_BLOCK=splits_block,
    )
    _medium_argmax_final_kernel[(rows,)](
        block_scores, block_indices, out, num_splits, splits_block, num_warps=1
    )
    return out
