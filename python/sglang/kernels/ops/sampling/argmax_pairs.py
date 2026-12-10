"""Greedy top-1 over vocab shards as per-rank ``(max, index)`` pairs.

Unlike softcap_row_argmax (one CTA per row, no NaN rule), these split each row
over CTAs for the few rows of a draft step and keep a NaN rule: the first NaN
wins as in torch.argmax, or with ``draft_nan_sentinel`` a NaN loses to every
number as in draft_topk1_postprocess. Ties take the lowest index. CUDA only.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _partial_max(
    X,
    V,
    I,
    N: tl.constexpr,
    STRIDE: tl.constexpr,
    START: tl.constexpr,
    SPLITS: tl.constexpr,
    SENTINEL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    col = split * BLOCK + tl.arange(0, BLOCK)
    valid = col < N
    x = tl.load(X + row * STRIDE + col, valid, other=-float("inf")).to(tl.float32)
    if SENTINEL:
        x = tl.where(x == x, x, -1e30)
    nan = valid & (x != x)
    first_nan = tl.min(tl.where(nan, col, 2147483647), 0)
    maximum = tl.max(tl.where(nan, -float("inf"), x), 0)
    index = tl.min(tl.where(valid & (x == maximum), col, 2147483647), 0)
    index = tl.where(first_nan != 2147483647, first_nan, index)
    maximum = tl.where(first_nan != 2147483647, float("nan"), maximum)
    tl.store(V + row * SPLITS + split, maximum)
    tl.store(I + row * SPLITS + split, index + START)


@triton.jit
def _merge(
    V,
    I,
    OUT,
    ROWS: tl.constexpr,
    PARTS: tl.constexpr,
    RANK_MAJOR: tl.constexpr,
    PACK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.arange(0, BLOCK)
    if RANK_MAJOR:
        off = (part * ROWS + row) * 2
        value = tl.load(V + off, part < PARTS, other=-float("inf"))
        index = tl.load(V + off + 1, part < PARTS, other=2147483647).to(tl.int32)
    else:
        off = row * PARTS + part
        value = tl.load(V + off, part < PARTS, other=-float("inf"))
        index = tl.load(I + off, part < PARTS, other=2147483647)
    nan = (part < PARTS) & (value != value)
    nan_index = tl.min(tl.where(nan, index, 2147483647), 0)
    maximum = tl.max(tl.where(nan, -float("inf"), value), 0)
    result = tl.min(tl.where((part < PARTS) & (value == maximum), index, 2147483647), 0)
    result = tl.where(nan_index != 2147483647, nan_index, result)
    if PACK:
        maximum = tl.where(nan_index != 2147483647, float("nan"), maximum)
        tl.store(OUT + row * 2, maximum)
        tl.store(OUT + row * 2 + 1, result.to(tl.float32))
    else:
        tl.store(OUT + row, result.to(tl.int64))


def local_argmax_pair(
    logits, vocab_start=0, valid_vocab=None, draft_nan_sentinel=False
):
    """fp32 ``[rows, 2]``: the max of ``logits[:, :valid_vocab]`` and its index
    plus ``vocab_start``; the index is exact while ``vocab_start + width < 2**24``.
    A rank with no valid column gives ``(-inf, 2**24 - 1)``, which never wins."""
    rows, width = logits.shape
    width = width if valid_vocab is None else valid_vocab
    pairs = torch.empty((rows, 2), device=logits.device, dtype=torch.float32)
    if rows == 0:
        return pairs
    if width == 0:
        pairs[:, 0] = -float("inf")
        pairs[:, 1] = 2**24 - 1
        return pairs
    splits = triton.cdiv(width, 8192)
    vals = torch.empty((rows, splits), device=logits.device, dtype=torch.float32)
    ids = torch.empty((rows, splits), device=logits.device, dtype=torch.int32)
    _partial_max[(rows, splits)](
        logits,
        vals,
        ids,
        width,
        logits.stride(0),
        vocab_start,
        splits,
        draft_nan_sentinel,
        8192,
        num_warps=8,
    )
    _merge[(rows,)](
        vals,
        ids,
        pairs,
        rows,
        splits,
        False,
        True,
        triton.next_power_of_2(splits),
        num_warps=1,
    )
    return pairs


def merge_argmax_pairs(pairs):
    """int64 ``[rows, 1]`` global top-1 from rank-major ``[ranks, rows, 2]`` pairs."""
    ranks, rows, _ = pairs.shape
    result = torch.empty((rows, 1), dtype=torch.int64, device=pairs.device)
    if rows:
        _merge[(rows,)](
            pairs,
            pairs,
            result,
            rows,
            ranks,
            True,
            False,
            triton.next_power_of_2(ranks),
            num_warps=1,
        )
    return result
