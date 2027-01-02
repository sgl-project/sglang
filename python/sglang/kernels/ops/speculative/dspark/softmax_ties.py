"""Temperature softmax over whole rows that gives equal logits equal probabilities.

Each row is normalized with one maximum and one sum: ``p = exp(l / T - M) / Z``. Tokens
with the same logit therefore get the same bits, which a thresholding consumer (top-p)
needs: a cut on the probabilities keeps or drops a group of tied tokens as a whole.

Two launches. The first reduces each row slice to (max, sum of exp against that max),
adding its tiles in a fixed order. The second combines a row's slices in slice order,
identically in every program, and writes the probabilities. No float atomics, so the
same logits give the same bits on every call and device.

Both kernels are built without floating-point contraction. With it, the compiler fuses
multiply-adds in some unrolled copies of the element code and not in others, and two
tokens with one logit then differ in the last bit depending on where they sit.

No serving path calls this module: the one-call top-p kernel (``top_p_probs``) runs the
same arithmetic, and the tests hold it to this reference.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Tile of one reduction, the most slices a row is split into, warps per program.
_BLOCK = 2048
_MAX_SLICES = 64
_NUM_WARPS = 8


@triton.jit
def _row_softmax_stats_kernel(
    logits_ptr,
    temp_ptr,
    stats_ptr,
    row_stride,
    VOCAB: tl.constexpr,
    SLICE: tl.constexpr,
    S: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1).to(tl.int64)
    temp = tl.load(temp_ptr + row)
    base = logits_ptr + row * row_stride
    start = part * SLICE
    stop = tl.minimum(start + SLICE, VOCAB)

    slice_max = float("-inf")
    for tile in range(TILES):
        offs = start + tile * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(base + offs, mask=offs < stop, other=float("-inf")).to(tl.float32)
        slice_max = tl.maximum(slice_max, tl.max(tl.div_rn(x, temp), 0))

    slice_sum = 0.0
    for tile in range(TILES):
        offs = start + tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < stop
        x = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        e = tl.exp(tl.div_rn(x, temp) - slice_max)
        slice_sum += tl.sum(tl.where(mask, e, 0.0), 0)
    # A slice with nothing finite contributes nothing (exp(-inf - -inf) is NaN).
    if slice_max == float("-inf"):
        slice_sum = 0.0

    out = stats_ptr + (row * S + part) * 2
    tl.store(out, slice_max)
    tl.store(out + 1, slice_sum)


@triton.jit
def _row_softmax_apply_kernel(
    logits_ptr,
    temp_ptr,
    stats_ptr,
    out_ptr,
    row_stride,
    VOCAB: tl.constexpr,
    SLICE: tl.constexpr,
    S: tl.constexpr,
    S_P2: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1).to(tl.int64)
    temp = tl.load(temp_ptr + row)

    # The row's maximum and sum, combined the same way by each of its programs.
    parts = tl.arange(0, S_P2)
    live = parts < S
    stats = stats_ptr + (row * S + parts) * 2
    maxes = tl.load(stats, mask=live, other=float("-inf"))
    sums = tl.load(stats + 1, mask=live, other=0.0)
    row_max = tl.max(maxes, 0)
    scale = tl.where(maxes == float("-inf"), 0.0, tl.exp(maxes - row_max))
    row_sum = tl.sum(sums * scale, 0)

    base = logits_ptr + row * row_stride
    out = out_ptr + row * VOCAB
    start = part * SLICE
    stop = tl.minimum(start + SLICE, VOCAB)
    for tile in range(TILES):
        offs = start + tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < stop
        x = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        e = tl.exp(tl.div_rn(x, temp) - row_max)
        tl.store(out + offs, tl.div_rn(e, row_sum), mask=mask)


def _num_slices(vocab: int) -> int:
    slices = 1
    while slices < _MAX_SLICES and vocab // (slices * 2) >= _BLOCK:
        slices *= 2
    return slices


def softmax_temp_keep_ties(
    *,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rows_per_request: int,
) -> torch.Tensor:
    """FP32 ``softmax(logits / temperature)`` per row, ``[rows, vocab]``, with one
    temperature per request (``rows_per_request`` consecutive rows)."""
    if logits.ndim != 2 or not logits.is_contiguous():
        raise ValueError("logits must be a contiguous [rows, vocab] tensor")
    rows, vocab = logits.shape
    bs = rows // rows_per_request
    if bs * rows_per_request != rows:
        raise ValueError(
            f"{rows} rows are not a multiple of rows_per_request {rows_per_request}"
        )
    temps = torch.repeat_interleave(
        temperatures.reshape(bs).to(torch.float32), rows_per_request, dim=0
    ).contiguous()
    slices = _num_slices(vocab)
    slice_len = triton.cdiv(vocab, slices)
    tiles = triton.cdiv(slice_len, _BLOCK)
    stats = torch.empty(rows * slices * 2, dtype=torch.float32, device=logits.device)
    out = torch.empty(rows, vocab, dtype=torch.float32, device=logits.device)
    grid = (rows, slices)
    _row_softmax_stats_kernel[grid](
        logits,
        temps,
        stats,
        logits.stride(0),
        VOCAB=vocab,
        SLICE=slice_len,
        S=slices,
        TILES=tiles,
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    _row_softmax_apply_kernel[grid](
        logits,
        temps,
        stats,
        out,
        logits.stride(0),
        VOCAB=vocab,
        SLICE=slice_len,
        S=slices,
        S_P2=triton.next_power_of_2(slices),
        TILES=tiles,
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return out
