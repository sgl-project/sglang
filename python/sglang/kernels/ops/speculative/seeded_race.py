import torch
import triton
import triton.language as tl

from sglang.kernels.ops.sampling.murmur_hash import hash_seed_position_column
from sglang.kernels.ops.speculative.row_argmax import (
    _argmax_pair,
    _medium_argmax_final_kernel,
)

# Relative; FP32 scores are within 4e-7 of the FP64 ones for every uint32 hash.
_SCREEN_MARGIN = tl.constexpr(1e-5)
_HASH_SPACING = tl.constexpr(2.0**-32)


@triton.jit
def _score_fp32(prob, hashed):
    u = (hashed.to(tl.float32) + 0.5) * _HASH_SPACING
    # FP32 u has lost bits near 1; rescale by the exact 1 - u from the integer hash.
    v = ((0xFFFFFFFF - hashed).to(tl.uint32).to(tl.float32) + 0.5) * _HASH_SPACING
    e = -tl.log(u) * tl.where(u < 0.5, 1.0, v / (1.0 - u))
    return prob / tl.where(u == 1.0, v, e)


@triton.jit
def _score_fp64(prob, hashed):
    u = (hashed.to(tl.float64) + 0.5) * _HASH_SPACING
    return prob.to(tl.float64) * (1.0 / -tl.log(u))


@triton.jit
def _seeded_race_partial_kernel(
    PROBS,
    SEEDS,
    POSITIONS,
    PV,
    PI,
    stride,
    col_offset,
    N: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0).to(tl.int64), tl.program_id(1)
    seed = tl.load(SEEDS + row).to(tl.uint64)
    position = tl.load(POSITIONS + row).to(tl.uint32)
    ix = part * BLOCK + tl.arange(0, BLOCK)
    valid = ix < N
    prob = tl.load(PROBS + row * stride + ix, valid, 0.0)
    hashed = hash_seed_position_column(seed, position, (col_offset + ix).to(tl.uint32))
    score = _score_fp32(prob, hashed)
    # A NaN wins the argmax, so it must reach the FP64 scores.
    score = tl.where(score == score, score, float("inf"))
    score = tl.where(valid, score, -1.0)
    best, index = tl.reduce((score, ix), 0, _argmax_pair)
    near = tl.sum((score >= best * (1.0 - _SCREEN_MARGIN)).to(tl.int32), axis=0)
    if (near > 1) & (best > 0):
        exact = tl.where(valid, _score_fp64(prob, hashed), -1.0)
        value, index = tl.reduce((exact, ix), 0, _argmax_pair)
    else:
        top_prob = tl.load(PROBS + row * stride + index)
        column = (col_offset + index).to(tl.uint32)
        value = _score_fp64(top_prob, hash_seed_position_column(seed, position, column))
    tl.store(PV + row * SPLITS + part, value)
    tl.store(PI + row * SPLITS + part, index)


def seeded_race_argmax(
    probs: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    col_offset: int = 0,
) -> torch.Tensor:
    """[rows] int64 argmax of ``probs / -log(u)``, u hashed from (seed, position, column).

    FP32 ``probs`` rows are distributions with unit column stride. The index is that of
    the FP64 scores: FP32 only screens each block for its winner.
    """
    assert probs.ndim == 2 and probs.dtype == torch.float32 and probs.stride(1) == 1
    rows, n = probs.shape
    block = 2048
    splits = triton.cdiv(n, block)
    values = torch.empty((rows, splits), dtype=torch.float64, device=probs.device)
    indices = torch.empty((rows, splits), dtype=torch.int32, device=probs.device)
    out = torch.empty(rows, dtype=torch.int64, device=probs.device)
    _seeded_race_partial_kernel[(rows, splits)](
        probs,
        seeds,
        positions,
        values,
        indices,
        probs.stride(0),
        col_offset,
        n,
        splits,
        block,
        num_warps=4,
        enable_fp_fusion=False,  # _score_fp32 needs u rounded before 1 - u
    )
    _medium_argmax_final_kernel[(rows,)](
        values, indices, out, splits, triton.next_power_of_2(splits), num_warps=1
    )
    return out
