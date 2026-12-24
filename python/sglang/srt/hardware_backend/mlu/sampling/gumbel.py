"""Seeded Gumbel sampling on MLU."""

import math

import torch
import triton
import triton.language as tl
import triton.language.extra.mlu.libdevice as libdevice

from sglang.srt.hardware_backend.mlu.sampling.murmur_hash import (
    murmur_hash32_row,
    normalize_seed,
)


@triton.jit
def _prepare_gumbel_kernel(
    seed_ptr,
    positions_ptr,
    token_ids_ptr,
    hashes_ptr,
    log_u_ptr,
    num_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offsets = row_idx * num_cols + col_offsets
    token_ids = col_offsets
    if token_ids_ptr is not None:
        token_ids = tl.load(
            token_ids_ptr + offsets, mask=col_offsets < num_cols, other=0
        )
    signed_hashes = murmur_hash32_row(seed_ptr, positions_ptr, row_idx, token_ids).to(
        tl.int32, bitcast=True
    )
    # Form U - 1 before the FP32 conversion to preserve the upper-end hash bins.
    u_minus_one = (tl.minimum(signed_hashes, -1) + 1).to(tl.float32) * (
        1.0 / (2**32 - 1)
    )
    tl.store(hashes_ptr + offsets, signed_hashes, mask=col_offsets < num_cols)
    tl.store(log_u_ptr + offsets, u_minus_one, mask=col_offsets < num_cols)


@triton.jit
def _max_with_token_id(scores, token_ids):
    # Match argmax in vocabulary order, including ties across sorted blocks.
    scores = tl.where(scores != scores, float("inf"), scores)
    max_score = tl.max(scores, axis=0)
    token_id = tl.min(tl.where(scores == max_score, token_ids, 0x7FFFFFFF), axis=0)
    return max_score, token_id


@triton.jit
def _gumbel_argmax_partial_kernel(
    logprobs_ptr,
    token_ids_ptr,
    hashes_ptr,
    log_u_ptr,
    partial_max_ptr,
    partial_argmax_ptr,
    output_ptr,
    row_stride,
    col_stride,
    num_cols,
    NUM_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MIN_GUMBEL: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    col_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offsets = row_idx * num_cols + col_offsets
    mask = col_offsets < num_cols
    signed_hashes = tl.load(hashes_ptr + offsets, mask=mask, other=0)
    negative_log_u = tl.load(log_u_ptr + offsets, mask=mask, other=0.0)
    u = tl.maximum(signed_hashes, 1).to(tl.float32) * (1.0 / (2**32 - 1))
    log_u = tl.where(signed_hashes < 0, negative_log_u, libdevice.log(u))
    gumbel = -libdevice.log(-tl.minimum(log_u, -(2.0**-32)))
    # Keep the finite lower endpoint of the FP64 sampler when the hash is zero.
    gumbel = tl.where(signed_hashes == 0, MIN_GUMBEL, gumbel)
    logprobs = tl.load(
        logprobs_ptr + row_idx * row_stride + col_offsets * col_stride,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    scores = tl.where(mask, logprobs + gumbel, -float("inf"))
    if token_ids_ptr is None:
        value, index = tl.max(scores, axis=0, return_indices=True)
        index += block_idx * BLOCK_SIZE
    else:
        token_ids = tl.load(token_ids_ptr + offsets, mask=mask, other=0x7FFFFFFF)
        value, index = _max_with_token_id(scores, token_ids.to(tl.int32))
    if NUM_BLOCKS == 1:
        tl.store(output_ptr + row_idx, index.to(tl.int64))
    else:
        tl.store(partial_max_ptr + row_idx * NUM_BLOCKS + block_idx, value)
        tl.store(partial_argmax_ptr + row_idx * NUM_BLOCKS + block_idx, index)


@triton.jit
def _gumbel_argmax_final_kernel(
    partial_max_ptr,
    partial_argmax_ptr,
    output_ptr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    block_offsets = tl.arange(0, BLOCK_SIZE)
    partial_max = tl.load(
        partial_max_ptr + row_idx * NUM_BLOCKS + block_offsets,
        mask=block_offsets < NUM_BLOCKS,
        other=-float("inf"),
    )
    partial_argmax = tl.load(
        partial_argmax_ptr + row_idx * NUM_BLOCKS + block_offsets,
        mask=block_offsets < NUM_BLOCKS,
        other=0x7FFFFFFF,
    )
    _, index = _max_with_token_id(partial_max, partial_argmax)
    tl.store(output_ptr + row_idx, index.to(tl.int64))


def multinomial_with_seed(
    logprobs: torch.Tensor,
    seed: torch.Tensor,
    positions: torch.Tensor,
    *,
    token_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Draw from floating-point log weights [batch, num_cols] using FP32 Gumbel noise.

    Each row is keyed by its 64-bit seed, position and vocabulary token ID.
    For sorted weights, token_ids maps each column to its vocabulary ID.
    Return int64 token IDs of shape [batch, 1].
    """
    batch_size, num_cols = logprobs.shape
    if token_ids is not None:
        token_ids = token_ids.contiguous()
    block_size = 8192
    num_blocks = triton.cdiv(num_cols, block_size)
    hashes = torch.empty(logprobs.shape, device=logprobs.device, dtype=torch.int32)
    log_u = torch.empty(logprobs.shape, device=logprobs.device, dtype=torch.float32)
    output = torch.empty((batch_size, 1), device=logprobs.device, dtype=torch.int64)
    partial_max = torch.empty(
        (batch_size, num_blocks), device=logprobs.device, dtype=torch.float32
    )
    partial_argmax = torch.empty_like(partial_max, dtype=torch.int32)
    grid = (batch_size, num_blocks)
    _prepare_gumbel_kernel[grid](
        normalize_seed(seed),
        positions.contiguous(),
        token_ids,
        hashes,
        log_u,
        num_cols,
        BLOCK_SIZE=block_size,
        num_warps=1,
        num_stages=2,
    )
    # Compute log(U) from U - 1 for hashes in the upper half of the uint32 range.
    log_u.log1p_()
    _gumbel_argmax_partial_kernel[grid](
        logprobs,
        token_ids,
        hashes,
        log_u,
        partial_max,
        partial_argmax,
        output,
        *logprobs.stride(),
        num_cols,
        NUM_BLOCKS=num_blocks,
        BLOCK_SIZE=block_size,
        MIN_GUMBEL=-math.log(torch.finfo(torch.float64).max),
        num_warps=1,
        num_stages=2,
    )
    if num_blocks > 1:
        _gumbel_argmax_final_kernel[(batch_size,)](
            partial_max,
            partial_argmax,
            output,
            NUM_BLOCKS=num_blocks,
            BLOCK_SIZE=triton.next_power_of_2(num_blocks),
            num_warps=1,
        )
    return output
