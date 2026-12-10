"""Seeded Gumbel sampling on MLU."""

import math

import torch
import triton
import triton.language as tl
import triton.language.extra.mlu.libdevice as libdevice

from sglang.kernels.ops.sampling.murmur_hash import fmix32
from sglang.srt.hardware_backend.mlu.sampling.murmur_hash import (
    murmur3_mix,
    normalize_seed,
)


@triton.jit
def _prepare_gumbel_kernel(
    seed_ptr,
    positions_ptr,
    hashes_ptr,
    log_u_ptr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    seed_dtype: tl.constexpr = seed_ptr.dtype.element_ty
    tl.static_assert(
        (seed_dtype == tl.int64) or (seed_dtype == tl.uint64),
        "MLU _prepare_gumbel_kernel requires int64 or uint64 seed pointers.",
    )
    # Load both words directly: MLU's 64-bit shift can lose the upper seed bits.
    words = (seed_ptr + row_idx).to(tl.pointer_type(tl.uint32))
    h = tl.full((), 0, tl.uint32)
    h = murmur3_mix(h, tl.load(words))
    h = murmur3_mix(h, tl.load(words + 1))
    h = murmur3_mix(h, tl.load(positions_ptr + row_idx).to(tl.uint32))
    h = murmur3_mix(h, col_offsets.to(tl.uint32))
    signed_hashes = fmix32(h ^ 16).to(tl.int32, bitcast=True)
    # Form U - 1 before the FP32 conversion to preserve the upper-end hash bins.
    u_minus_one = (tl.minimum(signed_hashes, -1) + 1).to(tl.float32) * (
        1.0 / (2**32 - 1)
    )
    offsets = row_idx * VOCAB_SIZE + col_offsets
    tl.store(hashes_ptr + offsets, signed_hashes, mask=col_offsets < VOCAB_SIZE)
    tl.store(log_u_ptr + offsets, u_minus_one, mask=col_offsets < VOCAB_SIZE)


@triton.jit
def _gumbel_argmax_partial_kernel(
    logprobs_ptr,
    hashes_ptr,
    log_u_ptr,
    partial_max_ptr,
    partial_argmax_ptr,
    output_ptr,
    row_stride,
    col_stride,
    VOCAB_SIZE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MIN_GUMBEL: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    col_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offsets = row_idx * VOCAB_SIZE + col_offsets
    mask = col_offsets < VOCAB_SIZE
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
    value, index = tl.max(scores, axis=0, return_indices=True)
    index += block_idx * BLOCK_SIZE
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
    # Blocks follow vocabulary order, so the first winning block breaks ties
    # the same way as torch.argmax over the full row, including NaNs.
    block_idx = tl.argmax(partial_max, axis=0)
    index = tl.load(partial_argmax_ptr + row_idx * NUM_BLOCKS + block_idx)
    tl.store(output_ptr + row_idx, index.to(tl.int64))


def multinomial_with_seed(
    logprobs: torch.Tensor, seed: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Draw from floating-point log weights [batch, vocab] using FP32 Gumbel noise.

    Each row is keyed by its 64-bit seed, position and vocabulary token ID.
    Return int64 token IDs of shape [batch, 1], independently of batch layout.
    """
    batch_size, vocab_size = logprobs.shape
    block_size = 8192
    num_blocks = triton.cdiv(vocab_size, block_size)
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
        hashes,
        log_u,
        VOCAB_SIZE=vocab_size,
        BLOCK_SIZE=block_size,
        num_warps=1,
        num_stages=2,
    )
    # Compute log(U) from U - 1 for hashes in the upper half of the uint32 range.
    log_u.log1p_()
    _gumbel_argmax_partial_kernel[grid](
        logprobs,
        hashes,
        log_u,
        partial_max,
        partial_argmax,
        output,
        *logprobs.stride(),
        VOCAB_SIZE=vocab_size,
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
