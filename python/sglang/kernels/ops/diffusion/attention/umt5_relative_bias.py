# SPDX-License-Identifier: Apache-2.0
"""Materialize the masked, per-layer UMT5 relative attention bias."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches


@triton.jit
def _masked_relative_bias_kernel(
    weight,
    buckets,
    attention_mask,
    output,
    length: tl.constexpr,
    heads: tl.constexpr,
    total_heads: tl.constexpr,
    head_offset: tl.constexpr,
    mask_batch_stride: tl.constexpr,
    mask_token_stride: tl.constexpr,
    floor: tl.constexpr,
    block: tl.constexpr,
):
    key = tl.program_id(0) * block + tl.arange(0, block)
    query = tl.program_id(1)
    batch_head = tl.program_id(2)
    valid = key < length
    bucket = tl.load(buckets + key - query + length - 1, valid, other=0)
    bias = tl.load(weight + bucket * total_heads + head_offset + (batch_head % heads))
    mask_row = (batch_head // heads).to(tl.int64) * mask_batch_stride
    keep = tl.load(attention_mask + mask_row + key * mask_token_stride, valid, other=0)
    row = batch_head.to(tl.int64) * length + query
    tl.store(output + row * length + key, tl.where(keep != 0, bias, floor), valid)


@replay_launches
def masked_relative_bias(
    weight: torch.Tensor,
    buckets: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    head_offset: int = 0,
    num_heads: int | None = None,
) -> torch.Tensor:
    batch, length = attention_mask.shape
    total_heads = weight.shape[1]
    heads = total_heads if num_heads is None else num_heads
    output = weight.new_empty((batch, heads, length, length))
    _masked_relative_bias_kernel[(triton.cdiv(length, 256), length, batch * heads)](
        weight,
        buckets,
        attention_mask,
        output,
        length,
        heads,
        total_heads,
        head_offset,
        *attention_mask.stride(),
        torch.finfo(weight.dtype).min,
        256,
    )
    return output
