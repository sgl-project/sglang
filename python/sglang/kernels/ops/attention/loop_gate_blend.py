# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Fused per-head query gate projection and global/local attention blending for LoopCoder."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_loop_gate_blend_kernel(
    q_ptr,
    global_ptr,
    local_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    num_tokens,
    num_heads,
    q_stride_t,
    q_stride_h,
    g_stride_t,
    g_stride_h,
    l_stride_t,
    l_stride_h,
    w_stride_h,
    o_stride_t,
    o_stride_h,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid // num_heads
    h = pid - t * num_heads

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_DIM

    q = tl.load(
        q_ptr + t * q_stride_t + h * q_stride_h + offs_d,
        mask=mask_d,
        other=0.0,
    ).to(tl.float32)
    w = tl.load(
        weight_ptr + h * w_stride_h + offs_d,
        mask=mask_d,
        other=0.0,
    ).to(tl.float32)

    logit = tl.sum(q * w, axis=0)
    if HAS_BIAS:
        logit += tl.load(bias_ptr + h).to(tl.float32)

    # Match eager BF16 path: gate = sigmoid(logit).to(bf16),
    # out = (global * gate + local * (1 - gate)).to(bf16).
    gate = tl.sigmoid(logit).to(tl.bfloat16).to(tl.float32)
    one_minus_gate = (1.0 - gate).to(tl.bfloat16).to(tl.float32)

    g_val = tl.load(
        global_ptr + t * g_stride_t + h * g_stride_h + offs_d,
        mask=mask_d,
        other=0.0,
    ).to(tl.float32)
    l_val = tl.load(
        local_ptr + t * l_stride_t + h * l_stride_h + offs_d,
        mask=mask_d,
        other=0.0,
    ).to(tl.float32)

    g_part = (g_val * gate).to(tl.bfloat16).to(tl.float32)
    l_part = (l_val * one_minus_gate).to(tl.bfloat16).to(tl.float32)
    out = (g_part + l_part).to(tl.bfloat16)

    tl.store(
        out_ptr + t * o_stride_t + h * o_stride_h + offs_d,
        out,
        mask=mask_d,
    )


def fused_loop_gate_blend(
    q: torch.Tensor,
    global_attn: torch.Tensor,
    local_attn: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Compute per-head gate g = sigmoid(q_h . w_h + b_h) and blend g * global + (1 - g) * local.

    Args:
        q: [num_tokens, num_heads * head_dim] BF16
        global_attn: [num_tokens, num_heads * head_dim] BF16
        local_attn: [num_tokens, num_heads * head_dim] BF16
        weight: [num_heads, head_dim] BF16
        bias: [num_heads] BF16 or None
    Returns:
        out: [num_tokens, num_heads * head_dim] BF16
    """
    num_tokens = q.shape[0]
    out = torch.empty_like(global_attn)
    if num_tokens == 0:
        return out

    q_3d = q.view(num_tokens, num_heads, head_dim)
    g_3d = global_attn.view(num_tokens, num_heads, head_dim)
    l_3d = local_attn.view(num_tokens, num_heads, head_dim)
    o_3d = out.view(num_tokens, num_heads, head_dim)

    block_d = triton.next_power_of_2(head_dim)
    grid = (num_tokens * num_heads,)
    _fused_loop_gate_blend_kernel[grid](
        q_3d,
        g_3d,
        l_3d,
        weight,
        bias if bias is not None else weight,
        o_3d,
        num_tokens,
        num_heads,
        q_3d.stride(0),
        q_3d.stride(1),
        g_3d.stride(0),
        g_3d.stride(1),
        l_3d.stride(0),
        l_3d.stride(1),
        weight.stride(0),
        o_3d.stride(0),
        o_3d.stride(1),
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        HAS_BIAS=bias is not None,
        num_warps=4 if block_d >= 128 else 2,
    )
    return out
