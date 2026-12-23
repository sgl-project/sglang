# SPDX-License-Identifier: Apache-2.0
"""Fused Triton T5 RMSNorm preserving FP32 statistics and cast-before-scale order."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches


@triton.jit
def _t5_layer_norm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_row,
    N: tl.constexpr,
    eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_row + cols, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, axis=0) / N
    inv = tl.rsqrt(var + eps)
    # Match T5LayerNorm: cast normalized activations to weight dtype before scaling.
    normed = (xf * inv).to(x.dtype)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row * stride_row + cols, w * normed, mask=mask)


@replay_launches
def t5_layer_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    x2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    out = torch.empty_like(x2d)
    hidden_size = x2d.shape[-1]
    block = triton.next_power_of_2(hidden_size)
    num_warps = 8 if block >= 2048 else 4
    _t5_layer_norm_kernel[(x2d.shape[0],)](
        x2d,
        weight,
        out,
        x2d.stride(0),
        hidden_size,
        eps,
        BLOCK=block,
        num_warps=num_warps,
    )
    return out.view_as(hidden_states)
