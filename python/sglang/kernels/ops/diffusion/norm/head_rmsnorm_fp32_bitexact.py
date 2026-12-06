# SPDX-License-Identifier: Apache-2.0
"""ATen-ordered FP32 RMSNorm on token-major BF16 attention heads."""

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import cuda_rsqrtf, mul_rn_f32
from sglang.kernels.ops.diffusion.norm.rmsnorm_cast_before_weight_bitexact import (
    _ordered_mean_from_partials,
)
from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _head_rmsnorm_fp32_kernel(
    X,
    Weight,
    Out,
    num_rows,
    HEAD_STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, 128)
    # Q/K may be slices of [T, H, 3, D]. The FP32 result is dense [T, H, D].
    x = tl.load(
        X + rows[:, None] * HEAD_STRIDE + cols[None, :],
        rows[:, None] < num_rows,
        other=0,
    ).to(tl.float32)
    weight = tl.load(Weight + cols).to(tl.float32)
    squares = tl.reshape(mul_rn_f32(x, x), (ROWS, 32, 4))
    mean = _ordered_mean_from_partials(squares, ROWS, 128)
    inv_rms = cuda_rsqrtf(mean + 1e-6)
    y = mul_rn_f32(mul_rn_f32(x, inv_rms[:, None]), weight[None, :])
    tl.store(Out + rows[:, None] * 128 + cols[None, :], y, rows[:, None] < num_rows)


def can_use_head_rmsnorm_fp32(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and torch.version.hip is None
        and x.dtype == torch.bfloat16
        and x.ndim == 4
        and x.shape[0] == 1
        and x.shape[1] > 1
        and x.shape[2] > 1
        and x.shape[3] == 128
        and 16 * 128 <= x.numel() < 2**29
        and x.stride(3) == 1
        and x.stride(1) in (128, 384)
        and x.stride(2) == x.shape[1] * x.stride(1)
        and x.device == weight.device
        and weight.dtype == torch.bfloat16
        and weight.shape == (128,)
        and weight.is_contiguous()
    )


def _fake_head_rmsnorm_fp32(x, weight):
    return torch.empty_like(x, dtype=torch.float32)


@register_custom_op(
    op_name="head_rmsnorm_fp32_bitexact",
    mutates_args=[],
    fake_impl=_fake_head_rmsnorm_fp32,
)
def head_rmsnorm_fp32_bitexact(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Normalize [1, H, T, 128] in FP32, preserving the eager result's strides."""
    if not can_use_head_rmsnorm_fp32(x, weight):
        raise ValueError("Unsupported head RMSNorm FP32 inputs")
    with torch.cuda.device(x.device):
        out = torch.empty_like(x, dtype=torch.float32)
        num_rows = x.numel() // 128
        _head_rmsnorm_fp32_kernel[(triton.cdiv(num_rows, 16),)](
            x,
            weight,
            out,
            num_rows,
            x.stride(1),
            ROWS=16,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
