# SPDX-License-Identifier: Apache-2.0
"""FP32 RMSNorm and scale, with BF16 rounding before an optional residual."""

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.kernels.ops.diffusion.norm.rmsnorm_cast_before_weight_bitexact import (
    _ordered_rstd,
)
from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _rmsnorm_indexed_scale_kernel(
    X,
    Scale,
    Selector,
    Residual,
    Out,
    num_rows,
    scale_stride,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, DIM)
    offsets = rows[:, None] * DIM + cols[None, :]
    valid = rows < num_rows
    rstd = _ordered_rstd(X, num_rows, DIM, ROWS)
    x = tl.load(X + offsets, valid[:, None], 0).to(tl.float32)
    if Selector is None:
        scale = tl.load(Scale + cols)[None, :]
    else:
        use_second = tl.load(Selector + rows, valid, False)
        scale_row = tl.where(use_second, scale_stride, 0).to(tl.int64)
        scale = tl.load(Scale + scale_row[:, None] + cols[None, :])
    delta = mul_rn_f32(mul_rn_f32(x, rstd[:, None]), scale).to(tl.bfloat16)
    if Residual is not None:
        residual = tl.load(Residual + offsets, valid[:, None], 0).to(tl.float32)
        delta = (residual + delta.to(tl.float32)).to(tl.bfloat16)
    tl.store(Out + offsets, delta, valid[:, None])


def can_use_rmsnorm_indexed_scale(x, scale, selector=None, residual=None):
    # ATen uses the vectorized 32-lane mean reduction in this row/width regime.
    if not (
        x.is_cuda
        and torch.version.hip is None
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.shape[0] == 1
        and x.shape[-1] == 4096
        and x.shape[1] >= 16
        and x.numel() < 2**29
        and x.is_contiguous()
        and scale.device == x.device
        and scale.dtype == torch.float32
        and scale.shape == ((4096,) if selector is None else (2, 4096))
        and scale.stride(-1) == 1
    ):
        return False
    if selector is not None and not (
        isinstance(selector, torch.Tensor)
        and selector.device == x.device
        and selector.dtype == torch.bool
        and selector.shape == (x.shape[1],)
        and selector.is_contiguous()
    ):
        return False
    return residual is None or (
        residual.device == x.device
        and residual.dtype == x.dtype
        and residual.shape == x.shape
        and residual.is_contiguous()
    )


@register_custom_op(op_name="rmsnorm_indexed_scale_bitexact", out_shape="x")
@replay_launches
def rmsnorm_indexed_scale_bitexact(
    x: torch.Tensor,
    scale: torch.Tensor,
    selector: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Each row uses a shared scale or one of two FP32 scales selected by a bool."""
    if not can_use_rmsnorm_indexed_scale(x, scale, selector, residual):
        raise ValueError("Unsupported indexed RMSNorm scale inputs")
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        _rmsnorm_indexed_scale_kernel[(triton.cdiv(x.shape[1], 4),)](
            x,
            scale,
            selector,
            residual,
            out,
            x.shape[1],
            scale.stride(0),
            DIM=4096,
            ROWS=4,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
