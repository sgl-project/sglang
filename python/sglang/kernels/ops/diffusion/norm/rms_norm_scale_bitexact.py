# SPDX-License-Identifier: Apache-2.0
"""ATen FP32 ``F.rms_norm`` over BF16 rows of 4096, then a BF16 scale.

Replaces ``F.rms_norm(x.float(), (4096,)).to(bf16) * scale`` and the optional
``residual + ...`` after it with one kernel, bit for bit.

ATen's vectorized layer-norm kernel runs one 32x4 block per row. Thread t
loads four elements at 512 * j + 4 * t and adds their squares in order. Lanes
fold with shfl_down offsets 16..1, then warps fold as (w0 + w2) + (w1 + w3).
rstd = rsqrtf(sum / 4096 + eps). The input is BF16 upcast, so every square
is exact in FP32 and FMA contraction cannot change the sum.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import cuda_rsqrtf, mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.srt.utils.custom_op import register_custom_op

_DIM = 4096


@triton.jit
def _fold_halves(values, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # shfl_down: element i adds element i + WIDTH.
    lo, hi = tl.split(tl.permute(tl.reshape(values, (ROWS, 2, WIDTH)), (0, 2, 1)))
    return lo + hi


@triton.jit
def _rms_norm_scale_kernel(
    X,
    Scale,
    Residual,
    Out,
    num_rows,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
):
    THREADS: tl.constexpr = 128
    CHUNK: tl.constexpr = THREADS * 4
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    valid = rows < num_rows
    acc = tl.zeros((ROWS, THREADS), tl.float32)
    for j in tl.static_range(DIM // CHUNK):
        cols = j * CHUNK + tl.arange(0, CHUNK)
        x = tl.load(X + rows[:, None] * DIM + cols[None, :], valid[:, None], 0)
        x = x.to(tl.float32)
        even, odd = tl.split(tl.reshape(x, (ROWS, THREADS, 2, 2)))
        x0, x2 = tl.split(even)
        x1, x3 = tl.split(odd)
        acc = acc + x0 * x0
        acc = acc + x1 * x1
        acc = acc + x2 * x2
        acc = acc + x3 * x3
    # Thread t is lane t % 32 of warp t // 32.
    total = tl.reshape(acc, (ROWS * 4, 32))
    total = _fold_halves(total, ROWS * 4, 16)
    total = _fold_halves(total, ROWS * 4, 8)
    total = _fold_halves(total, ROWS * 4, 4)
    total = _fold_halves(total, ROWS * 4, 2)
    total = _fold_halves(total, ROWS * 4, 1)
    total = tl.reshape(total, (ROWS, 4))
    total = _fold_halves(total, ROWS, 2)
    total = _fold_halves(total, ROWS, 1)
    rstd = cuda_rsqrtf(mul_rn_f32(tl.reshape(total, (ROWS,)), 1.0 / DIM) + 1e-6)

    cols = tl.arange(0, DIM)
    offsets = rows[:, None] * DIM + cols[None, :]
    x = tl.load(X + offsets, valid[:, None], 0).to(tl.float32)
    normed = mul_rn_f32(x, rstd[:, None]).to(tl.bfloat16).to(tl.float32)
    scale = tl.load(Scale + cols).to(tl.float32)
    # mul.rn keeps the BF16 multiply and residual add from fusing into an FMA.
    out = mul_rn_f32(normed, scale[None, :]).to(tl.bfloat16)
    if Residual is not None:
        residual = tl.load(Residual + offsets, valid[:, None], 0).to(tl.float32)
        out = (residual + out.to(tl.float32)).to(tl.bfloat16)
    tl.store(Out + offsets, out, valid[:, None])


def can_use_rms_norm_scale(x, scale, residual=None) -> bool:
    return (
        x.is_cuda
        and torch.version.hip is None
        and x.dtype == torch.bfloat16
        and x.ndim >= 2
        and x.shape[-1] == _DIM
        and 0 < x.numel() < 2**31
        and x.is_contiguous()
        and scale.device == x.device
        and scale.dtype == torch.bfloat16
        and scale.numel() == _DIM
        and scale.shape[-1] == _DIM
        and scale.ndim <= x.ndim
        and scale.is_contiguous()
        and (
            residual is None
            or (
                residual.device == x.device
                and residual.dtype == x.dtype
                and residual.shape == x.shape
                and residual.is_contiguous()
            )
        )
    )


@register_custom_op(op_name="rms_norm_scale_bitexact", out_shape="x")
@replay_launches
def rms_norm_scale_bitexact(
    x: torch.Tensor, scale: torch.Tensor, residual: torch.Tensor | None = None
) -> torch.Tensor:
    """``residual + F.rms_norm(x.float()).to(bf16) * scale`` for rows of 4096."""
    if not can_use_rms_norm_scale(x, scale, residual):
        raise ValueError("Unsupported RMSNorm scale inputs")
    rows = x.numel() // _DIM
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        _rms_norm_scale_kernel[(rows,)](
            x,
            scale,
            residual,
            out,
            rows,
            DIM=_DIM,
            ROWS=1,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
