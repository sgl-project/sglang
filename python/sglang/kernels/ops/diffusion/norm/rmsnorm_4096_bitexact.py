# SPDX-License-Identifier: Apache-2.0
"""Single-pass register-sequential width-4096 BF16 RMSNorm and residual+RMSNorm.

Matches ATen's vectorized CUDA Reduce.cuh FP32 summation order (32 lanes,
4-element vectors, 32 sequential chunks of 128 elements, descending warp
shuffles) while keeping the entire 4096-element row resident in registers
(1 row per CTA, 4 warps). This eliminates the register spills and extra HBM
traffic of multi-row CTA kernels on Hopper SM90 while preserving bitwise
identity with ``x + delta`` followed by Qwen3-style cast-before-weight RMSNorm.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import cuda_rsqrtf, mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.kernels.ops.diffusion.common.platform import is_cuda
from sglang.kernels.ops.diffusion.norm.rmsnorm_cast_before_weight_bitexact import (
    _ordered_mean_from_partials,
)
from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _acc4_seq(acc, t4):
    p0, p1 = tl.split(tl.permute(tl.reshape(t4, (32, 4, 2, 2)), (0, 1, 3, 2)))
    c0, c1 = tl.split(p0)
    c2, c3 = tl.split(p1)
    acc = acc + c0
    acc = acc + c1
    acc = acc + c2
    acc = acc + c3
    return acc


@triton.jit
def _seq_sum_32_chunks(sq_t):
    """Sum ``[32, 4, 32]`` sequentially along axis 2 in exact chunk order 0..31."""
    a, b = tl.split(tl.permute(tl.reshape(sq_t, (32, 4, 2, 16)), (0, 1, 3, 2)))
    a0, a1 = tl.split(tl.permute(tl.reshape(a, (32, 4, 2, 8)), (0, 1, 3, 2)))
    b0, b1 = tl.split(tl.permute(tl.reshape(b, (32, 4, 2, 8)), (0, 1, 3, 2)))

    a00, a01 = tl.split(tl.permute(tl.reshape(a0, (32, 4, 2, 4)), (0, 1, 3, 2)))
    a10, a11 = tl.split(tl.permute(tl.reshape(a1, (32, 4, 2, 4)), (0, 1, 3, 2)))
    b00, b01 = tl.split(tl.permute(tl.reshape(b0, (32, 4, 2, 4)), (0, 1, 3, 2)))
    b10, b11 = tl.split(tl.permute(tl.reshape(b1, (32, 4, 2, 4)), (0, 1, 3, 2)))

    acc = tl.zeros((32, 4), dtype=tl.float32)
    acc = _acc4_seq(acc, a00)
    acc = _acc4_seq(acc, a01)
    acc = _acc4_seq(acc, a10)
    acc = _acc4_seq(acc, a11)
    acc = _acc4_seq(acc, b00)
    acc = _acc4_seq(acc, b01)
    acc = _acc4_seq(acc, b10)
    acc = _acc4_seq(acc, b11)
    return acc


@triton.jit
def _rmsnorm_4096_regseq_kernel(X, W, NormOut, M, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    base = row * 4096
    cols = tl.arange(0, 4096)
    xf = tl.load(X + base + cols).to(tl.float32)
    sq = mul_rn_f32(xf, xf)
    sq_t = tl.permute(tl.reshape(sq, (32, 32, 4)), (1, 2, 0))
    acc = _seq_sum_32_chunks(sq_t)
    mean = _ordered_mean_from_partials(tl.reshape(acc, (1, 32, 4)), 1, 4096)
    rstd = cuda_rsqrtf(mean + EPS)
    w = tl.load(W + cols).to(tl.float32)
    normed = mul_rn_f32(xf, rstd).to(tl.bfloat16).to(tl.float32)
    out = mul_rn_f32(normed, w).to(tl.bfloat16)
    tl.store(NormOut + base + cols, out)


@triton.jit
def _res_rmsnorm_4096_regseq_kernel(X, Delta, W, ResOut, NormOut, M, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    base = row * 4096
    cols = tl.arange(0, 4096)
    x = tl.load(X + base + cols).to(tl.float32)
    d = tl.load(Delta + base + cols).to(tl.float32)
    res_bf16 = (x + d).to(tl.bfloat16)
    tl.store(ResOut + base + cols, res_bf16)

    xf = res_bf16.to(tl.float32)
    sq = mul_rn_f32(xf, xf)
    sq_t = tl.permute(tl.reshape(sq, (32, 32, 4)), (1, 2, 0))
    acc = _seq_sum_32_chunks(sq_t)
    mean = _ordered_mean_from_partials(tl.reshape(acc, (1, 32, 4)), 1, 4096)
    rstd = cuda_rsqrtf(mean + EPS)
    w = tl.load(W + cols).to(tl.float32)
    normed = mul_rn_f32(xf, rstd).to(tl.bfloat16).to(tl.float32)
    out = mul_rn_f32(normed, w).to(tl.bfloat16)
    tl.store(NormOut + base + cols, out)


def can_use_rmsnorm_4096_bitexact(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    delta: torch.Tensor | None = None,
) -> bool:
    """Return True when single-pass register-sequential width-4096 norm applies."""
    if not (
        is_cuda()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.ndim >= 2
        and x.shape[-1] == 4096
        and 16 <= x.numel() // 4096
        and x.numel() < 2**29
        and weight.device == x.device
        and weight.dtype == torch.bfloat16
        and weight.shape == (4096,)
        and weight.is_contiguous()
        and eps in (1e-6, 1e-5)
    ):
        return False
    if delta is not None and not (
        delta.device == x.device
        and delta.dtype == torch.bfloat16
        and delta.shape == x.shape
        and delta.is_contiguous()
    ):
        return False
    return True


def _fake_rmsnorm_4096(x, weight, eps=1e-6):
    return torch.empty_like(x)


def _fake_res_rmsnorm_4096(x, delta, weight, eps=1e-6):
    return torch.empty_like(x), torch.empty_like(x)


@register_custom_op(
    op_name="rmsnorm_4096_bitexact",
    mutates_args=[],
    fake_impl=_fake_rmsnorm_4096,
)
@replay_launches
def rmsnorm_4096_bitexact(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Bit-exact width-4096 BF16 RMSNorm (cast before weight) in one HBM pass."""
    if not can_use_rmsnorm_4096_bitexact(x, weight, eps):
        raise ValueError(
            "rmsnorm_4096_bitexact requires contiguous CUDA BF16 width-4096 "
            "inputs with >=16 rows, contiguous BF16 weight, and eps in (1e-6, 1e-5)."
        )
    rows = x.numel() // 4096
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        _rmsnorm_4096_regseq_kernel[(rows,)](
            x,
            weight,
            out,
            rows,
            eps,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


@register_custom_op(
    op_name="residual_add_rmsnorm_4096_bitexact",
    mutates_args=[],
    fake_impl=_fake_res_rmsnorm_4096,
)
@replay_launches
def residual_add_rmsnorm_4096_bitexact(
    x: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact ``res = x + delta`` fused with width-4096 BF16 RMSNorm(res)."""
    if not can_use_rmsnorm_4096_bitexact(x, weight, eps, delta):
        raise ValueError(
            "residual_add_rmsnorm_4096_bitexact requires matching contiguous CUDA "
            "BF16 width-4096 tensors with >=16 rows and eps in (1e-6, 1e-5)."
        )
    rows = x.numel() // 4096
    with torch.cuda.device(x.device):
        res_out = torch.empty_like(x)
        norm_out = torch.empty_like(x)
        _res_rmsnorm_4096_regseq_kernel[(rows,)](
            x,
            delta,
            weight,
            res_out,
            norm_out,
            rows,
            eps,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return res_out, norm_out
