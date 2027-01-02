# SPDX-License-Identifier: Apache-2.0
"""Fused RMSNorm + adaLN affine/residual kernels for Vidu S3 Dense & Refiner blocks.

Numerical contract (``lossless`` tier):
- Keeps FP32 RMSNorm variance accumulation (``mean(x.float()^2) + 1e-6``) and
  IEEE-refined ``libdevice.rsqrt``.
- Refiner kernels preserve FP32 modulation scaling before the single BF16 cast
  (``(x.float() * rsqrt(...) * scale_f32).to(bf16)``) and BF16 residual add.
- Dense kernels preserve the BF16 round after RMSNorm before BF16 modulation
  scaling (``rms_norm(x).to(bf16) * scale_bf16``) and BF16 residual add.
- Verified on SM90 (H200) and SM103 (B300) for hidden sizes 3072 (Refiner) and
  2048/3072/4096 (Dense Backbone) against an FP64 oracle via
  ``quality_tier_admission``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

try:
    from triton.language.extra.cuda import libdevice
except ImportError:
    libdevice = None


@triton.jit(do_not_specialize=["M", "T"])
def _vidu_refiner_residual_and_norm_kernel(
    UPD_ptr,
    GATE_ptr,
    RES_ptr,
    NEXT_SCALE_ptr,
    SEL_ptr,
    OUT_RES_ptr,
    OUT_NORM_ptr,
    M,
    T,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_SELECTOR: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_C)
    mask = cols < C
    offset = row * C + cols

    upd = tl.load(UPD_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    mean_sq1 = tl.sum(upd * upd, axis=0) * (1.0 / C)
    inv_rms1 = libdevice.rsqrt(mean_sq1 + EPS)

    if HAS_SELECTOR:
        tok = row % T
        sel_idx = tl.load(SEL_ptr + tok).to(tl.int64)
        s_off = sel_idx * C + cols
        gate = tl.load(GATE_ptr + s_off, mask=mask, other=0.0).to(tl.float32)
        next_scale = tl.load(NEXT_SCALE_ptr + s_off, mask=mask, other=0.0).to(
            tl.float32
        )
    else:
        gate = tl.load(GATE_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        next_scale = tl.load(NEXT_SCALE_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    delta_bf16 = ((upd * inv_rms1) * gate).to(tl.bfloat16)
    res = tl.load(RES_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    new_res_bf16 = (res + delta_bf16.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT_RES_ptr + offset, new_res_bf16, mask=mask)

    new_res_f32 = tl.where(mask, new_res_bf16.to(tl.float32), 0.0)
    mean_sq2 = tl.sum(new_res_f32 * new_res_f32, axis=0) * (1.0 / C)
    inv_rms2 = libdevice.rsqrt(mean_sq2 + EPS)
    next_in_bf16 = ((new_res_f32 * inv_rms2) * next_scale).to(tl.bfloat16)
    tl.store(OUT_NORM_ptr + offset, next_in_bf16, mask=mask)


@triton.jit(do_not_specialize=["M"])
def _vidu_dense_rms_affine_kernel(
    X_ptr,
    SCALE_ptr,
    RES_ptr,
    OUT_ptr,
    M,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_C)
    mask = cols < C
    offset = row * C + cols

    x = tl.load(X_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) * (1.0 / C)
    inv_rms = libdevice.rsqrt(mean_sq + EPS)
    # DenseBlock's RMSNorm rounds to BF16 before multiplying by BF16 modulation.
    norm_bf16 = (x * inv_rms).to(tl.bfloat16)
    scale_bf16 = tl.load(SCALE_ptr + cols, mask=mask, other=0.0).to(tl.bfloat16)
    delta_bf16 = (norm_bf16.to(tl.float32) * scale_bf16.to(tl.float32)).to(tl.bfloat16)
    if HAS_RESIDUAL:
        res = tl.load(RES_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        out = (res + delta_bf16.to(tl.float32)).to(tl.bfloat16)
    else:
        out = delta_bf16
    tl.store(OUT_ptr + offset, out, mask=mask)


@triton.jit(do_not_specialize=["M"])
def _vidu_dense_residual_and_norm_kernel(
    UPD_ptr,
    GATE_ptr,
    RES_ptr,
    NEXT_SCALE_ptr,
    OUT_RES_ptr,
    OUT_NORM_ptr,
    M,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_C)
    mask = cols < C
    offset = row * C + cols

    upd = tl.load(UPD_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    mean_sq1 = tl.sum(upd * upd, axis=0) * (1.0 / C)
    inv_rms1 = libdevice.rsqrt(mean_sq1 + EPS)
    norm1_bf16 = (upd * inv_rms1).to(tl.bfloat16)
    gate_bf16 = tl.load(GATE_ptr + cols, mask=mask, other=0.0).to(tl.bfloat16)
    delta_bf16 = (norm1_bf16.to(tl.float32) * gate_bf16.to(tl.float32)).to(tl.bfloat16)

    res = tl.load(RES_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    new_res_bf16 = (res + delta_bf16.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT_RES_ptr + offset, new_res_bf16, mask=mask)

    new_res_f32 = tl.where(mask, new_res_bf16.to(tl.float32), 0.0)
    mean_sq2 = tl.sum(new_res_f32 * new_res_f32, axis=0) * (1.0 / C)
    inv_rms2 = libdevice.rsqrt(mean_sq2 + EPS)
    norm2_bf16 = (new_res_f32 * inv_rms2).to(tl.bfloat16)
    next_scale_bf16 = tl.load(NEXT_SCALE_ptr + cols, mask=mask, other=0.0).to(
        tl.bfloat16
    )
    next_in_bf16 = (norm2_bf16.to(tl.float32) * next_scale_bf16.to(tl.float32)).to(
        tl.bfloat16
    )
    tl.store(OUT_NORM_ptr + offset, next_in_bf16, mask=mask)


def _num_warps_for(block_c: int) -> int:
    if block_c <= 1024:
        return 4
    if block_c <= 4096:
        return 8
    return 16


def vidu_refiner_residual_and_norm(
    update: Tensor,
    gate_scale: Tensor,
    residual: Tensor,
    next_scale: Tensor,
    *,
    selector: Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Fused residual add + next pre-norm for RefinerBlock."""
    if update.device.type == "npu":
        if not torch.compiler.is_compiling():
            from sglang.kernels.ops.diffusion.norm.vidu_s3_fused_npu_triton import (
                vidu_refiner_residual_and_norm_npu,
            )

            return vidu_refiner_residual_and_norm_npu(
                update, gate_scale, residual, next_scale, selector=selector, eps=eps
            )
        raise ValueError("vidu_refiner_residual_and_norm does not support NPU compile")
    if not update.is_cuda or update.dtype != torch.bfloat16:
        raise ValueError("vidu_refiner_residual_and_norm requires CUDA BF16 input")
    c = update.shape[-1]
    if c <= 0 or c > 8192:
        raise ValueError(f"Unsupported hidden size {c}")
    upd_c = update.contiguous()
    res_c = residual.contiguous()
    m = upd_c.numel() // c
    out_res = torch.empty_like(upd_c)
    out_norm = torch.empty_like(upd_c)
    if m == 0:
        return out_res, out_norm
    gate_c = gate_scale.contiguous()
    next_c = next_scale.contiguous()
    has_sel = selector is not None
    if has_sel:
        sel_c = (
            selector.to(torch.int32) if selector.dtype == torch.bool else selector
        ).contiguous()
        t = sel_c.numel()
        if m % t != 0:
            raise ValueError(f"selector length {t} does not divide rows {m}")
    else:
        sel_c = upd_c
        t = 1
    block_c = max(64, triton.next_power_of_2(c))
    with torch.cuda.device(upd_c.device):
        _vidu_refiner_residual_and_norm_kernel[(m,)](
            upd_c,
            gate_c,
            res_c,
            next_c,
            sel_c,
            out_res,
            out_norm,
            m,
            t,
            c,
            block_c,
            has_sel,
            eps,
            num_warps=_num_warps_for(block_c),
            enable_fp_fusion=False,
        )
    return out_res, out_norm


def vidu_dense_rms_affine(
    x: Tensor,
    scale: Tensor,
    residual: Tensor | None = None,
    *,
    eps: float = 1e-6,
) -> Tensor:
    """Fused ``RMSNorm(x) * scale`` (or ``residual + RMSNorm(x) * scale``) for DenseBlock."""
    if x.device.type == "npu":
        if not torch.compiler.is_compiling():
            from sglang.kernels.ops.diffusion.norm.vidu_s3_fused_npu_triton import (
                vidu_dense_rms_affine_npu,
            )

            return vidu_dense_rms_affine_npu(x, scale, residual, eps=eps)
        raise ValueError("vidu_dense_rms_affine does not support NPU compile")
    if not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("vidu_dense_rms_affine requires CUDA BF16 input")
    c = x.shape[-1]
    if c <= 0 or c > 8192:
        raise ValueError(f"Unsupported hidden size {c}")
    x_c = x.contiguous()
    m = x_c.numel() // c
    out = torch.empty_like(x_c)
    if m == 0:
        return out
    scale_c = scale.contiguous()
    res_c = x_c if residual is None else residual.contiguous()
    block_c = max(64, triton.next_power_of_2(c))
    with torch.cuda.device(x_c.device):
        _vidu_dense_rms_affine_kernel[(m,)](
            x_c,
            scale_c,
            res_c,
            out,
            m,
            c,
            block_c,
            residual is not None,
            eps,
            num_warps=_num_warps_for(block_c),
            enable_fp_fusion=False,
        )
    return out


def vidu_dense_residual_and_norm(
    update: Tensor,
    gate_scale: Tensor,
    residual: Tensor,
    next_scale: Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Fused ``new = res + norm(upd)*gate`` and ``next_in = norm(new)*next_scale``."""
    if update.device.type == "npu":
        if not torch.compiler.is_compiling():
            from sglang.kernels.ops.diffusion.norm.vidu_s3_fused_npu_triton import (
                vidu_dense_residual_and_norm_npu,
            )

            return vidu_dense_residual_and_norm_npu(
                update, gate_scale, residual, next_scale, eps=eps
            )
        raise ValueError("vidu_dense_residual_and_norm does not support NPU compile")
    if not update.is_cuda or update.dtype != torch.bfloat16:
        raise ValueError("vidu_dense_residual_and_norm requires CUDA BF16 input")
    c = update.shape[-1]
    if c <= 0 or c > 8192:
        raise ValueError(f"Unsupported hidden size {c}")
    upd_c = update.contiguous()
    res_c = residual.contiguous()
    m = upd_c.numel() // c
    out_res = torch.empty_like(upd_c)
    out_norm = torch.empty_like(upd_c)
    if m == 0:
        return out_res, out_norm
    gate_c = gate_scale.contiguous()
    next_c = next_scale.contiguous()
    block_c = max(64, triton.next_power_of_2(c))
    with torch.cuda.device(upd_c.device):
        _vidu_dense_residual_and_norm_kernel[(m,)](
            upd_c,
            gate_c,
            res_c,
            next_c,
            out_res,
            out_norm,
            m,
            c,
            block_c,
            eps,
            num_warps=_num_warps_for(block_c),
            enable_fp_fusion=False,
        )
    return out_res, out_norm
