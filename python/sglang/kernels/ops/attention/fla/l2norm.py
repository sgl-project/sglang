# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/l2norm.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

from typing import Optional

import torch
import torch.nn as nn
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.utils import input_guard, is_amd

BT_LIST = [8, 16, 32, 64, 128]


def _rocm_l2norm_launch_config(T: int, D: int) -> tuple[int, int, int]:
    """Deterministic Wave64 (CDNA3/gfx942) launch config for l2norm_fwd (D <= 512).

    Avoids startup autotune overhead and HIP-graph issues while replacing the
    NVIDIA-tuned (BT=16, num_warps=8, num_stages=3) defaults that oversubscribe
    Wave64 warps per workgroup on small decode batches and under-pack tiles on
    large prefill sweeps.
    """
    if D == 96:
        if T <= 1024:
            return 4, 1, 1
        if T <= 2048:
            return 16, 2, 1
        if T <= 131072:
            return 32, 4, 1
        return 64, 8, 1
    if D <= 64:
        if T <= 1024:
            return 8, 1, 1
        if T <= 2048:
            return 16, 2, 1
        if T <= 131072:
            return 32, 4, 1
        return 64, 4, 1
    if D <= 128:
        if T <= 1024:
            return 4, 1, 1
        if T <= 2048:
            return 8, 2, 1
        if T <= 131072:
            return 32, 4, 1
        return 64, 8, 1
    if D <= 256:
        if T <= 2048:
            return 8, 4, 1
        return 32, 8, 1
    if T <= 2048:
        return 4, 4, 1
    return 16, 8, 1


# @triton.autotune(
#     configs=[
#         triton.Config({}, num_warps=num_warps) for num_warps in [1, 2, 4, 8, 16, 32]
#     ],
#     key=["D"],
# )
@triton.jit
def l2norm_fwd_kernel1(
    x,
    y,
    D,
    BD: tl.constexpr,
    eps,
    EVEN_D: tl.constexpr = False,
    USE_RSQRT: tl.constexpr = False,
):
    i_t = tl.program_id(0).to(tl.int64)
    x += i_t * D
    y += i_t * D
    # Compute mean and variance
    cols = tl.arange(0, BD)
    if EVEN_D:
        b_x = tl.load(x + cols).to(tl.float32)
    else:
        mask = cols < D
        b_x = tl.load(x + cols, mask=mask, other=0.0).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=0)
    if USE_RSQRT:
        b_rstd = tl.rsqrt(b_var + eps)
    else:
        b_rstd = 1 / tl.sqrt(b_var + eps)
    # tl.store(Rstd + i_t, rstd)
    # Normalize and apply linear transformation
    b_y = (b_x * b_rstd).to(y.dtype.element_ty)
    if EVEN_D:
        tl.store(y + cols, b_y)
    else:
        mask = cols < D
        tl.store(y + cols, b_y, mask=mask)


# @triton.autotune(
#     configs=[
#         triton.Config({"BT": BT}, num_warps=num_warps)
#         for num_warps in [1, 2, 4, 8, 16]
#         for BT in BT_LIST
#     ],
#     key=["D", "NB"],
# )
@triton.jit(do_not_specialize=["T"])
def l2norm_fwd_kernel(
    x,
    y,
    eps,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    EVEN_D: tl.constexpr = False,
    USE_RSQRT: tl.constexpr = False,
):
    # Rebase pointers with scalar int64 CTA offset so 2D tile offsets stay int32
    # (enabling 128-bit buffer_load_dwordx4 / buffer_store_dwordx4 on CDNA3).
    t_start = tl.program_id(0).to(tl.int64) * BT
    x_base = x + t_start * D
    y_base = y + t_start * D
    o_t = tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    offs = o_t[:, None] * D + o_d[None, :]
    full_t = t_start + BT <= T
    if EVEN_D and full_t:
        b_x = tl.load(x_base + offs).to(tl.float32)
    elif EVEN_D:
        m_t = o_t < (T - t_start)
        b_x = tl.load(x_base + offs, mask=m_t[:, None], other=0.0).to(tl.float32)
    else:
        m_x = (o_t[:, None] < (T - t_start)) & (o_d[None, :] < D)
        b_x = tl.load(x_base + offs, mask=m_x, other=0.0).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1)
    if USE_RSQRT:
        b_y = b_x * tl.rsqrt(b_var + eps)[:, None]
    else:
        b_y = b_x / tl.sqrt(b_var + eps)[:, None]
    b_out = b_y.to(y_base.dtype.element_ty)
    if EVEN_D and full_t:
        tl.store(y_base + offs, b_out)
    elif EVEN_D:
        m_t = o_t < (T - t_start)
        tl.store(y_base + offs, b_out, mask=m_t[:, None])
    else:
        m_x = (o_t[:, None] < (T - t_start)) & (o_d[None, :] < D)
        tl.store(y_base + offs, b_out, mask=m_x)


@triton.jit(do_not_specialize=["T"])
def _l2norm_fwd_d96_kernel(
    x,
    y,
    eps,
    T,
    BT: tl.constexpr,
):
    """Exact 64+32 unmasked split-vector L2-norm for D=96 on ROCm."""
    t_start = tl.program_id(0).to(tl.int64) * BT
    x_base = x + t_start * 96
    y_base = y + t_start * 96
    o_t = tl.arange(0, BT)
    row_offs = o_t[:, None] * 96
    c0 = tl.arange(0, 64)
    c1 = 64 + tl.arange(0, 32)
    full_t = t_start + BT <= T
    if full_t:
        b_x0 = tl.load(x_base + row_offs + c0[None, :]).to(tl.float32)
        b_x1 = tl.load(x_base + row_offs + c1[None, :]).to(tl.float32)
    else:
        m_t = o_t < (T - t_start)
        b_x0 = tl.load(
            x_base + row_offs + c0[None, :], mask=m_t[:, None], other=0.0
        ).to(tl.float32)
        b_x1 = tl.load(
            x_base + row_offs + c1[None, :], mask=m_t[:, None], other=0.0
        ).to(tl.float32)
    b_var = tl.sum(b_x0 * b_x0, axis=1) + tl.sum(b_x1 * b_x1, axis=1)
    b_rstd = tl.rsqrt(b_var + eps)
    b_y0 = (b_x0 * b_rstd[:, None]).to(y_base.dtype.element_ty)
    b_y1 = (b_x1 * b_rstd[:, None]).to(y_base.dtype.element_ty)
    if full_t:
        tl.store(y_base + row_offs + c0[None, :], b_y0)
        tl.store(y_base + row_offs + c1[None, :], b_y1)
    else:
        m_t = o_t < (T - t_start)
        tl.store(y_base + row_offs + c0[None, :], b_y0, mask=m_t[:, None])
        tl.store(y_base + row_offs + c1[None, :], b_y1, mask=m_t[:, None])


def l2norm_fwd(
    x: torch.Tensor, eps: float = 1e-6, output_dtype: Optional[torch.dtype] = None
):
    x_shape_og = x.shape
    x = x.view(-1, x.shape[-1])
    # allocate output
    if output_dtype is None:
        y = torch.empty_like(x)
    else:
        y = torch.empty_like(x, dtype=output_dtype)
    assert y.stride(-1) == 1
    T, D = x.shape[0], x.shape[-1]
    if T == 0:
        return y.view(x_shape_og)
    # rstd = torch.empty((T,), dtype=torch.float32, device=x.device)
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")

    if D <= 512:
        if is_amd and D == 96:
            bt, num_warps, num_stages = _rocm_l2norm_launch_config(T, D)
            _l2norm_fwd_d96_kernel[(triton.cdiv(T, bt),)](
                x,
                y,
                eps,
                T=T,
                BT=bt,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        else:
            if is_amd:
                bt, num_warps, num_stages = _rocm_l2norm_launch_config(T, D)
            else:
                bt, num_warps, num_stages = 16, 8, 3

            l2norm_fwd_kernel[(triton.cdiv(T, bt),)](
                x,
                y,
                eps,
                T=T,
                D=D,
                BD=BD,
                BT=bt,
                EVEN_D=(BD == D),
                USE_RSQRT=is_amd,
                num_warps=num_warps,
                num_stages=num_stages,
            )
    else:
        num_warps = (2 if BD <= 1024 else 4) if is_amd else 8
        num_stages = 1 if is_amd else 3
        l2norm_fwd_kernel1[(T,)](
            x,
            y,
            eps=eps,
            D=D,
            BD=BD,
            EVEN_D=(BD == D),
            USE_RSQRT=is_amd,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    return y.view(x_shape_og)


@triton.jit(do_not_specialize=["T"])
def gdn_prefill_qkv_prepare_kernel(
    q,
    k,
    v,
    q_out,
    k_out,
    v_out,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    v_stride_t,
    v_stride_h,
    v_stride_d,
    T,
    H_QK: tl.constexpr,
    H_V: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    """Materialize strided Q/K/V into token-major tensors in one launch."""
    token_block = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1)

    o_t = token_block * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_x = (o_t[:, None] < T) & (o_d[None, :] < D)
    if head_idx < H_QK:
        # Match l2norm_fwd_kernel's block layout so the BF16 reduction tree is
        # unchanged for strided inputs.
        q_block = (
            q
            + head_idx * q_stride_h
            + o_t[:, None] * q_stride_t
            + o_d[None, :] * q_stride_d
        )
        k_block = (
            k
            + head_idx * k_stride_h
            + o_t[:, None] * k_stride_t
            + o_d[None, :] * k_stride_d
        )
        q_values = tl.load(q_block, mask=m_x, other=0.0).to(tl.float32)
        k_values = tl.load(k_block, mask=m_x, other=0.0).to(tl.float32)
        q_output_block = q_out + head_idx * D + o_t[:, None] * (H_QK * D) + o_d[None, :]
        k_output_block = k_out + head_idx * D + o_t[:, None] * (H_QK * D) + o_d[None, :]
        tl.store(
            q_output_block,
            q_values.to(q_output_block.dtype.element_ty),
            mask=m_x,
        )
        tl.store(
            k_output_block,
            k_values.to(k_output_block.dtype.element_ty),
            mask=m_x,
        )
    else:
        value_head = head_idx - H_QK
        v_block = (
            v
            + value_head * v_stride_h
            + o_t[:, None] * v_stride_t
            + o_d[None, :] * v_stride_d
        )
        v_values = tl.load(v_block, mask=m_x, other=0.0)
        v_output_block = (
            v_out + value_head * D + o_t[:, None] * (H_V * D) + o_d[None, :]
        )
        tl.store(v_output_block, v_values, mask=m_x)


def gdn_prefill_qkv_prepare_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare Q/K/V for FlashInfer, materializing only strided inputs."""
    if q.ndim != 3 or k.shape != q.shape or v.ndim != 3:
        raise ValueError(
            "GDN fused prepare requires equal Q/K [T, Hqk, D] shapes and "
            "V [T, Hv, D], got "
            f"{q.shape=}, {k.shape=}, {v.shape=}"
        )
    if v.shape[0] != q.shape[0] or v.shape[2] != q.shape[2]:
        raise ValueError(
            "GDN fused prepare requires common token and head-dim axes, got "
            f"{q.shape=}, {v.shape=}"
        )
    if q.device != k.device or q.device != v.device:
        raise ValueError("GDN fused prepare requires Q/K/V on the same device")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("GDN fused prepare requires equal Q/K/V dtypes")

    T, H_QK, D = q.shape
    H_V = v.shape[1]
    if D > 512:
        raise ValueError(f"GDN fused prepare supports head dim <= 512, got {D}")
    if q.is_contiguous() and k.is_contiguous() and v.is_contiguous():
        return l2norm_fwd(q, eps), l2norm_fwd(k, eps), v

    q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    v_out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    BT = 16
    BD = triton.next_power_of_2(D)
    grid = (triton.cdiv(T, BT), H_QK + H_V)
    gdn_prefill_qkv_prepare_kernel[grid](
        q,
        k,
        v,
        q_out,
        k_out,
        v_out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        T=T,
        H_QK=H_QK,
        H_V=H_V,
        D=D,
        BT=BT,
        BD=BD,
        num_warps=4,
        num_stages=2,
    )
    return l2norm_fwd(q_out, eps), l2norm_fwd(k_out, eps), v_out


class L2NormFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    def forward(ctx, x, eps=1e-6, output_dtype=None):
        return l2norm_fwd(x, eps, output_dtype)


def l2norm(
    x: torch.Tensor, eps: float = 1e-6, output_dtype: Optional[torch.dtype] = None
) -> torch.Tensor:
    return L2NormFunction.apply(x, eps, output_dtype)


l2_norm = l2norm


class L2Norm(nn.Module):
    def __init__(self, eps: float = 1e-6, output_dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.eps = eps
        self.output_dtype = output_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l2norm(x, self.eps, self.output_dtype)
