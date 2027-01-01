# SPDX-License-Identifier: Apache-2.0
"""Coalesced fused QK-RMSNorm + Interleaved RoPE Triton kernel for LingBot-Video.

Replaces 4 separate memory-bound passes (``norm_q``, ``norm_k``, ``rope(q)``,
``rope(k)``) with a single 2D-grid pass that performs contiguous vectorized loads,
keeps RMSNorm statistics and interleaved rotation in FP32 registers, and writes
``(q_out, k_out)`` once.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.ops.diffusion.common.platform import is_cuda


@triton.jit
def _lingbot_qknorm_interleaved_rope_kernel(
    q_ptr,
    k_ptr,
    wq_ptr,
    wk_ptr,
    cos_ptr,
    sin_ptr,
    qo_ptr,
    ko_ptr,
    stride_qs,
    stride_qh,
    stride_ks,
    stride_kh,
    stride_cs,
    eps,
    HEADS: tl.constexpr,
    HEADS_PAD: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
):
    s = tl.program_id(0)
    is_k = tl.program_id(1)

    offs_half = tl.arange(0, HALF_D)
    cos_v = tl.load(cos_ptr + s * stride_cs + offs_half).to(tl.float32)
    sin_v = tl.load(sin_ptr + s * stride_cs + offs_half).to(tl.float32)

    in_ptr = k_ptr if is_k == 1 else q_ptr
    out_ptr = ko_ptr if is_k == 1 else qo_ptr
    w_ptr = wk_ptr if is_k == 1 else wq_ptr
    s_stride = stride_ks if is_k == 1 else stride_qs
    h_stride = stride_kh if is_k == 1 else stride_qh

    offs_d = tl.arange(0, D)
    w = tl.load(w_ptr + offs_d).to(tl.float32)

    offs_h = tl.arange(0, HEADS_PAD)
    h_mask = offs_h < HEADS
    base = s * s_stride + offs_h[:, None] * h_stride + offs_d[None, :]
    x = tl.load(in_ptr + base, mask=h_mask[:, None], other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=1) / D
    xn = x * tl.rsqrt(var + eps)[:, None] * w[None, :]

    xe, xo = tl.split(tl.reshape(xn, (HEADS_PAD, HALF_D, 2)))
    re = xe * cos_v[None, :] - xo * sin_v[None, :]
    ro = xe * sin_v[None, :] + xo * cos_v[None, :]
    out = tl.reshape(tl.join(re, ro), (HEADS_PAD, D))
    tl.store(out_ptr + base, out.to(out_ptr.dtype.element_ty), mask=h_mask[:, None])


def can_use_lingbot_qknorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    if not (
        is_cuda()
        and q.is_cuda
        and k.is_cuda
        and wq.is_cuda
        and wk.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and q.device == k.device == wq.device == wk.device == cos.device == sin.device
        and q.ndim == 4
        and k.shape == q.shape
        and q.dtype == k.dtype
        and q.dtype in (torch.bfloat16, torch.float16)
        and wq.dtype in (q.dtype, torch.float32)
        and wk.dtype in (q.dtype, torch.float32)
        and cos.dtype == torch.float32
        and sin.dtype == torch.float32
        and q.is_contiguous()
        and k.is_contiguous()
        and wq.is_contiguous()
        and wk.is_contiguous()
        and cos.is_contiguous()
        and sin.is_contiguous()
    ):
        return False
    b, s, h, d = q.shape
    m = b * s
    if (
        m <= 0
        or h < 1
        or h > 32
        or d < 16
        or d > 256
        or (d & (d - 1)) != 0
        or wq.shape != (d,)
        or wk.shape != (d,)
        or cos.shape != (m, d // 2)
        or sin.shape != (m, d // 2)
    ):
        return False
    return True


def lingbot_qknorm_interleaved_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, s, h, d = q.shape
    m = b * s
    q_flat = q.view(m, h, d)
    k_flat = k.view(m, h, d)
    qo = torch.empty_like(q_flat)
    ko = torch.empty_like(k_flat)
    heads_pad = triton.next_power_of_2(h)
    _lingbot_qknorm_interleaved_rope_kernel[(m, 2)](
        q_flat,
        k_flat,
        wq,
        wk,
        cos,
        sin,
        qo,
        ko,
        q_flat.stride(0),
        q_flat.stride(1),
        k_flat.stride(0),
        k_flat.stride(1),
        cos.stride(0),
        float(eps),
        HEADS=h,
        HEADS_PAD=heads_pad,
        D=d,
        HALF_D=d // 2,
        num_warps=4,
    )
    return qo.view(b, s, h, d), ko.view(b, s, h, d)
