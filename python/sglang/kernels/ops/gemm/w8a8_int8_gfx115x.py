# SPDX-License-Identifier: Apache-2.0
"""gfx115x Triton W8A8 INT8 dense linear kernels (M=1 GEMV, M<=8 GEMV, M>8 GEMM)."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

_GEMV_MAX_M = 8


@triton.jit
def _w8a8_gemv_m1_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    b_ptr,
    o_ptr,
    N,
    K,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """M=1: per-token absmax quant fused into int8 GEMV + per-channel scale."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K
        x = tl.load(x_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x)))
    amax = tl.maximum(amax, 1e-10)
    x_scale = amax / 127.0
    inv = 127.0 / amax
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K
        x = tl.load(x_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
        xq = libdevice.round(x * inv).to(tl.int32)
        w = tl.load(
            w_ptr + offs_n[:, None] * K + offs_k[None, :],
            mask=mask_n[:, None] & mk[None, :],
            other=0,
        ).to(tl.int32)
        acc += tl.sum(w * xq[None, :], axis=1)
    sc = tl.load(s_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    y = (acc.to(tl.float32) * x_scale) * sc
    if HAS_BIAS:
        y += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(o_ptr + offs_n, y.to(o_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def _w8a8_gemv_multi_kernel(
    xq_ptr,
    xs_ptr,
    w_ptr,
    s_ptr,
    b_ptr,
    o_ptr,
    M,
    N,
    K,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """2<=M<=8: pre-quantized xq [M,K] int8 + xs [M] fp32, weight read once."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_m = tl.arange(0, BLOCK_M)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K
        w = tl.load(
            w_ptr + offs_n[:, None] * K + offs_k[None, :],
            mask=mask_n[:, None] & mk[None, :],
            other=0,
        ).to(tl.int32)
        for m in tl.static_range(0, BLOCK_M):
            valid_m = m < M
            xm = tl.load(xq_ptr + m * K + offs_k, mask=mk & valid_m, other=0).to(
                tl.int32
            )
            contrib = tl.sum(w * xm[None, :], axis=1)
            acc = tl.where(offs_m[:, None] == m, acc + contrib[None, :], acc)
    sc = tl.load(s_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    accf = acc.to(tl.float32)
    for m in tl.static_range(0, BLOCK_M):
        valid_m = m < M
        xs = tl.load(xs_ptr + m, mask=valid_m, other=0.0).to(tl.float32)
        row = tl.sum(tl.where(offs_m[:, None] == m, accf, 0.0), axis=0)
        y = (row * xs) * sc
        if HAS_BIAS:
            y += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(
            o_ptr + m * N + offs_n,
            y.to(o_ptr.dtype.element_ty),
            mask=mask_n & valid_m,
        )


@triton.jit
def _w8a8_gemm_fused_kernel(
    a_ptr,
    xs_ptr,
    w_ptr,
    s_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """M>8: int8 GEMM with fused per-token/per-channel scale (+bias) epilogue."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_K):
        mk = (k0 + offs_k) < K
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mk[None, :], other=0)
        b = tl.load(w_ptrs, mask=mask_n[None, :] & mk[:, None], other=0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    a_sc = tl.load(xs_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    w_sc = tl.load(s_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    y = acc.to(tl.float32) * a_sc[:, None] * w_sc[None, :]
    if HAS_BIAS:
        y += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(
        c_ptrs,
        y.to(c_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _w8a8_moe_gateup_kernel(
    x_ptr,
    w13_ptr,
    s13_ptr,
    inter_ptr,
    topk_ids_ptr,
    I,
    K,
    TOPK,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One program per (token, slot) x N-block: fused x quant + gate/up GEMV + swiglu."""
    pid_p = tl.program_id(0)  # t * TOPK + slot
    pid_n = tl.program_id(1)
    t = pid_p // TOPK
    expert = tl.load(topk_ids_ptr + pid_p).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < I
    x_row = x_ptr + t * K
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K
        x = tl.load(x_row + offs_k, mask=mk, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x)))
    amax = tl.maximum(amax, 1e-10)
    x_scale = amax / 127.0
    inv = 127.0 / amax
    acc_g = tl.zeros((BLOCK_N,), dtype=tl.int32)
    acc_u = tl.zeros((BLOCK_N,), dtype=tl.int32)
    w_base = w13_ptr + expert * (2 * I * K)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K
        x = tl.load(x_row + offs_k, mask=mk, other=0.0).to(tl.float32)
        xq = libdevice.round(x * inv).to(tl.int32)
        wg = tl.load(
            w_base + offs_n[:, None] * K + offs_k[None, :],
            mask=mask_n[:, None] & mk[None, :],
            other=0,
        ).to(tl.int32)
        wu = tl.load(
            w_base + (I + offs_n)[:, None] * K + offs_k[None, :],
            mask=mask_n[:, None] & mk[None, :],
            other=0,
        ).to(tl.int32)
        acc_g += tl.sum(wg * xq[None, :], axis=1)
        acc_u += tl.sum(wu * xq[None, :], axis=1)
    s_base = s13_ptr + expert * (2 * I)
    sg = tl.load(s_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    su = tl.load(s_base + I + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    # Match the Triton runner: bf16 GEMM output, then silu(gate) * up -> bf16.
    g = ((acc_g.to(tl.float32) * x_scale) * sg).to(tl.bfloat16).to(tl.float32)
    u = ((acc_u.to(tl.float32) * x_scale) * su).to(tl.bfloat16).to(tl.float32)
    a = g * tl.sigmoid(g) * u
    tl.store(
        inter_ptr + pid_p * I + offs_n,
        a.to(inter_ptr.dtype.element_ty),
        mask=mask_n,
    )


@triton.jit
def _w8a8_moe_down_combine_kernel(
    inter_ptr,
    w2_ptr,
    s2_ptr,
    topk_ids_ptr,
    topk_w_ptr,
    out_ptr,
    I,
    H,
    TOPK,
    ROUTED_SCALE,
    TOPK_STATIC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One program per (token, N-block): per-slot quant + down GEMV + weighted fp32 combine."""
    pid_t = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < H
    total = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for slot in tl.static_range(0, TOPK_STATIC):
        expert = tl.load(topk_ids_ptr + pid_t * TOPK + slot).to(tl.int64)
        a_row = inter_ptr + (pid_t * TOPK + slot) * I
        amax = 0.0
        for k0 in range(0, I, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mk = offs_k < I
            a = tl.load(a_row + offs_k, mask=mk, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(a)))
        amax = tl.maximum(amax, 1e-10)
        a_scale = amax / 127.0
        inv = 127.0 / amax
        acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
        for k0 in range(0, I, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mk = offs_k < I
            a = tl.load(a_row + offs_k, mask=mk, other=0.0).to(tl.float32)
            aq = libdevice.round(a * inv).to(tl.int32)
            w = tl.load(
                w2_ptr + (expert * H + offs_n[:, None]) * I + offs_k[None, :],
                mask=mask_n[:, None] & mk[None, :],
                other=0,
            ).to(tl.int32)
            acc += tl.sum(w * aq[None, :], axis=1)
        sc = tl.load(s2_ptr + expert * H + offs_n, mask=mask_n, other=0.0).to(
            tl.float32
        )
        rw = tl.load(topk_w_ptr + pid_t * TOPK + slot).to(tl.float32)
        # Match the down GEMM (router weight in fp32, cast bf16) + fp32 top-k sum.
        y = (((acc.to(tl.float32) * a_scale) * sc) * rw).to(tl.bfloat16).to(tl.float32)
        total += y
    tl.store(
        out_ptr + pid_t * H + offs_n,
        (total * ROUTED_SCALE).to(out_ptr.dtype.element_ty),
        mask=mask_n,
    )


def _gemv_cfg_m1(K: int):
    if K <= 512:
        return 16, 512, 8
    if K <= 2048:
        return 8, 2048, 4
    return 4, 2048, 4


def _gemv_cfg_multi(K: int, block_m: int):
    if K <= 512:
        return 8, 512, 4
    if K <= 2048:
        return (16, 2048, 4) if block_m <= 2 else (16, 1024, 4)
    return 8, 1024, 4


def _gemm_cfg(M: int, N: int, K: int):
    if M <= 16:
        bm = 16
    elif M <= 32:
        bm = 32
    else:
        bm = 64
    bn = 128 if N >= 128 else 64
    return bm, bn, 128, 8, 4


def w8a8_int8_gfx115x_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    """Dynamic per-token int8 linear with fused per-channel scale and optional bias."""
    orig_shape = x.shape
    K = orig_shape[-1]
    x2 = x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.shape[0]
    if weight.stride(0) == 1 and weight.shape[0] == K:
        N = weight.shape[1]
        w_nk = weight.t()
        if not w_nk.is_contiguous():
            w_nk = w_nk.contiguous()
    else:
        N = weight.shape[0]
        w_nk = weight if weight.is_contiguous() else weight.contiguous()
        assert w_nk.shape[1] == K
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    if M == 0 or N == 0:
        return out.reshape(*orig_shape[:-1], N)
    ws = weight_scale.reshape(-1)
    if not ws.is_contiguous():
        ws = ws.contiguous()
    has_bias = bias is not None
    if has_bias and not bias.is_contiguous():
        bias = bias.contiguous()
    b_ptr = bias if has_bias else ws

    if M <= _GEMV_MAX_M:
        if M == 1:
            bn, bk, nw = _gemv_cfg_m1(K)
            _w8a8_gemv_m1_kernel[(triton.cdiv(N, bn),)](
                x2,
                w_nk,
                ws,
                b_ptr,
                out,
                N,
                K,
                HAS_BIAS=has_bias,
                BLOCK_N=bn,
                BLOCK_K=bk,
                num_warps=nw,
            )
        else:
            xq, x_scale = per_token_quant_int8(x2)
            xs = x_scale.reshape(-1)
            block_m = triton.next_power_of_2(M)
            bn, bk, nw = _gemv_cfg_multi(K, block_m)
            _w8a8_gemv_multi_kernel[(triton.cdiv(N, bn),)](
                xq,
                xs,
                w_nk,
                ws,
                b_ptr,
                out,
                M,
                N,
                K,
                HAS_BIAS=has_bias,
                BLOCK_M=block_m,
                BLOCK_N=bn,
                BLOCK_K=bk,
                num_warps=nw,
            )
    else:
        xq, x_scale = per_token_quant_int8(x2)
        xs = x_scale.reshape(-1)
        bm, bn, bk, gm, nw = _gemm_cfg(M, N, K)
        grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
        _w8a8_gemm_fused_kernel[grid](
            xq,
            xs,
            w_nk,
            ws,
            b_ptr,
            out,
            M,
            N,
            K,
            HAS_BIAS=has_bias,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=gm,
            num_warps=nw,
        )
    return out.reshape(*orig_shape[:-1], N)
