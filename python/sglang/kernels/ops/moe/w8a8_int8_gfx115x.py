# SPDX-License-Identifier: Apache-2.0
"""gfx115x Triton W8A8 INT8 MoE decode kernels (grouped GEMV + fused combine)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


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


def w8a8_int8_gfx115x_decode(
    hidden_states: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_scaling_factor: float,
) -> torch.Tensor:
    """Small-batch grouped int8 MoE decode with fused SwiGLU and weighted combine."""
    if not hidden_states.is_contiguous():
        hidden_states = hidden_states.contiguous()
    if not w13_weight.is_contiguous():
        w13_weight = w13_weight.contiguous()
    if not w2_weight.is_contiguous():
        w2_weight = w2_weight.contiguous()
    s13 = w13_scale.reshape(-1)
    s2 = w2_scale.reshape(-1)
    if not s13.is_contiguous():
        s13 = s13.contiguous()
    if not s2.is_contiguous():
        s2 = s2.contiguous()
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    T = hidden_states.shape[0]
    K = hidden_states.shape[1]
    I = w2_weight.shape[2]
    H = w2_weight.shape[1]
    topk = topk_ids.shape[1]
    inter = torch.empty(
        (T * topk, I), device=hidden_states.device, dtype=hidden_states.dtype
    )
    out = torch.empty_like(hidden_states)
    bk_g = 2048 if K >= 2048 else max(32, triton.next_power_of_2(K))
    _w8a8_moe_gateup_kernel[(T * topk, triton.cdiv(I, 8))](
        hidden_states,
        w13_weight,
        s13,
        inter,
        topk_ids,
        I,
        K,
        topk,
        BLOCK_N=8,
        BLOCK_K=bk_g,
        num_warps=4,
    )
    bk_d = min(512, max(32, triton.next_power_of_2(I)))
    _w8a8_moe_down_combine_kernel[(T, triton.cdiv(H, 16))](
        inter,
        w2_weight,
        s2,
        topk_ids,
        topk_weights,
        out,
        I,
        H,
        topk,
        float(routed_scaling_factor),
        TOPK_STATIC=topk,
        BLOCK_N=16,
        BLOCK_K=bk_d,
        num_warps=4,
    )
    return out
