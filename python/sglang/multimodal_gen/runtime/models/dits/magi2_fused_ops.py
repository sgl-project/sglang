# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 Triton structural kernels for MAGI-2 Preview DiT.

Eliminates large FP32/BF16 intermediate allocations and reduces kernel
launches across the DiT backbone:
- ``fused_mhc_prep``: streaming BF16 tensor-core RMSNorm + phi_fused + 20-iter
  register Sinkhorn (avoids materializing ``[T, 4*H]`` FP32).
- ``fused_mhc_mix_input_and_norm``: 4-stream mix + pre-norm in one pass.
- ``fused_mhc_mix_output_inplace`` / ``fused_mhc_mix_output_and_prep``:
  in-place 4-stream residual update fused with the next mHC projection.
- ``fused_qk_norm_partial_rope``: fused QK RMSNorm + partial RoPE.
- ``fused_swiglu7_interleaved``: single-pass clamped SwiGLU7.
- ``fused_attn_sigmoid_gate_inplace`` & ``fused_qkvg_linear``.

Opt-in via ``SGLANG_MAGI2_FUSED_DIT_OPS=1`` (default off).
Note: ``fused_mhc_prep`` / ``fused_mhc_mix_output_and_prep`` run the
``mhc_norm * phi_fused`` projection on BF16 tensor cores (cos > 0.99999 vs FP32).
"""

from __future__ import annotations

import os
from weakref import WeakKeyDictionary

import torch
import triton
import triton.language as tl

from sglang.multimodal_gen.runtime.models.dits.magi2_layers import modality_runs
from sglang.multimodal_gen.runtime.models.dits.magi2_moe import (
    SWIGLU7_ALPHA,
    SWIGLU7_LIMIT,
)

ENV_ENABLE_MAGI2_FUSED_DIT = "SGLANG_MAGI2_FUSED_DIT_OPS"


def is_magi2_fused_dit_enabled() -> bool:
    return os.environ.get(ENV_ENABLE_MAGI2_FUSED_DIT, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


# ---------------------------------------------------------------------------
#  Fused mHC RMSNorm + phi_fused projection + Sinkhorn + mix_input
# ---------------------------------------------------------------------------


# Module-keyed weak caches (freed automatically on GC; invalidated by clear_magi2_fused_caches)
_MHC_WEIGHT_CACHE: WeakKeyDictionary = WeakKeyDictionary()
_MHC_WEIGHT_BF16_CACHE: WeakKeyDictionary = WeakKeyDictionary()
_QKVG_WEIGHT_CACHE: WeakKeyDictionary = WeakKeyDictionary()


def clear_magi2_fused_caches() -> None:
    """Clear all derived weight caches (called on weight reload / offload)."""
    _MHC_WEIGHT_CACHE.clear()
    _MHC_WEIGHT_BF16_CACHE.clear()
    _QKVG_WEIGHT_CACHE.clear()


def _get_mhc_w_eff(mhc_norm: torch.nn.Module, mhc: torch.nn.Module) -> torch.Tensor:
    """Pre-multiply norm_weight * phi_fused -> [M, 4*H, 32] fp32 (padded 24->32)."""
    nw = mhc_norm.weight
    phi = mhc.phi_fused
    entry = _MHC_WEIGHT_CACHE.get(mhc)
    if entry is not None and entry[0] == (nw.device, nw.shape, phi.device, phi.shape):
        return entry[1]
    nw_f = nw.detach().float().view(mhc_norm.num_modality, -1)
    phi_f = phi.detach().float()
    M, W = nw_f.shape
    w_eff = torch.zeros((M, W, 32), dtype=torch.float32, device=nw.device)
    w_eff[:, :, :24] = nw_f.unsqueeze(-1) * phi_f.unsqueeze(0)
    w_eff = w_eff.contiguous()
    _MHC_WEIGHT_CACHE[mhc] = ((nw.device, nw.shape, phi.device, phi.shape), w_eff)
    return w_eff


def _get_mhc_w_eff_bf16(
    mhc_norm: torch.nn.Module, mhc: torch.nn.Module
) -> torch.Tensor:
    """Pre-multiply norm_weight * phi_fused -> [M, 4*H, 32] bf16 for BF16 tensor cores."""
    nw = mhc_norm.weight
    phi = mhc.phi_fused
    entry = _MHC_WEIGHT_BF16_CACHE.get(mhc)
    if entry is not None and entry[0] == (nw.device, nw.shape, phi.device, phi.shape):
        return entry[1]
    w_f32 = _get_mhc_w_eff(mhc_norm, mhc)
    w_bf16 = w_f32.to(torch.bfloat16).contiguous()
    _MHC_WEIGHT_BF16_CACHE[mhc] = ((nw.device, nw.shape, phi.device, phi.shape), w_bf16)
    return w_bf16


@triton.jit
def _mhc_sinkhorn_gates_kernel(
    fused_ptr,
    alpha_pre_ptr,
    alpha_post_ptr,
    alpha_res_ptr,
    bias_pre_ptr,
    bias_post_ptr,
    bias_res_ptr,
    pre_gate_ptr,
    post_gate_ptr,
    res_mat_ptr,
    T,
    MATMUL_SCALE: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Fused pre/post sigmoid gates + 20-iter 4x4 Sinkhorn-Knopp in registers."""
    pid = tl.program_id(0).to(tl.int64)
    offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < T

    a_pre = tl.load(alpha_pre_ptr).to(tl.float32) * MATMUL_SCALE
    a_post = tl.load(alpha_post_ptr).to(tl.float32) * MATMUL_SCALE
    a_res = tl.load(alpha_res_ptr).to(tl.float32) * MATMUL_SCALE

    offs_n = tl.arange(0, 4)
    b_pre = tl.load(bias_pre_ptr + offs_n).to(tl.float32)
    b_post = tl.load(bias_post_ptr + offs_n).to(tl.float32)

    base = offs_t[:, None] * 24
    h_pre = tl.load(fused_ptr + base + offs_n[None, :], mask=mask_t[:, None], other=0.0)
    h_post = tl.load(
        fused_ptr + base + 4 + offs_n[None, :], mask=mask_t[:, None], other=0.0
    )

    pre_g = tl.sigmoid(a_pre * h_pre + b_pre[None, :])
    post_g = 2.0 * tl.sigmoid(a_post * h_post + b_post[None, :])
    tl.store(
        pre_gate_ptr + offs_t[:, None] * 4 + offs_n[None, :],
        pre_g,
        mask=mask_t[:, None],
    )
    tl.store(
        post_gate_ptr + offs_t[:, None] * 4 + offs_n[None, :],
        post_g,
        mask=mask_t[:, None],
    )

    # Load 4x4 h_res as [BLOCK_T, 4, 4] via 16 scalar columns (tiny & register-resident!)
    offs_16 = tl.arange(0, 16)
    b_res = tl.load(bias_res_ptr + offs_16).to(tl.float32)
    h_res_flat = tl.load(
        fused_ptr + base + 8 + offs_16[None, :], mask=mask_t[:, None], other=0.0
    )
    h_res = a_res * h_res_flat + b_res[None, :]
    # Subtract per-row max over 16 elements before exp
    h_max = tl.max(h_res, axis=1)
    m = tl.exp(h_res - h_max[:, None])
    m = tl.reshape(m, [BLOCK_T, 4, 4])

    for _ in tl.static_range(SINKHORN_ITERS):
        # Match sinkhorn_knopp: col-sum (dim=-2) then row-sum (dim=-1)
        col_sum = tl.sum(m, axis=1)  # [BLOCK_T, 4]
        m = m / (col_sum[:, None, :] + EPS)
        row_sum = tl.sum(m, axis=2)  # [BLOCK_T, 4]
        m = m / (row_sum[:, :, None] + EPS)

    m_flat = tl.reshape(m, [BLOCK_T, 16])
    tl.store(
        res_mat_ptr + offs_t[:, None] * 16 + offs_16[None, :],
        m_flat,
        mask=mask_t[:, None],
    )


@triton.jit
def _mhc_mix_input_kernel(
    streams_ptr,
    pre_gate_ptr,
    out_ptr,
    T,
    HIDDEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    offs_c = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < HIDDEN

    # Match torch.einsum("tn,tnc->tc", gate.to(streams.dtype), streams)
    g0 = (
        tl.load(pre_gate_ptr + tok * 4 + 0)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    g1 = (
        tl.load(pre_gate_ptr + tok * 4 + 1)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    g2 = (
        tl.load(pre_gate_ptr + tok * 4 + 2)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    g3 = (
        tl.load(pre_gate_ptr + tok * 4 + 3)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )

    base = tok * 4 * HIDDEN + offs_c
    s0 = tl.load(streams_ptr + base + 0 * HIDDEN, mask=mask_c, other=0.0).to(tl.float32)
    s1 = tl.load(streams_ptr + base + 1 * HIDDEN, mask=mask_c, other=0.0).to(tl.float32)
    s2 = tl.load(streams_ptr + base + 2 * HIDDEN, mask=mask_c, other=0.0).to(tl.float32)
    s3 = tl.load(streams_ptr + base + 3 * HIDDEN, mask=mask_c, other=0.0).to(tl.float32)

    acc = g0 * s0 + g1 * s1 + g2 * s2 + g3 * s3
    tl.store(
        out_ptr + tok * HIDDEN + offs_c, acc.to(out_ptr.dtype.element_ty), mask=mask_c
    )


@triton.jit
def _mhc_mix_input_rmsnorm_kernel(
    streams_ptr,
    pre_gate_ptr,
    norm_w_ptr,
    out_ptr,
    T,
    HIDDEN: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused mix_input(streams, pre_gate) + RMSNorm(weight) in 1 pass (for any HIDDEN % 128 == 0)."""
    tok = tl.program_id(0).to(tl.int64)
    g0 = (
        tl.load(pre_gate_ptr + tok * 4 + 0)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    g1 = (
        tl.load(pre_gate_ptr + tok * 4 + 1)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    g2 = (
        tl.load(pre_gate_ptr + tok * 4 + 2)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    g3 = (
        tl.load(pre_gate_ptr + tok * 4 + 3)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )

    # Pass 1: compute sum_sq of BF16-rounded mixed row (matches mix_input -> pre_norm)
    sum_sq = tl.zeros([], dtype=tl.float32)
    base_tok = tok * 4 * HIDDEN
    for c0 in range(0, HIDDEN, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        mask_c = offs_c < HIDDEN
        s0 = tl.load(
            streams_ptr + base_tok + 0 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        s1 = tl.load(
            streams_ptr + base_tok + 1 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        s2 = tl.load(
            streams_ptr + base_tok + 2 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        s3 = tl.load(
            streams_ptr + base_tok + 3 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        x_bf16 = (
            (g0 * s0 + g1 * s1 + g2 * s2 + g3 * s3)
            .to(streams_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        sum_sq += tl.sum(tl.where(mask_c, x_bf16 * x_bf16, 0.0), axis=0)

    rms_inv = tl.rsqrt(sum_sq * (1.0 / HIDDEN) + EPS)

    # Pass 2 (streams hot in L2!): normalize & scale
    out_tok = tok * HIDDEN
    for c0 in range(0, HIDDEN, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        mask_c = offs_c < HIDDEN
        s0 = tl.load(
            streams_ptr + base_tok + 0 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        s1 = tl.load(
            streams_ptr + base_tok + 1 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        s2 = tl.load(
            streams_ptr + base_tok + 2 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        s3 = tl.load(
            streams_ptr + base_tok + 3 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        x_bf16 = (
            (g0 * s0 + g1 * s1 + g2 * s2 + g3 * s3)
            .to(streams_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        w = tl.load(norm_w_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        tl.store(
            out_ptr + out_tok + offs_c,
            (x_bf16 * rms_inv * w).to(out_ptr.dtype.element_ty),
            mask=mask_c,
        )


def fused_mhc_prep(
    streams: torch.Tensor,
    mhc_norm,
    mhc,
    modality_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (pre_gate [T, 4], post_gate [T, 4], res_mat [T, 4, 4]) in fp32
    without materializing [T, 4*H] fp32 normed."""
    T, num_stream, hidden = streams.shape
    if T == 0:
        e4 = torch.empty((0, 4), dtype=torch.float32, device=streams.device)
        return (
            e4,
            e4,
            torch.empty((0, 4, 4), dtype=torch.float32, device=streams.device),
        )
    if mhc_norm.num_modality > 1 and modality_ids is None:
        raise ValueError("modality_ids is required when num_modality > 1")
    assert num_stream == 4 and hidden % 128 == 0
    flat = streams.contiguous().view(T, num_stream * hidden)
    num_mod = mhc_norm.num_modality
    w_eff = _get_mhc_w_eff_bf16(mhc_norm, mhc)
    out_cols = mhc.phi_fused.shape[1]
    out_pad = w_eff.shape[2]
    fused = torch.empty((T, out_cols), dtype=torch.float32, device=streams.device)

    BLOCK_T = 32
    BLOCK_C = 128
    if num_mod == 1:
        _mhc_norm_project_bf16tc_kernel[(triton.cdiv(T, BLOCK_T),)](
            flat,
            w_eff[0],
            fused,
            T,
            WIDTH=num_stream * hidden,
            OUT_PAD=out_pad,
            OUT_COLS=out_cols,
            EPS=mhc_norm.eps,
            BLOCK_T=BLOCK_T,
            BLOCK_C=BLOCK_C,
            num_warps=4,
            num_stages=2,
        )
    elif modality_ids.numel() == 1:
        mod = int(modality_ids[0])
        _mhc_norm_project_bf16tc_kernel[(triton.cdiv(T, BLOCK_T),)](
            flat,
            w_eff[mod],
            fused,
            T,
            WIDTH=num_stream * hidden,
            OUT_PAD=out_pad,
            OUT_COLS=out_cols,
            EPS=mhc_norm.eps,
            BLOCK_T=BLOCK_T,
            BLOCK_C=BLOCK_C,
            num_warps=4,
            num_stages=2,
        )
    else:
        for start, count, mod in modality_runs(modality_ids):
            _mhc_norm_project_bf16tc_kernel[(triton.cdiv(count, BLOCK_T),)](
                flat.narrow(0, start, count),
                w_eff[mod],
                fused.narrow(0, start, count),
                count,
                WIDTH=num_stream * hidden,
                OUT_PAD=out_pad,
                OUT_COLS=out_cols,
                EPS=mhc_norm.eps,
                BLOCK_T=BLOCK_T,
                BLOCK_C=BLOCK_C,
                num_warps=4,
                num_stages=2,
            )

    pre_gate = torch.empty((T, 4), dtype=torch.float32, device=streams.device)
    post_gate = torch.empty((T, 4), dtype=torch.float32, device=streams.device)
    res_mat = torch.empty((T, 4, 4), dtype=torch.float32, device=streams.device)
    BLOCK_S = 64
    _mhc_sinkhorn_gates_kernel[(triton.cdiv(T, BLOCK_S),)](
        fused,
        mhc.alpha_pre,
        mhc.alpha_post,
        mhc.alpha_res,
        mhc.bias_pre,
        mhc.bias_post,
        mhc.bias_res,
        pre_gate,
        post_gate,
        res_mat,
        T,
        MATMUL_SCALE=mhc.matmul_scale,
        SINKHORN_ITERS=mhc.sinkhorn_iters,
        EPS=mhc.eps,
        BLOCK_T=BLOCK_S,
        num_warps=4,
    )
    return pre_gate, post_gate, res_mat


def fused_mhc_mix_input(streams: torch.Tensor, pre_gate: torch.Tensor) -> torch.Tensor:
    T, num_stream, hidden = streams.shape
    if T == 0:
        return torch.empty((0, hidden), dtype=streams.dtype, device=streams.device)
    out = torch.empty((T, hidden), dtype=streams.dtype, device=streams.device)
    BLOCK_C = 1024
    _mhc_mix_input_kernel[(T, triton.cdiv(hidden, BLOCK_C))](
        streams.contiguous(),
        pre_gate,
        out,
        T,
        HIDDEN=hidden,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return out


def fused_mhc_mix_input_and_norm(
    streams: torch.Tensor,
    pre_gate: torch.Tensor,
    pre_norm,
    modality_ids: torch.Tensor | None,
) -> torch.Tensor:
    T, num_stream, hidden = streams.shape
    if T == 0:
        return torch.empty((0, hidden), dtype=streams.dtype, device=streams.device)
    if pre_norm.num_modality > 1 and modality_ids is None:
        raise ValueError("modality_ids is required when num_modality > 1")
    out = torch.empty((T, hidden), dtype=streams.dtype, device=streams.device)
    streams_c = streams.contiguous()
    num_mod = pre_norm.num_modality
    w = pre_norm.weight.view(num_mod, hidden)
    if num_mod == 1:
        _mhc_mix_input_rmsnorm_kernel[(T,)](
            streams_c,
            pre_gate,
            w[0],
            out,
            T,
            HIDDEN=hidden,
            EPS=pre_norm.eps,
            BLOCK_C=1024,
            num_warps=8,
        )
    elif modality_ids.numel() == 1:
        mod = int(modality_ids[0])
        _mhc_mix_input_rmsnorm_kernel[(T,)](
            streams_c,
            pre_gate,
            w[mod],
            out,
            T,
            HIDDEN=hidden,
            EPS=pre_norm.eps,
            BLOCK_C=1024,
            num_warps=8,
        )
    else:
        for start, count, mod in modality_runs(modality_ids):
            _mhc_mix_input_rmsnorm_kernel[(count,)](
                streams_c.narrow(0, start, count),
                pre_gate.narrow(0, start, count),
                w[mod],
                out.narrow(0, start, count),
                count,
                HIDDEN=hidden,
                EPS=pre_norm.eps,
                BLOCK_C=1024,
                num_warps=8,
            )
    return out


# ---------------------------------------------------------------------------
#  Fused QK RMSNorm + 96-dim partial RoPE -> BF16 directly
# ---------------------------------------------------------------------------


@triton.jit
def _qk_norm_partial_rope_kernel(
    x_ptr,
    stride_xt,
    stride_xh,
    w_ptr,
    rope_ptr,
    stride_rt,
    out_ptr,
    stride_ot,
    stride_oh,
    T,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_ROT: tl.constexpr,
    EPS: tl.constexpr,
):
    """One CTA per (token, head) for HEAD_DIM=128, HALF_ROT=48 (96-dim partial RoPE)."""
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // H
    head = pid % H

    offs_d = tl.arange(0, HEAD_DIM)
    x_row = x_ptr + tok * stride_xt + head * stride_xh
    x = tl.load(x_row + offs_d).to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / HEAD_DIM) + EPS)
    w = tl.load(w_ptr + offs_d).to(tl.float32)
    xn = x * rms_inv * w

    # Partial RoPE: first HALF_ROT (0..47) paired with second HALF_ROT (48..95); 96..127 pass through
    # rope[tok] layout: [sin(0..47), cos(0..47)] (stride 96)
    offs_r = tl.arange(0, 64)
    mask_r = offs_r < HALF_ROT
    sin_v = tl.load(rope_ptr + tok * stride_rt + offs_r, mask=mask_r, other=0.0).to(
        tl.float32
    )
    cos_v = tl.load(
        rope_ptr + tok * stride_rt + HALF_ROT + offs_r, mask=mask_r, other=1.0
    ).to(tl.float32)

    # Re-load/extract first, second, passthrough via masked loads from registers (stored via direct index)
    x0 = (
        tl.load(x_row + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        * rms_inv
        * tl.load(w_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
    )
    x1 = (
        tl.load(x_row + HALF_ROT + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        * rms_inv
        * tl.load(w_ptr + HALF_ROT + offs_r, mask=mask_r, other=0.0).to(tl.float32)
    )

    r0 = x0 * cos_v - x1 * sin_v
    r1 = x1 * cos_v + x0 * sin_v

    out_row = out_ptr + tok * stride_ot + head * stride_oh
    # Disjoint single-write per channel: [0..HALF_ROT), [HALF_ROT..2*HALF_ROT), [2*HALF_ROT..HEAD_DIM)
    tl.store(out_row + offs_r, r0.to(out_ptr.dtype.element_ty), mask=mask_r)
    tl.store(out_row + HALF_ROT + offs_r, r1.to(out_ptr.dtype.element_ty), mask=mask_r)
    tl.store(
        out_row + offs_d, xn.to(out_ptr.dtype.element_ty), mask=(offs_d >= 2 * HALF_ROT)
    )


def fused_qk_norm_partial_rope(
    x: torch.Tensor,
    norm_mod,
    rope: torch.Tensor,
    modality_ids: torch.Tensor | None,
) -> torch.Tensor:
    """Apply exact FP32 ModalityRMSNorm + 96-dim partial RoPE and emit BF16 [T, H, D]."""
    T, H, D = x.shape
    half_rot = rope.shape[-1] // 2  # 48 for 96-dim rotary span
    if half_rot > 64 or 2 * half_rot > D or D != 128:
        raise ValueError(
            f"fused_qk_norm_partial_rope requires D=128 and half_rot<=64, got D={D}, half_rot={half_rot}"
        )
    if T == 0:
        return torch.empty_like(x)
    if norm_mod.num_modality > 1 and modality_ids is None:
        raise ValueError("modality_ids is required when num_modality > 1")
    out = torch.empty((T, H, D), dtype=x.dtype, device=x.device)
    rope_c = rope.contiguous()
    num_mod = norm_mod.num_modality
    w = norm_mod.weight.view(num_mod, D)

    if num_mod == 1:
        _qk_norm_partial_rope_kernel[(T * H,)](
            x,
            x.stride(0),
            x.stride(1),
            w[0],
            rope_c,
            rope_c.stride(0),
            out,
            out.stride(0),
            out.stride(1),
            T,
            H=H,
            HEAD_DIM=D,
            HALF_ROT=half_rot,
            EPS=norm_mod.eps,
            num_warps=4,
        )
    elif modality_ids.numel() == 1:
        mod = int(modality_ids[0])
        _qk_norm_partial_rope_kernel[(T * H,)](
            x,
            x.stride(0),
            x.stride(1),
            w[mod],
            rope_c,
            rope_c.stride(0),
            out,
            out.stride(0),
            out.stride(1),
            T,
            H=H,
            HEAD_DIM=D,
            HALF_ROT=half_rot,
            EPS=norm_mod.eps,
            num_warps=4,
        )
    else:
        for start, count, mod in modality_runs(modality_ids):
            xs = x.narrow(0, start, count)
            rs = rope_c.narrow(0, start, count)
            os_ = out.narrow(0, start, count)
            _qk_norm_partial_rope_kernel[(count * H,)](
                xs,
                xs.stride(0),
                xs.stride(1),
                w[mod],
                rs,
                rs.stride(0),
                os_,
                os_.stride(0),
                os_.stride(1),
                count,
                H=H,
                HEAD_DIM=D,
                HALF_ROT=half_rot,
                EPS=norm_mod.eps,
                num_warps=4,
            )
    return out


# ---------------------------------------------------------------------------
#  Fused interleaved SwiGLU7 BF16 -> BF16 (zero FP32 intermediate!)
# ---------------------------------------------------------------------------


@triton.jit
def _swiglu7_interleaved_kernel(
    x_ptr,
    out_ptr,
    N_PAIRS,
    LIMIT: tl.constexpr,
    ALPHA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_PAIRS
    gate = tl.load(x_ptr + offs * 2, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(x_ptr + offs * 2 + 1, mask=mask, other=0.0).to(tl.float32)
    gate = tl.minimum(gate, LIMIT)
    up = tl.maximum(tl.minimum(up, LIMIT), -LIMIT)
    val = gate * tl.sigmoid(ALPHA * gate) * (up + 1.0)
    tl.store(out_ptr + offs, val.to(out_ptr.dtype.element_ty), mask=mask)


def fused_swiglu7_interleaved(x: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    out_shape = x_c.shape[:-1] + (x_c.shape[-1] // 2,)
    out = torch.empty(out_shape, dtype=x_c.dtype, device=x_c.device)
    n_pairs = out.numel()
    if n_pairs == 0:
        return out
    BLOCK = 1024
    _swiglu7_interleaved_kernel[(triton.cdiv(n_pairs, BLOCK),)](
        x_c,
        out,
        n_pairs,
        LIMIT=SWIGLU7_LIMIT,
        ALPHA=SWIGLU7_ALPHA,
        BLOCK=BLOCK,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
#  In-place sigmoid gate multiply for attention output [T, H, D]
# ---------------------------------------------------------------------------


@triton.jit
def _attn_sigmoid_gate_inplace_kernel(
    out_ptr,
    gate_ptr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // H
    head = pid % H
    offs_d = tl.arange(0, D)
    g = tl.sigmoid(tl.load(gate_ptr + tok * H + head).to(tl.float32))
    ptr = out_ptr + (tok * H + head) * D + offs_d
    val = tl.load(ptr).to(tl.float32) * g
    tl.store(ptr, val.to(out_ptr.dtype.element_ty))


def fused_attn_sigmoid_gate_inplace(
    out: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    T, H, D = out.shape
    if T == 0:
        return out
    if not out.is_contiguous():
        return out.mul_(torch.sigmoid(gate.to(out.dtype)).unsqueeze(-1))
    out_c = out.contiguous()
    _attn_sigmoid_gate_inplace_kernel[(T * H,)](
        out_c, gate.contiguous(), T, H=H, D=D, num_warps=4
    )
    return out_c


# ---------------------------------------------------------------------------
#  Fused QKV + Gate linear for num_modality == 1
# ---------------------------------------------------------------------------


def fused_qkvg_linear(
    normed: torch.Tensor,
    linear_qkv: torch.nn.Module,
    linear_g: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse linear_qkv + linear_g into one cuBLAS GEMM when num_modality == 1."""
    wq = linear_qkv.weight
    wg = linear_g.weight
    qkv_out = wq.shape[0]
    g_out = wg.shape[0]
    entry = _QKVG_WEIGHT_CACHE.get(linear_qkv)
    if entry is not None and entry[0] == (wq.device, wq.dtype, wq.shape, wg.shape):
        w_cat = entry[1]
    else:
        w_cat = torch.cat((wq.detach(), wg.detach()), dim=0).contiguous()
        _QKVG_WEIGHT_CACHE[linear_qkv] = (
            (wq.device, wq.dtype, wq.shape, wg.shape),
            w_cat,
        )
    x_in = normed if normed.dtype == w_cat.dtype else normed.to(w_cat.dtype)
    qg = torch.nn.functional.linear(x_in, w_cat)
    return qg[:, :qkv_out], qg[:, qkv_out : qkv_out + g_out]


@triton.jit
def _mhc_norm_project_bf16tc_kernel(
    x_ptr,
    w_eff_bf16_ptr,
    out_ptr,
    T,
    WIDTH: tl.constexpr,
    OUT_PAD: tl.constexpr,
    OUT_COLS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused BF16 Tensor Core mhc_norm + phi_fused projection."""
    pid_t = tl.program_id(0).to(tl.int64)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    mask_t = offs_t < T
    offs_o = tl.arange(0, OUT_PAD)
    sum_sq = tl.zeros([BLOCK_T], dtype=tl.float32)
    acc = tl.zeros([BLOCK_T, OUT_PAD], dtype=tl.float32)
    for c_start in range(0, WIDTH, BLOCK_C):
        offs_c = c_start + tl.arange(0, BLOCK_C)
        x_bf16 = tl.load(
            x_ptr + offs_t[:, None] * WIDTH + offs_c[None, :],
            mask=mask_t[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
        x_f32 = x_bf16.to(tl.float32)
        sum_sq += tl.sum(x_f32 * x_f32, axis=1)
        w_bf16 = tl.load(w_eff_bf16_ptr + offs_c[:, None] * OUT_PAD + offs_o[None, :])
        acc = tl.dot(x_bf16, w_bf16, acc)
    rms_inv = tl.rsqrt(sum_sq * (1.0 / WIDTH) + EPS)
    out = acc * rms_inv[:, None]
    tl.store(
        out_ptr + offs_t[:, None] * OUT_COLS + offs_o[None, :],
        out,
        mask=mask_t[:, None] & (offs_o[None, :] < OUT_COLS),
    )


@triton.jit
def _mhc_mix_output_inplace_kernel(
    streams_ptr,
    block_out_ptr,
    post_ptr,
    res_ptr,
    T,
    HIDDEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Zero-allocation in-place 4-stream mhc_mix_output."""
    tok = tl.program_id(0).to(tl.int64)
    offs_c = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C).to(
        tl.int64
    )
    mask_c = offs_c < HIDDEN
    b = tl.load(
        block_out_ptr + tok * HIDDEN + offs_c,
        mask=mask_c,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    base = tok * 4 * HIDDEN + offs_c
    s0 = tl.load(
        streams_ptr + base + 0 * HIDDEN,
        mask=mask_c,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    s1 = tl.load(
        streams_ptr + base + 1 * HIDDEN,
        mask=mask_c,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    s2 = tl.load(
        streams_ptr + base + 2 * HIDDEN,
        mask=mask_c,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    s3 = tl.load(
        streams_ptr + base + 3 * HIDDEN,
        mask=mask_c,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    rbase = tok * 16
    pbase = tok * 4
    for i in tl.static_range(4):
        r0 = tl.load(res_ptr + rbase + i * 4 + 0)
        r1 = tl.load(res_ptr + rbase + i * 4 + 1)
        r2 = tl.load(res_ptr + rbase + i * 4 + 2)
        r3 = tl.load(res_ptr + rbase + i * 4 + 3)
        p = tl.load(post_ptr + pbase + i)
        o = r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3 + p * b
        tl.store(
            streams_ptr + base + i * HIDDEN,
            o.to(streams_ptr.dtype.element_ty),
            mask=mask_c,
            cache_modifier=".cs",
        )


@triton.jit
def _mhc_mix_output_and_norm_project_kernel(
    streams_ptr,
    block_out_ptr,
    post_ptr,
    res_ptr,
    w_eff_bf16_ptr,
    fused_out_ptr,
    T,
    HIDDEN: tl.constexpr,
    OUT_PAD: tl.constexpr,
    OUT_COLS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-pass in-place mhc_mix_output + next mhc_norm_project."""
    pid_t = tl.program_id(0).to(tl.int64)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    mask_t = offs_t < T
    offs_o = tl.arange(0, OUT_PAD)

    pbase = offs_t * 4
    rbase = offs_t * 16
    p0 = tl.load(post_ptr + pbase + 0, mask=mask_t, other=0.0)
    p1 = tl.load(post_ptr + pbase + 1, mask=mask_t, other=0.0)
    p2 = tl.load(post_ptr + pbase + 2, mask=mask_t, other=0.0)
    p3 = tl.load(post_ptr + pbase + 3, mask=mask_t, other=0.0)
    r00 = tl.load(res_ptr + rbase + 0, mask=mask_t, other=0.0)
    r01 = tl.load(res_ptr + rbase + 1, mask=mask_t, other=0.0)
    r02 = tl.load(res_ptr + rbase + 2, mask=mask_t, other=0.0)
    r03 = tl.load(res_ptr + rbase + 3, mask=mask_t, other=0.0)
    r10 = tl.load(res_ptr + rbase + 4, mask=mask_t, other=0.0)
    r11 = tl.load(res_ptr + rbase + 5, mask=mask_t, other=0.0)
    r12 = tl.load(res_ptr + rbase + 6, mask=mask_t, other=0.0)
    r13 = tl.load(res_ptr + rbase + 7, mask=mask_t, other=0.0)
    r20 = tl.load(res_ptr + rbase + 8, mask=mask_t, other=0.0)
    r21 = tl.load(res_ptr + rbase + 9, mask=mask_t, other=0.0)
    r22 = tl.load(res_ptr + rbase + 10, mask=mask_t, other=0.0)
    r23 = tl.load(res_ptr + rbase + 11, mask=mask_t, other=0.0)
    r30 = tl.load(res_ptr + rbase + 12, mask=mask_t, other=0.0)
    r31 = tl.load(res_ptr + rbase + 13, mask=mask_t, other=0.0)
    r32 = tl.load(res_ptr + rbase + 14, mask=mask_t, other=0.0)
    r33 = tl.load(res_ptr + rbase + 15, mask=mask_t, other=0.0)

    sum_sq = tl.zeros([BLOCK_T], dtype=tl.float32)
    acc = tl.zeros([BLOCK_T, OUT_PAD], dtype=tl.float32)
    s_tok_base = offs_t[:, None] * (4 * HIDDEN)
    b_tok_base = offs_t[:, None] * HIDDEN

    for c0 in range(0, HIDDEN, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        b = tl.load(
            block_out_ptr + b_tok_base + offs_c[None, :],
            mask=mask_t[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        s0 = tl.load(
            streams_ptr + s_tok_base + 0 * HIDDEN + offs_c[None, :],
            mask=mask_t[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        s1 = tl.load(
            streams_ptr + s_tok_base + 1 * HIDDEN + offs_c[None, :],
            mask=mask_t[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        s2 = tl.load(
            streams_ptr + s_tok_base + 2 * HIDDEN + offs_c[None, :],
            mask=mask_t[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        s3 = tl.load(
            streams_ptr + s_tok_base + 3 * HIDDEN + offs_c[None, :],
            mask=mask_t[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

        o0 = (
            r00[:, None] * s0
            + r01[:, None] * s1
            + r02[:, None] * s2
            + r03[:, None] * s3
            + p0[:, None] * b
        ).to(tl.bfloat16)
        tl.store(
            streams_ptr + s_tok_base + 0 * HIDDEN + offs_c[None, :],
            o0,
            mask=mask_t[:, None],
            cache_modifier=".cs",
        )
        o0f = o0.to(tl.float32)
        sum_sq += tl.sum(o0f * o0f, axis=1)
        acc = tl.dot(
            o0,
            tl.load(
                w_eff_bf16_ptr
                + (0 * HIDDEN + offs_c)[:, None] * OUT_PAD
                + offs_o[None, :]
            ),
            acc,
        )

        o1 = (
            r10[:, None] * s0
            + r11[:, None] * s1
            + r12[:, None] * s2
            + r13[:, None] * s3
            + p1[:, None] * b
        ).to(tl.bfloat16)
        tl.store(
            streams_ptr + s_tok_base + 1 * HIDDEN + offs_c[None, :],
            o1,
            mask=mask_t[:, None],
            cache_modifier=".cs",
        )
        o1f = o1.to(tl.float32)
        sum_sq += tl.sum(o1f * o1f, axis=1)
        acc = tl.dot(
            o1,
            tl.load(
                w_eff_bf16_ptr
                + (1 * HIDDEN + offs_c)[:, None] * OUT_PAD
                + offs_o[None, :]
            ),
            acc,
        )

        o2 = (
            r20[:, None] * s0
            + r21[:, None] * s1
            + r22[:, None] * s2
            + r23[:, None] * s3
            + p2[:, None] * b
        ).to(tl.bfloat16)
        tl.store(
            streams_ptr + s_tok_base + 2 * HIDDEN + offs_c[None, :],
            o2,
            mask=mask_t[:, None],
            cache_modifier=".cs",
        )
        o2f = o2.to(tl.float32)
        sum_sq += tl.sum(o2f * o2f, axis=1)
        acc = tl.dot(
            o2,
            tl.load(
                w_eff_bf16_ptr
                + (2 * HIDDEN + offs_c)[:, None] * OUT_PAD
                + offs_o[None, :]
            ),
            acc,
        )

        o3 = (
            r30[:, None] * s0
            + r31[:, None] * s1
            + r32[:, None] * s2
            + r33[:, None] * s3
            + p3[:, None] * b
        ).to(tl.bfloat16)
        tl.store(
            streams_ptr + s_tok_base + 3 * HIDDEN + offs_c[None, :],
            o3,
            mask=mask_t[:, None],
            cache_modifier=".cs",
        )
        o3f = o3.to(tl.float32)
        sum_sq += tl.sum(o3f * o3f, axis=1)
        acc = tl.dot(
            o3,
            tl.load(
                w_eff_bf16_ptr
                + (3 * HIDDEN + offs_c)[:, None] * OUT_PAD
                + offs_o[None, :]
            ),
            acc,
        )

    rms_inv = tl.rsqrt(sum_sq * (1.0 / (4 * HIDDEN)) + EPS)
    out = acc * rms_inv[:, None]
    tl.store(
        fused_out_ptr + offs_t[:, None] * OUT_COLS + offs_o[None, :],
        out,
        mask=mask_t[:, None] & (offs_o[None, :] < OUT_COLS),
    )


def fused_mhc_mix_output_inplace(
    streams: torch.Tensor,
    block_out: torch.Tensor,
    post_gate: torch.Tensor,
    res_mat: torch.Tensor,
) -> torch.Tensor:
    T, num_stream, hidden = streams.shape
    if T == 0:
        return streams
    assert num_stream == 4 and streams.is_contiguous()
    BLOCK_C = 1024
    _mhc_mix_output_inplace_kernel[(T, triton.cdiv(hidden, BLOCK_C))](
        streams,
        block_out.contiguous(),
        post_gate.contiguous(),
        res_mat.contiguous(),
        T,
        HIDDEN=hidden,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return streams


def fused_mhc_mix_output_and_prep(
    streams: torch.Tensor,
    block_out: torch.Tensor,
    post_gate: torch.Tensor,
    res_mat: torch.Tensor,
    next_mhc_norm,
    next_mhc,
    modality_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Update streams in-place AND produce (next_pre_gate, next_post_gate, next_res_mat) in 1 pass."""
    T, num_stream, hidden = streams.shape
    if T == 0:
        e4 = torch.empty((0, 4), dtype=torch.float32, device=streams.device)
        return (
            streams,
            e4,
            e4,
            torch.empty((0, 4, 4), dtype=torch.float32, device=streams.device),
        )
    if next_mhc_norm.num_modality > 1 and modality_ids is None:
        raise ValueError("modality_ids is required when num_modality > 1")
    assert num_stream == 4 and hidden % 128 == 0 and streams.is_contiguous()
    b_c = block_out.contiguous()
    p_c = post_gate.contiguous()
    r_c = res_mat.contiguous()
    num_mod = next_mhc_norm.num_modality
    w_bf16 = _get_mhc_w_eff_bf16(next_mhc_norm, next_mhc)
    out_cols = next_mhc.phi_fused.shape[1]
    out_pad = w_bf16.shape[2]
    fused = torch.empty((T, out_cols), dtype=torch.float32, device=streams.device)

    BLOCK_T, BLOCK_C = 16, 64
    if num_mod == 1:
        _mhc_mix_output_and_norm_project_kernel[(triton.cdiv(T, BLOCK_T),)](
            streams,
            b_c,
            p_c,
            r_c,
            w_bf16[0],
            fused,
            T,
            HIDDEN=hidden,
            OUT_PAD=out_pad,
            OUT_COLS=out_cols,
            EPS=next_mhc_norm.eps,
            BLOCK_T=BLOCK_T,
            BLOCK_C=BLOCK_C,
            num_warps=4,
            num_stages=2,
        )
    elif modality_ids.numel() == 1:
        mod = int(modality_ids[0])
        _mhc_mix_output_and_norm_project_kernel[(triton.cdiv(T, BLOCK_T),)](
            streams,
            b_c,
            p_c,
            r_c,
            w_bf16[mod],
            fused,
            T,
            HIDDEN=hidden,
            OUT_PAD=out_pad,
            OUT_COLS=out_cols,
            EPS=next_mhc_norm.eps,
            BLOCK_T=BLOCK_T,
            BLOCK_C=BLOCK_C,
            num_warps=4,
            num_stages=2,
        )
    else:
        for start, count, mod in modality_runs(modality_ids):
            _mhc_mix_output_and_norm_project_kernel[(triton.cdiv(count, BLOCK_T),)](
                streams.narrow(0, start, count),
                b_c.narrow(0, start, count),
                p_c.narrow(0, start, count),
                r_c.narrow(0, start, count),
                w_bf16[mod],
                fused.narrow(0, start, count),
                count,
                HIDDEN=hidden,
                OUT_PAD=out_pad,
                OUT_COLS=out_cols,
                EPS=next_mhc_norm.eps,
                BLOCK_T=BLOCK_T,
                BLOCK_C=BLOCK_C,
                num_warps=4,
                num_stages=2,
            )

    n_pre = torch.empty((T, 4), dtype=torch.float32, device=streams.device)
    n_post = torch.empty((T, 4), dtype=torch.float32, device=streams.device)
    n_res = torch.empty((T, 4, 4), dtype=torch.float32, device=streams.device)
    BLOCK_S = 64
    _mhc_sinkhorn_gates_kernel[(triton.cdiv(T, BLOCK_S),)](
        fused,
        next_mhc.alpha_pre,
        next_mhc.alpha_post,
        next_mhc.alpha_res,
        next_mhc.bias_pre,
        next_mhc.bias_post,
        next_mhc.bias_res,
        n_pre,
        n_post,
        n_res,
        T,
        MATMUL_SCALE=next_mhc.matmul_scale,
        SINKHORN_ITERS=next_mhc.sinkhorn_iters,
        EPS=next_mhc.eps,
        BLOCK_T=BLOCK_S,
        num_warps=4,
    )
    return streams, n_pre, n_post, n_res
