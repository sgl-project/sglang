# SPDX-License-Identifier: Apache-2.0
"""Fused single-pass Triton kernels for SANA-Video 3D DiT blocks.

Provides three bandwidth- and Tensor-Core-optimized building blocks:
1. ``sana_video_fused_linear_attention``: fuses packed QKV unpack, global Q/K
   RMSNorm, ReLU, interleaved RoPE, deterministic key-sum / normalizer
   computation, BF16 Tensor-Core ``V^T @ K_rot -> FP32``, and split-BF16
   Tensor-Core ``(Q_rot @ scores^T) * normalizer -> [B, S, H*D]``.
2. ``sana_video_silu_dw3x3_glu``: 2-row shift-register NHWC kernel fusing
   ``conv_inverted`` bias + SiLU + 3x3 depthwise convolution + bias + GLU.
3. ``sana_video_res_gate_ln_modulate``: single-pass FP32-compute fusion of
   optional gated residual ``residual + gate * update`` with AdaLN
   ``LayerNorm(x, eps) * (1 + scale) + shift``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_MAX_FUSED_DIM = 8192
_MAX_HEAD_DIM = 256


@triton.jit
def _sana_kv_rmsnorm_relu_rope_ksum_kernel(
    QKV_PTR,
    WK_PTR,
    COS_PTR,
    SIN_PTR,
    K_ROT_PTR,
    V_OUT_PTR,
    KSUM_PART_PTR,
    S,
    B,
    H: tl.constexpr,
    HD: tl.constexpr,
    HD_PAD: tl.constexpr,
    H_PAD: tl.constexpr,
    D: tl.constexpr,
    eps,
    ROWS_PER_CTA: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
):
    cid = tl.program_id(0)
    b = tl.program_id(1)
    r_start = cid * ROWS_PER_CTA
    r_end = tl.minimum(r_start + ROWS_PER_CTA, S)

    hh = tl.arange(0, H_PAD)[:, None]
    dd = tl.arange(0, HD_PAD)[None, :]
    m2 = (hh < H) & (dd < HD)
    off_d = hh * HD + dd
    wk = tl.load(WK_PTR + off_d, mask=m2, other=0.0).to(tl.float32)
    ksum = tl.zeros([H_PAD, HD_PAD], dtype=tl.float32)

    bh_base = b.to(tl.int64) * H + hh
    for r in range(r_start, r_end):
        row = b.to(tl.int64) * S + r
        base_k = row * (3 * D) + D
        base_v = base_k + D

        k = tl.load(QKV_PTR + base_k + off_d, mask=m2, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(k * k) / D + eps)
        yk = tl.maximum(
            (k * rstd * wk).to(K_ROT_PTR.dtype.element_ty).to(tl.float32), 0.0
        )
        ksum += yk

        cs_base = r.to(tl.int64) * HD
        c_v = tl.load(COS_PTR + cs_base + dd, mask=(dd < HD), other=1.0).to(tl.float32)
        s_v = tl.load(SIN_PTR + cs_base + dd, mask=(dd < HD), other=0.0).to(tl.float32)
        yk_pair = tl.reshape(yk, [H_PAD, HD_PAD // 2, 2])
        ye, yo = tl.split(yk_pair)
        c_pair = tl.reshape(c_v, [1, HD_PAD // 2, 2])
        ce_v, _ = tl.split(c_pair)
        s_pair = tl.reshape(s_v, [1, HD_PAD // 2, 2])
        _, so_v = tl.split(s_pair)
        re = ye * ce_v - yo * so_v
        ro = ye * so_v + yo * ce_v
        rk = tl.reshape(tl.interleave(re, ro), [H_PAD, HD_PAD])

        out_off = (bh_base * S + r) * HD + dd
        tl.store(K_ROT_PTR + out_off, rk.to(K_ROT_PTR.dtype.element_ty), mask=m2)

        v = tl.load(QKV_PTR + base_v + off_d, mask=m2)
        tl.store(V_OUT_PTR + out_off, v, mask=m2)

    ks_off = (b.to(tl.int64) * NUM_CHUNKS + cid) * D + off_d
    tl.store(KSUM_PART_PTR + ks_off, ksum, mask=m2)


@triton.jit
def _sana_q_rmsnorm_relu_rope_norm_kernel(
    QKV_PTR,
    WQ_PTR,
    COS_PTR,
    SIN_PTR,
    KSUM_PTR,
    Q_ROT_PTR,
    NORM_PTR,
    S,
    H: tl.constexpr,
    HD: tl.constexpr,
    HD_PAD: tl.constexpr,
    H_PAD: tl.constexpr,
    D: tl.constexpr,
    eps,
    ROWS_PER_CTA: tl.constexpr,
):
    cid = tl.program_id(0)
    b = tl.program_id(1)
    r_start = cid * ROWS_PER_CTA
    r_end = tl.minimum(r_start + ROWS_PER_CTA, S)

    hh = tl.arange(0, H_PAD)[:, None]
    dd = tl.arange(0, HD_PAD)[None, :]
    m2 = (hh < H) & (dd < HD)
    off_d = hh * HD + dd
    wq = tl.load(WQ_PTR + off_d, mask=m2, other=0.0).to(tl.float32)
    ks = tl.load(KSUM_PTR + b.to(tl.int64) * D + off_d, mask=m2, other=0.0).to(
        tl.float32
    )
    h_vec = tl.arange(0, H_PAD)
    hm = h_vec < H
    bh_base = b.to(tl.int64) * H + hh
    bh_vec = b.to(tl.int64) * H + h_vec

    for r in range(r_start, r_end):
        row = b.to(tl.int64) * S + r
        base_q = row * (3 * D)
        q = tl.load(QKV_PTR + base_q + off_d, mask=m2, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(q * q) / D + eps)
        yq = tl.maximum(
            (q * rstd * wq).to(Q_ROT_PTR.dtype.element_ty).to(tl.float32), 0.0
        )

        dot_h = tl.sum(yq * ks, axis=1)
        nm_h = 1.0 / (dot_h + 1e-15)
        tl.store(NORM_PTR + bh_vec * S + r, nm_h, mask=hm)

        cs_base = r.to(tl.int64) * HD
        c_v = tl.load(COS_PTR + cs_base + dd, mask=(dd < HD), other=1.0).to(tl.float32)
        s_v = tl.load(SIN_PTR + cs_base + dd, mask=(dd < HD), other=0.0).to(tl.float32)
        yq_pair = tl.reshape(yq, [H_PAD, HD_PAD // 2, 2])
        ye, yo = tl.split(yq_pair)
        c_pair = tl.reshape(c_v, [1, HD_PAD // 2, 2])
        ce_v, _ = tl.split(c_pair)
        s_pair = tl.reshape(s_v, [1, HD_PAD // 2, 2])
        _, so_v = tl.split(s_pair)
        re = ye * ce_v - yo * so_v
        ro = ye * so_v + yo * ce_v
        rq = tl.reshape(tl.interleave(re, ro), [H_PAD, HD_PAD])

        out_off = (bh_base * S + r) * HD + dd
        tl.store(Q_ROT_PTR + out_off, rq.to(Q_ROT_PTR.dtype.element_ty), mask=m2)


@triton.jit
def _sana_linattn_out_splitbf16_kernel(
    Q_PTR,
    S_HI_PTR,
    S_LO_PTR,
    NORM_PTR,
    OUT_PTR,
    S,
    H: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_s = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, D_PAD)
    sm = offs_s < S
    dm = offs_d < D

    q_ptrs = Q_PTR + (bh.to(tl.int64) * S + offs_s[:, None]) * D + offs_d[None, :]
    q = tl.load(q_ptrs, mask=sm[:, None] & dm[None, :], other=0.0)

    s_base = bh.to(tl.int64) * D * D
    st_ptrs = s_base + offs_d[None, :] * D + offs_d[:, None]
    st_mask = dm[:, None] & dm[None, :]
    s_hi_t = tl.load(S_HI_PTR + st_ptrs, mask=st_mask, other=0.0)
    s_lo_t = tl.load(S_LO_PTR + st_ptrs, mask=st_mask, other=0.0)

    acc = tl.dot(q, s_hi_t, out_dtype=tl.float32)
    acc = tl.dot(q, s_lo_t, acc=acc, out_dtype=tl.float32)

    nm = tl.load(NORM_PTR + bh.to(tl.int64) * S + offs_s, mask=sm, other=0.0)
    out = (acc * nm[:, None]).to(OUT_PTR.dtype.element_ty)

    out_row = b.to(tl.int64) * S + offs_s[:, None]
    out_ptrs = OUT_PTR + out_row * (H * D) + (h * D + offs_d[None, :])
    tl.store(out_ptrs, out, mask=sm[:, None] & dm[None, :])


@triton.jit
def _sana_silu_dw3x3_glu_2row_kernel(
    X_PTR,
    B_INV_PTR,
    W_DW_PTR,
    B_DW_PTR,
    OUT_PTR,
    N,
    H: tl.constexpr,
    W: tl.constexpr,
    C_HALF: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_nh = tl.program_id(0)
    pid_c = tl.program_id(1)
    ht = tl.cdiv(H, 2)
    n = pid_nh // ht
    h0 = (pid_nh % ht) * 2
    h1 = h0 + 1

    c0 = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c1 = C_HALF + c0
    cm = c0 < C_HALF
    C_FULL: tl.constexpr = 2 * C_HALF

    bi0 = tl.load(B_INV_PTR + c0, mask=cm, other=0.0).to(tl.float32)
    bi1 = tl.load(B_INV_PTR + c1, mask=cm, other=0.0).to(tl.float32)
    bd0 = tl.load(B_DW_PTR + c0, mask=cm, other=0.0).to(tl.float32)
    bd1 = tl.load(B_DW_PTR + c1, mask=cm, other=0.0).to(tl.float32)

    w0_00 = tl.load(W_DW_PTR + c0 * 9 + 0, mask=cm, other=0.0).to(tl.float32)
    w0_01 = tl.load(W_DW_PTR + c0 * 9 + 1, mask=cm, other=0.0).to(tl.float32)
    w0_02 = tl.load(W_DW_PTR + c0 * 9 + 2, mask=cm, other=0.0).to(tl.float32)
    w0_10 = tl.load(W_DW_PTR + c0 * 9 + 3, mask=cm, other=0.0).to(tl.float32)
    w0_11 = tl.load(W_DW_PTR + c0 * 9 + 4, mask=cm, other=0.0).to(tl.float32)
    w0_12 = tl.load(W_DW_PTR + c0 * 9 + 5, mask=cm, other=0.0).to(tl.float32)
    w0_20 = tl.load(W_DW_PTR + c0 * 9 + 6, mask=cm, other=0.0).to(tl.float32)
    w0_21 = tl.load(W_DW_PTR + c0 * 9 + 7, mask=cm, other=0.0).to(tl.float32)
    w0_22 = tl.load(W_DW_PTR + c0 * 9 + 8, mask=cm, other=0.0).to(tl.float32)

    w1_00 = tl.load(W_DW_PTR + c1 * 9 + 0, mask=cm, other=0.0).to(tl.float32)
    w1_01 = tl.load(W_DW_PTR + c1 * 9 + 1, mask=cm, other=0.0).to(tl.float32)
    w1_02 = tl.load(W_DW_PTR + c1 * 9 + 2, mask=cm, other=0.0).to(tl.float32)
    w1_10 = tl.load(W_DW_PTR + c1 * 9 + 3, mask=cm, other=0.0).to(tl.float32)
    w1_11 = tl.load(W_DW_PTR + c1 * 9 + 4, mask=cm, other=0.0).to(tl.float32)
    w1_12 = tl.load(W_DW_PTR + c1 * 9 + 5, mask=cm, other=0.0).to(tl.float32)
    w1_20 = tl.load(W_DW_PTR + c1 * 9 + 6, mask=cm, other=0.0).to(tl.float32)
    w1_21 = tl.load(W_DW_PTR + c1 * 9 + 7, mask=cm, other=0.0).to(tl.float32)
    w1_22 = tl.load(W_DW_PTR + c1 * 9 + 8, mask=cm, other=0.0).to(tl.float32)

    r0 = h0 - 1
    r1 = h0
    r2 = h0 + 1
    r3 = h0 + 2
    v_r0 = (r0 >= 0) & (r0 < H)
    v_r1 = (r1 >= 0) & (r1 < H)
    v_r2 = (r2 >= 0) & (r2 < H)
    v_r3 = (r3 >= 0) & (r3 < H)

    row0_b = (n * H + r0).to(tl.int64) * W * C_FULL
    row1_b = (n * H + r1).to(tl.int64) * W * C_FULL
    row2_b = (n * H + r2).to(tl.int64) * W * C_FULL
    row3_b = (n * H + r3).to(tl.int64) * W * C_FULL

    z = tl.zeros([BLOCK_C], dtype=tl.float32)
    p0_0 = z
    p0_1 = z
    p0_2 = z
    p0_3 = z
    p1_0 = z
    p1_1 = z
    p1_2 = z
    p1_3 = z

    x = tl.load(X_PTR + row0_b + c0, mask=v_r0 & cm, other=0.0).to(tl.float32) + bi0
    c0_0 = tl.where(v_r0, x * tl.sigmoid(x), 0.0)
    x = tl.load(X_PTR + row1_b + c0, mask=v_r1 & cm, other=0.0).to(tl.float32) + bi0
    c0_1 = tl.where(v_r1, x * tl.sigmoid(x), 0.0)
    x = tl.load(X_PTR + row2_b + c0, mask=v_r2 & cm, other=0.0).to(tl.float32) + bi0
    c0_2 = tl.where(v_r2, x * tl.sigmoid(x), 0.0)
    x = tl.load(X_PTR + row3_b + c0, mask=v_r3 & cm, other=0.0).to(tl.float32) + bi0
    c0_3 = tl.where(v_r3, x * tl.sigmoid(x), 0.0)

    x = tl.load(X_PTR + row0_b + c1, mask=v_r0 & cm, other=0.0).to(tl.float32) + bi1
    c1_0 = tl.where(v_r0, x * tl.sigmoid(x), 0.0)
    x = tl.load(X_PTR + row1_b + c1, mask=v_r1 & cm, other=0.0).to(tl.float32) + bi1
    c1_1 = tl.where(v_r1, x * tl.sigmoid(x), 0.0)
    x = tl.load(X_PTR + row2_b + c1, mask=v_r2 & cm, other=0.0).to(tl.float32) + bi1
    c1_2 = tl.where(v_r2, x * tl.sigmoid(x), 0.0)
    x = tl.load(X_PTR + row3_b + c1, mask=v_r3 & cm, other=0.0).to(tl.float32) + bi1
    c1_3 = tl.where(v_r3, x * tl.sigmoid(x), 0.0)

    out_r0_b = (n * H + h0).to(tl.int64) * W * C_HALF + c0
    out_r1_b = (n * H + h1).to(tl.int64) * W * C_HALF + c0

    for w in range(0, W):
        wn = w + 1
        vn = wn < W
        woff = wn.to(tl.int64) * C_FULL

        x = (
            tl.load(X_PTR + row0_b + woff + c0, mask=vn & v_r0 & cm, other=0.0).to(
                tl.float32
            )
            + bi0
        )
        n0_0 = tl.where(vn & v_r0, x * tl.sigmoid(x), 0.0)
        x = (
            tl.load(X_PTR + row1_b + woff + c0, mask=vn & v_r1 & cm, other=0.0).to(
                tl.float32
            )
            + bi0
        )
        n0_1 = tl.where(vn & v_r1, x * tl.sigmoid(x), 0.0)
        x = (
            tl.load(X_PTR + row2_b + woff + c0, mask=vn & v_r2 & cm, other=0.0).to(
                tl.float32
            )
            + bi0
        )
        n0_2 = tl.where(vn & v_r2, x * tl.sigmoid(x), 0.0)
        x = (
            tl.load(X_PTR + row3_b + woff + c0, mask=vn & v_r3 & cm, other=0.0).to(
                tl.float32
            )
            + bi0
        )
        n0_3 = tl.where(vn & v_r3, x * tl.sigmoid(x), 0.0)

        x = (
            tl.load(X_PTR + row0_b + woff + c1, mask=vn & v_r0 & cm, other=0.0).to(
                tl.float32
            )
            + bi1
        )
        n1_0 = tl.where(vn & v_r0, x * tl.sigmoid(x), 0.0)
        x = (
            tl.load(X_PTR + row1_b + woff + c1, mask=vn & v_r1 & cm, other=0.0).to(
                tl.float32
            )
            + bi1
        )
        n1_1 = tl.where(vn & v_r1, x * tl.sigmoid(x), 0.0)
        x = (
            tl.load(X_PTR + row2_b + woff + c1, mask=vn & v_r2 & cm, other=0.0).to(
                tl.float32
            )
            + bi1
        )
        n1_2 = tl.where(vn & v_r2, x * tl.sigmoid(x), 0.0)
        x = (
            tl.load(X_PTR + row3_b + woff + c1, mask=vn & v_r3 & cm, other=0.0).to(
                tl.float32
            )
            + bi1
        )
        n1_3 = tl.where(vn & v_r3, x * tl.sigmoid(x), 0.0)

        a0 = (
            bd0
            + p0_0 * w0_00
            + c0_0 * w0_01
            + n0_0 * w0_02
            + p0_1 * w0_10
            + c0_1 * w0_11
            + n0_1 * w0_12
            + p0_2 * w0_20
            + c0_2 * w0_21
            + n0_2 * w0_22
        )
        g0 = (
            bd1
            + p1_0 * w1_00
            + c1_0 * w1_01
            + n1_0 * w1_02
            + p1_1 * w1_10
            + c1_1 * w1_11
            + n1_1 * w1_12
            + p1_2 * w1_20
            + c1_2 * w1_21
            + n1_2 * w1_22
        )
        o0 = a0 * (g0 * tl.sigmoid(g0))
        tl.store(
            OUT_PTR + out_r0_b + w.to(tl.int64) * C_HALF,
            o0.to(OUT_PTR.dtype.element_ty),
            mask=v_r1 & cm,
        )

        a1 = (
            bd0
            + p0_1 * w0_00
            + c0_1 * w0_01
            + n0_1 * w0_02
            + p0_2 * w0_10
            + c0_2 * w0_11
            + n0_2 * w0_12
            + p0_3 * w0_20
            + c0_3 * w0_21
            + n0_3 * w0_22
        )
        g1 = (
            bd1
            + p1_1 * w1_00
            + c1_1 * w1_01
            + n1_1 * w1_02
            + p1_2 * w1_10
            + c1_2 * w1_11
            + n1_2 * w1_12
            + p1_3 * w1_20
            + c1_3 * w1_21
            + n1_3 * w1_22
        )
        o1 = a1 * (g1 * tl.sigmoid(g1))
        tl.store(
            OUT_PTR + out_r1_b + w.to(tl.int64) * C_HALF,
            o1.to(OUT_PTR.dtype.element_ty),
            mask=v_r2 & cm,
        )

        p0_0 = c0_0
        p0_1 = c0_1
        p0_2 = c0_2
        p0_3 = c0_3
        p1_0 = c1_0
        p1_1 = c1_1
        p1_2 = c1_2
        p1_3 = c1_3
        c0_0 = n0_0
        c0_1 = n0_1
        c0_2 = n0_2
        c0_3 = n0_3
        c1_0 = n1_0
        c1_1 = n1_1
        c1_2 = n1_2
        c1_3 = n1_3


@triton.jit
def _sana_res_gate_ln_modulate_kernel(
    RES_PTR,
    UPD_PTR,
    GATE_PTR,
    SCALE_PTR,
    SHIFT_PTR,
    RES_OUT_PTR,
    NORM_OUT_PTR,
    S,
    F_FRAMES,
    TOKENS_PER_FRAME,
    D: tl.constexpr,
    eps,
    HAS_UPDATE: tl.constexpr,
    HAS_GATE: tl.constexpr,
    WRITE_RES_OUT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // S
    s = row % S
    f = s // TOKENS_PER_FRAME
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    off = row.to(tl.int64) * D + cols
    f_off = (b * F_FRAMES + f).to(tl.int64) * D + cols

    if HAS_UPDATE:
        r = tl.load(RES_PTR + off, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(UPD_PTR + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            g = tl.load(GATE_PTR + f_off, mask=mask, other=0.0).to(tl.float32)
            res_f = r + g * u
        else:
            res_f = r + u
        if WRITE_RES_OUT:
            tl.store(
                RES_OUT_PTR + off, res_f.to(RES_OUT_PTR.dtype.element_ty), mask=mask
            )
    else:
        res_f = tl.load(RES_PTR + off, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(res_f, axis=0) / D
    diff = tl.where(mask, res_f - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    sc = tl.load(SCALE_PTR + f_off, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(SHIFT_PTR + f_off, mask=mask, other=0.0).to(tl.float32)
    y = (res_f - mean) * rstd * (1.0 + sc) + sh
    tl.store(NORM_OUT_PTR + off, y.to(NORM_OUT_PTR.dtype.element_ty), mask=mask)


def can_use_sana_video_linear_attn_fused(
    qkv: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> bool:
    """Whether ``sana_video_fused_linear_attention`` supports ``qkv`` [B, S, 3*D]."""
    if not qkv.is_cuda or qkv.ndim != 3 or qkv.numel() == 0:
        return False
    _, s, d3 = qkv.shape
    d = num_heads * head_dim
    return (
        qkv.dtype in _SUPPORTED_DTYPES
        and qkv.is_contiguous()
        and d3 == 3 * d
        and head_dim >= 2
        and head_dim % 2 == 0
        and head_dim <= _MAX_HEAD_DIM
        and num_heads >= 1
        and wq.is_cuda
        and wk.is_cuda
        and wq.shape == (d,)
        and wk.shape == (d,)
        and cos.is_cuda
        and sin.is_cuda
        and cos.shape == (s, head_dim)
        and sin.shape == (s, head_dim)
        and cos.is_contiguous()
        and sin.is_contiguous()
    )


def sana_video_fused_linear_attention(
    qkv: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Fused SANA-Video ReLU linear attention from packed ``qkv`` [B, S, 3*D].

    Returns contiguous ``[B, S, num_heads * head_dim]`` in ``qkv.dtype``.
    """
    b, s, _ = qkv.shape
    d = num_heads * head_dim
    h_pad = triton.next_power_of_2(num_heads)
    hd_pad = max(16, triton.next_power_of_2(head_dim))
    rows_per_cta = 32 if s >= 1024 else 16
    num_chunks = triton.cdiv(s, rows_per_cta)

    bh = b * num_heads
    q_rot = torch.empty((bh, s, head_dim), device=qkv.device, dtype=qkv.dtype)
    k_rot = torch.empty((bh, s, head_dim), device=qkv.device, dtype=qkv.dtype)
    v_out = torch.empty((bh, s, head_dim), device=qkv.device, dtype=qkv.dtype)
    ksum_part = torch.empty((b, num_chunks, d), device=qkv.device, dtype=torch.float32)
    norm = torch.empty((bh, s), device=qkv.device, dtype=torch.float32)
    out = torch.empty((b, s, d), device=qkv.device, dtype=qkv.dtype)

    wq_c = wq.contiguous()
    wk_c = wk.contiguous()
    _sana_kv_rmsnorm_relu_rope_ksum_kernel[(num_chunks, b)](
        qkv,
        wk_c,
        cos,
        sin,
        k_rot,
        v_out,
        ksum_part,
        s,
        b,
        H=num_heads,
        HD=head_dim,
        HD_PAD=hd_pad,
        H_PAD=h_pad,
        D=d,
        eps=float(eps),
        ROWS_PER_CTA=rows_per_cta,
        NUM_CHUNKS=num_chunks,
        num_warps=4,
    )
    ksum = ksum_part.sum(dim=1)
    _sana_q_rmsnorm_relu_rope_norm_kernel[(num_chunks, b)](
        qkv,
        wq_c,
        cos,
        sin,
        ksum,
        q_rot,
        norm,
        s,
        H=num_heads,
        HD=head_dim,
        HD_PAD=hd_pad,
        H_PAD=h_pad,
        D=d,
        eps=float(eps),
        ROWS_PER_CTA=rows_per_cta,
        num_warps=4,
    )

    scores = torch.bmm(v_out.transpose(1, 2), k_rot, out_dtype=torch.float32)
    s_hi = scores.to(qkv.dtype)
    s_lo = (scores - s_hi.float()).to(qkv.dtype)

    block_s = 128 if s >= 128 else 64
    _sana_linattn_out_splitbf16_kernel[(triton.cdiv(s, block_s), bh)](
        q_rot,
        s_hi,
        s_lo,
        norm,
        out,
        s,
        H=num_heads,
        D=head_dim,
        D_PAD=hd_pad,
        BLOCK_S=block_s,
        num_warps=8 if block_s >= 128 else 4,
    )
    return out


def can_use_sana_video_silu_dw3x3_glu(
    x: torch.Tensor,
    b_inv: torch.Tensor | None,
    w_dw: torch.Tensor,
    b_dw: torch.Tensor | None,
) -> bool:
    """Whether ``sana_video_silu_dw3x3_glu`` supports NHWC ``x`` [N, H, W, 2*C]."""
    return (
        x.is_cuda
        and x.ndim == 4
        and x.numel() > 0
        and x.dtype in _SUPPORTED_DTYPES
        and x.is_contiguous()
        and x.shape[-1] % 2 == 0
        and b_inv is not None
        and b_dw is not None
        and w_dw.is_cuda
        and w_dw.shape == (x.shape[-1], 1, 3, 3)
        and b_inv.shape == (x.shape[-1],)
        and b_dw.shape == (x.shape[-1],)
    )


def sana_video_silu_dw3x3_glu(
    x: torch.Tensor,
    b_inv: torch.Tensor,
    w_dw: torch.Tensor,
    b_dw: torch.Tensor,
) -> torch.Tensor:
    """Fused ``bias_inv + SiLU + 3x3 depthwise conv + bias_dw + GLU`` on NHWC ``x``."""
    n, h, w, c_full = x.shape
    c_half = c_full // 2
    out = torch.empty((n, h, w, c_half), device=x.device, dtype=x.dtype)
    block_c = 256 if c_half >= 256 else triton.next_power_of_2(c_half)
    grid = (n * triton.cdiv(h, 2), triton.cdiv(c_half, block_c))
    _sana_silu_dw3x3_glu_2row_kernel[grid](
        x,
        b_inv.contiguous(),
        w_dw.contiguous(),
        b_dw.contiguous(),
        out,
        n,
        H=h,
        W=w,
        C_HALF=c_half,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


def can_use_sana_video_res_gate_ln_modulate(
    residual: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> bool:
    """Whether ``sana_video_res_gate_ln_modulate`` supports ``residual`` [B, S, D]."""
    if (
        not residual.is_cuda
        or residual.ndim != 3
        or residual.numel() == 0
        or residual.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    b, s, d = residual.shape
    if d <= 0 or d > _MAX_FUSED_DIM:
        return False
    if scale.ndim != 3 or shift.shape != scale.shape or scale.shape[-1] != d:
        return False
    if scale.shape[0] not in (1, b):
        return False
    num_frames = scale.shape[1]
    return num_frames > 0 and s % num_frames == 0


def sana_video_res_gate_ln_modulate(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    gate: torch.Tensor | None,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    *,
    return_residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fuse optional ``res = residual + gate * update`` with ``LN(res) * (1 + scale) + shift``."""
    r = residual.contiguous()
    b, s, d = r.shape
    sc = scale.contiguous()
    sh = shift.contiguous()
    num_frames = sc.shape[1]
    if sc.shape[0] == 1 and b > 1:
        sc = sc.expand(b, num_frames, d).contiguous()
        sh = sh.expand(b, num_frames, d).contiguous()
    tokens_per_frame = s // num_frames

    has_update = update is not None
    u_c = update.contiguous() if has_update else r
    has_gate = has_update and gate is not None
    if has_gate:
        g_c = gate.contiguous()
        if g_c.shape[0] == 1 and b > 1:
            g_c = g_c.expand(b, num_frames, d).contiguous()
    else:
        g_c = r

    write_res = has_update and return_residual
    res_out = torch.empty_like(r) if write_res else None
    norm_out = torch.empty_like(r)
    block_d = triton.next_power_of_2(d)
    num_warps = 8 if block_d >= 4096 else 4

    _sana_res_gate_ln_modulate_kernel[(b * s,)](
        r,
        u_c,
        g_c,
        sc,
        sh,
        res_out if res_out is not None else r,
        norm_out,
        s,
        num_frames,
        tokens_per_frame,
        D=d,
        eps=float(eps),
        HAS_UPDATE=has_update,
        HAS_GATE=has_gate,
        WRITE_RES_OUT=write_res,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return norm_out, res_out


__all__ = [
    "can_use_sana_video_linear_attn_fused",
    "can_use_sana_video_res_gate_ln_modulate",
    "can_use_sana_video_silu_dw3x3_glu",
    "sana_video_fused_linear_attention",
    "sana_video_res_gate_ln_modulate",
    "sana_video_silu_dw3x3_glu",
]
