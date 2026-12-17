# SPDX-License-Identifier: Apache-2.0
"""Route lane of the DeepSeek-V4 TP router (384 routed experts + 1 shared, hidden 7168).

K1  _route_k1 / _route_k1b: sqrtsoftplus top-6 (aiter topk_gating_kernel_opt<384> bit for bit,
    ties to the lowest lane) + shared slot, plus the MXFP8 quant of x: a1 [M, 7168] fp8 and the
    e8m0 exponents comp [M, 224] in token order. _route_k1b keys each candidate as one int64
    (value | 63 - lane | expert), so a selection round is one max-reduction.
K2  _route_k2: aiter's sort layout for M <= 292 (shared expert analytic: count M, rank = token),
    the exponents of each route at its swizzled sorted row, moe_buf zeroed. The HIP kernel in
    route_k2.hip is the same contract for block size 32, and is preferred where it builds.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.rocm_router_gate import _cas, _score, _slot

N_COLS = 7168
SCALEN_PAD = (N_COLS // 32 + 7) // 8 * 8
NUM_EXPERTS = 385  # 384 routed + the fused shared expert
TOPK = 6
# Rows the K2 sort serves: aiter's fused quant + sort cut-over (8 * 256 / 7).
K2_MAX_ROWS = 292
QCH = 1024


@triton.jit
def _route_k1(
    logits_ptr,
    bias_ptr,
    x_ptr,
    ntnp_ptr,
    ids_ptr,
    w_ptr,
    q_ptr,
    comp_ptr,
    stride_lm,
    rsf,
    shared_scale,
    TOPK: tl.constexpr,
    NUM_SHARED: tl.constexpr,
    RENORM: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_PAD: tl.constexpr,
    NE: tl.constexpr,
    N_COLS: tl.constexpr,
    QCH: tl.constexpr,
    SCALEN_PAD: tl.constexpr,
):
    WIDTH: tl.constexpr = TOPK + NUM_SHARED
    NQ: tl.constexpr = N_COLS // QCH
    t = tl.program_id(0)
    c = tl.program_id(1)
    if HAS_PAD:
        nt = tl.load(ntnp_ptr)
        padrow = t >= nt
    else:
        padrow = t < 0
    if c < NQ:
        GPC: tl.constexpr = QCH // 32
        offs_q = tl.arange(0, QCH)
        offs_g = tl.arange(0, GPC)
        xv = tl.load(x_ptr + t.to(tl.int64) * N_COLS + c * QCH + offs_q).to(tl.float32)
        x2 = tl.reshape(xv, (GPC, 32))
        amax = tl.maximum(tl.max(tl.abs(x2), axis=1), 1e-10)
        sf = amax * (1.0 / 448.0)
        bits = sf.to(tl.int32, bitcast=True)
        ex = (bits >> 23) & 0xFF
        ex = tl.where((bits & 0x7FFFFF) != 0, ex + 1, ex)
        sc = (ex << 23).to(tl.float32, bitcast=True)
        qv = tl.clamp(x2 / sc[:, None], -448.0, 448.0)
        qv = tl.where(padrow, 0.0, qv)
        ex = tl.where(padrow, 0, ex)
        tl.store(
            q_ptr + t.to(tl.int64) * N_COLS + c * QCH + offs_q,
            tl.reshape(qv, (QCH,)).to(q_ptr.dtype.element_ty),
        )
        tl.store(comp_ptr + t * SCALEN_PAD + c * GPC + offs_g, ex.to(tl.uint8))
    else:
        lane = tl.arange(0, 64)
        lrow = logits_ptr + t * stride_lm
        i0 = lane
        i1 = lane + 64
        i2 = lane + 128
        i3 = lane + 192
        i4 = lane + 256
        i5 = lane + 320
        s0 = _score(tl.load(lrow + i0).to(tl.float32))
        s1 = _score(tl.load(lrow + i1).to(tl.float32))
        s2 = _score(tl.load(lrow + i2).to(tl.float32))
        s3 = _score(tl.load(lrow + i3).to(tl.float32))
        s4 = _score(tl.load(lrow + i4).to(tl.float32))
        s5 = _score(tl.load(lrow + i5).to(tl.float32))
        o0 = tl.where(s0 != s0, 0.0, s0)
        o1 = tl.where(s1 != s1, 0.0, s1)
        o2 = tl.where(s2 != s2, 0.0, s2)
        o3 = tl.where(s3 != s3, 0.0, s3)
        o4 = tl.where(s4 != s4, 0.0, s4)
        o5 = tl.where(s5 != s5, 0.0, s5)
        if HAS_BIAS:
            v0 = s0 + tl.load(bias_ptr + i0).to(tl.float32)
            v1 = s1 + tl.load(bias_ptr + i1).to(tl.float32)
            v2 = s2 + tl.load(bias_ptr + i2).to(tl.float32)
            v3 = s3 + tl.load(bias_ptr + i3).to(tl.float32)
            v4 = s4 + tl.load(bias_ptr + i4).to(tl.float32)
            v5 = s5 + tl.load(bias_ptr + i5).to(tl.float32)
        else:
            v0 = s0
            v1 = s1
            v2 = s2
            v3 = s3
            v4 = s4
            v5 = s5
        ninf = float("-inf")
        v0 = tl.where(v0 != v0, ninf, v0)
        v1 = tl.where(v1 != v1, ninf, v1)
        v2 = tl.where(v2 != v2, ninf, v2)
        v3 = tl.where(v3 != v3, ninf, v3)
        v4 = tl.where(v4 != v4, ninf, v4)
        v5 = tl.where(v5 != v5, ninf, v5)
        v0, o0, i0, v1, o1, i1 = _cas(v0, o0, i0, v1, o1, i1)
        v2, o2, i2, v3, o3, i3 = _cas(v2, o2, i2, v3, o3, i3)
        v4, o4, i4, v5, o5, i5 = _cas(v4, o4, i4, v5, o5, i5)
        v0, o0, i0, v2, o2, i2 = _cas(v0, o0, i0, v2, o2, i2)
        v1, o1, i1, v4, o4, i4 = _cas(v1, o1, i1, v4, o4, i4)
        v3, o3, i3, v5, o5, i5 = _cas(v3, o3, i3, v5, o5, i5)
        v0, o0, i0, v1, o1, i1 = _cas(v0, o0, i0, v1, o1, i1)
        v2, o2, i2, v3, o3, i3 = _cas(v2, o2, i2, v3, o3, i3)
        v4, o4, i4, v5, o5, i5 = _cas(v4, o4, i4, v5, o5, i5)
        v1, o1, i1, v2, o2, i2 = _cas(v1, o1, i1, v2, o2, i2)
        v3, o3, i3, v4, o4, i4 = _cas(v3, o3, i3, v4, o4, i4)
        v2, o2, i2, v3, o3, i3 = _cas(v2, o2, i2, v3, o3, i3)
        cursor = tl.zeros([64], dtype=tl.int32)
        sel_val = tl.zeros([64], dtype=tl.float32)
        sel_idx = tl.zeros([64], dtype=tl.int32)
        total = 0.0
        for k in tl.static_range(TOPK):
            my_val = _slot(cursor, v0, v1, v2, v3, v4, v5, ninf)
            my_idx = _slot(cursor, i0, i1, i2, i3, i4, i5, 0)
            max_val = tl.max(my_val, axis=0)
            win_lane = tl.min(tl.where(my_val == max_val, lane, 64), axis=0)
            win_idx = tl.sum(tl.where(lane == win_lane, my_idx, 0), axis=0)
            i_won = (cursor < 6) & (my_idx == win_idx)
            my_orig = tl.where(i_won, _slot(cursor, o0, o1, o2, o3, o4, o5, 0.0), 0.0)
            cursor = cursor + i_won.to(tl.int32)
            src_lane = win_idx & 63
            weight_bits = tl.sum(
                tl.where(lane == src_lane, my_orig.to(tl.int32, bitcast=True), 0),
                axis=0,
            )
            weight = weight_bits.to(tl.float32, bitcast=True)
            sel_val = tl.where(lane == k, weight, sel_val)
            sel_idx = tl.where(lane == k, win_idx, sel_idx)
            total = total + weight
        if RENORM:
            scale = rsf / tl.maximum(total, 1e-20)
        else:
            scale = rsf * 1.0
        w = sel_val * scale
        ids = sel_idx
        is_shared = lane >= TOPK
        w = tl.where(is_shared, shared_scale, w)
        ids = tl.where(is_shared, NE - NUM_SHARED + lane - TOPK, ids)
        if HAS_PAD:
            nt = tl.load(ntnp_ptr)
            padrow = t >= nt
            w = tl.where(padrow, 0.0, w)
            ids = tl.where(padrow & (lane < TOPK), 0, ids)
        omask = lane < WIDTH
        tl.store(w_ptr + t * WIDTH + lane, w, mask=omask)
        tl.store(ids_ptr + t * WIDTH + lane, ids, mask=omask)


@triton.jit
def _route_k2(
    ids_ptr,
    w_ptr,
    ntnp_ptr,
    comp_ptr,
    sorted_ids_ptr,
    sorted_w_ptr,
    sorted_eid_ptr,
    nvalid_ptr,
    moe_buf_ptr,
    scale_ptr,
    M,
    TOPK: tl.constexpr,
    WIDTH: tl.constexpr,
    W2: tl.constexpr,
    HAS_PAD: tl.constexpr,
    DEDUP: tl.constexpr,
    BM: tl.constexpr,
    P_POW2: tl.constexpr,
    E_POW2: tl.constexpr,
    N_COLS: tl.constexpr,
    SCALEN_PAD: tl.constexpr,
    ZERO_BUF: tl.constexpr,
    ZCH: tl.constexpr,
    NE: tl.constexpr,
    NS: tl.constexpr,
    SPLIT: tl.constexpr,
):
    t = tl.program_id(0)
    r = tl.program_id(1)
    # roles (SPLIT = programs per token): sort writes + pads (r 0), scale scatter, moe_buf zero
    SC: tl.constexpr = 0 if SPLIT == 1 else 1
    ZR: tl.constexpr = 0 if SPLIT == 1 else SPLIT - 1
    if ZERO_BUF and r == ZR:
        offs_z = tl.arange(0, ZCH)
        for z0 in tl.static_range(0, N_COLS, ZCH):
            tl.store(
                moe_buf_ptr + t.to(tl.int64) * N_COLS + z0 + offs_z,
                tl.zeros((ZCH,), moe_buf_ptr.dtype.element_ty),
                mask=(z0 + offs_z) < N_COLS,
            )
    if SPLIT == 3:
        if r == 2:
            return
    SENT: tl.constexpr = E_POW2 - 1
    # every load that does not depend on the histogram is issued first (token t's
    # compact scales, ids, weights) so its latency hides behind the histogram
    yy = tl.arange(0, 256)
    exv_all = tl.load(comp_ptr + t * SCALEN_PAD + yy, mask=yy < (N_COLS // 32), other=0)
    P = M * WIDTH
    l8 = tl.arange(0, W2)
    m8 = l8 < WIDTH
    if HAS_PAD:
        nt = tl.load(ntnp_ptr)
    if HAS_PAD and DEDUP:
        # opus keeps ONE entry per duplicate (token, expert): padded rows carry expert 0 in every
        # routed slot -> keep slot 0
        m8 = m8 & ~((t >= nt) & (l8 >= 1) & (l8 < TOPK))
    my_e = tl.load(ids_ptr + t * WIDTH + l8, mask=m8, other=SENT)
    my_w = tl.load(w_ptr + t * WIDTH + l8, mask=m8, other=0.0)
    my_e = tl.where(m8, my_e, SENT)
    my_p = t * WIDTH + l8
    offs_e = tl.arange(0, E_POW2)
    offs_p = tl.arange(0, P_POW2)
    vp = offs_p < P
    e_all = tl.load(ids_ptr + offs_p, mask=vp, other=SENT)
    if HAS_PAD and DEDUP:
        sl_all = offs_p % WIDTH
        e_all = tl.where(
            ((offs_p // WIDTH) >= nt) & (sl_all >= 1) & (sl_all < TOPK), SENT, e_all
        )
    # shared-expert slots (one per token, id NE-NS+s) are not histogrammed: their count is M and the
    # rank of token t's shared pair is t (keeps the hot bin out of the LDS-atomic histogram)
    sl_all2 = offs_p % WIDTH
    e_hist = tl.where(sl_all2 >= TOPK, SENT, e_all)
    # NOTE triton 3.7 AMD: comparisons on raw tl.histogram results mis-fold; a float round-trip fixes it
    cnt = tl.histogram(e_hist, E_POW2).to(tl.float32).to(tl.int32)
    same = (e_hist[:, None] == my_e[None, :]) & (offs_p[:, None] < my_p[None, :])
    rank = tl.sum(same.to(tl.int32), axis=0)
    cnt = tl.where(offs_e < SENT, cnt, 0)
    cnt = tl.where((offs_e >= NE - NS) & (offs_e < NE), M, cnt)
    blocks = (cnt + BM - 1) // BM
    bb = tl.cumsum(blocks, 0) - blocks
    rank = tl.where(l8 >= TOPK, t, rank)
    dest = tl.gather(bb, tl.where(m8, my_e, 0), 0) * BM + rank
    if r == 0:
        tl.store(sorted_ids_ptr + dest, (l8 << 24) | t, mask=m8)
        tl.store(sorted_w_ptr + dest, my_w, mask=m8)
        tl.store(sorted_eid_ptr + dest // BM, my_e, mask=m8)
    # compact scales of token t -> swizzled rows of its dests (aiter: weight-0 row -> scale 0)
    dsw = (dest // 32) * (SCALEN_PAD * 32) + (dest % 16) * 4 + (dest % 32) // 16
    nzw = (my_w != 0.0)[:, None]
    if (r == SC) | (SPLIT == 1):
        # one 2-D store of token t's 224 e8m0 bytes to the swizzled rows of its dests
        sw = (
            dsw[:, None]
            + ((yy // 8) * 256 + (yy % 4) * 64 + ((yy % 8) // 4) * 2)[None, :]
        )
        tl.store(
            scale_ptr + sw,
            tl.where(nzw, exv_all[None, :], 0).to(tl.uint8),
            mask=m8[:, None] & (yy < (N_COLS // 32))[None, :],
        )
    if SPLIT > 1:
        if r != 0:
            return
    # block-tail padding of an expert: written by the CTA that owns its last pair
    my_cnt = tl.gather(cnt, tl.where(m8, my_e, 0), 0)
    my_tail = tl.gather(blocks, tl.where(m8, my_e, 0), 0) * BM - my_cnt
    is_last = m8 & (rank == my_cnt - 1)
    pad_val = (WIDTH << 24) | M
    jj = tl.arange(0, BM)
    pos = (dest + 1)[:, None] + jj[None, :]
    pm = is_last[:, None] & (jj[None, :] < my_tail[:, None])
    tl.store(sorted_ids_ptr + pos, tl.full((W2, BM), 0, tl.int32) + pad_val, mask=pm)
    tl.store(sorted_w_ptr + pos, tl.zeros((W2, BM), tl.float32), mask=pm)
    if t == 0:
        nv = tl.sum(blocks, 0) * BM
        two = tl.arange(0, 2)
        tl.store(nvalid_ptr + two, tl.where(two == 0, nv, M))


# Packed-key selection helpers of _route_k1b. _score_cr is aiter's score with a correctly
# rounded sqrt built from v_sqrt_f32 (checked over all 65536 bf16 logits).
@triton.jit
def _hw_exp2(x):
    return tl.inline_asm_elementwise(
        "v_exp_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _hw_log2(x):
    return tl.inline_asm_elementwise(
        "v_log_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _hw_sqrt(x):
    return tl.inline_asm_elementwise(
        "v_sqrt_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _sqrt_cr(x):
    """correctly rounded sqrt for x >= 0 normal or 0 (LLVM AMDGPU f32 fsqrt fixup without the denorm scaling)."""
    s = _hw_sqrt(x)
    sb = s.to(tl.int32, bitcast=True)
    s_dn = (sb - 1).to(tl.float32, bitcast=True)
    s_up = (sb + 1).to(tl.float32, bitcast=True)
    r_dn = tl.math.fma(-s_dn, s, x)
    r_up = tl.math.fma(-s_up, s, x)
    s = tl.where(r_dn <= 0.0, s_dn, s)
    s = tl.where(r_up > 0.0, s_up, s)
    s = tl.where(x == 0.0, x, s)
    return s


@triton.jit
def _score_cr(lg):
    # aiter compute_score<SQRTSOFTPLUS> clamps +inf to FLT_MAX (rocm_router_gate._score)
    lg = tl.where(lg > 3.4028234663852886e38, 3.4028234663852886e38, lg)
    sp = tl.where(
        lg > 20.0,
        lg,
        _hw_log2(1.0 + _hw_exp2(lg * 1.4426950408889634)) * 0.6931471805599453,
    )
    return _sqrt_cr(sp)


@triton.jit
def _load_key(logits_ptr, stride_lm, bias_ptr, rows, rmask, lane, SLOT: tl.constexpr):
    """int64 key = (order-preserving int32 of the selection value) << 32 | (63 - lane) << 16 | expert id."""
    e = lane + SLOT * 64
    lg = tl.load(
        logits_ptr + rows[:, None] * stride_lm + e[None, :],
        mask=rmask[:, None],
        other=0.0,
    ).to(tl.float32)
    score = _score_cr(lg)
    b = tl.load(bias_ptr + e).to(tl.float32)
    v = score + b[None, :]
    v = tl.maximum(v, float("-inf"))
    v = tl.where(v != v, float("-inf"), v)
    bits = v.to(tl.int32, bitcast=True)
    s = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    low = (63 - lane) * 65536 + e
    return (s.to(tl.int64) << 32) | low[None, :].to(tl.int64)


@triton.jit
def _cas_key(ka, kb):
    # swap iff value(a) < value(b) (strict, value only: identical to sort_network_desc<6>)
    sw = (ka >> 32) < (kb >> 32)
    return tl.where(sw, kb, ka), tl.where(sw, ka, kb)


@triton.jit
def _route_k1b_kernel(
    logits_ptr,
    stride_lm,
    bias_ptr,
    w_ptr,
    ids_ptr,
    ntnp_ptr,
    M,
    rsf,
    shared_scale,
    x_ptr,
    q_ptr,
    s_ptr,
    n_groups,
    n_route_progs,
    HAS_NTNP: tl.constexpr,
    RENORM: tl.constexpr,
    TOPK: tl.constexpr,
    NE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    QG: tl.constexpr,
    NGRP: tl.constexpr,
):
    WIDTH: tl.constexpr = TOPK + 1
    pid = tl.program_id(0)
    if pid < n_route_progs:
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        lane = tl.arange(0, 64)
        rmask = rows < M
        K0 = _load_key(logits_ptr, stride_lm, bias_ptr, rows, rmask, lane, 0)
        K1 = _load_key(logits_ptr, stride_lm, bias_ptr, rows, rmask, lane, 1)
        K2 = _load_key(logits_ptr, stride_lm, bias_ptr, rows, rmask, lane, 2)
        K3 = _load_key(logits_ptr, stride_lm, bias_ptr, rows, rmask, lane, 3)
        K4 = _load_key(logits_ptr, stride_lm, bias_ptr, rows, rmask, lane, 4)
        K5 = _load_key(logits_ptr, stride_lm, bias_ptr, rows, rmask, lane, 5)
        K0, K1 = _cas_key(K0, K1)
        K2, K3 = _cas_key(K2, K3)
        K4, K5 = _cas_key(K4, K5)
        K0, K2 = _cas_key(K0, K2)
        K1, K4 = _cas_key(K1, K4)
        K3, K5 = _cas_key(K3, K5)
        K0, K1 = _cas_key(K0, K1)
        K2, K3 = _cas_key(K2, K3)
        K4, K5 = _cas_key(K4, K5)
        K1, K2 = _cas_key(K1, K2)
        K3, K4 = _cas_key(K3, K4)
        K2, K3 = _cas_key(K2, K3)
        kcol = tl.arange(0, 8)
        out_i = tl.zeros([BLOCK_R, 8], dtype=tl.int32)
        NEG: tl.constexpr = -9223372036854775807
        for k in tl.static_range(TOPK):
            km = tl.max(K0, axis=1)
            ik = (km & 511).to(tl.int32)
            lmin = 63 - ((km >> 16) & 63).to(tl.int32)
            out_i = tl.where(kcol[None, :] == k, ik[:, None], out_i)
            if k + 1 < TOPK:
                win = lane[None, :] == lmin[:, None]
                K0 = tl.where(win, K1, K0)
                if k + 2 < TOPK:
                    K1 = tl.where(win, K2, K1)
                    if k + 3 < TOPK:
                        K2 = tl.where(win, K3, K2)
                        if k + 4 < TOPK:
                            K3 = tl.where(win, K4, K3)
                            if k + 5 < TOPK:
                                K4 = tl.where(win, K5, K4)
                K5 = tl.where(win, NEG, K5)
        smask = rmask[:, None] & (kcol[None, :] < TOPK)
        lgw = tl.load(
            logits_ptr + rows[:, None] * stride_lm + out_i, mask=smask, other=0.0
        ).to(tl.float32)
        sc = _score_cr(lgw)
        sc = tl.where(sc != sc, 0.0, sc)
        sc = tl.where(smask, sc, 0.0)
        s = tl.zeros([BLOCK_R], dtype=tl.float32)
        for k in tl.static_range(TOPK):
            s = s + tl.sum(tl.where(kcol[None, :] == k, sc, 0.0), axis=1)
        if RENORM:
            scale = rsf / tl.maximum(s, 1e-20)
        else:
            scale = tl.zeros([BLOCK_R], dtype=tl.float32) + rsf
        out_w = sc * scale[:, None]
        is_sh = kcol[None, :] == TOPK
        out_w = tl.where(is_sh, shared_scale, out_w)
        out_i = tl.where(is_sh, NE - 1, out_i)
        if HAS_NTNP:
            nt = tl.load(ntnp_ptr)
            pad = (rows >= nt)[:, None]
            out_w = tl.where(pad, 0.0, out_w)
            out_i = tl.where(pad & (kcol[None, :] < TOPK), 0, out_i)
        wm = rmask[:, None] & (kcol[None, :] < WIDTH)
        off = rows[:, None] * WIDTH + kcol[None, :]
        tl.store(w_ptr + off, out_w, mask=wm)
        tl.store(ids_ptr + off, out_i, mask=wm)
    else:
        g = (pid - n_route_progs) * QG + tl.arange(0, QG)
        j = tl.arange(0, 32)
        gmask = g < n_groups
        offs = g.to(tl.int64)[:, None] * 32 + j[None, :]
        xv = tl.load(x_ptr + offs, mask=gmask[:, None], other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(xv), axis=1), 1e-10)
        sf = amax * (1.0 / 448.0)
        bits = sf.to(tl.int32, bitcast=True)
        ex = (bits >> 23) & 0xFF
        ex = tl.where((bits & 0x7FFFFF) != 0, ex + 1, ex)
        qs = ((254 - ex) << 23).to(tl.float32, bitcast=True)
        qv = tl.clamp(xv * qs[:, None], -448.0, 448.0)
        if HAS_NTNP:
            nt = tl.load(ntnp_ptr)
            padg = (g // NGRP) >= nt
            qv = tl.where(padg[:, None], 0.0, qv)
            ex = tl.where(padg, 0, ex)
        tl.store(q_ptr + offs, qv.to(q_ptr.dtype.element_ty), mask=gmask[:, None])
        tl.store(s_ptr + g, ex.to(tl.uint8), mask=gmask)


def _k1b_cfg(M: int) -> Tuple[int, int, int]:
    # (rows per route program, warps, groups per quant program); MI355X, after a read-evict flush
    if M > 3072:
        return 4, 1, 128
    if M > 512:
        return 2, 1, 64
    return 1, 1, 64


def route_quant(
    logits: torch.Tensor,
    bias: Optional[torch.Tensor],
    x: torch.Tensor,
    renormalize: bool,
    routed_scaling_factor: Optional[float],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """K1: (ids [M, 7] i32, weights [M, 7] fp32 with the shared slot id 384 / weight 1.0,
    a1 [M, 7168] fp8, comp [M, 224] u8 e8m0) for bf16 x [M, 7168]."""
    M = logits.shape[0]
    dev = logits.device
    width = TOPK + 1
    ids = torch.empty((M, width), dtype=torch.int32, device=dev)
    w = torch.empty((M, width), dtype=torch.float32, device=dev)
    a1 = torch.empty((M, N_COLS), dtype=torch.float8_e4m3fn, device=dev)
    comp = torch.empty((M, SCALEN_PAD), dtype=torch.uint8, device=dev)
    rsf = float(1.0 if routed_scaling_factor is None else routed_scaling_factor)
    if bias is not None:
        br, nw, qg = _k1b_cfg(M)
        n_route = triton.cdiv(M, br)
        n_groups = M * SCALEN_PAD
        _route_k1b_kernel[(n_route + triton.cdiv(n_groups, qg),)](
            logits, logits.stride(0), bias, w, ids, ids, M, rsf, 1.0,
            x, a1, comp, n_groups, n_route,
            HAS_NTNP=False, RENORM=bool(renormalize), TOPK=TOPK, NE=NUM_EXPERTS,
            BLOCK_R=br, QG=qg, NGRP=SCALEN_PAD, num_warps=nw,
        )  # fmt: skip
        return ids, w, a1, comp
    _route_k1[(M, N_COLS // QCH + 1)](
        logits, logits, x, ids, ids, w, a1, comp,
        logits.stride(0), rsf, 1.0,
        TOPK=TOPK, NUM_SHARED=1, RENORM=bool(renormalize), HAS_BIAS=False,
        HAS_PAD=False, NE=NUM_EXPERTS, N_COLS=N_COLS, QCH=QCH, SCALEN_PAD=SCALEN_PAD,
        num_warps=1,  # MI355X: 1 warp beats 2 / 4 from M 28 to 16384
    )  # fmt: skip
    return ids, w, a1, comp


def sort_routes(
    ids: torch.Tensor,
    w: torch.Tensor,
    comp: torch.Tensor,
    sorted_ids: torch.Tensor,
    sorted_w: torch.Tensor,
    sorted_eid: torch.Tensor,
    nvalid: torch.Tensor,
    a1_scale: torch.Tensor,
    moe_buf: Optional[torch.Tensor],
    block_size: int,
) -> None:
    """K2 into the caller's buffers for M <= K2_MAX_ROWS; moe_buf None: no zeroing."""
    M, width = ids.shape
    numel = M * width
    # MI355X: 3 programs per token up to 64 rows, 2 up to 128, then 1 (the extra programs
    # repeat the histogram); 8 warps where the pair vector is 2048 wide and about half full
    split = 3 if M <= 64 else (2 if M <= 128 else 1)
    _route_k2[(M, split)](
        ids, w, ids, comp,
        sorted_ids, sorted_w, sorted_eid, nvalid, moe_buf if moe_buf is not None else sorted_w, a1_scale,
        M,
        TOPK=TOPK, WIDTH=width, W2=triton.next_power_of_2(width), HAS_PAD=False,
        DEDUP=numel > 256, BM=block_size, P_POW2=triton.next_power_of_2(numel),
        E_POW2=triton.next_power_of_2(NUM_EXPERTS + 1), N_COLS=N_COLS, SCALEN_PAD=SCALEN_PAD,
        ZERO_BUF=moe_buf is not None, ZCH=2048, NE=NUM_EXPERTS, NS=width - TOPK,
        num_warps=8 if 147 <= M <= 256 else 4, SPLIT=split,
    )  # fmt: skip
