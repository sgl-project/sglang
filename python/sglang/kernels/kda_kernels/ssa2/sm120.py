# SPDX-License-Identifier: Apache-2.0
"""SM120 SSA2 preprocessing for packed video QKV. See the parent package for the layout."""

import ctypes
import glob
import os

import torch
import triton
import triton.language as tl

SCALE = tl.constexpr(0.12751743082459868)
_LN2 = tl.constexpr(0.6931471805599453)
_RD = tl.constexpr(0.08838834764831845)


# ------------------------------------------------------------ sampled fit
@triton.jit
def _samp(
    X, S, SO, H: tl.constexpr, STEP: tl.constexpr, NS: tl.constexpr, BS: tl.constexpr
):
    pid = tl.program_id(0)
    g = tl.program_id(1)
    part = g // H
    head = g % H
    s = pid * BS + tl.arange(0, BS)
    msk = s < NS
    d = tl.arange(0, 128)
    src = (((s * STEP) * H + head) * 3 + part) * 128
    val = tl.load(X + src[:, None] + d[None, :], msk[:, None], 0.0)
    tl.store(S + SO + (g * NS + s)[:, None] * 128 + d[None, :], val, msk[:, None])


@triton.jit
def _welford_combine(mean_a, m2_a, weight_a, mean_b, m2_b, weight_b):
    delta = mean_b - mean_a
    weight = weight_a + weight_b
    bfrac = tl.where(weight > 0.0, weight_b / weight, 0.0)
    mean = mean_a + delta * bfrac
    m2 = m2_a + m2_b + delta * delta * weight_a * bfrac
    return mean, m2, weight


@triton.jit
def _welford_update(mean, m2, weight, value, valid):
    new_weight = weight + 1.0
    delta = value - mean
    new_mean = mean + delta / new_weight
    new_delta = value - new_mean
    new_m2 = m2 + delta * new_delta
    return (
        tl.where(valid, new_mean, mean),
        tl.where(valid, new_m2, m2),
        tl.where(valid, new_weight, weight),
    )


@triton.jit
def _stats_welford(Fb, F, PO, MO, VO, NR: tl.constexpr, NT: tl.constexpr):
    out = tl.program_id(0)
    lane = tl.arange(0, 32)
    mean0 = tl.zeros((32,), tl.float32)
    mean1 = tl.zeros((32,), tl.float32)
    mean2 = tl.zeros((32,), tl.float32)
    mean3 = tl.zeros((32,), tl.float32)
    m20 = tl.zeros((32,), tl.float32)
    m21 = tl.zeros((32,), tl.float32)
    m22 = tl.zeros((32,), tl.float32)
    m23 = tl.zeros((32,), tl.float32)
    weight0 = tl.zeros((32,), tl.float32)
    weight1 = tl.zeros((32,), tl.float32)
    weight2 = tl.zeros((32,), tl.float32)
    weight3 = tl.zeros((32,), tl.float32)
    # Reproduce Reduce.cuh's input-vectorized alignment for every output row.
    shift = (out * NR) & 3
    head_valid = (shift > 0) & (lane >= shift) & (lane < 4)
    head_pos = lane - shift
    head = tl.load(Fb + 2 * PO + out * NR + head_pos, head_valid, 0.0)
    mean0, m20, weight0 = _welford_update(mean0, m20, weight0, head, head_valid)
    aligned = tl.where(shift > 0, 4 - shift, 0)
    end = NR - aligned
    vectors = end >> 2
    for tile in tl.static_range(NT):
        vec = tile * 32 + lane
        pos = aligned + vec * 4
        valid0 = vec < vectors
        valid1 = valid0
        valid2 = valid0
        valid3 = valid0
        base = Fb + 2 * PO + out * NR + pos
        x0 = tl.load(base, valid0, 0.0)
        x1 = tl.load(base + 1, valid1, 0.0)
        x2 = tl.load(base + 2, valid2, 0.0)
        x3 = tl.load(base + 3, valid3, 0.0)
        mean0, m20, weight0 = _welford_update(mean0, m20, weight0, x0, valid0)
        mean1, m21, weight1 = _welford_update(mean1, m21, weight1, x1, valid1)
        mean2, m22, weight2 = _welford_update(mean2, m22, weight2, x2, valid2)
        mean3, m23, weight3 = _welford_update(mean3, m23, weight3, x3, valid3)
    tail_valid = lane < (end & 3)
    tail_pos = aligned + (vectors << 2) + lane
    tail = tl.load(Fb + 2 * PO + out * NR + tail_pos, tail_valid, 0.0)
    mean0, m20, weight0 = _welford_update(mean0, m20, weight0, tail, tail_valid)
    mean, m2, weight = _welford_combine(mean0, m20, weight0, mean1, m21, weight1)
    mean, m2, weight = _welford_combine(mean, m2, weight, mean2, m22, weight2)
    mean, m2, weight = _welford_combine(mean, m2, weight, mean3, m23, weight3)
    mean, m2, weight = tl.reduce((mean, m2, weight), 0, _welford_combine)
    tl.store(F + MO + out, mean)
    tl.store(F + VO + out, tl.rsqrt(tl.maximum(m2 / weight, 1.0e-8)))


# ------------------------------------------------- projection, code and sort


@triton.jit
def _project_stats(
    X,
    Axes,
    Fb,
    PSO,
    NR: tl.constexpr,
    STEP: tl.constexpr,
    H: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    g = tl.program_id(1)
    part = g // H
    head = g % H
    s = pid * B + tl.arange(0, B)
    tok = s * STEP
    d = tl.arange(0, 128)
    e = tl.arange(0, 16)
    a = tl.load(Axes + (g * 128 + d[:, None]) * 8 + e[None, :], e[None, :] < 8, 0.0)
    c = tl.load(
        X + ((tok[:, None] * H + head) * 3 + part) * 128 + d[None, :],
        s[:, None] < NR,
        0.0,
    )
    p = tl.dot(c, a).to(tl.bfloat16)
    tl.store(
        Fb + 2 * PSO + (g * 8 + e[None, :]) * NR + s[:, None],
        p,
        (s[:, None] < NR) & (e[None, :] < 8),
    )


@triton.jit
def _codes(
    X,
    a,
    PROJ,
    mean,
    rsd,
    start,
    off,
    d,
    e,
    N,
    H,
    head,
    part,
    PRE: tl.constexpr,
    FULL: tl.constexpr,
):
    tok = start + off
    if FULL:
        valid = tl.full(tok.shape, True, tl.int1)
    else:
        valid = tok < N
    if PRE:
        p = tl.load(
            PROJ + ((part * H + head) * N + tok[:, None]) * 8 + e[None, :],
            valid[:, None] & (e[None, :] < 8),
            0.0,
        ).to(tl.float32)
    else:
        c = tl.load(
            X + ((tok[:, None] * H + head) * 3 + part) * 128 + d[None, :],
            valid[:, None],
            0.0,
        )
        p = tl.dot(c, a).to(tl.bfloat16).to(tl.float32)
    z = (p - mean[None, :]) * rsd[None, :]
    dig = tl.minimum(tl.maximum(z * (8.0 / 6.0) + 4.0, 0.0), 7.0).to(tl.int32)
    dig = tl.where(e[None, :] < 8, dig, 0)
    bits = (dig & 1) | ((dig & 2) << 7) | ((dig & 4) << 14)
    lane = tl.where(e < 8, 7 - e, 0)
    code = tl.sum(bits << lane[None, :], axis=1)
    return tl.where(valid, code, 16777216)


@triton.jit
def _merge_binary(tmp, u0, u1, base, LOAD: tl.constexpr):
    """Exact stable merge ranks for two sorted 256-element code halves."""
    i = tl.arange(0, 256)
    tl.store(tmp + i, u0.to(tl.int32, bitcast=True))
    tl.store(tmp + 256 + i, u1.to(tl.int32, bitcast=True))
    tl.debug_barrier()
    lc = (u0 >> 8).to(tl.int32)
    rc = (u1 >> 8).to(tl.int32)
    lo0 = tl.zeros((256,), tl.int32)
    hi0 = tl.full((256,), 256, tl.int32)
    lo1 = tl.zeros((256,), tl.int32)
    hi1 = tl.full((256,), 256, tl.int32)
    for _ in tl.static_range(9):
        m0 = (lo0 + hi0) >> 1
        pr = (tl.load(tmp + 256 + m0, m0 < 256, 0).to(tl.uint32, bitcast=True) >> 8).to(
            tl.int32
        )
        take0 = (m0 < 256) & (pr < lc)
        lo0 = tl.where(take0, m0 + 1, lo0)
        hi0 = tl.where(take0, hi0, m0)
        m1 = (lo1 + hi1) >> 1
        pl = (tl.load(tmp + m1, m1 < 256, 0).to(tl.uint32, bitcast=True) >> 8).to(
            tl.int32
        )
        take1 = (m1 < 256) & (pl <= rc)
        lo1 = tl.where(take1, m1 + 1, lo1)
        hi1 = tl.where(take1, hi1, m1)
    dst0 = i + lo0
    dst1 = i + lo1
    src0 = base + (u0 & 255).to(tl.int32)
    src1 = base + 256 + (u1 & 255).to(tl.int32)
    tl.debug_barrier()
    tl.store(tmp + dst0, src0)
    tl.store(tmp + dst1, src1)
    tl.debug_barrier()
    if LOAD:
        return tl.load(tmp + tl.arange(0, 512))
    else:
        return tl.zeros((512,), tl.int32)


@triton.jit
def _merge_indicator(n_dims: tl.constexpr, j: tl.constexpr):
    ar = tl.arange(0, 2)
    return tl.reshape(ar, [1] * (n_dims - j - 1) + [2] + [1] * j)


@triton.jit
def _merge_compare_swap(x, i: tl.constexpr):
    n_dims: tl.constexpr = 9
    peer = x ^ tl.xor_sum(x, n_dims - 1 - i, True)
    is_right = _merge_indicator(n_dims, i)
    return tl.where((x > peer) != is_right, peer, x)


@triton.jit
def _merge_sorted_halves(pair):
    h = tl.reshape(pair, [2] * 9)
    for r in tl.static_range(9):
        h = _merge_compare_swap(h, 8 - r)
    return tl.reshape(h, (512,))


@triton.jit
def _pcode(
    X,
    Fb,
    AO,
    MEANP,
    VARP,
    PROJ,
    OQ,
    OK,
    Fi,
    MERGEO,
    N: tl.constexpr,
    H: tl.constexpr,
    NW: tl.constexpr,
    BINARY: tl.constexpr,
    PARTIAL: tl.constexpr,
    W: tl.constexpr,
    PRE: tl.constexpr,
):
    """Fused projection, 3-bit Morton code and stable in-window sort."""
    g = tl.program_id(0)
    pid = tl.program_id(1)
    part = g // H
    head = g - part * H
    hw: tl.constexpr = W // 2
    ch: tl.constexpr = W // 4
    off = tl.arange(0, ch)
    d = tl.arange(0, 128)
    e = tl.arange(0, 16)
    a = tl.load(Fb + AO + g * 1024 + d[:, None] * 8 + e[None, :], e[None, :] < 8, 0.0)
    mean = tl.load(MEANP + g * 8 + e, e < 8, 0.0)
    if PRE:
        rsd = tl.rsqrt(tl.maximum(tl.load(VARP + g * 8 + e, e < 8, 1.0), 1.0e-8))
    else:
        rsd = tl.load(VARP + g * 8 + e, e < 8, 1.0)
    base = pid * W
    k0 = _cat2(
        _codes(
            X, a, PROJ, mean, rsd, base, off, d, e, N, H, head, part, PRE, not PARTIAL
        ),
        _codes(
            X,
            a,
            PROJ,
            mean,
            rsd,
            base + ch,
            off,
            d,
            e,
            N,
            H,
            head,
            part,
            PRE,
            not PARTIAL,
        ),
        ch,
    )
    k1 = _cat2(
        _codes(
            X,
            a,
            PROJ,
            mean,
            rsd,
            base + 2 * ch,
            off,
            d,
            e,
            N,
            H,
            head,
            part,
            PRE,
            not PARTIAL,
        ),
        _codes(
            X,
            a,
            PROJ,
            mean,
            rsd,
            base + 3 * ch,
            off,
            d,
            e,
            N,
            H,
            head,
            part,
            PRE,
            not PARTIAL,
        ),
        ch,
    )
    # Sort packed uint32 keys inside each half, then perform only the final
    # nine bitonic merge rounds on the full int64 stable keys.
    hoff = tl.arange(0, hw)
    sign = tl.full((hw,), 0x80000000, tl.uint32)
    if PARTIAL:
        c0 = tl.minimum(k0, 0xFFFFFF).to(tl.uint32)
        c1 = tl.minimum(k1, 0xFFFFFF).to(tl.uint32)
    else:
        c0 = k0.to(tl.uint32)
        c1 = k1.to(tl.uint32)
    u0 = (c0 << 8) | hoff.to(tl.uint32)
    u1 = (c1 << 8) | hoff.to(tl.uint32)
    s0 = (u0 ^ sign).to(tl.int32, bitcast=True)
    s1 = (u1 ^ sign).to(tl.int32, bitcast=True)
    halves = tl.trans(tl.join(s0, s1))
    halves = tl.sort(halves, dim=1)
    s0, s1 = tl.split(tl.trans(halves))
    u0 = s0.to(tl.uint32, bitcast=True) ^ sign
    u1 = s1.to(tl.uint32, bitcast=True) ^ sign
    if BINARY:
        order = tl.where(part == 0, OQ, OK) + head * N + base
        if PARTIAL:
            full = base + W <= N
            scratch = Fi + MERGEO + g * W
            tmp = tl.where(full, order, scratch)
            target = _merge_binary(tmp, u0, u1, base, True)
            pos = tl.arange(0, W)
            tok = pid * W + pos
            tl.store(order + pos, target, (~full) & (tok < N))
        else:
            _merge_binary(order, u0, u1, base, False)
    else:
        p0 = (u0 >> 8).to(tl.int64) * W + (u0 & 255).to(tl.int64)
        p1 = (u1 >> 8).to(tl.int64) * W + (u1 & 255).to(tl.int64) + hw
        pair = tl.reshape(tl.trans(tl.join(p0, tl.flip(p1, 0))), (W,))
        target = _merge_sorted_halves(pair)
        pos = tl.arange(0, W)
        tok = pid * W + pos
        value = pid * W + (target & (W - 1)).to(tl.int32)
        if PARTIAL:
            tl.store(OQ + head * N + tok, value, (tok < N) & (part == 0))
            tl.store(OK + head * N + tok, value, (tok < N) & (part == 1))
        else:
            tl.store(OQ + head * N + tok, value, part == 0)
            tl.store(OK + head * N + tok, value, part == 1)


@triton.jit
def _cat2(a, b, L: tl.constexpr):
    return tl.reshape(tl.trans(tl.join(a, b)), (2 * L,))


@triton.jit
def _pcode_reorder(
    X,
    Fb,
    AO,
    MEANP,
    VARP,
    PROJ,
    OQ,
    OK,
    SQ,
    SK,
    SV,
    Route,
    QPO,
    KMO,
    INV,
    K64O,
    V64O,
    RESO,
    Fi,
    MERGEO,
    N: tl.constexpr,
    H: tl.constexpr,
    C: tl.constexpr,
    NB: tl.constexpr,
    PF: tl.constexpr,
    COUNT: tl.constexpr,
    W: tl.constexpr,
    NCH: tl.constexpr,
    LF: tl.constexpr,
    PRE: tl.constexpr,
    FULL: tl.constexpr,
    SPLIT: tl.constexpr,
    PART: tl.constexpr,
    CENTER_GROUP: tl.constexpr,
):
    """Project/sort a window and consume its sorted leaves in one CTA."""
    pid = tl.program_id(1)
    if SPLIT:
        head = tl.program_id(0)
        part = PART
        g = PART * H + head
    else:
        g = tl.program_id(0)
        part = g // H
        head = g - part * H
    ch: tl.constexpr = W // NCH
    off = tl.arange(0, ch)
    d = tl.arange(0, 128)
    e = tl.arange(0, 16)
    a = tl.load(Fb + AO + g * 1024 + d[:, None] * 8 + e[None, :], e[None, :] < 8, 0.0)
    mean = tl.load(MEANP + g * 8 + e, e < 8, 0.0)
    if PRE:
        rsd = tl.rsqrt(tl.maximum(tl.load(VARP + g * 8 + e, e < 8, 1.0), 1.0e-8))
    else:
        rsd = tl.load(VARP + g * 8 + e, e < 8, 1.0)
    base = pid * W
    k0 = _cat2(
        _codes(X, a, PROJ, mean, rsd, base, off, d, e, N, H, head, part, PRE, FULL),
        _codes(
            X, a, PROJ, mean, rsd, base + ch, off, d, e, N, H, head, part, PRE, FULL
        ),
        ch,
    )
    k1 = _cat2(
        _codes(
            X, a, PROJ, mean, rsd, base + 2 * ch, off, d, e, N, H, head, part, PRE, FULL
        ),
        _codes(
            X, a, PROJ, mean, rsd, base + 3 * ch, off, d, e, N, H, head, part, PRE, FULL
        ),
        ch,
    )
    # Sort packed 24-bit Morton code + 8-bit local offset inside each half,
    # then merge the two sorted halves with the exact stable int64 network.
    hw: tl.constexpr = W // 2
    hoff = tl.arange(0, hw)
    sign = tl.full((hw,), 0x80000000, tl.uint32)
    if FULL:
        c0 = k0.to(tl.uint32)
        c1 = k1.to(tl.uint32)
    else:
        c0 = tl.minimum(k0, 0xFFFFFF).to(tl.uint32)
        c1 = tl.minimum(k1, 0xFFFFFF).to(tl.uint32)
    u0 = (c0 << 8) | hoff.to(tl.uint32)
    u1 = (c1 << 8) | hoff.to(tl.uint32)
    s0 = (u0 ^ sign).to(tl.int32, bitcast=True)
    s1 = (u1 ^ sign).to(tl.int32, bitcast=True)
    halves = tl.trans(tl.join(s0, s1))
    halves = tl.sort(halves, dim=1)
    s0, s1 = tl.split(tl.trans(halves))
    u0 = s0.to(tl.uint32, bitcast=True) ^ sign
    u1 = s1.to(tl.uint32, bitcast=True) ^ sign
    # Full windows merge in their public order row.  The final partial window
    # uses a private 512-int row, avoiding the wider int64 merge network while
    # only copying its live prefix back to the output.
    order = tl.where(part == 0, OQ, OK) + head * N + base
    if FULL:
        sorted_tok = _merge_binary(order, u0, u1, base, True)
    else:
        full = base + W <= N
        scratch = Fi + MERGEO + g * W
        tmp = tl.where(full, order, scratch)
        sorted_tok = _merge_binary(tmp, u0, u1, base, True)
        wpos = tl.arange(0, W)
        abspos = base + wpos
        tl.store(order + wpos, sorted_tok, (~full) & (abspos < N))

    nl: tl.constexpr = W // (64 * LF)
    order8 = tl.reshape(sorted_tok, (nl, 64 * LF))
    leaf_ids = tl.arange(0, nl)
    i = tl.arange(0, 64 * LF)
    lane = tl.arange(0, 4 * LF)
    for leaf in range(nl):
        block = pid * (8 // LF) + leaf
        bl = block * LF + tl.arange(0, LF)
        if FULL:
            valid_block = tl.full(bl.shape, True, tl.int1)
        else:
            valid_block = bl < NB
        tok = tl.sum(tl.where(leaf_ids[:, None] == leaf, order8, 0), axis=0)
        spos = block * 64 * LF + i
        if FULL:
            valid = tl.full(spos.shape, True, tl.int1)
        else:
            valid = (spos < N) & (spos < NB * 64)
        outrow = head * N + spos
        out = outrow[:, None] * 128 + d[None, :]
        src = ((tok * H + head) * 3)[:, None] * 128 + d[None, :]
        if part == 0:
            q = tl.load(X + src, valid[:, None], 0.0).to(tl.float32)
            tl.store(SQ + out, q, valid[:, None])
            q4 = tl.reshape(q, (4 * LF, 16, 128))
            qm16 = tl.sum(q4, axis=1) * 0.0625
            if FULL:
                route_valid = tl.full((4 * LF, 1), True, tl.int1)
            else:
                route_valid = (block * 4 * LF + lane[:, None]) < C
            tl.store(
                Route
                + QPO
                + (head * C + block * 4 * LF + lane[:, None]) * 128
                + d[None, :],
                qm16 * SCALE,
                route_valid,
            )
        else:
            k = tl.load(X + src + 128, valid[:, None], 0.0).to(tl.float32)
            v = tl.load(X + src + 256, valid[:, None], 0.0).to(tl.float32)
            tl.store(SK + out, k, valid[:, None])
            tl.store(SV + out, v, valid[:, None])
            tl.store(INV + head * NB * 64 + tok, block * LF + (i // 64), valid)
            k4 = tl.reshape(k, (4 * LF, 16, 128))
            km16 = tl.sum(k4, axis=1) * 0.0625
            if FULL:
                route_valid = tl.full((4 * LF, 1), True, tl.int1)
            else:
                route_valid = (block * 4 * LF + lane[:, None]) < C
            tl.store(
                Route
                + KMO
                + (head * C + block * 4 * LF + lane[:, None]) * 128
                + d[None, :],
                km16,
                route_valid,
            )
            k64 = tl.reshape(k, (LF, 64, 128))
            v64 = tl.reshape(v, (LF, 64, 128))
            km = tl.sum(k64, axis=1) * (1.0 / 64.0)
            vm = tl.sum(v64, axis=1) * (1.0 / 64.0)
            if CENTER_GROUP == 2:
                pair = bl[:, None] >> 1
                lane2 = bl[:, None] & 1
                center = head * NB * 256 + pair * 512 + lane2 * 128 + d[None, :]
                vcenter = center + 256
                if NB & 1:
                    last = bl[:, None] == NB - 1
                    tail_center = head * NB * 256 + (NB - 1) * 256 + d[None, :]
                    center = tl.where(last, tail_center, center)
                    vcenter = tl.where(last, tail_center + 128, vcenter)
                tl.store(Fb + K64O + center, km, valid_block[:, None])
                tl.store(Fb + K64O + vcenter, vm, valid_block[:, None])
            else:
                tl.store(
                    Fb + K64O + (head * NB + bl[:, None]) * 128 + d[None, :],
                    km,
                    valid_block[:, None],
                )
                tl.store(
                    Fb + V64O + (head * NB + bl[:, None]) * 128 + d[None, :],
                    vm,
                    valid_block[:, None],
                )
            kmf = tl.reshape(
                tl.broadcast_to(km[:, None, :], (LF, 64, 128)), (64 * LF, 128)
            )
            vmf = tl.reshape(
                tl.broadcast_to(vm[:, None, :], (LF, 64, 128)), (64 * LF, 128)
            )
            orig = tok // 16
            rg = orig // 16
            s = rg * 16
            rot = (5 * (s // PF) + 3 * ((s % PF) // 16) + 7 * head) % 16
            side = rot // 8
            chosen = s + (side * 8 + (rot + 3 * side) % 8) % tl.minimum(16, C - s)
            use = valid & (orig == chosen)
            dst = ((head * COUNT + rg) * 16 + tok % 16)[:, None] * 256
            dst += d[None, :]
            tl.store(Route + RESO + dst, k - kmf, mask=use[:, None])
            tl.store(Route + RESO + dst + 128, v - vmf, mask=use[:, None])


# ------------------------------------------- gather, pooling and residuals
@triton.jit
def _reorder_kv64(
    X,
    OQ,
    OK,
    SQ,
    SK,
    SV,
    Route,
    QPO,
    KMO,
    INV,
    Fb,
    K64O,
    V64O,
    RESO,
    H: tl.constexpr,
    C: tl.constexpr,
    NB: tl.constexpr,
    PF: tl.constexpr,
    COUNT: tl.constexpr,
    CENTER_GROUP: tl.constexpr,
):
    row = tl.program_id(0)
    h = row // NB
    block = row - h * NB
    d = tl.arange(0, 128)
    i = tl.arange(0, 64)
    lane = tl.arange(0, 4)
    outrow = (h * NB + block) * 64 + i
    out = outrow[:, None] * 128 + d[None, :]
    qtok = tl.load(OQ + outrow).to(tl.int32)
    qpos = ((qtok * H + h) * 3)[:, None] * 128 + d[None, :]
    q = tl.load(X + qpos).to(tl.float32)
    tl.store(SQ + out, q)
    q4 = tl.reshape(q, (4, 16, 128))
    qm16 = tl.sum(q4, axis=1) * 0.0625
    tl.store(
        Route + QPO + (h * C + block * 4 + lane[:, None]) * 128 + d[None, :],
        qm16 * SCALE,
    )

    tok = tl.load(OK + outrow).to(tl.int32)
    orig = tok // 16
    pos = ((tok * H + h) * 3)[:, None] * 128 + d[None, :]
    k = tl.load(X + pos + 128).to(tl.float32)
    v = tl.load(X + pos + 256).to(tl.float32)
    tl.store(SK + out, k)
    tl.store(SV + out, v)
    tl.store(INV + h * NB * 64 + tok, block)

    k4 = tl.reshape(k, (4, 16, 128))
    km16 = tl.sum(k4, axis=1) * 0.0625
    tl.store(Route + KMO + (h * C + block * 4 + lane[:, None]) * 128 + d[None, :], km16)
    km = tl.sum(k, axis=0) * (1.0 / 64.0)
    vm = tl.sum(v, axis=0) * (1.0 / 64.0)
    if CENTER_GROUP == 2:
        pair = block >> 1
        lane2 = block & 1
        center = h * NB * 256 + pair * 512 + lane2 * 128 + d
        vcenter = center + 256
        if NB & 1:
            last = block == NB - 1
            tail_center = h * NB * 256 + (NB - 1) * 256 + d
            center = tl.where(last, tail_center, center)
            vcenter = tl.where(last, tail_center + 128, vcenter)
        tl.store(Fb + K64O + center, km)
        tl.store(Fb + K64O + vcenter, vm)
    else:
        tl.store(Fb + K64O + row * 128 + d, km)
        tl.store(Fb + V64O + row * 128 + d, vm)

    g = orig // 16
    s = g * 16
    rot = (5 * (s // PF) + 3 * ((s % PF) // 16) + 7 * h) % 16
    side = rot // 8
    chosen = s + (side * 8 + (rot + 3 * side) % 8) % tl.minimum(16, C - s)
    use = orig == chosen
    dst = ((h * COUNT + g) * 16 + tok % 16)[:, None] * 256 + d[None, :]
    tl.store(Route + RESO + dst, k - km[None, :], mask=use[:, None])
    tl.store(Route + RESO + dst + 128, v - vm[None, :], mask=use[:, None])


# ------------------------------------------------- sampled residual moments
@triton.jit
def _covp(
    Fb,
    RESO,
    F,
    CPO,
    Out,
    COVO,
    ROWS,
    PER,
    NORM,
    H: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    FINAL: tl.constexpr,
):
    """Split-k sampled residual second moments, kk | kv in one pass."""
    hh = tl.program_id(0)
    tile = tl.program_id(1)
    ks = tl.program_id(2)
    nn: tl.constexpr = 256 // BN
    mt = tile // nn
    nt = tile - mt * nn
    i = mt * BM + tl.arange(0, BM)
    j = nt * BN + tl.arange(0, BN)
    base = Fb + RESO + hh * ROWS * 256
    start = ks * PER
    acc = tl.zeros((BM, BN), tl.float32)
    for r0 in range(start, start + PER, BK):
        rr = r0 + tl.arange(0, BK)
        ok = rr < ROWS
        a = tl.load(base + rr[:, None] * 256 + i[None, :], ok[:, None], 0.0)
        b = tl.load(base + rr[:, None] * 256 + j[None, :], ok[:, None], 0.0)
        acc = tl.dot(tl.trans(a), b, acc)
    if FINAL:
        tl.store(
            Out + COVO + (hh * 128 + i[:, None]) * 256 + j[None, :],
            (acc.to(tl.bfloat16).to(tl.float32) * NORM).to(tl.bfloat16),
        )
    else:
        tl.store(F + CPO + ((ks * H + hh) * 128 + i[:, None]) * 256 + j[None, :], acc)


@triton.jit
def _covnorm(Cov, N, NORM, B: tl.constexpr):
    """Apply the shared residual-covariance normalization once in BF16."""
    o = tl.program_id(0) * B + tl.arange(0, B)
    valid = o < N
    x = tl.load(Cov + o, valid, 0.0).to(tl.float32)
    tl.store(Cov + o, (x * NORM).to(tl.bfloat16), valid)


# ------------------------------------------------ pooled routing and select
@triton.jit
def _scoresk(Fb, QPO, KMO, F, SCO, C, CB, BM: tl.constexpr, BN: tl.constexpr):
    """Pooled 4x4 LSE scores with even and odd K panels."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    h = tl.program_id(2)
    half = tl.arange(0, BN // 2)
    d = tl.arange(0, 128)
    oe = pn * BN + 2 * half
    oo = oe + 1
    bte = tl.trans(
        tl.load(
            Fb + KMO + (h * C + oe[:, None]) * 128 + d[None, :], oe[:, None] < C, 0.0
        )
    )
    bto = tl.trans(
        tl.load(
            Fb + KMO + (h * C + oo[:, None]) * 128 + d[None, :], oo[:, None] < C, 0.0
        )
    )
    s_0 = tl.zeros((BM // 4, BN // 4), tl.float32)
    s_1 = s_0
    s_2 = s_0
    s_3 = s_0
    for i in tl.static_range(4):
        om = pm * BM + i + 4 * tl.arange(0, BM // 4)
        a = tl.load(
            Fb + QPO + (h * C + om[:, None]) * 128 + d[None, :], om[:, None] < C, 0.0
        )
        c0, c2 = tl.split(tl.reshape(tl.dot(a, bte), (BM // 4, BN // 4, 2)))
        c1, c3 = tl.split(tl.reshape(tl.dot(a, bto), (BM // 4, BN // 4, 2)))
        m1 = tl.maximum(tl.maximum(c0, c1), tl.maximum(c2, c3))
        s1 = m1 + tl.log2(
            (tl.exp2(c0 - m1) + tl.exp2(c2 - m1))
            + (tl.exp2(c1 - m1) + tl.exp2(c3 - m1))
        )
        if i == 0:
            s_0 = s1
        elif i == 1:
            s_1 = s1
        elif i == 2:
            s_2 = s1
        else:
            s_3 = s1
    m2 = tl.maximum(tl.maximum(s_0, s_1), tl.maximum(s_2, s_3))
    fs = ((tl.exp2(s_0 - m2) + tl.exp2(s_1 - m2)) + tl.exp2(s_2 - m2)) + tl.exp2(
        s_3 - m2
    )
    out = (m2 + tl.log2(fs)) * _LN2
    rm = pm * (BM // 4) + tl.arange(0, BM // 4)
    rn = pn * (BN // 4) + tl.arange(0, BN // 4)
    tl.store(
        F + SCO + (h * CB + rm[:, None]) * CB + rn[None, :],
        out,
        (rm[:, None] < CB) & (rn[None, :] < CB),
    )


@triton.jit
def _scoresk64(Fb, QPO, KMO, F, SCO, C, CB, BM: tl.constexpr, BN: tl.constexpr):
    """Lower-footprint pooled 4x4 LSE scores for small block grids."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    h = tl.program_id(2)
    on = pn * BN + tl.arange(0, BN)
    d = tl.arange(0, 128)
    b = tl.load(
        Fb + KMO + (h * C + on[:, None]) * 128 + d[None, :], on[:, None] < C, 0.0
    )
    bt = tl.trans(b)
    s_0 = tl.zeros((BM // 4, BN // 4), tl.float32)
    s_1 = s_0
    s_2 = s_0
    s_3 = s_0
    for i in tl.static_range(4):
        om = pm * BM + i + 4 * tl.arange(0, BM // 4)
        a = tl.load(
            Fb + QPO + (h * C + om[:, None]) * 128 + d[None, :], om[:, None] < C, 0.0
        )
        z = tl.dot(a, bt)
        z4 = tl.reshape(z, (BM // 4, BN // 4, 2, 2))
        q0, q1 = tl.split(z4)
        c0, c2 = tl.split(q0)
        c1, c3 = tl.split(q1)
        m1 = tl.maximum(tl.maximum(c0, c1), tl.maximum(c2, c3))
        s1 = m1 + tl.log2(
            (tl.exp2(c0 - m1) + tl.exp2(c2 - m1))
            + (tl.exp2(c1 - m1) + tl.exp2(c3 - m1))
        )
        if i == 0:
            s_0 = s1
        elif i == 1:
            s_1 = s1
        elif i == 2:
            s_2 = s1
        else:
            s_3 = s1
    m2 = tl.maximum(tl.maximum(s_0, s_1), tl.maximum(s_2, s_3))
    fs = ((tl.exp2(s_0 - m2) + tl.exp2(s_1 - m2)) + tl.exp2(s_2 - m2)) + tl.exp2(
        s_3 - m2
    )
    out = (m2 + tl.log2(fs)) * _LN2
    rm = pm * (BM // 4) + tl.arange(0, BM // 4)
    rn = pn * (BN // 4) + tl.arange(0, BN // 4)
    tl.store(
        F + SCO + (h * CB + rm[:, None]) * CB + rn[None, :],
        out,
        (rm[:, None] < CB) & (rn[None, :] < CB),
    )


@triton.jit(do_not_specialize=["Keep"])
def _select(
    F,
    SCO,
    Fi,
    Ids,
    OQ,
    Inv,
    Cov,
    Keep,
    C,
    CB,
    PF: tl.constexpr,
    NORM,
    BLOCK: tl.constexpr,
    COMPACT: tl.constexpr,
    SHORT: tl.constexpr,
    COVNORM: tl.constexpr,
    CENTER_GROUP: tl.constexpr,
    NIB: tl.constexpr = 8,
):
    blk = tl.program_id(0)
    h = tl.program_id(1)
    idx = tl.arange(0, BLOCK)
    valid = idx < CB
    if PF == 0:
        s = tl.load(F + SCO + (h * CB + blk) * CB + idx, valid, -float("inf"))
    elif BLOCK <= 256:
        s = tl.load(F + SCO + (h * CB + blk) * CB + idx, valid, -float("inf"))
        prot = tl.zeros((BLOCK,), tl.int1)
        for jj in tl.static_range(12):
            cell = tl.load(OQ + h * C * 16 + blk * 64 + (jj & 3) * 16 + 8).to(tl.int32)
            tgt = cell + (jj // 4 - 1) * PF * 16
            ok = (tgt >= 0) & (tgt < C * 16)
            col = tl.load(Inv + h * C * 16 + tgt, ok, -1).to(tl.int32)
            prot |= (idx == col) & ok
        s = tl.where(prot, float("inf"), s)
    else:
        j = tl.arange(0, 16)
        cell = tl.load(OQ + h * C * 16 + blk * 64 + (j & 3) * 16 + 8, j < 12, 0).to(
            tl.int32
        )
        tgt = cell + (j // 4 - 1) * PF * 16
        protected = (j < 12) & (tgt >= 0) & (tgt < C * 16)
        col = tl.load(Inv + h * C * 16 + tgt, protected, 0).to(tl.int32)
        tl.store(F + SCO + (h * CB + blk) * CB + col, float("inf"), protected)
        tl.debug_barrier()
        s = tl.load(F + SCO + (h * CB + blk) * CB + idx, valid, -float("inf"))
    bits = s.to(tl.int32, bitcast=True)
    key = (bits ^ ((bits >> 31) & 0x7FFFFFFF)) ^ (-2147483648)
    ukey = key.to(tl.uint32, bitcast=True)
    ukey = tl.where(valid, ukey, 0)
    prefix = tl.zeros((), tl.uint32)
    active = valid
    rem = Keep
    if NIB == 4:
        bins = tl.arange(0, 16)
        for shift in tl.static_range(28, -1, -4):
            digit = ((ukey >> shift) & 15).to(tl.int32)
            vals = tl.where(active, digit, 0)
            hist = tl.histogram(vals, 16)
            cumulative = tl.cumsum(hist, axis=0)
            above = BLOCK - cumulative
            pick = (above < rem) & (above + hist >= rem)
            chosen = tl.sum(tl.where(pick, bins, 0), axis=0)
            skipped = tl.sum(tl.where(pick, above, 0), axis=0)
            rem -= skipped
            active &= digit == chosen
            prefix |= chosen.to(tl.uint32) << shift
    else:
        bins = tl.arange(0, 256)
        for shift in tl.static_range(24, -1, -8):
            digit = ((ukey >> shift) & 255).to(tl.int32)
            vals = tl.where(active, digit, 0)
            hist = tl.histogram(vals, 256)
            cumulative = tl.cumsum(hist, axis=0)
            above = BLOCK - cumulative
            pick = (above < rem) & (above + hist >= rem)
            chosen = tl.sum(tl.where(pick, bins, 0), axis=0)
            skipped = tl.sum(tl.where(pick, above, 0), axis=0)
            rem -= skipped
            active &= digit == chosen
            prefix |= chosen.to(tl.uint32) << shift
    gt = (ukey > prefix) & valid
    eq = (ukey == prefix) & valid
    ngt = tl.sum(tl.where(gt, 1, 0))
    rank = tl.cumsum(tl.where(eq, 1, 0), 0) - tl.where(eq, 1, 0)
    sel = gt | (eq & (rank < Keep - ngt))
    seli = tl.where(sel, 1, 0)
    pos = tl.cumsum(seli, 0) - seli
    tl.store(Ids + (h * CB + blk) * Keep + pos, idx, sel)
    if COMPACT:
        miss = valid & ~sel
        mpos = idx - pos
        if CENTER_GROUP == 2:
            midx = (idx >> 1) * 4 + (idx & 1)
        else:
            midx = idx
        if SHORT:
            F16 = Fi.to(tl.pointer_type(tl.int16))
            tl.store(
                F16 + 2 * SCO + (h * CB + blk) * (2 * CB) + mpos,
                midx.to(tl.int16),
                miss,
            )
        else:
            tl.store(Fi + SCO + (h * CB + blk) * CB + mpos, midx, miss)
    elif BLOCK < 64:
        bit = idx & 31
        packed0 = tl.sum(tl.where(idx < 32, seli << bit, 0), axis=0)
        packed1 = tl.sum(tl.where(idx >= 32, seli << bit, 0), axis=0)
        base = SCO + (h * CB + blk) * CB
        tl.store(Fi + base, packed0)
        tl.store(Fi + base + 1, packed1)
    else:
        nw: tl.constexpr = BLOCK // 32
        word = tl.arange(0, nw)
        packed = tl.sum(tl.reshape(seli << (idx % 32), (nw, 32)), axis=1)
        tl.store(Fi + SCO + (h * CB + blk) * CB + word, packed, word < CB)
    if COVNORM:
        # cb=448 supplies 448 selector CTAs per head.  Only the first 256
        # normalize one disjoint 128-element covariance slice apiece.
        if blk < 256:
            co = blk * 128 + tl.arange(0, 128)
            cov_off = h * 128 * 256 + co
            cv = tl.load(Cov + cov_off).to(tl.float32)
            tl.store(Cov + cov_off, (cv * NORM).to(tl.bfloat16))


@triton.jit(do_not_specialize=["Keep"])
def _select_split(
    F,
    SCO,
    Fi,
    Ids,
    OQ,
    Inv,
    Keep,
    C,
    CB,
    PF: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    COMPACT: tl.constexpr,
    SHORT: tl.constexpr,
    CENTER_GROUP: tl.constexpr,
    NIB: tl.constexpr = 8,
):
    """Exact byte-radix selection without next-power-of-two lane padding."""
    blk = tl.program_id(0)
    h = tl.program_id(1)
    row = (h * CB + blk) * CB
    i0 = tl.arange(0, B0)
    i1 = B0 + tl.arange(0, B1)
    v0 = i0 < CB
    v1 = i1 < CB

    if PF:
        j = tl.arange(0, 16)
        cell = tl.load(OQ + h * C * 16 + blk * 64 + (j & 3) * 16 + 8, j < 12, 0).to(
            tl.int32
        )
        tgt = cell + (j // 4 - 1) * PF * 16
        protected = (j < 12) & (tgt >= 0) & (tgt < C * 16)
        col = tl.load(Inv + h * C * 16 + tgt, protected, 0).to(tl.int32)
        tl.store(F + SCO + row + col, float("inf"), protected)
        tl.debug_barrier()
    s0 = tl.load(F + SCO + row + i0, v0, -float("inf"))
    s1 = tl.load(F + SCO + row + i1, v1, -float("inf"))
    b0 = s0.to(tl.int32, bitcast=True)
    b1 = s1.to(tl.int32, bitcast=True)
    k0 = b0 ^ ((b0 >> 31) | (-2147483648))
    k1 = b1 ^ ((b1 >> 31) | (-2147483648))
    u0 = tl.where(v0, k0.to(tl.uint32, bitcast=True), 0)
    u1 = tl.where(v1, k1.to(tl.uint32, bitcast=True), 0)
    prefix = tl.zeros((), tl.uint32)
    a0 = v0
    a1 = v1
    rem = Keep
    if NIB == 4:
        bins = tl.arange(0, 16)
        for shift in tl.static_range(28, -1, -4):
            d0 = ((u0 >> shift) & 15).to(tl.int32)
            d1 = ((u1 >> shift) & 15).to(tl.int32)
            hist = tl.histogram(tl.where(a0, d0, 0), 16)
            hist += tl.histogram(tl.where(a1, d1, 0), 16)
            cumulative = tl.cumsum(hist, axis=0)
            above = (B0 + B1) - cumulative
            pick = (above < rem) & (above + hist >= rem)
            chosen = tl.sum(tl.where(pick, bins, 0), axis=0)
            skipped = tl.sum(tl.where(pick, above, 0), axis=0)
            rem -= skipped
            a0 &= d0 == chosen
            a1 &= d1 == chosen
            prefix |= chosen.to(tl.uint32) << shift
    else:
        bins = tl.arange(0, 256)
        for shift in tl.static_range(24, -1, -8):
            d0 = ((u0 >> shift) & 255).to(tl.int32)
            d1 = ((u1 >> shift) & 255).to(tl.int32)
            hist = tl.histogram(tl.where(a0, d0, 0), 256)
            hist += tl.histogram(tl.where(a1, d1, 0), 256)
            cumulative = tl.cumsum(hist, axis=0)
            above = (B0 + B1) - cumulative
            pick = (above < rem) & (above + hist >= rem)
            chosen = tl.sum(tl.where(pick, bins, 0), axis=0)
            skipped = tl.sum(tl.where(pick, above, 0), axis=0)
            rem -= skipped
            a0 &= d0 == chosen
            a1 &= d1 == chosen
            prefix |= chosen.to(tl.uint32) << shift

    gt0 = (u0 > prefix) & v0
    gt1 = (u1 > prefix) & v1
    eq0 = (u0 == prefix) & v0
    eq1 = (u1 == prefix) & v1
    xeq0 = eq0.to(tl.int32)
    xeq1 = eq1.to(tl.int32)
    ngt0 = tl.sum(gt0.to(tl.int32), axis=0)
    ngt = ngt0 + tl.sum(gt1.to(tl.int32), axis=0)
    need = Keep - ngt
    r0 = tl.cumsum(xeq0, axis=0) - xeq0
    neq0 = tl.sum(xeq0, axis=0)
    r1 = tl.cumsum(xeq1, axis=0) - xeq1 + neq0
    sel0 = gt0 | (eq0 & (r0 < need))
    sel1 = gt1 | (eq1 & (r1 < need))
    x0 = sel0.to(tl.int32)
    x1 = sel1.to(tl.int32)
    p0 = tl.cumsum(x0, axis=0) - x0
    n0 = tl.sum(x0, axis=0)
    p1 = tl.cumsum(x1, axis=0) - x1 + n0
    out = (h * CB + blk) * Keep
    tl.store(Ids + out + p0, i0, sel0)
    tl.store(Ids + out + p1, i1, sel1)

    if COMPACT:
        miss0 = v0 & ~sel0
        miss1 = v1 & ~sel1
        if CENTER_GROUP == 2:
            mi0 = (i0 >> 1) * 4 + (i0 & 1)
            mi1 = (i1 >> 1) * 4 + (i1 & 1)
        else:
            mi0 = i0
            mi1 = i1
        if SHORT:
            F16 = Fi.to(tl.pointer_type(tl.int16))
            srow = (h * CB + blk) * (2 * CB)
            tl.store(F16 + 2 * SCO + srow + i0 - p0, mi0.to(tl.int16), miss0)
            tl.store(F16 + 2 * SCO + srow + i1 - p1, mi1.to(tl.int16), miss1)
        else:
            tl.store(Fi + SCO + row + i0 - p0, mi0, miss0)
            tl.store(Fi + SCO + row + i1 - p1, mi1, miss1)
    else:
        w0: tl.constexpr = B0 // 32
        w1: tl.constexpr = B1 // 32
        q0 = tl.arange(0, w0)
        q1 = tl.arange(0, w1)
        m0 = tl.sum(tl.reshape(x0 << (i0 & 31), (w0, 32)), axis=1)
        m1 = tl.sum(tl.reshape(x1 << (i1 & 31), (w1, 32)), axis=1)
        tl.store(Fi + SCO + row + q0, m0)
        tl.store(Fi + SCO + row + w0 + q1, m1)


# -------------------------------------------- per-query K64 compensation
@triton.jit
def _tail(
    Q,
    Cov,
    q,
    row,
    pos,
    value,
    weight,
    Out,
    Lse,
    qvalid,
    NORM,
    BQ: tl.constexpr,
    MASKED: tl.constexpr,
    PRESCALED: tl.constexpr,
    QR: tl.constexpr = False,
):
    d = tl.arange(0, 128)
    ptr = 128 * 256 * tl.program_id(1) + d[:, None] * 256 + d[None, :]
    kv = tl.load(Cov + ptr + 128)
    if not PRESCALED:
        kv = (kv.to(tl.float32) * NORM).to(tl.bfloat16)
    value = tl.dot(q, kv, value * 11.313708498984761) * _RD
    if MASKED:
        tl.store(Out + pos, value, qvalid[:, None])
    else:
        tl.store(Out + pos, value)
    var = tl.zeros((BQ,), tl.float32)
    # Where it pays, the halves of the quadratic form come from the query tile
    # already held in registers instead of a second read of the same rows.
    if QR:
        qh = tl.split(tl.permute(tl.reshape(q, (BQ, 2, 64)), (0, 2, 1)))
    for c0 in tl.static_range(2):
        cs = c0 * 64 + tl.arange(0, 64)
        kk = tl.load(
            Cov + 128 * 256 * tl.program_id(1) + d[:, None] * 256 + cs[None, :]
        )
        if not PRESCALED:
            kk = (kk.to(tl.float32) * NORM).to(tl.bfloat16)
        if QR:
            if c0 == 0:
                qs = qh[0]
            else:
                qs = qh[1]
        elif MASKED:
            qs = tl.load(Q + row[:, None] * 128 + cs[None, :], qvalid[:, None], 0.0)
        else:
            qs = tl.load(Q + row[:, None] * 128 + cs[None, :])
        var += tl.sum(tl.dot(q, kk) * qs.to(tl.float32), 1)
    weight += 0.5 * tl.minimum(6.0, tl.maximum(0.0, var * (1.0 / 128)))
    if MASKED:
        tl.store(Lse + row, weight, qvalid)
    else:
        tl.store(Lse + row, weight)


@triton.jit
def _q1(Q, KM, VM, Mask, Cov, Out, Lse, NB, NORM):
    g = tl.program_id(0)
    h = tl.program_id(1)
    qi = tl.arange(0, 128)
    qlocal = g * 128 + qi
    qvalid = qlocal < NB * 64
    row = h * NB * 64 + qlocal
    d = tl.arange(0, 128)
    pos = row[:, None] * 128 + d[None, :]
    q = tl.load(Q + pos, qvalid[:, None], 0.0)
    m = tl.full((128,), -1.0e20, tl.float32)
    l = tl.zeros((128,), tl.float32)
    a = tl.zeros((128, 128), tl.float32)
    for start in range(0, NB, 64):
        j = start + tl.arange(0, 64)
        off = (h * NB + j[:, None]) * 128 + d[None, :]
        k = tl.load(KM + off, j[:, None] < NB, 0.0)
        word0 = tl.load(Mask + (h * NB + g * 2) * NB + j // 32, g * 2 < NB, 0)
        word1 = tl.load(Mask + (h * NB + g * 2 + 1) * NB + j // 32, g * 2 + 1 < NB, 0)
        keep0 = ((word0 >> (j % 32)) & 1) != 0
        keep1 = ((word1 >> (j % 32)) & 1) != 0
        keep = tl.where(qi[:, None] < 64, keep0[None, :], keep1[None, :])
        excluded = keep | (j >= NB)[None, :]
        z = tl.where(excluded, -float("inf"), tl.dot(q, tl.trans(k)) * SCALE)
        peak = tl.maximum(m, tl.max(z, 1))
        p = tl.exp2(z - peak[:, None])
        r = tl.exp2(m - peak)
        l = l * r + tl.sum(p, 1)
        v = tl.load(VM + off, j[:, None] < NB, 0.0)
        a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
        m = peak
    value = a / l[:, None]
    weight = (m + tl.log2(l * 64.0)) * _LN2
    _tail(Q, Cov, q, row, pos, value, weight, Out, Lse, qvalid, NORM, 128, True, False)


@triton.jit
def _q1_compact(
    Q,
    KM,
    VM,
    List,
    Cov,
    Out,
    Lse,
    NB,
    NORM,
    MISSING: tl.constexpr,
    NT: tl.constexpr,
    PRESCALED: tl.constexpr,
    SHORT: tl.constexpr,
    PREFETCH: tl.constexpr,
    TAILB: tl.constexpr,
    CENTER_GROUP: tl.constexpr,
    ODD: tl.constexpr,
    QR: tl.constexpr,
    PW: tl.constexpr,
):
    g = tl.program_id(0)
    h = tl.program_id(1)
    qi = tl.arange(0, 64)
    row = h * NB * 64 + g * 64 + qi
    d = tl.arange(0, 128)
    pos = row[:, None] * 128 + d[None, :]
    q = tl.load(Q + pos)
    m = tl.full((64,), -1.0e20, tl.float32)
    l = tl.zeros((64,), tl.float32)
    a = tl.zeros((64, 128), tl.float32)
    s0 = tl.arange(0, PW)
    if SHORT:
        LP = List.to(tl.pointer_type(tl.int16)) + (h * NB + g) * (2 * NB)
    else:
        LP = List + (h * NB + g) * NB
    if TAILB < PW:
        if PREFETCH and NT > 1:
            jn = tl.load(LP + s0, s0 < MISSING, 0).to(tl.int32)
        for it in tl.static_range(NT - 1):
            slot = it * PW + s0
            if PREFETCH:
                j = jn
            else:
                j = tl.load(LP + slot).to(tl.int32)
            if CENTER_GROUP == 2:
                off = (h * NB * 2 + j[:, None]) * 128 + d[None, :]
                voff = off + 256
                if ODD:
                    last = j[:, None] == 2 * (NB - 1)
                    voff = tl.where(last, off + 128, voff)
            else:
                off = (h * NB + j[:, None]) * 128 + d[None, :]
                voff = off
            k = tl.load(KM + off)
            if PREFETCH and it + 1 < NT - 1:
                nslot = slot + PW
                jn = tl.load(LP + nslot, nslot < MISSING, 0).to(tl.int32)
            z = tl.dot(q, tl.trans(k)) * SCALE
            peak = tl.maximum(m, tl.max(z, 1))
            p = tl.exp2(z - peak[:, None])
            r = tl.exp2(m - peak)
            l = l * r + tl.sum(p, 1)
            v = tl.load(VM + voff)
            a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
            m = peak
        ts = tl.arange(0, TAILB)
        slot = (NT - 1) * PW + ts
        valid = slot < MISSING
        j = tl.load(LP + slot, valid, 0).to(tl.int32)
        if CENTER_GROUP == 2:
            off = (h * NB * 2 + j[:, None]) * 128 + d[None, :]
            voff = off + 256
            if ODD:
                last = j[:, None] == 2 * (NB - 1)
                voff = tl.where(last, off + 128, voff)
        else:
            off = (h * NB + j[:, None]) * 128 + d[None, :]
            voff = off
        k = tl.load(KM + off, valid[:, None], 0.0)
        z = tl.where(valid[None, :], tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
        peak = tl.maximum(m, tl.max(z, 1))
        p = tl.exp2(z - peak[:, None])
        r = tl.exp2(m - peak)
        l = l * r + tl.sum(p, 1)
        v = tl.load(VM + voff, valid[:, None], 0.0)
        a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
        m = peak
    else:
        if PREFETCH:
            jn = tl.load(LP + s0, s0 < MISSING, 0).to(tl.int32)
        for it in tl.static_range(NT):
            start = it * PW
            slot = start + s0
            valid = slot < MISSING
            if PREFETCH:
                j = jn
            else:
                j = tl.load(LP + slot, valid, 0).to(tl.int32)
            if CENTER_GROUP == 2:
                off = (h * NB * 2 + j[:, None]) * 128 + d[None, :]
                voff = off + 256
                if ODD:
                    last = j[:, None] == 2 * (NB - 1)
                    voff = tl.where(last, off + 128, voff)
            else:
                off = (h * NB + j[:, None]) * 128 + d[None, :]
                voff = off
            k = tl.load(KM + off, valid[:, None], 0.0)
            if PREFETCH and it + 1 < NT:
                nslot = slot + PW
                jn = tl.load(LP + nslot, nslot < MISSING, 0).to(tl.int32)
            z = tl.where(valid[None, :], tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
            peak = tl.maximum(m, tl.max(z, 1))
            p = tl.exp2(z - peak[:, None])
            r = tl.exp2(m - peak)
            l = l * r + tl.sum(p, 1)
            v = tl.load(VM + voff, valid[:, None], 0.0)
            a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
            m = peak
    value = a / l[:, None]
    weight = (m + tl.log2(l * 64.0)) * _LN2
    _tail(
        Q,
        Cov,
        q,
        row,
        pos,
        value,
        weight,
        Out,
        Lse,
        qi > 0,
        NORM,
        64,
        False,
        PRESCALED,
        QR,
    )


@triton.jit
def _q1_compact_static(
    Q,
    Fb,
    Fi,
    Cov,
    Out,
    Lse,
    NB: tl.constexpr,
    NORM,
    KMO: tl.constexpr,
    VMO: tl.constexpr,
    SCO: tl.constexpr,
    MISSING: tl.constexpr,
    NT: tl.constexpr,
    TAILB: tl.constexpr,
    PRESCALED: tl.constexpr,
    QR: tl.constexpr,
):
    """Small compact tail with flat compile-time scratch offsets."""
    g = tl.program_id(0)
    h = tl.program_id(1)
    qi = tl.arange(0, 64)
    row = h * NB * 64 + g * 64 + qi
    d = tl.arange(0, 128)
    pos = row[:, None] * 128 + d[None, :]
    q = tl.load(Q + pos)
    m = tl.full((64,), -1.0e20, tl.float32)
    l = tl.zeros((64,), tl.float32)
    a = tl.zeros((64, 128), tl.float32)
    if TAILB < 64:
        for it in tl.static_range(NT - 1):
            slot = it * 64 + tl.arange(0, 64)
            j = tl.load(Fi + SCO + (h * NB + g) * NB + slot).to(tl.int32)
            off = (h * NB + j[:, None]) * 128 + d[None, :]
            k = tl.load(Fb + KMO + off)
            z = tl.dot(q, tl.trans(k)) * SCALE
            peak = tl.maximum(m, tl.max(z, 1))
            p = tl.exp2(z - peak[:, None])
            r = tl.exp2(m - peak)
            l = l * r + tl.sum(p, 1)
            v = tl.load(Fb + VMO + off)
            a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
            m = peak
        ts = tl.arange(0, TAILB)
        slot = (NT - 1) * 64 + ts
        valid = slot < MISSING
        j = tl.load(Fi + SCO + (h * NB + g) * NB + slot, valid, 0).to(tl.int32)
        off = (h * NB + j[:, None]) * 128 + d[None, :]
        k = tl.load(Fb + KMO + off, valid[:, None], 0.0)
        z = tl.where(valid[None, :], tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
        peak = tl.maximum(m, tl.max(z, 1))
        p = tl.exp2(z - peak[:, None])
        r = tl.exp2(m - peak)
        l = l * r + tl.sum(p, 1)
        v = tl.load(Fb + VMO + off, valid[:, None], 0.0)
        a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
        m = peak
    else:
        for it in tl.static_range(NT):
            slot = it * 64 + tl.arange(0, 64)
            valid = slot < MISSING
            j = tl.load(Fi + SCO + (h * NB + g) * NB + slot, valid, 0).to(tl.int32)
            off = (h * NB + j[:, None]) * 128 + d[None, :]
            k = tl.load(Fb + KMO + off, valid[:, None], 0.0)
            z = tl.where(valid[None, :], tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
            peak = tl.maximum(m, tl.max(z, 1))
            p = tl.exp2(z - peak[:, None])
            r = tl.exp2(m - peak)
            l = l * r + tl.sum(p, 1)
            v = tl.load(Fb + VMO + off, valid[:, None], 0.0)
            a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
            m = peak
    value = a / l[:, None]
    weight = (m + tl.log2(l * 64.0)) * _LN2
    _tail(
        Q,
        Cov,
        q,
        row,
        pos,
        value,
        weight,
        Out,
        Lse,
        qi > 0,
        NORM,
        64,
        False,
        PRESCALED,
        QR,
    )


@triton.jit
def _rnorm(Z, LEN, Basis, U):
    """u = where(len > 1e-12, z / max(len, 1e-12), basis), one head per CTA."""
    hh = tl.program_id(0)
    i = tl.arange(0, 128)
    e = tl.arange(0, 8)
    o = hh * 1024 + i[:, None] * 8 + e[None, :]
    z = tl.load(Z + o)
    ln = tl.load(LEN + hh * 8 + e)
    b = tl.load(Basis + i[:, None] * 8 + e[None, :])
    q = tl.fdiv(z, tl.maximum(ln, 1e-12)[None, :], ieee_rounding=True)
    tl.store(U + o, tl.where(ln[None, :] > 1e-12, q, b))


@triton.jit
def _sym(G, S):
    hh = tl.program_id(0)
    e = tl.arange(0, 8)
    j = tl.arange(0, 8)
    g = tl.load(G + hh * 64 + e[:, None] * 8 + j[None, :])
    tl.store(S + hh * 64 + e[:, None] * 8 + j[None, :], (g + tl.trans(g)) * 0.5)


@triton.jit
def _ridge(S, MEAN, A):
    """A = sym gram + (mean of its diagonal) * 1e-4, floored at 1e-8."""
    hh = tl.program_id(0)
    e = tl.arange(0, 8)
    j = tl.arange(0, 8)
    o = hh * 64 + e[:, None] * 8 + j[None, :]
    r = tl.maximum(tl.load(MEAN + hh) * 1.0e-4, 1.0e-8)
    tl.store(A + o, tl.load(S + o) + tl.where(e[:, None] == j[None, :], r, 0.0))


@triton.jit
def _rtail2(UU, VV, Axes, H):
    """Canonical axis signs from the pivot row, packed straight to BF16."""
    hh = tl.program_id(0)
    d = tl.arange(0, 128)
    j = tl.arange(0, 8)
    o = hh * 1024 + d[:, None] * 8 + j[None, :]
    uu = tl.load(UU + o)
    vv = tl.load(VV + o)
    idx = tl.argmax(tl.abs(uu), 0)
    piv = tl.sum(tl.where(d[:, None] == idx[None, :], uu, 0.0), 0)
    sgn = tl.where(piv < 0, -1.0, 1.0)
    tl.store(Axes + o, (uu * sgn[None, :]).to(tl.bfloat16))
    tl.store(Axes + H * 1024 + o, (vv * sgn[None, :]).to(tl.bfloat16))


@triton.jit
def _pscat(
    P, F, PSO, NR: tl.constexpr, STEP: tl.constexpr, NTOT: tl.constexpr, B: tl.constexpr
):
    """Widen the sampled projection rows into the strided FP32 statistics view
    so the library reduction sees identical tensor metadata."""
    pid = tl.program_id(0)
    g = tl.program_id(1)
    s = pid * B + tl.arange(0, B)
    msk = s < NR
    tok = s * STEP
    e = tl.arange(0, 8)
    o = (g * NTOT + tok[:, None]) * 8 + e[None, :]
    tl.store(
        F + PSO + o, tl.load(P + o, msk[:, None], 0.0).to(tl.float32), msk[:, None]
    )


# ----------------------------------------------------------- cusolver bridge
# The ATen wrapper synchronizes on the eigensolver info tensor.  Calling the
# same cuSOLVER routines directly keeps the dependent launch chain asynchronous
# while retaining the library algorithm and its exact eigenvector layout.


class Runner:
    """Keep compiled launches, cuSOLVER handles and scratch state local to one device."""

    def __init__(self):
        self._CS_HANDLE = None
        self._CS_PARAMS = None
        self._CS_SYEVJ = None
        self._CS_SETSTREAM = None
        self._CS_BUFSIZE = None
        self._CS_WORK = {}
        self._CS_STATE = 0
        self._KC = {}
        self._AUX_STREAM = None
        self._AUX_READY = None
        self._AUX_DONE = None

    def _moments(self, dkt, res, cov):
        if res.shape[0] != 1:
            torch.bmm(dkt, res, out=cov)
            return
        # In the one-head case the fused 128 x 256 product can change the
        # reduction order relative to two contiguous 128 x 128 BF16 products.
        # Match both products first. The usual rescaling is still applied once.
        dk = res[:, :, :128].contiguous()
        dv = res[:, :, 128:].contiguous()
        kt = dk.transpose(1, 2)
        cov[:, :, :128].copy_(kt @ dk)
        cov[:, :, 128:].copy_(kt @ dv)

    def _ritz_exact(self, samples, basis, m, axes, h, stream):
        """Contract Ritz fit op-for-op: every GEMM, norm and factorization stays in
        the library; only the broadcast glue collapses into Triton kernels."""
        m.mul_(1.0 / samples.shape[1])
        mq, mk = m.chunk(2, 0)
        u = basis.expand(h, -1, -1)
        for _ in range(2):
            z = mk @ (mq @ u)
            length = z.norm(dim=1, keepdim=True)
            u = torch.empty_like(z)
            self._launch(_rnorm, (h,), (z, length, basis, u), (50, h), stream, 1)
            gram = u.transpose(1, 2) @ (mq @ u)
            sg = torch.empty_like(gram)
            self._launch(_sym, (h,), (gram, sg), (51, h), stream, 1)
            a = torch.empty_like(sg)
            self._launch(
                _ridge,
                (h,),
                (sg, sg.diagonal(dim1=-2, dim2=-1).mean(-1), a),
                (52, h),
                stream,
                1,
            )
            L = torch.linalg.cholesky_ex(a).L
            u = torch.linalg.solve_triangular(
                L, u.transpose(1, 2), upper=False
            ).transpose(1, 2)
        v = mq @ u
        gram = v.transpose(1, 2) @ (mk @ v)
        sg = torch.empty_like(gram)
        self._launch(_sym, (h,), (gram, sg), (51, h), stream, 1)

        if h > 1 and self._CS_STATE == 0:
            self._cusolver_setup()
        solved = False
        if h > 1 and self._CS_STATE == 1:
            # The input is explicitly symmetric. The in-place column-major
            # solver writes the transposed vectors to our row-major scratch.
            buf = sg.clone()
            values = torch.empty((h, 8), dtype=torch.float32, device=sg.device)
            solved = self._cusolver_eigh(buf, values, h, stream, sg.device)
        if solved:
            rot = buf.transpose(1, 2).flip(-1)
        else:
            rot = torch.ops.aten._linalg_eigh.default(sg, "L", True)[1].flip(-1)
        self._launch(_rtail2, (h,), (u @ rot, v @ rot, axes, h), (53, h), stream, 1)

    def _cusolver_setup(self):
        self._CS_STATE = -1
        cands = []
        try:
            base = os.path.dirname(os.path.abspath(torch.__file__))
            cands += sorted(glob.glob(os.path.join(base, "lib", "libcusolver.so*")))
            cands += sorted(
                glob.glob(
                    os.path.join(
                        base, os.pardir, "nvidia", "cusolver", "lib", "libcusolver.so*"
                    )
                )
            )
        except Exception:
            pass
        cands += ["libcusolver.so.12", "libcusolver.so.11", "libcusolver.so"]
        lib = None
        for name in cands:
            try:
                lib = ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
                break
            except OSError:
                continue
        if lib is None:
            return
        vp, ci = ctypes.c_void_p, ctypes.c_int
        try:
            create = lib.cusolverDnCreate
            create.restype, create.argtypes = ci, [ctypes.POINTER(vp)]
            setstream = lib.cusolverDnSetStream
            setstream.restype, setstream.argtypes = ci, [vp, vp]
            mkinfo = lib.cusolverDnCreateSyevjInfo
            mkinfo.restype, mkinfo.argtypes = ci, [ctypes.POINTER(vp)]
            sortcall = lib.cusolverDnXsyevjSetSortEig
            sortcall.restype, sortcall.argtypes = ci, [vp, ci]
            bufb = lib.cusolverDnSsyevjBatched_bufferSize
            bufb.restype = ci
            bufb.argtypes = [vp, ci, ci, ci, vp, ci, vp, ctypes.POINTER(ci), vp, ci]
            sysb = lib.cusolverDnSsyevjBatched
            sysb.restype = ci
            sysb.argtypes = [vp, ci, ci, ci, vp, ci, vp, vp, ci, vp, vp, ci]
            buf1 = lib.cusolverDnSsyevd_bufferSize
            buf1.restype = ci
            buf1.argtypes = [vp, ci, ci, ci, vp, ci, vp, ctypes.POINTER(ci)]
            sys1 = lib.cusolverDnSsyevd
            sys1.restype = ci
            sys1.argtypes = [vp, ci, ci, ci, vp, ci, vp, vp, ci, vp]
        except AttributeError:
            return
        handle = vp()
        if create(ctypes.byref(handle)) != 0:
            return
        params = vp()
        if mkinfo(ctypes.byref(params)) != 0:
            return
        if sortcall(params, 1) != 0:
            return
        self._CS_HANDLE = handle
        self._CS_PARAMS = (params,)
        self._CS_SYEVJ = (sysb, sys1)
        self._CS_SETSTREAM = setstream
        self._CS_BUFSIZE = (bufb, buf1)
        self._CS_STATE = 1

    def _cusolver_eigh(self, reg, vals, h, stream, dev):
        """Issue the reference cuSOLVER family in-place on ``stream``."""
        vp = ctypes.c_void_p
        work_key = (h, int(stream))
        work = self._CS_WORK.get(work_key)
        if work is None:
            lwork = ctypes.c_int(0)
            if h > 1:
                st = self._CS_BUFSIZE[0](
                    self._CS_HANDLE,
                    1,
                    0,
                    8,
                    vp(reg.data_ptr()),
                    8,
                    vp(vals.data_ptr()),
                    ctypes.byref(lwork),
                    self._CS_PARAMS[0],
                    h,
                )
            else:
                st = self._CS_BUFSIZE[1](
                    self._CS_HANDLE,
                    1,
                    0,
                    8,
                    vp(reg.data_ptr()),
                    8,
                    vp(vals.data_ptr()),
                    ctypes.byref(lwork),
                )
            if st != 0:
                return False
            work = (
                torch.empty(max(int(lwork.value), 1), device=dev, dtype=torch.float32),
                torch.empty(h, device=dev, dtype=torch.int32),
                int(lwork.value),
            )
            self._CS_WORK[work_key] = work
        if self._CS_SETSTREAM(self._CS_HANDLE, vp(stream)) != 0:
            return False
        if h > 1:
            return (
                self._CS_SYEVJ[0](
                    self._CS_HANDLE,
                    1,
                    0,
                    8,
                    vp(reg.data_ptr()),
                    8,
                    vp(vals.data_ptr()),
                    vp(work[0].data_ptr()),
                    work[2],
                    vp(work[1].data_ptr()),
                    self._CS_PARAMS[0],
                    h,
                )
                == 0
            )
        return (
            self._CS_SYEVJ[1](
                self._CS_HANDLE,
                1,
                0,
                8,
                vp(reg.data_ptr()),
                8,
                vp(vals.data_ptr()),
                vp(work[0].data_ptr()),
                work[2],
                vp(work[1].data_ptr()),
            )
            == 0
        )

    def _launch(
        self,
        jit_fn,
        grid,
        args,
        key,
        stream,
        num_warps,
        num_stages=None,
        fp_fusion=True,
        maxnreg=None,
        launch_pdl=False,
    ):
        """Launch once through Triton's JIT, then reuse its code and static metadata."""
        entry = self._KC.get(key)
        if entry is None:
            if maxnreg is not None:
                compiled = jit_fn[grid](
                    *args,
                    num_warps=num_warps,
                    num_stages=num_stages,
                    maxnreg=maxnreg,
                    launch_pdl=launch_pdl,
                )
            elif fp_fusion and num_stages is None:
                compiled = jit_fn[grid](
                    *args, num_warps=num_warps, launch_pdl=launch_pdl
                )
            elif fp_fusion:
                compiled = jit_fn[grid](
                    *args,
                    num_warps=num_warps,
                    num_stages=num_stages,
                    launch_pdl=launch_pdl,
                )
            else:
                compiled = jit_fn[grid](
                    *args,
                    num_warps=num_warps,
                    num_stages=num_stages,
                    enable_fp_fusion=False,
                    launch_pdl=launch_pdl,
                )
            dims = len(grid)
            self._KC[key] = (
                compiled,
                grid[0],
                grid[1] if dims > 1 else 1,
                grid[2] if dims > 2 else 1,
                compiled.function,
                compiled.packed_metadata,
            )
            return
        compiled, g0, g1, g2, function, metadata = entry
        compiled.run(g0, g1, g2, stream, function, metadata, None, None, None, *args)

    def run(
        self,
        qkv,
        basis,
        keep,
        sq,
        sk,
        sv,
        iq,
        ik,
        ids,
        missed,
        lse,
        frame_tokens,
        temporal_anchors,
    ):
        n, h = qkv.shape[:2]
        cb = n >> 6
        c = n >> 4
        h2 = h << 1
        spatial = frame_tokens
        pf = spatial >> 4
        step = (n + 1023) >> 10
        ns = (n + step - 1) // step
        stride = (n + 4095) >> 12
        nr = (n + stride - 1) // stride
        count = (c + 15) >> 4
        rows = count << 4
        # A single-head batched rotation can round to a different BF16 axis.
        # Preserve the canonical reduction order before the discrete Morton bins.
        exact = h == 1 or n <= 4096 or h > 8
        fused_window = (h * n >= 160000) and not exact and h != 2
        dev = qkv.device
        current_stream = torch.cuda.current_stream()
        stream = current_stream.cuda_stream
        if self._AUX_STREAM is None:
            self._AUX_STREAM = torch.cuda.Stream(device=dev)
            self._AUX_READY = torch.cuda.Event(enable_timing=False)
            self._AUX_DONE = torch.cuda.Event(enable_timing=False)

        # ---- one fp32 scratch block; every kernel takes a base plus an offset
        wo = (h2 * 16384 + 127) & -128
        pso = (wo + h * 5216 + 127) & -128
        meano = (pso + h2 * 8 * nr + 127) & -128
        varo = (meano + h2 * 8 + 127) & -128
        if exact:
            pso = wo
            meano = (pso + h2 * n * 8 + 127) & -128
            varo = (meano + h2 * 8 + 127) & -128
            projo = (varo + h2 * 8 + 127) & -128
            ceno = (projo + h2 * n * 4 + 127) & -128
            axo = (ceno + h2 * n * 64 + 127) & -128
        else:
            axo = (varo + h2 * 8 + 127) & -128
        sampo = (axo + h2 * 512 + 127) & -128
        k64o = (sampo + h2 * ns * 64 + 127) & -128
        v64o = (k64o + h * cb * 64 + 127) & -128
        covo = (v64o + h * cb * 64 + 127) & -128
        sco = (covo + h * 16384 + 127) & -128
        tail = (sco + h * cb * cb + 127) & -128
        nwindows = (n + 511) >> 9
        binary_merge = n >= 9000
        mergeo = tail
        if binary_merge and (n & 511):
            tail = (mergeo + h2 * 512 + 127) & -128
        roto = tail
        rwo = roto + h * 64
        tail = (rwo + h * 8 + 127) & -128

        dense_long = (
            (cb == 896 or cb == 960 or cb == 1792 or cb == 1920) and keep * 10 <= cb + 9
        ) or (cb == 2880 and keep * 20 <= cb * 3)
        compact = cb <= 2880 and not dense_long
        short_list = compact and 256 < cb <= 2880
        prenorm = compact and cb >= 448
        center_group = (
            2 if (compact and cb == 896 and not (h == 3 and keep * 4 == cb * 3)) else 0
        )
        # Measured per family: taking the quadratic form's query halves from the
        # resident tile wins on these grids and loses on the longer missed lists
        # and the small grids, whose unrolled panel loops are at the register cap.
        qreuse = (
            cb == 960
            or (cb == 896 and (h == 3 or keep * 4 >= cb))
            or (cb == 546 and h <= 3 and ((cb - keep - 1) & 63) >= 16)
        )
        F = torch.empty(tail, device=dev, dtype=torch.float32)
        Fb = F.view(torch.bfloat16)
        Fi = F.view(torch.int32)

        # Shape-derived views, offsets and schedule decisions are built here, in
        # front of the Ritz fit.  The library eigendecomposition ends with a host
        # synchronization on its info tensor, so anything constructed after it
        # sits on the critical path while the GPU has already drained; none of
        # this depends on tensor values, so it costs nothing to build early.
        route_start = h2 * c * 2
        route = missed
        qpo = route_start
        kmo = qpo + h * c * 128
        reso = kmo + h * c * 128
        inv = lse.view(torch.int32)
        norm = 1.0 / rows
        res = missed.view(-1)[reso : reso + h * rows * 256].view(h, rows, 256)
        dk = res[:, :, :128]
        dkt = dk.transpose(1, 2)
        cov = Fb[2 * covo : 2 * covo + h * 128 * 256].view(h, 128, 256)
        triton_cov = h != 1 and (cb <= 256 or cb == 448)
        sequential = cb <= 256 or cb == 448
        select_covnorm = cb == 448 and not triton_cov
        BLK = triton.next_power_of_2(cb)
        full_window = not bool(n & 511)
        # Pin the column-major 8x8 eigensolve layout and build the first dependent
        # launch metadata before the eigensolve's host synchronization.
        rs1, rs2 = 1, 8
        snt = (nr + 127) >> 7
        sproj_grid = (snt, h2)
        sproj_key = (4, n, h, rs1, rs2)
        stats_grid = (h2 * 8,)
        stats_key = (18, h, nr, snt)
        nt = (cb - keep + 63) >> 6
        compact_stages = (
            2
            if (
                cb <= 256
                or (cb == 546 and h == 6 and keep == 137)
                or (cb == 896 and keep <= 180)
                or (cb == 1260 and keep <= 252)
                or (cb == 1792 and keep == 448)
                or (cb == 1920 and keep == 288)
            )
            else 3
            if (cb == 2040 and keep == 408)
            else 4
            if cb == 2040
            else 3
        )
        if cb == 2880 and keep == 576:
            compact_stages = 2
        tailb = 64
        if compact and cb > 256:
            if center_group:
                ka = Fb[2 * k64o : 2 * covo]
                vb = ka
            else:
                ka = Fb[2 * k64o : 2 * k64o + h * cb * 128]
                vb = Fb[2 * v64o : 2 * v64o + h * cb * 128]
            cl = Fi[sco : sco + h * cb * cb]
            prefetch = (
                (cb == 448 or (cb == 546 and h <= 3))
                or (960 <= cb < 2880)
                or (cb == 2880 and h == 1 and (keep == 576 or keep == 432))
                or (cb == 896 and (keep * 20 >= cb * 3))
            )
            rem = cb - keep - ((nt - 1) << 6)
            # Use narrow final panels only on the shape/head schedules where their
            # reduced final MMA is large enough to amortize the split path.  These
            # predicates depend solely on public tensor shape and keep budget; all
            # other compact lists retain the 64-wide panel.
            use16 = (
                (cb == 448)
                or (cb == 546 and (h == 3 or h == 6))
                or (cb == 896 and (h == 3 or h == 6))
                or (cb == 960)
                or (cb == 2040)
            )
            use32 = (
                (cb == 448)
                or (cb == 546 and (h == 3 or h == 6))
                or (cb == 896 and (h == 3 or h == 6))
                or (cb == 1792)
                or (cb == 2040)
                or (cb == 1920 and nt <= 23)
            )
            if rem <= 16 and use16:
                tailb = 16
            elif 16 < rem <= 32 and use32:
                tailb = 32
        elif not compact:
            # Four stages require 132608 bytes on SM120, above the 99 KiB/block
            # limit.  Keep the proven three-stage dense schedule and use the
            # resource-safe two-stage schedule for the other dense grids.
            q_stages = 3 if dense_long else 2
            km64 = Fb[2 * k64o : 2 * k64o + h * cb * 128]
            vm64 = Fb[2 * v64o : 2 * v64o + h * cb * 128]
            mask = Fi[sco : sco + h * cb * cb]

        # ---------------------------------------------------- sampled Ritz fit
        self._launch(
            _samp,
            ((ns + 127) >> 7, h2),
            (qkv, Fb, 2 * sampo, h, step, ns, 128),
            (0, h, step, ns),
            stream,
            4,
        )
        samples = Fb[2 * sampo : 2 * sampo + h2 * ns * 128].view(h2, ns, 128)
        m = F[: h2 * 16384].view(h2, 128, 128)
        torch.bmm(samples.transpose(1, 2), samples, out=m, out_dtype=torch.float32)

        axesv = Fb[2 * axo : 2 * axo + h2 * 1024].view(h2, 128, 8)
        meanv = F[meano : meano + h2 * 8]
        varv = F[varo : varo + h2 * 8]
        if exact:
            self._ritz_exact(samples, basis, m, axesv, h, stream)
            proj = Fb[2 * projo : 2 * projo + h2 * n * 8].view(h2, n, 8)
            centers = Fb[2 * ceno : 2 * ceno + h2 * n * 128].view(h2, n, 128)
            qv, kv_ = qkv.view(n, h, 3, 128).permute(2, 1, 0, 3)[:2]
            torch.cat([qv, kv_], 0, out=centers)
            torch.bmm(centers, axesv, out=proj)
            self._launch(
                _pscat,
                ((nr + 255) >> 8, h2),
                (proj, F, pso, nr, stride, n, 256),
                (41, n, h, stride),
                stream,
                4,
            )
            pv = F[pso : pso + h2 * n * 8].view(h2, n, 8)[:, ::stride]
            varv, meanv = torch.var_mean(pv, dim=1, correction=0, keepdim=True)
        else:
            # Keep full-precision small-matrix reductions for the two Ritz iterations.
            # Projection of sampled rows and the window reorder remain fused on device.
            proj = qkv
            self._ritz_exact(samples, basis, m, axesv, h, stream)
            self._launch(
                _project_stats,
                sproj_grid,
                (qkv, axesv, Fb, pso, nr, stride, h, 128),
                sproj_key,
                stream,
                4,
            )
            self._launch(
                _stats_welford,
                stats_grid,
                (Fb, F, pso, meano, varo, nr, snt),
                stats_key,
                stream,
                1,
            )
        if not fused_window:
            self._launch(
                _pcode,
                (h2, nwindows),
                (
                    qkv,
                    Fb,
                    2 * axo,
                    meanv,
                    varv,
                    proj,
                    iq,
                    ik,
                    Fi,
                    mergeo,
                    n,
                    h,
                    nwindows,
                    binary_merge,
                    bool(n & 511),
                    512,
                    exact,
                ),
                (5, n, h, binary_merge, bool(n & 511), exact),
                stream,
                8,
                2,
                False,
            )

        if fused_window:
            if full_window and (cb != 896 or h == 3):
                for part in (0, 1):
                    self._launch(
                        _pcode_reorder,
                        (h, nwindows),
                        (
                            qkv,
                            Fb,
                            2 * axo,
                            meanv,
                            varv,
                            proj,
                            iq,
                            ik,
                            sq,
                            sk,
                            sv,
                            route,
                            qpo,
                            kmo,
                            inv,
                            2 * k64o,
                            2 * v64o,
                            reso,
                            Fi,
                            mergeo,
                            n,
                            h,
                            c,
                            cb,
                            pf,
                            count,
                            512,
                            4,
                            2,
                            False,
                            True,
                            True,
                            part,
                            center_group,
                        ),
                        (30, n, h, spatial, count, 2, True, True, part, center_group),
                        stream,
                        8 if part == 1 else 4,
                        2,
                        False,
                    )
            else:
                self._launch(
                    _pcode_reorder,
                    (h2, nwindows),
                    (
                        qkv,
                        Fb,
                        2 * axo,
                        meanv,
                        varv,
                        proj,
                        iq,
                        ik,
                        sq,
                        sk,
                        sv,
                        route,
                        qpo,
                        kmo,
                        inv,
                        2 * k64o,
                        2 * v64o,
                        reso,
                        Fi,
                        mergeo,
                        n,
                        h,
                        c,
                        cb,
                        pf,
                        count,
                        512,
                        4,
                        2,
                        False,
                        full_window,
                        False,
                        0,
                        center_group,
                    ),
                    (30, n, h, spatial, count, 2, full_window, False, 0, center_group),
                    stream,
                    8,
                    2,
                    False,
                )
        else:
            self._launch(
                _reorder_kv64,
                (h * cb,),
                (
                    qkv,
                    iq,
                    ik,
                    sq,
                    sk,
                    sv,
                    route,
                    qpo,
                    kmo,
                    inv,
                    Fb,
                    2 * k64o,
                    2 * v64o,
                    reso,
                    h,
                    c,
                    cb,
                    pf,
                    count,
                    center_group,
                ),
                (6, n, h, spatial, count, center_group),
                stream,
                4,
            )

        if not sequential:
            self._AUX_READY.record(current_stream)
            self._AUX_STREAM.wait_event(self._AUX_READY)
            with torch.cuda.stream(self._AUX_STREAM):
                self._moments(dkt, res, cov)
                if prenorm:
                    self._launch(
                        _covnorm,
                        ((h * 32768 + 255) >> 8,),
                        (cov, h * 32768, norm, 256),
                        (31, h),
                        self._AUX_STREAM.cuda_stream,
                        4,
                    )
                self._AUX_DONE.record(self._AUX_STREAM)

        elif triton_cov:
            # The small-grid residual moments depend only on the reorder, so they
            # run on the ordered auxiliary stream and overlap the pooled scoring
            # and selection instead of extending the dependent chain.
            if cb == 448:
                cov_bm, cov_bn, cov_bk = 32, 32, 128
            else:
                cov_bm, cov_bn, cov_bk = 64, 32, 128
            self._AUX_READY.record(current_stream)
            self._AUX_STREAM.wait_event(self._AUX_READY)
            self._launch(
                _covp,
                (h, (128 // cov_bm) * (256 // cov_bn), 1),
                (
                    missed,
                    reso,
                    F,
                    0,
                    Fb,
                    2 * covo,
                    rows,
                    rows,
                    norm,
                    h,
                    cov_bm,
                    cov_bn,
                    cov_bk,
                    True,
                ),
                (40, n, h, rows, cov_bm, cov_bn, cov_bk),
                self._AUX_STREAM.cuda_stream,
                4,
                2,
            )
            self._AUX_DONE.record(self._AUX_STREAM)

        # ---------------------------------------- routing, selection and tails
        if cb <= 512:
            BM, BN = 128, 64
            score_stages = 2
            self._launch(
                _scoresk64,
                ((c + BM - 1) // BM, (c + BN - 1) // BN, h),
                (route, qpo, kmo, F, sco, c, cb, BM, BN),
                (42, n, h, score_stages, BM, BN),
                stream,
                4,
                score_stages,
            )
        else:
            BM, BN = 128, 128
            score_stages = 2 if cb <= 512 else 3
            self._launch(
                _scoresk,
                ((c + 127) >> 7, (c + 127) >> 7, h),
                (route, qpo, kmo, F, sco, c, cb, BM, BN),
                (7, n, h, score_stages, BM, BN),
                stream,
                8,
                score_stages,
            )
        anchor_pf = pf if temporal_anchors else 0
        if select_covnorm:
            # This family is already sequential.  Producing covariance before
            # selection lets the selector normalize it without another launch.
            self._moments(dkt, res, cov)
        if (
            cb == 546
            or cb == 1260
            or cb == 2880
            or 4096 < cb <= 4128
            or 8192 < cb <= 8224
        ):
            if cb == 546:
                SB0, SB1 = 512, 64
            elif cb == 1260:
                SB0, SB1 = 1024, 256
            elif cb == 2880:
                SB0, SB1 = 2048, 1024
            elif cb <= 4128:
                # Required 4097-block equal-score prefix: avoid padding one
                # monolithic selector to 8192 live lanes.
                SB0, SB1 = 4096, 32
            else:
                # Required 8193/8194/8208-block equal-score prefixes: retain wide
                # int32 ranks while avoiding a 16384-lane monolithic selector.
                SB0, SB1 = 8192, 32
            snib = 4 if max(SB0, SB1) <= 1024 else 8
            self._launch(
                _select_split,
                (cb, h),
                (
                    F,
                    sco,
                    Fi,
                    ids,
                    iq,
                    inv,
                    keep,
                    c,
                    cb,
                    anchor_pf,
                    SB0,
                    SB1,
                    compact,
                    short_list,
                    center_group,
                    snib,
                ),
                (
                    28,
                    n,
                    h,
                    anchor_pf,
                    keep,
                    SB0,
                    SB1,
                    compact,
                    short_list,
                    center_group,
                    snib,
                ),
                stream,
                4,
            )
        else:
            select_warps = (
                1
                if cb <= 160
                else 4
                if h == 3 and (cb == 896 or cb == 960)
                else 8
                if BLK >= 2048 and h == 1
                else min(4, max(2, BLK >> 9))
            )
            nib = 4 if BLK <= 1024 else 8
            self._launch(
                _select,
                (cb, h),
                (
                    F,
                    sco,
                    Fi,
                    ids,
                    iq,
                    inv,
                    cov,
                    keep,
                    c,
                    cb,
                    anchor_pf,
                    norm,
                    BLK,
                    compact,
                    short_list,
                    select_covnorm,
                    center_group,
                    nib,
                ),
                (
                    8,
                    n,
                    h,
                    anchor_pf,
                    keep,
                    compact,
                    short_list,
                    select_covnorm,
                    center_group,
                    nib,
                ),
                stream,
                select_warps,
            )
        if triton_cov:
            current_stream.wait_event(self._AUX_DONE)
        if sequential and not triton_cov and not select_covnorm:
            self._moments(dkt, res, cov)
            if prenorm:
                cov_elems = h * 128 * 256
                self._launch(
                    _covnorm,
                    ((cov_elems + 255) >> 8,),
                    (cov, cov_elems, norm, 256),
                    (31, h),
                    stream,
                    4,
                )
        elif not sequential:
            current_stream.wait_event(self._AUX_DONE)
        if compact:
            if cb <= 256:
                # Narrow final panels lost on the small-grid families: their
                # smaller MMA does not repay the extra control-flow specialization.
                self._launch(
                    _q1_compact_static,
                    (cb, h),
                    (
                        sq,
                        Fb,
                        Fi,
                        cov,
                        missed,
                        lse,
                        cb,
                        norm,
                        2 * k64o,
                        2 * v64o,
                        sco,
                        cb - keep,
                        nt,
                        tailb,
                        triton_cov,
                        qreuse,
                    ),
                    (34, n, h, keep, compact_stages, nt, tailb, triton_cov, qreuse),
                    stream,
                    4,
                    compact_stages,
                )
            else:
                use_pw32 = (
                    h == 3
                    and (
                        (cb == 1792 and (keep == 448 or keep == 359))
                        or (cb == 1920 and (keep == 480 or keep == 288))
                    )
                ) or (
                    h == 1
                    and ((cb == 2040 and keep == 408) or (cb == 2880 and keep == 576))
                )
                if h == 6 and cb == 546 and keep == 137:
                    use_pw32 = True
                q_pw = 32 if use_pw32 else 64
                nt = (cb - keep + q_pw - 1) // q_pw
                q_reg = 168 if q_pw == 32 else None
                if q_pw == 32:
                    tailb = 32
                self._launch(
                    _q1_compact,
                    (cb, h),
                    (
                        sq,
                        ka,
                        vb,
                        cl,
                        cov,
                        missed,
                        lse,
                        cb,
                        norm,
                        cb - keep,
                        nt,
                        prenorm,
                        short_list,
                        prefetch,
                        tailb,
                        center_group,
                        bool(cb & 1),
                        qreuse,
                        q_pw,
                    ),
                    (
                        9,
                        n,
                        h,
                        keep,
                        compact_stages,
                        nt,
                        prenorm,
                        short_list,
                        prefetch,
                        tailb,
                        center_group,
                        bool(cb & 1),
                        qreuse,
                        q_pw,
                    ),
                    stream,
                    4,
                    compact_stages,
                    maxnreg=q_reg,
                )
        else:
            self._launch(
                _q1,
                ((cb + 1) >> 1, h),
                (sq, km64, vm64, mask, cov, missed, lse, cb, norm),
                (10, n, h, q_stages),
                stream,
                8,
                q_stages,
            )
