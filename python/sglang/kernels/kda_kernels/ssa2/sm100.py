# SPDX-License-Identifier: Apache-2.0
"""SM100 SSA2 preprocessing for packed video QKV. See the parent package for the layout."""

import torch
import triton
import triton.language as tl

SCALE = tl.constexpr(0.12751743082459868)
_LN2 = tl.constexpr(0.6931471805599453)
_RD = tl.constexpr(0.08838834764831845)


# Token gather, score, select and per-query tail
@triton.jit
def _reorder_kv64(
    X,
    OQ,
    OK,
    SQ,
    SK,
    SV,
    IQ,
    IK,
    MF,
    QPO,
    KMO,
    INV,
    TMP,
    KM64O,
    VM64O,
    COVO,
    FP,
    FPO: tl.constexpr,
    RES,
    H: tl.constexpr,
    C: tl.constexpr,
    NB: tl.constexpr,
    PF: tl.constexpr,
    COUNT: tl.constexpr,
    Scale: tl.constexpr,
    SEPARATE_RES: tl.constexpr,
    FUSE_KV: tl.constexpr,
):
    INV = INV.to(tl.pointer_type(tl.int32))
    QP = MF + QPO
    KM16 = MF + KMO
    KM64 = TMP + KM64O
    VM64 = TMP + VM64O
    FP = FP.to(tl.pointer_type(tl.int32)) + FPO
    Kin = X + 128
    Vin = X + 256
    row = tl.program_id(0)
    part = tl.program_id(1)
    h = row // NB
    block = row - h * NB
    d = tl.arange(0, 128)
    i = tl.arange(0, 64)
    lane = tl.arange(0, 4)
    outrow = (h * NB + block) * 64 + i
    out = outrow[:, None] * 128 + d[None, :]
    if part == 0:
        # cuBLAS may read the BF16 out= destination even with beta=0. Four
        # Q CTAs per head initialize the complete 128x256 matrix (or the two
        # contiguous 128x128 matrices on the one-head split path).
        if block < 4:
            zoff = COVO + (h * 4 + block) * 8192
            tl.store(TMP + zoff + i[:, None] * 128 + d[None, :], 0.0)
        qtok = tl.load(OQ + outrow).to(tl.int32)
        qpos = ((qtok * H + h) * 3)[:, None] * 128 + d[None, :]
        qb = tl.load(X + qpos)
        tl.store(SQ + out, qb)
        q = qb.to(tl.float32)
        q4 = tl.reshape(q, (4, 16, 128))
        qm16 = tl.sum(q4, axis=1) * 0.0625
        tl.store(
            QP + (h * C + block * 4 + lane[:, None]) * 128 + d[None, :], qm16 * Scale
        )

    else:
        tok = tl.load(OK + outrow).to(tl.int32)
        pos = ((tok * H + h) * 3)[:, None] * 128 + d[None, :]
        if not SEPARATE_RES:
            orig = tok // 16
            gg = orig // 16
            s = gg * 16
            rot = (5 * (s // PF) + 3 * ((s % PF) // 16) + 7 * h) % 16
            side = rot // 8
            chosen = s + (side * 8 + (rot + 3 * side) % 8) % tl.minimum(16, C - s)
            use = orig == chosen
            dst = ((h * COUNT + gg) * 16 + tok % 16)[:, None] * 256 + d[None, :]
        if part == 1:
            kb = tl.load(Kin + pos)
            tl.store(SK + out, kb)
            k = kb.to(tl.float32)
            tl.store(INV + h * NB * 64 + tok, block)
            k4 = tl.reshape(k, (4, 16, 128))
            km16 = tl.sum(k4, axis=1) * 0.0625
            tl.store(
                KM16 + (h * C + block * 4 + lane[:, None]) * 128 + d[None, :], km16
            )
            km = tl.sum(k, axis=0) * (1.0 / 64.0)
            tl.store(KM64 + row * 128 + d, km)
            if SEPARATE_RES:
                tl.store(FP + row * 128 + d, km.to(tl.int32, bitcast=True))
            else:
                tl.store(RES + dst, k - km[None, :], mask=use[:, None])
            if FUSE_KV:
                vb = tl.load(Vin + pos)
                tl.store(SV + out, vb)
                v = vb.to(tl.float32)
                vm = tl.sum(v, axis=0) * (1.0 / 64.0)
                tl.store(VM64 + row * 128 + d, vm)
                tl.store(RES + dst + 128, v - vm[None, :], mask=use[:, None])
        else:
            vb = tl.load(Vin + pos)
            tl.store(SV + out, vb)
            v = vb.to(tl.float32)
            vm = tl.sum(v, axis=0) * (1.0 / 64.0)
            tl.store(VM64 + row * 128 + d, vm)
            if SEPARATE_RES:
                tl.store(
                    FP + H * NB * 128 + row * 128 + d, vm.to(tl.int32, bitcast=True)
                )
            else:
                tl.store(RES + dst + 128, v - vm[None, :], mask=use[:, None])


@triton.jit
def _sample_res(
    X,
    Inv,
    FP,
    FPO: tl.constexpr,
    Res,
    H: tl.constexpr,
    C: tl.constexpr,
    NB: tl.constexpr,
    PF: tl.constexpr,
    Count: tl.constexpr,
):
    Inv = Inv.to(tl.pointer_type(tl.int32))
    FP = FP.to(tl.pointer_type(tl.int32)) + FPO
    gg = tl.program_id(0)
    h = tl.program_id(1)
    s = gg * 16
    rot = (5 * (s // PF) + 3 * ((s % PF) // 16) + 7 * h) % 16
    side = rot // 8
    chosen = s + (side * 8 + (rot + 3 * side) % 8) % tl.minimum(16, C - s)
    r = tl.arange(0, 16)
    d = tl.arange(0, 128)
    tok = chosen * 16 + r
    parent = tl.load(Inv + h * NB * 64 + tok).to(tl.int32)
    pos = ((tok * H + h) * 3)[:, None] * 128 + d[None, :]
    k = tl.load(X + 128 + pos).to(tl.float32)
    v = tl.load(X + 256 + pos).to(tl.float32)
    km = tl.load(FP + (h * NB + parent[:, None]) * 128 + d[None, :])
    km = km.to(tl.float32, bitcast=True)
    vm = tl.load(FP + H * NB * 128 + (h * NB + parent[:, None]) * 128 + d[None, :])
    vm = vm.to(tl.float32, bitcast=True)
    dst = ((h * Count + gg) * 16 + r)[:, None] * 256 + d[None, :]
    tl.store(Res + dst, k - km)
    tl.store(Res + dst + 128, v - vm)


@triton.jit
def _scoresk(
    MF,
    QPO: tl.constexpr,
    KMO: tl.constexpr,
    S,
    SO: tl.constexpr,
    C: tl.constexpr,
    CB: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    QP = MF + QPO
    KM = MF + KMO
    S = S.to(tl.pointer_type(tl.int32)) + SO
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    h = tl.program_id(2)
    on = pn * BN + tl.arange(0, BN)
    d = tl.arange(0, 128)
    b = tl.load(KM + (h * C + on[:, None]) * 128 + d[None, :])
    bt = tl.trans(b)
    s_0 = tl.zeros((BM // 4, BN // 4), tl.float32)
    s_1 = s_0
    s_2 = s_0
    s_3 = s_0
    for i in tl.static_range(4):
        om = pm * BM + i + 4 * tl.arange(0, BM // 4)
        a = tl.load(QP + (h * C + om[:, None]) * 128 + d[None, :])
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
    bits = out.to(tl.int32, bitcast=True)
    key = (bits ^ ((bits >> 31) & 0x7FFFFFFF)) ^ (-2147483648)
    rm = pm * (BM // 4) + tl.arange(0, BM // 4)
    rn = pn * (BN // 4) + tl.arange(0, BN // 4)
    tl.store(
        S + (h * CB + rm[:, None]) * CB + rn[None, :],
        key,
        (rm[:, None] < CB) & (rn[None, :] < CB),
    )


@triton.jit
def _select(
    S,
    SO: tl.constexpr,
    MissIds,
    MIO: tl.constexpr,
    Ids,
    OQ,
    Inv,
    Cov,
    CVO: tl.constexpr,
    Norm: tl.constexpr,
    Keep: tl.constexpr,
    C: tl.constexpr,
    CB: tl.constexpr,
    PF: tl.constexpr,
    NMiss: tl.constexpr,
    BLOCK: tl.constexpr,
    INLINE_PROTECT: tl.constexpr,
    BYTE_RADIX: tl.constexpr,
    SCALE_COV: tl.constexpr,
):
    S = S.to(tl.pointer_type(tl.int32)) + SO
    MissIds = MissIds.to(tl.pointer_type(tl.int32)) + MIO
    Inv = Inv.to(tl.pointer_type(tl.int32))
    blk = tl.program_id(0)
    h = tl.program_id(1)
    idx = tl.arange(0, BLOCK)
    valid = idx < CB
    ukey = tl.load(S + (h * CB + blk) * CB + idx, valid, 0).to(tl.uint32, bitcast=True)
    if INLINE_PROTECT:
        # One anchor per sorted Q16, as in the sequence baseline where all
        # 16 members map to the same target K64 for any valid temporal offset.
        prot = tl.zeros((BLOCK,), tl.int1)
        for dt in tl.static_range(3):
            for q16 in tl.static_range(4):
                cell = tl.load(OQ + h * C * 16 + blk * 64 + q16 * 16 + 8).to(tl.int32)
                tgt = cell + (dt - 1) * PF * 16
                ok = (tgt >= 0) & (tgt < C * 16)
                col = tl.load(Inv + h * C * 16 + tgt, ok, -1).to(tl.int32)
                prot = prot | ((idx == col) & ok)
        ukey = tl.where(prot, tl.full((BLOCK,), 0xFFFFFFFF, tl.uint32), ukey)
    prefix = tl.zeros((), tl.uint32)
    remaining = Keep
    done = False
    thr = tl.zeros((), tl.uint32)
    if BYTE_RADIX:
        bins = tl.arange(0, 256)
        active = valid
        # The surviving-candidate count is already in the histogram bin the
        # threshold selected, so each pass reads it from 256 bins instead of
        # reducing the full candidate width again.  Inactive lanes are folded
        # into bin zero, so subtract them when the threshold digit is zero.
        nact = CB
        for sh in tl.static_range(24, -1, -8):
            if not done:
                digit = ((ukey >> sh) & 255).to(tl.int32)
                hist = tl.histogram(tl.where(active, digit, 0), 256)
                total = tl.sum(hist)
                suffix = total - (tl.cumsum(hist, 0) - hist)
                threshold = tl.max(tl.where(suffix >= remaining, bins, -1))
                above = tl.sum(tl.where(bins > threshold, hist, 0))
                remaining -= above
                prefix |= threshold.to(tl.uint32) << sh
                nact = tl.sum(tl.where(bins == threshold, hist, 0)) - tl.where(
                    threshold == 0, BLOCK - nact, 0
                )
                active = active & (digit == threshold)
                if nact == remaining:
                    thr = tl.min(tl.where(active, ukey, 0xFFFFFFFF))
                    done = True
    else:
        for bit in tl.static_range(31, -1, -1):
            cand = prefix | (tl.full((), 1, tl.uint32) << bit)
            cnt = tl.sum(tl.where(ukey >= cand, 1, 0))
            prefix = tl.where(cnt >= Keep, cand, prefix)
    if done:
        sel = (ukey >= thr) & valid
    else:
        gt = (ukey > prefix) & valid
        eq = (ukey == prefix) & valid
        if not BYTE_RADIX:
            remaining -= tl.sum(tl.where(gt, 1, 0))
        rank = tl.cumsum(tl.where(eq, 1, 0), 0) - tl.where(eq, 1, 0)
        sel = gt | (eq & (rank < remaining))
    seli = tl.where(sel, 1, 0)
    pos = tl.cumsum(seli, 0) - seli
    tl.store(Ids + (h * CB + blk) * Keep + pos, idx, sel)
    unsel = valid & ~sel
    if BYTE_RADIX:
        # idx minus selected-before is exactly unselected-before.
        upos = idx - pos
    else:
        unseli = tl.where(unsel, 1, 0)
        upos = tl.cumsum(unseli, 0) - unseli
    tl.store(MissIds + (h * CB + blk) * NMiss + upos, (h * CB + idx) * 128, unsel)
    if SCALE_COV:
        # Scale the BF16 covariance output once per head.  The Q1 correction
        # otherwise repeats this conversion for every Q64 CTA.
        e = blk * BLOCK + idx
        ok = e < 32768
        cv = tl.load(Cov + CVO + h * 32768 + e, ok, 0.0).to(tl.float32)
        tl.store(Cov + CVO + h * 32768 + e, (cv * Norm).to(tl.bfloat16), ok)
        if CB * BLOCK < 32768:
            e2 = e + CB * BLOCK
            ok2 = e2 < 32768
            cv2 = tl.load(Cov + CVO + h * 32768 + e2, ok2, 0.0).to(tl.float32)
            tl.store(Cov + CVO + h * 32768 + e2, (cv2 * Norm).to(tl.bfloat16), ok2)


@triton.jit
def _select2(
    S,
    SO: tl.constexpr,
    MissIds,
    MIO: tl.constexpr,
    Ids,
    Keep: tl.constexpr,
    CB: tl.constexpr,
    NMiss: tl.constexpr,
    P: tl.constexpr,
    T: tl.constexpr,
):
    """Exact byte-radix selection over two ascending power-of-two chunks."""
    S = S.to(tl.pointer_type(tl.int32)) + SO
    MissIds = MissIds.to(tl.pointer_type(tl.int32)) + MIO
    blk = tl.program_id(0)
    h = tl.program_id(1)
    o0 = tl.arange(0, P)
    o1 = tl.arange(0, T)
    i0 = o0
    i1 = P + o1
    v1 = i1 < CB
    row = (h * CB + blk) * CB
    k0 = tl.load(S + row + i0).to(tl.uint32, bitcast=True)
    k1 = tl.load(S + row + i1, v1, 0).to(tl.uint32, bitcast=True)
    bins = tl.arange(0, 256)
    prefix = tl.zeros((), tl.uint32)
    remaining = Keep
    a0 = tl.full((P,), True, tl.int1)
    a1 = v1
    done = False
    nact = CB
    thr = tl.zeros((), tl.uint32)
    for sh in tl.static_range(24, -1, -8):
        if not done:
            d0 = ((k0 >> sh) & 255).to(tl.int32)
            d1 = ((k1 >> sh) & 255).to(tl.int32)
            hist = tl.histogram(tl.where(a0, d0, 0), 256)
            hist += tl.histogram(tl.where(a1, d1, 0), 256)
            total = tl.sum(hist)
            suffix = total - (tl.cumsum(hist, 0) - hist)
            threshold = tl.max(tl.where(suffix >= remaining, bins, -1))
            above = tl.sum(tl.where(bins > threshold, hist, 0))
            remaining -= above
            prefix |= threshold.to(tl.uint32) << sh
            nact = tl.sum(tl.where(bins == threshold, hist, 0)) - tl.where(
                threshold == 0, P + T - nact, 0
            )
            a0 = a0 & (d0 == threshold)
            a1 = a1 & (d1 == threshold)
            if nact == remaining:
                thr = tl.minimum(
                    tl.min(tl.where(a0, k0, 0xFFFFFFFF)),
                    tl.min(tl.where(a1, k1, 0xFFFFFFFF)),
                )
                done = True

    if done:
        s0 = k0 >= thr
        s1 = (k1 >= thr) & v1
    else:
        gt0 = k0 > prefix
        gt1 = (k1 > prefix) & v1
        eq0 = k0 == prefix
        eq1 = (k1 == prefix) & v1
        r0 = tl.cumsum(tl.where(eq0, 1, 0), 0) - tl.where(eq0, 1, 0)
        neq0 = tl.sum(tl.where(eq0, 1, 0))
        r1 = neq0 + tl.cumsum(tl.where(eq1, 1, 0), 0) - tl.where(eq1, 1, 0)
        s0 = gt0 | (eq0 & (r0 < remaining))
        s1 = gt1 | (eq1 & (r1 < remaining))
    si0 = tl.where(s0, 1, 0)
    si1 = tl.where(s1, 1, 0)
    p0 = tl.cumsum(si0, 0) - si0
    ns0 = tl.sum(si0)
    p1 = ns0 + tl.cumsum(si1, 0) - si1
    dst = (h * CB + blk) * Keep
    tl.store(Ids + dst + p0, i0, s0)
    tl.store(Ids + dst + p1, i1, s1)

    u0 = ~s0
    u1 = v1 & ~s1
    mdst = (h * CB + blk) * NMiss
    tl.store(MissIds + mdst + i0 - p0, (h * CB + i0) * 128, u0)
    tl.store(MissIds + mdst + i1 - p1, (h * CB + i1) * 128, u1)


@triton.jit
def _protect_scores(
    S,
    SO: tl.constexpr,
    OQ,
    Inv,
    Cov,
    CVO: tl.constexpr,
    Cov32,
    C: tl.constexpr,
    CB: tl.constexpr,
    PF: tl.constexpr,
    Norm: tl.constexpr,
    B: tl.constexpr,
    SB: tl.constexpr,
    SCALE_COV: tl.constexpr,
    FP32_COV: tl.constexpr,
    VEC: tl.constexpr,
):
    S = S.to(tl.pointer_type(tl.int32)) + SO
    Inv = Inv.to(tl.pointer_type(tl.int32))
    Cov = Cov + CVO
    pid = tl.program_id(0)
    blk = pid * B + tl.arange(0, B)
    h = tl.program_id(1)
    valid = blk < CB
    if VEC:
        j = tl.arange(0, 16)
        jvalid = j < 12
        cell = tl.load(
            OQ + h * C * 16 + blk[:, None] * 64 + (j[None, :] % 4) * 16 + 8,
            mask=valid[:, None] & jvalid[None, :],
            other=0,
        ).to(tl.int32)
        tgt = cell + (j[None, :] // 4 - 1) * PF * 16
        ok = valid[:, None] & jvalid[None, :] & (tgt >= 0) & (tgt < C * 16)
        col = tl.load(Inv + h * C * 16 + tgt, ok, 0).to(tl.int32)
        tl.store(S + (h * CB + blk[:, None]) * CB + col, -1, mask=ok)
    else:
        for dt in tl.static_range(3):
            for q16 in tl.static_range(4):
                cell = tl.load(
                    OQ + h * C * 16 + blk * 64 + q16 * 16 + 8, mask=valid, other=0
                ).to(tl.int32)
                tgt = cell + (dt - 1) * PF * 16
                ok = valid & (tgt >= 0) & (tgt < C * 16)
                col = tl.load(Inv + h * C * 16 + tgt, ok, 0).to(tl.int32)
                tl.store(S + (h * CB + blk) * CB + col, -1, mask=ok)
    if SCALE_COV:
        # The covariance bmm has BF16 output. Scale that rounded result here,
        # preserving the second BF16 rounding while sharing this launch.
        e = pid * SB + tl.arange(0, SB)
        ok = e < 32768
        if FP32_COV:
            # Preserve the reference's BF16 GEMM-output rounding before the
            # second BF16 rounding after normalization.
            cv = tl.load(Cov32 + h * 32768 + e, ok, 0.0).to(tl.bfloat16).to(tl.float32)
        else:
            cv = tl.load(Cov + h * 32768 + e, ok, 0.0).to(tl.float32)
        tl.store(Cov + h * 32768 + e, (cv * Norm).to(tl.bfloat16), ok)


@triton.jit
def _scale_cov(
    Cov, CVO: tl.constexpr, Norm: tl.constexpr, H: tl.constexpr, B: tl.constexpr
):
    """Apply the reference's post-BF16-GEMM normalization on the aux stream."""
    h = tl.program_id(1)
    e = tl.program_id(0) * B + tl.arange(0, B)
    ok = e < 32768
    v = tl.load(Cov + CVO + h * 32768 + e, ok, 0.0).to(tl.float32)
    tl.store(Cov + CVO + h * 32768 + e, (v * Norm).to(tl.bfloat16), ok)


@triton.jit
def _q1max(Q1KM, q, hNB, idb, NMiss, BQ: tl.constexpr, BK: tl.constexpr):
    """Exact per-query maximum over the whole compact missed list."""
    d = tl.arange(0, 128)
    mr = tl.full((BQ,), -float("inf"), tl.float32)
    nfull = (NMiss // BK) * BK
    for start in range(0, nfull, BK):
        jj = start + tl.arange(0, BK)
        j = tl.multiple_of(tl.load(idb + jj), 128)
        k = tl.load(Q1KM + j[:, None] + d[None, :])
        mr = tl.maximum(mr, tl.max(tl.dot(q, tl.trans(k)), 1))
    if nfull < NMiss:
        jj = nfull + tl.arange(0, BK)
        jv = jj < NMiss
        j = tl.multiple_of(tl.load(idb + jj, jv, 0), 128)
        k = tl.load(Q1KM + j[:, None] + d[None, :], jv[:, None], 0.0)
        z = tl.where(jv[None, :], tl.dot(q, tl.trans(k)), -float("inf"))
        mr = tl.maximum(mr, tl.max(z, 1))
    return mr


@triton.jit
def _q1acc(KM, VM, q, hNB, idb, NMiss, m, BQ: tl.constexpr, BK: tl.constexpr):
    """Sum and V-average against a fixed per-query normalizer.

    No tile touches the accumulator between MMAs, so the tcgen05 accumulator
    stays resident and each tile costs one FFMA, one exp2, one sum and one
    narrowing convert per logit."""
    d = tl.arange(0, 128)
    l = tl.zeros((BQ,), tl.float32)
    a = tl.zeros((BQ, 128), tl.float32)
    nfull = (NMiss // BK) * BK
    for start in range(0, nfull, BK):
        jj = start + tl.arange(0, BK)
        j = tl.multiple_of(tl.load(idb + jj), 128)
        off = j[:, None] + d[None, :]
        k = tl.load(KM + off)
        p = tl.exp2(tl.dot(q, tl.trans(k)) * SCALE - m[:, None])
        l += tl.sum(p, 1)
        v = tl.load(VM + off)
        a = tl.dot(p.to(tl.bfloat16), v, a)
    if nfull < NMiss:
        jj = nfull + tl.arange(0, BK)
        jv = jj < NMiss
        j = tl.multiple_of(tl.load(idb + jj, jv, 0), 128)
        off = j[:, None] + d[None, :]
        k = tl.load(KM + off, jv[:, None], 0.0)
        z = tl.where(jv[None, :], tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
        p = tl.exp2(z - m[:, None])
        l += tl.sum(p, 1)
        v = tl.load(VM + off, jv[:, None], 0.0)
        a = tl.dot(p.to(tl.bfloat16), v, a)
    return l, a


@triton.jit
def _q1acc_tail(
    KM,
    VM,
    q,
    hNB,
    idb,
    NMiss,
    z0,
    m,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    LEAD: tl.constexpr,
):
    """Accumulate the seed centers once, then continue at LEAD.

    This is used only when removing LEAD leaves one fewer 64-center tile.
    """
    d = tl.arange(0, 128)
    jj0 = tl.arange(0, LEAD)
    j0 = tl.multiple_of(tl.load(idb + jj0), 128)
    off0 = j0[:, None] + d[None, :]
    p0 = tl.exp2(z0 * SCALE - m[:, None])
    l = tl.sum(p0, 1)
    v0 = tl.load(VM + off0)
    a = tl.dot(p0.to(tl.bfloat16), v0)
    remain = NMiss - LEAD
    nfull = (remain // BK) * BK
    for start in range(0, nfull, BK):
        jj = LEAD + start + tl.arange(0, BK)
        j = tl.multiple_of(tl.load(idb + jj), 128)
        off = j[:, None] + d[None, :]
        k = tl.load(KM + off)
        p = tl.exp2(tl.dot(q, tl.trans(k)) * SCALE - m[:, None])
        l += tl.sum(p, 1)
        v = tl.load(VM + off)
        a = tl.dot(p.to(tl.bfloat16), v, a)
    if nfull < remain:
        rr = nfull + tl.arange(0, BK)
        rv = rr < remain
        jj = LEAD + rr
        j = tl.multiple_of(tl.load(idb + jj, rv, 0), 128)
        off = j[:, None] + d[None, :]
        k = tl.load(KM + off, rv[:, None], 0.0)
        z = tl.where(rv[None, :], tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
        p = tl.exp2(z - m[:, None])
        l += tl.sum(p, 1)
        v = tl.load(VM + off, rv[:, None], 0.0)
        a = tl.dot(p.to(tl.bfloat16), v, a)
    return l, a


@triton.jit
def _q1online(KM, VM, q, hNB, idb, NMiss, BQ: tl.constexpr, BK: tl.constexpr):
    """Reference-order stable online softmax for short compact lists."""
    d = tl.arange(0, 128)
    m = tl.full((BQ,), -1.0e20, tl.float32)
    l = tl.zeros((BQ,), tl.float32)
    a = tl.zeros((BQ, 128), tl.float32)
    nfull = (NMiss // BK) * BK
    for start in range(0, nfull, BK):
        jj = start + tl.arange(0, BK)
        j = tl.multiple_of(tl.load(idb + jj), 128)
        off = j[:, None] + d[None, :]
        k = tl.load(KM + off)
        z = tl.dot(q, tl.trans(k)) * SCALE
        peak = tl.maximum(m, tl.max(z, 1))
        p = tl.exp2(z - peak[:, None])
        r = tl.exp2(m - peak)
        l = l * r + tl.sum(p, 1)
        v = tl.load(VM + off)
        a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
        m = peak
    if nfull < NMiss:
        jj = nfull + tl.arange(0, BK)
        jv = jj < NMiss
        j = tl.multiple_of(tl.load(idb + jj, jv, 0), 128)
        off = j[:, None] + d[None, :]
        k = tl.load(KM + off, jv[:, None], 0.0)
        z = tl.where(jv[None, :], tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
        peak = tl.maximum(m, tl.max(z, 1))
        p = tl.exp2(z - peak[:, None])
        r = tl.exp2(m - peak)
        l = l * r + tl.sum(p, 1)
        v = tl.load(VM + off, jv[:, None], 0.0)
        a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
        m = peak
    return m, l, a


@triton.jit
def _q1(
    Q,
    TMP,
    ITMP,
    KM64O: tl.constexpr,
    VM64O: tl.constexpr,
    MIO: tl.constexpr,
    KKO: tl.constexpr,
    Out,
    Lse,
    FLGO: tl.constexpr,
    NB: tl.constexpr,
    NMiss: tl.constexpr,
    CORRECT: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    COMBINED: tl.constexpr,
    PRESCALED: tl.constexpr,
    SPLIT_COV: tl.constexpr,
    ONLINE: tl.constexpr,
    LEAD: tl.constexpr,
    TAIL_SKIP: tl.constexpr,
    BYTE_FLAG: tl.constexpr,
    NORM,
):
    ITMP = ITMP.to(tl.pointer_type(tl.int32))
    KM = TMP + KM64O
    VM = TMP + VM64O
    MissIds = ITMP + MIO
    if BYTE_FLAG:
        Flag = ITMP.to(tl.pointer_type(tl.uint8)) + FLGO * 4
    else:
        Flag = ITMP + FLGO
    KK = TMP + KKO
    g = tl.program_id(0)
    h = tl.program_id(1)
    qi = tl.arange(0, BQ)
    qlocal = g * BQ + qi
    row = h * NB * 64 + qlocal
    d = tl.arange(0, 128)
    pos = row[:, None] * 128 + d[None, :]
    q = tl.load(Q + pos)
    idb = MissIds + (h * NB + g) * NMiss
    hNB = h * NB
    if ONLINE:
        m, l, a = _q1online(KM, VM, q, hNB, idb, NMiss, BQ, BK)
    else:
        # The leading tile sets the running normalizer: a true per-query
        # maximum over a non-empty subset of the same logits.
        # An exact maximum over any nonempty subset is a valid finite seed;
        # the flag/recovery path below handles a later exponential overflow.
        # A smaller tensor-core tile trims the redundant seed work while
        # retaining the same 64-center accumulation tiles.
        jj = tl.arange(0, LEAD)
        jv = jj < NMiss
        j = tl.multiple_of(tl.load(idb + jj, jv, 0), 128)
        k = tl.load(KM + j[:, None] + d[None, :], jv[:, None], 0.0)
        z = tl.where(jv[None, :], tl.dot(q, tl.trans(k)), -float("inf"))
        m = tl.max(z, 1) * SCALE
        if TAIL_SKIP:
            l, a = _q1acc_tail(KM, VM, q, hNB, idb, NMiss, z, m, BQ, BK, LEAD)
        else:
            l, a = _q1acc(KM, VM, q, hNB, idb, NMiss, m, BQ, BK)
        # Record whether this block's dynamic range outran fp32 so the
        # follow-up pass can recompute it from the exact maximum.
        chk = tl.max(l) + tl.max(tl.abs(a))
        tl.store(Flag + h * NB + g, tl.where((chk > 1.0e30) | (chk != chk), 1, 0))
    rinv = tl.fdiv(1.0, l, ieee_rounding=True)
    value = a * rinv[:, None]
    weight = (m + tl.log2(l * 64.0)) * _LN2
    if CORRECT:
        if SPLIT_COV:
            ptr = h * 32768 + d[:, None] * 128 + d[None, :]
            kvptr = ptr + 16384
        else:
            ptr = h * 32768 + d[:, None] * 256 + d[None, :]
            kvptr = ptr + 128
        if PRESCALED:
            kv = tl.load(KK + kvptr)
        else:
            kv = (tl.load(KK + kvptr).to(tl.float32) * NORM).to(tl.bfloat16)
        value += tl.dot(q, kv) * _RD
        tl.store(Out + pos, value)
        if PRESCALED:
            kk = tl.load(KK + ptr)
        else:
            kk = (tl.load(KK + ptr).to(tl.float32) * NORM).to(tl.bfloat16)
        var = tl.sum(tl.dot(q, kk) * q.to(tl.float32), 1) * (1.0 / 128)
        weight += 0.5 * tl.minimum(6.0, tl.maximum(0.0, var))
    else:
        tl.store(Out + pos, value)
    tl.store(Lse + row, weight)


@triton.jit
def _q1_inline(
    Q,
    TMP,
    ITMP,
    KM64O: tl.constexpr,
    VM64O: tl.constexpr,
    MIO: tl.constexpr,
    KKO: tl.constexpr,
    Out,
    Lse,
    NB: tl.constexpr,
    NMiss: tl.constexpr,
    CORRECT: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    PRESCALED: tl.constexpr,
    SPLIT_COV: tl.constexpr,
    LEAD: tl.constexpr,
    TAIL_SKIP: tl.constexpr,
    NORM,
):
    """Fixed-normalizer Q1 with rare exact-max recovery in the owning CTA."""
    ITMP = ITMP.to(tl.pointer_type(tl.int32))
    KM = TMP + KM64O
    VM = TMP + VM64O
    MissIds = ITMP + MIO
    KK = TMP + KKO
    g = tl.program_id(0)
    h = tl.program_id(1)
    qi = tl.arange(0, BQ)
    row = h * NB * 64 + g * BQ + qi
    d = tl.arange(0, 128)
    pos = row[:, None] * 128 + d[None, :]
    q = tl.load(Q + pos)
    idb = MissIds + (h * NB + g) * NMiss
    hNB = h * NB
    jj = tl.arange(0, LEAD)
    jv = jj < NMiss
    j = tl.multiple_of(tl.load(idb + jj, jv, 0), 128)
    k = tl.load(KM + j[:, None] + d[None, :], jv[:, None], 0.0)
    z = tl.where(jv[None, :], tl.dot(q, tl.trans(k)), -float("inf"))
    m = tl.max(z, 1) * SCALE
    if TAIL_SKIP:
        l, a = _q1acc_tail(KM, VM, q, hNB, idb, NMiss, z, m, BQ, BK, LEAD)
    else:
        l, a = _q1acc(KM, VM, q, hNB, idb, NMiss, m, BQ, BK)
    chk = tl.max(l) + tl.max(tl.abs(a))
    if (chk > 1.0e30) | (chk != chk):
        m = _q1max(KM, q, hNB, idb, NMiss, BQ, BK) * SCALE
        l, a = _q1acc(KM, VM, q, hNB, idb, NMiss, m, BQ, BK)
    rinv = tl.fdiv(1.0, l, ieee_rounding=True)
    value = a * rinv[:, None]
    weight = (m + tl.log2(l * 64.0)) * _LN2
    if CORRECT:
        if SPLIT_COV:
            ptr = h * 32768 + d[:, None] * 128 + d[None, :]
            kvptr = ptr + 16384
        else:
            ptr = h * 32768 + d[:, None] * 256 + d[None, :]
            kvptr = ptr + 128
        if PRESCALED:
            kv = tl.load(KK + kvptr)
        else:
            kv = (tl.load(KK + kvptr).to(tl.float32) * NORM).to(tl.bfloat16)
        value += tl.dot(q, kv) * _RD
        tl.store(Out + pos, value)
        if PRESCALED:
            kk = tl.load(KK + ptr)
        else:
            kk = (tl.load(KK + ptr).to(tl.float32) * NORM).to(tl.bfloat16)
        var = tl.sum(tl.dot(q, kk) * q.to(tl.float32), 1) * (1.0 / 128.0)
        weight += 0.5 * tl.minimum(6.0, tl.maximum(0.0, var))
    else:
        tl.store(Out + pos, value)
    tl.store(Lse + row, weight)


@triton.jit
def _q1fix(
    Q,
    TMP,
    ITMP,
    KM64O: tl.constexpr,
    VM64O: tl.constexpr,
    MIO: tl.constexpr,
    KKO: tl.constexpr,
    Out,
    Lse,
    FLGO: tl.constexpr,
    NB: tl.constexpr,
    NMiss: tl.constexpr,
    CORRECT: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    PRESCALED: tl.constexpr,
    SPLIT_COV: tl.constexpr,
    BYTE_FLAG: tl.constexpr,
    NORM,
    SPAN: tl.constexpr,
):
    """Recompute, from the exact per-query maximum, any block whose weights
    could not be represented against the leading-tile normalizer.

    Each program owns SPAN blocks and leaves after one flag vector when none
    of them is set, so the clean path costs a single launch."""
    ITMP = ITMP.to(tl.pointer_type(tl.int32))
    if BYTE_FLAG:
        Flag = ITMP.to(tl.pointer_type(tl.uint8)) + FLGO * 4 + tl.program_id(1) * NB
    else:
        Flag = ITMP + FLGO + tl.program_id(1) * NB
    base = tl.program_id(0) * SPAN
    gi = base + tl.arange(0, SPAN)
    if tl.sum(tl.load(Flag + gi, gi < NB, 0)) != 0:
        h = tl.program_id(1)
        KM = TMP + KM64O
        VM = TMP + VM64O
        MissIds = ITMP + MIO
        KK = TMP + KKO
        d = tl.arange(0, 128)
        qi = tl.arange(0, BQ)
        hNB = h * NB
        span = tl.minimum(SPAN, NB - base)
        for u in range(span):
            g = base + u
            if tl.load(Flag + g) != 0:
                row = hNB * 64 + g * BQ + qi
                pos = row[:, None] * 128 + d[None, :]
                q = tl.load(Q + pos)
                idb = MissIds + (hNB + g) * NMiss
                m = _q1max(KM, q, hNB, idb, NMiss, BQ, BK) * SCALE
                l, a = _q1acc(KM, VM, q, hNB, idb, NMiss, m, BQ, BK)
                rinv = tl.fdiv(1.0, l, ieee_rounding=True)
                value = a * rinv[:, None]
                weight = (m + tl.log2(l * 64.0)) * _LN2
                if CORRECT:
                    if SPLIT_COV:
                        ptr = h * 32768 + d[:, None] * 128 + d[None, :]
                        kvptr = ptr + 16384
                    else:
                        ptr = h * 32768 + d[:, None] * 256 + d[None, :]
                        kvptr = ptr + 128
                    if PRESCALED:
                        kv = tl.load(KK + kvptr)
                    else:
                        kv = (tl.load(KK + kvptr).to(tl.float32) * NORM).to(tl.bfloat16)
                    value += tl.dot(q, kv) * _RD
                    if PRESCALED:
                        kk = tl.load(KK + ptr)
                    else:
                        kk = (tl.load(KK + ptr).to(tl.float32) * NORM).to(tl.bfloat16)
                    var = tl.sum(tl.dot(q, kk) * q.to(tl.float32), 1) * (1.0 / 128)
                    weight += 0.5 * tl.minimum(6.0, tl.maximum(0.0, var))
                tl.store(Out + pos, value)
                tl.store(Lse + row, weight)


# ---------------------------------------------------------------- paired Q1
@triton.jit
def _radix_sel(
    ukey,
    valid,
    Keep: tl.constexpr,
    CB: tl.constexpr,
    BLOCK: tl.constexpr,
    BYTE_RADIX: tl.constexpr,
):
    """Exact fixed-budget top-Keep selection, smaller index wins on ties."""
    idx = tl.arange(0, BLOCK)
    prefix = tl.zeros((), tl.uint32)
    remaining = Keep
    done = False
    thr = tl.zeros((), tl.uint32)
    if BYTE_RADIX:
        bins = tl.arange(0, 256)
        active = valid
        nact = CB
        for sh in tl.static_range(24, -1, -8):
            if not done:
                digit = ((ukey >> sh) & 255).to(tl.int32)
                hist = tl.histogram(tl.where(active, digit, 0), 256)
                total = tl.sum(hist)
                suffix = total - (tl.cumsum(hist, 0) - hist)
                threshold = tl.max(tl.where(suffix >= remaining, bins, -1))
                above = tl.sum(tl.where(bins > threshold, hist, 0))
                remaining -= above
                prefix |= threshold.to(tl.uint32) << sh
                nact = tl.sum(tl.where(bins == threshold, hist, 0)) - tl.where(
                    threshold == 0, BLOCK - nact, 0
                )
                active = active & (digit == threshold)
                if nact == remaining:
                    thr = tl.min(tl.where(active, ukey, 0xFFFFFFFF))
                    done = True
    else:
        for bit in tl.static_range(31, -1, -1):
            cand = prefix | (tl.full((), 1, tl.uint32) << bit)
            cnt = tl.sum(tl.where(ukey >= cand, 1, 0))
            prefix = tl.where(cnt >= Keep, cand, prefix)
    if done:
        sel = (ukey >= thr) & valid
    else:
        gt = (ukey > prefix) & valid
        eq = (ukey == prefix) & valid
        if not BYTE_RADIX:
            remaining -= tl.sum(tl.where(gt, 1, 0))
        rank = tl.cumsum(tl.where(eq, 1, 0), 0) - tl.where(eq, 1, 0)
        sel = gt | (eq & (rank < remaining))
    return sel


@triton.jit
def _prot_one(OQ, Inv, blk, h, C: tl.constexpr, PF: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    prot = tl.zeros((BLOCK,), tl.int1)
    for dt in tl.static_range(3):
        for q16 in tl.static_range(4):
            cell = tl.load(OQ + h * C * 16 + blk * 64 + q16 * 16 + 8).to(tl.int32)
            tgt = cell + (dt - 1) * PF * 16
            ok = (tgt >= 0) & (tgt < C * 16)
            col = tl.load(Inv + h * C * 16 + tgt, ok, -1).to(tl.int32)
            prot = prot | ((idx == col) & ok)
    return prot


@triton.jit
def _selectp(
    S,
    SO: tl.constexpr,
    MissIds,
    MIO: tl.constexpr,
    UCNT,
    UCO: tl.constexpr,
    Ids,
    OQ,
    Inv,
    Cov,
    CVO: tl.constexpr,
    Norm: tl.constexpr,
    Keep: tl.constexpr,
    C: tl.constexpr,
    CB: tl.constexpr,
    PF: tl.constexpr,
    NPAIR: tl.constexpr,
    UCAP: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    INLINE_PROTECT: tl.constexpr,
    BYTE_RADIX: tl.constexpr,
    SCALE_COV: tl.constexpr,
):
    """Select two adjacent Q64 blocks and emit their shared missed-center list.

    The list is ordered so that the centers missed by both blocks come first;
    a 128-query Q1 tile can then run that prefix with no membership test at
    all.  Only three prefix scans are needed: the one-sided group positions
    follow from the two selection scans, because each block misses exactly
    CB-Keep centers."""
    S = S.to(tl.pointer_type(tl.int32)) + SO
    MissIds = MissIds.to(tl.pointer_type(tl.int32)) + MIO
    UCNT = UCNT.to(tl.pointer_type(tl.int32)) + UCO
    Inv = Inv.to(tl.pointer_type(tl.int32))
    pair = tl.program_id(0)
    h = tl.program_id(1)
    idx = tl.arange(0, BLOCK)
    valid = idx < CB
    b0 = pair * 2
    b1 = b0 + 1
    full = tl.full((BLOCK,), 0xFFFFFFFF, tl.uint32)
    k0 = tl.load(S + (h * CB + b0) * CB + idx, valid, 0).to(tl.uint32, bitcast=True)
    if INLINE_PROTECT:
        k0 = tl.where(_prot_one(OQ, Inv, b0, h, C, PF, BLOCK), full, k0)
    sel0 = _radix_sel(k0, valid, Keep, CB, BLOCK, BYTE_RADIX)
    k1 = tl.load(S + (h * CB + b1) * CB + idx, valid, 0).to(tl.uint32, bitcast=True)
    if INLINE_PROTECT:
        k1 = tl.where(_prot_one(OQ, Inv, b1, h, C, PF, BLOCK), full, k1)
    sel1 = _radix_sel(k1, valid, Keep, CB, BLOCK, BYTE_RADIX)
    s0i = tl.where(sel0, 1, 0)
    s1i = tl.where(sel1, 1, 0)
    if BLOCK <= 32768:
        # Both selection ranks ride in one prefix scan: the per-block counts
        # never reach 2**16, so the low and high halves cannot collide.
        pk = tl.cumsum(s0i + (s1i << 16), 0)
        p0 = (pk & 0xFFFF) - s0i
        p1 = (pk >> 16) - s1i
    else:
        p0 = tl.cumsum(s0i, 0) - s0i
        p1 = tl.cumsum(s1i, 0) - s1i
    tl.store(Ids + (h * CB + b0) * Keep + p0, idx, sel0)
    tl.store(Ids + (h * CB + b1) * Keep + p1, idx, sel1)
    ga = valid & ~sel0 & ~sel1
    ai = tl.where(ga, 1, 0)
    pa = tl.cumsum(ai, 0) - ai
    na = tl.sum(ai)
    nm: tl.constexpr = CB - Keep
    # idx - p0 counts the centers before idx that block 0 misses, so the
    # one-sided ranks need no scan of their own.
    ub = na + (idx - p0 - pa)
    uc = nm + (idx - p1 - pa)
    upos = tl.where(ga, pa, tl.where(sel1, ub, uc))
    u = valid & ~(sel0 & sel1)
    bits = tl.where(sel0, 0, 1) + tl.where(sel1, 0, 2)
    tl.store(MissIds + (h * NPAIR + pair) * UCAP + upos, (h * CB + idx) * 128 + bits, u)
    nu = 2 * nm - na
    nup = ((nu + 63) // 64) * 64
    pidx = tl.arange(0, 64)
    tl.store(MissIds + (h * NPAIR + pair) * UCAP + nu + pidx, 0, pidx < nup - nu)
    tl.store(UCNT + h * NPAIR + pair, nup)
    tl.store(UCNT + NPAIR * H + h * NPAIR + pair, (na // 64) * 64)
    if SCALE_COV:
        for half in tl.static_range(2):
            e = (pair * 2 + half) * BLOCK + idx
            ok = e < 32768
            cv = tl.load(Cov + CVO + h * 32768 + e, ok, 0.0).to(tl.float32)
            tl.store(Cov + CVO + h * 32768 + e, (cv * Norm).to(tl.bfloat16), ok)
            if 2 * NPAIR * BLOCK < 32768:
                e2 = e + 2 * NPAIR * BLOCK
                ok2 = e2 < 32768
                cv2 = tl.load(Cov + CVO + h * 32768 + e2, ok2, 0.0).to(tl.float32)
                tl.store(Cov + CVO + h * 32768 + e2, (cv2 * Norm).to(tl.bfloat16), ok2)


@triton.jit
def _selectpf(
    S,
    SO: tl.constexpr,
    Ids,
    OQ,
    Inv,
    Cov,
    CVO: tl.constexpr,
    Norm: tl.constexpr,
    Keep: tl.constexpr,
    C: tl.constexpr,
    CB: tl.constexpr,
    PF: tl.constexpr,
    NPAIR: tl.constexpr,
    UCAP: tl.constexpr,
    BLOCK: tl.constexpr,
    INLINE_PROTECT: tl.constexpr,
    BYTE_RADIX: tl.constexpr,
    SCALE_COV: tl.constexpr,
):
    """Select one Q64 block and leave its selected-prefix ranks in place."""
    S = S.to(tl.pointer_type(tl.int32)) + SO
    Inv = Inv.to(tl.pointer_type(tl.int32))
    blk = tl.program_id(0)
    h = tl.program_id(1)
    pair = blk // 2
    half = blk & 1
    idx = tl.arange(0, BLOCK)
    valid = idx < CB
    row = (h * CB + blk) * CB
    key = tl.load(S + row + idx, valid, 0).to(tl.uint32, bitcast=True)
    if INLINE_PROTECT:
        full = tl.full((BLOCK,), 0xFFFFFFFF, tl.uint32)
        key = tl.where(_prot_one(OQ, Inv, blk, h, C, PF, BLOCK), full, key)
    sel = _radix_sel(key, valid, Keep, CB, BLOCK, BYTE_RADIX)
    si = tl.where(sel, 1, 0)
    pos = tl.cumsum(si, 0) - si
    tl.store(Ids + (h * CB + blk) * Keep + pos, idx, sel)
    tl.store(S + row + idx, (pos << 1) | si, valid)
    if SCALE_COV:
        e = blk * BLOCK + idx
        ok = e < 32768
        cv = tl.load(Cov + CVO + h * 32768 + e, ok, 0.0).to(tl.float32)
        tl.store(Cov + CVO + h * 32768 + e, (cv * Norm).to(tl.bfloat16), ok)
        if CB * BLOCK < 32768:
            e2 = e + CB * BLOCK
            ok2 = e2 < 32768
            cv2 = tl.load(Cov + CVO + h * 32768 + e2, ok2, 0.0).to(tl.float32)
            tl.store(Cov + CVO + h * 32768 + e2, (cv2 * Norm).to(tl.bfloat16), ok2)


@triton.jit
def _pairmerge(
    S,
    SO: tl.constexpr,
    PairBuf,
    PBO: tl.constexpr,
    UCNT,
    UCO: tl.constexpr,
    CB: tl.constexpr,
    NMISS: tl.constexpr,
    NPAIR: tl.constexpr,
    UCAP: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Build a common-first union from two selected-rank marker rows."""
    S = S.to(tl.pointer_type(tl.int32)) + SO
    PairBuf = PairBuf.to(tl.pointer_type(tl.int32)) + PBO
    UCNT = UCNT.to(tl.pointer_type(tl.int32)) + UCO
    pair = tl.program_id(0)
    h = tl.program_id(1)
    idx = tl.arange(0, BLOCK)
    valid = idx < CB
    b0 = pair * 2
    b1 = b0 + 1
    base = (h * NPAIR + pair) * UCAP
    r0 = tl.load(S + (h * CB + b0) * CB + idx, valid, 0)
    r1 = tl.load(S + (h * CB + b1) * CB + idx, valid, 0)
    sel0 = (r0 & 1) != 0
    sel1 = (r1 & 1) != 0
    p0 = r0 >> 1
    p1 = r1 >> 1
    common = valid & ~sel0 & ~sel1
    ai = tl.where(common, 1, 0)
    pa = tl.cumsum(ai, 0) - ai
    na = tl.sum(ai)
    pos0 = na + (idx - p0 - pa)
    pos1 = NMISS + (idx - p1 - pa)
    pos = tl.where(common, pa, tl.where(sel1, pos0, pos1))
    live = valid & ~(sel0 & sel1)
    bits = tl.where(sel0, 0, 1) + tl.where(sel1, 0, 2)
    tl.store(PairBuf + base + pos, (h * CB + idx) * 128 + bits, live)
    nu = 2 * NMISS - na
    nup = ((nu + 63) // 64) * 64
    pidx = tl.arange(0, 64)
    tl.store(PairBuf + base + nu + pidx, 0, pidx < nup - nu)
    tl.store(UCNT + h * NPAIR + pair, nup)
    tl.store(UCNT + NPAIR * H + h * NPAIR + pair, (na // 64) * 64)


@triton.jit
def _q1pmax(KM, q, idb, U, lo, BQ: tl.constexpr, BK: tl.constexpr):
    """Exact per-query maximum over the live entries of the shared list."""
    d = tl.arange(0, 128)
    mr = tl.full((BQ,), -float("inf"), tl.float32)
    for start in range(0, U, BK):
        jj = start + tl.arange(0, BK)
        raw = tl.load(idb + jj)
        j = tl.multiple_of(raw & (-128), 128)
        live = tl.where(lo, (raw & 1)[None, :] != 0, (raw & 2)[None, :] != 0)
        k = tl.load(KM + j[:, None] + d[None, :])
        z = tl.where(live, tl.dot(q, tl.trans(k)), -float("inf"))
        mr = tl.maximum(mr, tl.max(z, 1))
    return mr


@triton.jit
def _q1pacc(KM, VM, q, idb, U, lo, m, BQ: tl.constexpr, BK: tl.constexpr):
    d = tl.arange(0, 128)
    l = tl.zeros((BQ,), tl.float32)
    a = tl.zeros((BQ, 128), tl.float32)
    for start in range(0, U, BK):
        jj = start + tl.arange(0, BK)
        raw = tl.load(idb + jj)
        j = tl.multiple_of(raw & (-128), 128)
        live = tl.where(lo, (raw & 1)[None, :] != 0, (raw & 2)[None, :] != 0)
        off = j[:, None] + d[None, :]
        k = tl.load(KM + off)
        z = tl.where(live, tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
        p = tl.exp2(z - m[:, None])
        l += tl.sum(p, 1)
        v = tl.load(VM + off)
        a = tl.dot(p.to(tl.bfloat16), v, a)
    return l, a


@triton.jit
def _q1ptail(
    KM,
    VM,
    q,
    idb,
    AF,
    U,
    lo,
    z0,
    m,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    PREFETCH_V: tl.constexpr,
):
    """Accumulate the shared list: AF both-missed centers with no membership
    test, then the one-sided remainder under the stored two-bit mask."""
    d = tl.arange(0, 128)
    jj0 = tl.arange(0, BK)
    j0 = tl.multiple_of(tl.load(idb + jj0) & (-128), 128)
    p0 = tl.exp2(z0 * SCALE - m[:, None])
    l = tl.sum(p0, 1)
    v0 = tl.load(VM + j0[:, None] + d[None, :])
    a = tl.dot(p0.to(tl.bfloat16), v0)
    for start in range(BK, AF, BK):
        jj = start + tl.arange(0, BK)
        j = tl.multiple_of(tl.load(idb + jj) & (-128), 128)
        off = j[:, None] + d[None, :]
        k = tl.load(KM + off)
        if PREFETCH_V:
            v = tl.load(VM + off)
        p = tl.exp2(tl.dot(q, tl.trans(k)) * SCALE - m[:, None])
        l += tl.sum(p, 1)
        if not PREFETCH_V:
            v = tl.load(VM + off)
        a = tl.dot(p.to(tl.bfloat16), v, a)
    for start in range(AF, U, BK):
        jj = start + tl.arange(0, BK)
        raw = tl.load(idb + jj)
        j = tl.multiple_of(raw & (-128), 128)
        g0 = tl.where((raw & 1) != 0, 0.0, float("inf"))
        g1 = tl.where((raw & 2) != 0, 0.0, float("inf"))
        mm = m[:, None] + tl.where(lo, g0[None, :], g1[None, :])
        off = j[:, None] + d[None, :]
        k = tl.load(KM + off)
        if PREFETCH_V:
            v = tl.load(VM + off)
        p = tl.exp2(tl.dot(q, tl.trans(k)) * SCALE - mm)
        l += tl.sum(p, 1)
        if not PREFETCH_V:
            v = tl.load(VM + off)
        a = tl.dot(p.to(tl.bfloat16), v, a)
    return l, a


@triton.jit
def _q1p_epi(
    Q,
    q,
    a,
    l,
    m,
    KK,
    h,
    d,
    pos,
    Out,
    Lse,
    row,
    BQ: tl.constexpr,
    CORRECT: tl.constexpr,
    PRESCALED: tl.constexpr,
    SPLIT_COV: tl.constexpr,
    NORM,
):
    """Wide epilogue: the correction MMA reuses the normalized average as its
    own accumulator and the quadratic form runs in two 64-column passes, so no
    second full 128x128 FP32 tile is ever live."""
    rinv = tl.fdiv(1.0, l, ieee_rounding=True)
    value = a * rinv[:, None]
    weight = (m + tl.log2(l * 64.0)) * _LN2
    if CORRECT:
        if SPLIT_COV:
            kvptr = h * 32768 + d[:, None] * 128 + d[None, :] + 16384
        else:
            kvptr = h * 32768 + d[:, None] * 256 + d[None, :] + 128
        if PRESCALED:
            kv = tl.load(KK + kvptr)
        else:
            kv = (tl.load(KK + kvptr).to(tl.float32) * NORM).to(tl.bfloat16)
        value = tl.dot(q, kv, value * 11.313708498984761) * _RD
        tl.store(Out + pos, value)
        var = tl.zeros((BQ,), tl.float32)
        for c0 in tl.static_range(2):
            cs = c0 * 64 + tl.arange(0, 64)
            if SPLIT_COV:
                kkp = h * 32768 + d[:, None] * 128 + cs[None, :]
            else:
                kkp = h * 32768 + d[:, None] * 256 + cs[None, :]
            if PRESCALED:
                kk = tl.load(KK + kkp)
            else:
                kk = (tl.load(KK + kkp).to(tl.float32) * NORM).to(tl.bfloat16)
            qs = tl.load(Q + row[:, None] * 128 + cs[None, :])
            var += tl.sum(tl.dot(q, kk) * qs.to(tl.float32), 1)
        var *= 1.0 / 128.0
        weight += 0.5 * tl.minimum(6.0, tl.maximum(0.0, var))
    else:
        tl.store(Out + pos, value)
    tl.store(Lse + row, weight)


@triton.jit
def _q1p(
    Q,
    TMP,
    ITMP,
    KM64O: tl.constexpr,
    VM64O: tl.constexpr,
    MIO: tl.constexpr,
    UCO: tl.constexpr,
    FLGO: tl.constexpr,
    KKO: tl.constexpr,
    Out,
    Lse,
    NB: tl.constexpr,
    NPAIR: tl.constexpr,
    UCAP: tl.constexpr,
    H: tl.constexpr,
    CORRECT: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    PRESCALED: tl.constexpr,
    SPLIT_COV: tl.constexpr,
    NORM,
):
    """128-query Q1 over the paired blocks' shared missed-center list."""
    ITMP = ITMP.to(tl.pointer_type(tl.int32))
    KM = TMP + KM64O
    VM = TMP + VM64O
    MissIds = ITMP + MIO
    UCNT = ITMP + UCO
    Flag = ITMP + FLGO
    KK = TMP + KKO
    g = tl.program_id(0)
    h = tl.program_id(1)
    qi = tl.arange(0, BQ)
    row = h * NB * 64 + g * BQ + qi
    d = tl.arange(0, 128)
    pos = row[:, None] * 128 + d[None, :]
    q = tl.load(Q + pos)
    idb = MissIds + (h * NPAIR + g) * UCAP
    u = tl.load(UCNT + h * NPAIR + g)
    afull = tl.load(UCNT + NPAIR * H + h * NPAIR + g)
    lo = (qi < 64)[:, None]
    jj = tl.arange(0, BK)
    j = tl.multiple_of(tl.load(idb + jj) & (-128), 128)
    k = tl.load(KM + j[:, None] + d[None, :])
    z = tl.dot(q, tl.trans(k))
    m = tl.max(z, 1) * SCALE
    l, a = _q1ptail(KM, VM, q, idb, afull, u, lo, z, m, BQ, BK, H == 3)
    chk = tl.max(l) + tl.max(tl.abs(a))
    if (chk > 1.0e30) | (chk != chk):
        m = _q1pmax(KM, q, idb, u, lo, BQ, BK) * SCALE
        l, a = _q1pacc(KM, VM, q, idb, u, lo, m, BQ, BK)
    _q1p_epi(
        Q,
        q,
        a,
        l,
        m,
        KK,
        h,
        d,
        pos,
        Out,
        Lse,
        row,
        BQ,
        CORRECT,
        PRESCALED,
        SPLIT_COV,
        NORM,
    )


@triton.jit
def _samp(
    X, S, Lock, H: tl.constexpr, STEP: tl.constexpr, NS: tl.constexpr, BS: tl.constexpr
):
    pid = tl.program_id(0)
    g = tl.program_id(1)
    if pid == 0:
        tl.store(Lock + 64 + g * 32, 0)
        tl.store(Lock + 64 + g * 32 + 16, 0)
        if g == 0:
            lh = tl.arange(0, 8)
            tl.store(Lock + 8 + lh, tl.zeros((8,), tl.int32))
    part = g // H
    head = g % H
    s = pid * BS + tl.arange(0, BS)
    msk = s < NS
    d = tl.arange(0, 128)
    src = (((s * STEP) * H + head) * 3 + part) * 128
    val = tl.load(X + src[:, None] + d[None, :], msk[:, None], 0.0)
    tl.store(S + (g * NS + s)[:, None] * 128 + d[None, :], val, msk[:, None])


@triton.jit
def _mmA(
    M,
    U,
    UO: tl.constexpr,
    T,
    TO: tl.constexpr,
    MScale: tl.constexpr,
    FIRST: tl.constexpr,
    RM: tl.constexpr,
):
    """Row slice of t = mq @ u; each dot retains the same K order."""
    T = T + TO
    U = U + UO
    hh = tl.program_id(0)
    p = tl.program_id(1)
    i = p * RM + tl.arange(0, RM)
    k = tl.arange(0, 128)
    e = tl.arange(0, 16)
    if FIRST:
        u = tl.load(U + k[:, None] * 8 + e[None, :], e[None, :] < 8, 0.0)
    else:
        u = tl.load(U + hh * 1024 + k[:, None] * 8 + e[None, :], e[None, :] < 8, 0.0)
    mq = tl.load(M + hh * 16384 + i[:, None] * 128 + k[None, :]) * MScale
    t = tl.dot(mq, u, input_precision="ieee")
    tl.store(T + hh * 1024 + i[:, None] * 8 + e[None, :], t, e[None, :] < 8)


@triton.jit
def _mmB(
    M,
    T,
    TO: tl.constexpr,
    Z,
    ZO: tl.constexpr,
    H: tl.constexpr,
    MScale: tl.constexpr,
    RM: tl.constexpr,
):
    """Row slice of z = mk @ t."""
    T = T + TO
    Z = Z + ZO
    hh = tl.program_id(0)
    p = tl.program_id(1)
    i = p * RM + tl.arange(0, RM)
    k = tl.arange(0, 128)
    e = tl.arange(0, 16)
    t = tl.load(T + hh * 1024 + k[:, None] * 8 + e[None, :], e[None, :] < 8, 0.0)
    mk = tl.load(M + (H + hh) * 16384 + i[:, None] * 128 + k[None, :]) * MScale
    z = tl.dot(mk, t, input_precision="ieee")
    tl.store(Z + hh * 1024 + i[:, None] * 8 + e[None, :], z, e[None, :] < 8)


@triton.jit
def _rnorm(
    Z,
    ZO: tl.constexpr,
    Basis,
    U,
    UO: tl.constexpr,
    LN,
    LNO: tl.constexpr,
    TNORM: tl.constexpr,
):
    """ln = column L2 norms of z; u = z / ln, falling back to the basis."""
    hh = tl.program_id(0)
    i = tl.arange(0, 128)
    e = tl.arange(0, 16)
    em = e < 8
    z = tl.load(Z + ZO + hh * 1024 + i[:, None] * 8 + e[None, :], em[None, :], 0.0)
    if TNORM:
        # Mirror the ATen vector_norm block layout: 32 reduction lanes, four
        # sequentially combined partials per lane, then a halving tree.
        # Mirror the ATen reduce_kernel layout: block_width 16 / block_height
        # 8, four fma-accumulated partials per lane, then a halving tree.
        d4 = tl.reshape(z, (4, 4, 8, 16))
        sx = tl.arange(0, 4)[:, None, None, None]
        g0 = tl.sum(tl.where(sx == 0, d4, 0.0), axis=0)
        g1 = tl.sum(tl.where(sx == 1, d4, 0.0), axis=0)
        g2 = tl.sum(tl.where(sx == 2, d4, 0.0), axis=0)
        g3 = tl.sum(tl.where(sx == 3, d4, 0.0), axis=0)
        av = g0 * g0
        av = av + g1 * g1
        av = av + g2 * g2
        av = av + g3 * g3
        ix = tl.arange(0, 4)[:, None, None]
        a0 = tl.sum(tl.where(ix == 0, av, 0.0), axis=0)
        a1 = tl.sum(tl.where(ix == 1, av, 0.0), axis=0)
        a2 = tl.sum(tl.where(ix == 2, av, 0.0), axis=0)
        a3 = tl.sum(tl.where(ix == 3, av, 0.0), axis=0)
        sv = ((a0 + a1) + a2) + a3
        sv = tl.sum(tl.reshape(sv, (2, 4, 16)), axis=0)
        sv = tl.sum(tl.reshape(sv, (2, 2, 16)), axis=0)
        sv = tl.sum(tl.reshape(sv, (2, 1, 16)), axis=0)
        ln = tl.sqrt_rn(tl.reshape(sv, (16,)))
    else:
        ln = tl.load(LN + LNO + hh * 8 + e, em, 1.0)
    b = tl.load(Basis + i[:, None] * 8 + e[None, :], em[None, :], 0.0)
    if TNORM:
        tl.store(LN + LNO + hh * 8 + e, ln, em)
    else:
        qq = tl.fdiv(z, tl.maximum(ln, 1e-12)[None, :], ieee_rounding=True)
        u = tl.where(ln[None, :] > 1e-12, qq, b)
        tl.store(U + UO + hh * 1024 + i[:, None] * 8 + e[None, :], u, em[None, :])


@triton.jit
def _gram(
    U, UO: tl.constexpr, T, TO: tl.constexpr, REG, RO: tl.constexpr, RIDGE: tl.constexpr
):
    """reg = sym(u^T t) with the optional relative ridge on the diagonal."""
    hh = tl.program_id(0)
    i = tl.arange(0, 128)
    e = tl.arange(0, 16)
    j = tl.arange(0, 16)
    em = e < 8
    u = tl.load(U + UO + hh * 1024 + i[:, None] * 8 + e[None, :], em[None, :], 0.0)
    t = tl.load(T + TO + hh * 1024 + i[:, None] * 8 + e[None, :], em[None, :], 0.0)
    g = tl.dot(tl.trans(u), t, input_precision="ieee")
    s = (g + tl.trans(g)) * 0.5
    if RIDGE:
        diag = tl.sum(
            tl.where((e[:, None] == j[None, :]) & (e[:, None] < 8), g, 0.0), axis=1
        )
        ridge = tl.maximum(_dmean(diag) * 0.125 * 1e-4, 1e-8)
        s += tl.where(e[:, None] == j[None, :], ridge, 0.0)
    tl.store(
        REG + RO + hh * 64 + e[:, None] * 8 + j[None, :],
        s,
        (e[:, None] < 8) & (j[None, :] < 8),
    )


@triton.jit
def _vnorm(z):
    """Column L2 norms of a (128,16) tile in ATen's linalg_vector_norm order:
    four FMA accumulators over the reduction index modulo four, combined
    ((a0+a1)+a2)+a3, then a correctly rounded square root.

    One permute moves the reduction index into the fast axis so each chain
    step is a register-level slice instead of a masked reduction."""
    zp = tl.permute(tl.reshape(z, (32, 4, 16)), (1, 2, 0))
    t_ = tl.reshape(zp, (64, 2, 2, 2, 2, 2))
    v0, v1 = tl.split(t_)
    v00, v01 = tl.split(v0)
    v10, v11 = tl.split(v1)
    v000, v001 = tl.split(v00)
    v010, v011 = tl.split(v01)
    v100, v101 = tl.split(v10)
    v110, v111 = tl.split(v11)
    v0000, v0001 = tl.split(v000)
    v0010, v0011 = tl.split(v001)
    v0100, v0101 = tl.split(v010)
    v0110, v0111 = tl.split(v011)
    v1000, v1001 = tl.split(v100)
    v1010, v1011 = tl.split(v101)
    v1100, v1101 = tl.split(v110)
    v1110, v1111 = tl.split(v111)
    v00000, v00001 = tl.split(v0000)
    v00010, v00011 = tl.split(v0001)
    v00100, v00101 = tl.split(v0010)
    v00110, v00111 = tl.split(v0011)
    v01000, v01001 = tl.split(v0100)
    v01010, v01011 = tl.split(v0101)
    v01100, v01101 = tl.split(v0110)
    v01110, v01111 = tl.split(v0111)
    v10000, v10001 = tl.split(v1000)
    v10010, v10011 = tl.split(v1001)
    v10100, v10101 = tl.split(v1010)
    v10110, v10111 = tl.split(v1011)
    v11000, v11001 = tl.split(v1100)
    v11010, v11011 = tl.split(v1101)
    v11100, v11101 = tl.split(v1110)
    v11110, v11111 = tl.split(v1111)
    acc = tl.zeros((64,), tl.float32)
    acc = tl.math.fma(v00000, v00000, acc)
    acc = tl.math.fma(v10000, v10000, acc)
    acc = tl.math.fma(v01000, v01000, acc)
    acc = tl.math.fma(v11000, v11000, acc)
    acc = tl.math.fma(v00100, v00100, acc)
    acc = tl.math.fma(v10100, v10100, acc)
    acc = tl.math.fma(v01100, v01100, acc)
    acc = tl.math.fma(v11100, v11100, acc)
    acc = tl.math.fma(v00010, v00010, acc)
    acc = tl.math.fma(v10010, v10010, acc)
    acc = tl.math.fma(v01010, v01010, acc)
    acc = tl.math.fma(v11010, v11010, acc)
    acc = tl.math.fma(v00110, v00110, acc)
    acc = tl.math.fma(v10110, v10110, acc)
    acc = tl.math.fma(v01110, v01110, acc)
    acc = tl.math.fma(v11110, v11110, acc)
    acc = tl.math.fma(v00001, v00001, acc)
    acc = tl.math.fma(v10001, v10001, acc)
    acc = tl.math.fma(v01001, v01001, acc)
    acc = tl.math.fma(v11001, v11001, acc)
    acc = tl.math.fma(v00101, v00101, acc)
    acc = tl.math.fma(v10101, v10101, acc)
    acc = tl.math.fma(v01101, v01101, acc)
    acc = tl.math.fma(v11101, v11101, acc)
    acc = tl.math.fma(v00011, v00011, acc)
    acc = tl.math.fma(v10011, v10011, acc)
    acc = tl.math.fma(v01011, v01011, acc)
    acc = tl.math.fma(v11011, v11011, acc)
    acc = tl.math.fma(v00111, v00111, acc)
    acc = tl.math.fma(v10111, v10111, acc)
    acc = tl.math.fma(v01111, v01111, acc)
    acc = tl.math.fma(v11111, v11111, acc)
    a4 = tl.reshape(acc, (4, 16))
    ri = tl.arange(0, 4)[:, None]
    b0 = tl.sum(tl.where(ri == 0, a4, 0.0), axis=0)
    b1 = tl.sum(tl.where(ri == 1, a4, 0.0), axis=0)
    b2 = tl.sum(tl.where(ri == 2, a4, 0.0), axis=0)
    b3 = tl.sum(tl.where(ri == 3, a4, 0.0), axis=0)
    return tl.sqrt_rn(((b0 + b1) + b2) + b3)


@triton.jit
def _dchol(a, e, j, M1: tl.constexpr):
    """Right-looking Cholesky of an 8x8 SPD tile, matching the cuSOLVER
    library order. A batch of several matrices normalizes each column by the
    correctly rounded reciprocal of the square root of its pivot; a single
    matrix normalizes by the approximate reciprocal square root and forms the
    diagonal as the pivot times that reciprocal. Both then apply a fused
    rank-one update to the trailing block."""
    lo = tl.zeros((16, 16), tl.float32)
    one = tl.full((16,), 1.0, tl.float32)
    for k in tl.static_range(8):
        col = tl.sum(tl.where(j[None, :] == k, a, 0.0), axis=1)
        akk = tl.sum(tl.where(e == k, col, 0.0))
        if M1:
            ra = tl.rsqrt(akk)
            d = akk * ra
            cd = col * ra
        else:
            d = tl.sqrt_rn(akk)
            cd = col * tl.fdiv(one, one * d, ieee_rounding=True)
        lk = tl.where(e == k, d, tl.where(e > k, cd, 0.0))
        lo = lo + tl.where(j[None, :] == k, lk[:, None], 0.0)
        a = a - lk[:, None] * lk[None, :]
    return lo


@triton.jit
def _rsolve(u0, lo, e, j):
    """x with x L^T = u0 for lower-triangular L, by the column-oriented
    forward substitution cuBLAS uses: one IEEE division per column, then a
    fused rank-one update of the trailing columns."""
    cur = u0
    x = tl.zeros((128, 16), tl.float32)
    for jj in tl.static_range(8):
        lcol = tl.sum(tl.where(j[None, :] == jj, lo, 0.0), axis=1)
        ljj = tl.sum(tl.where(e == jj, lcol, 0.0))
        cj = tl.sum(tl.where(e[None, :] == jj, cur, 0.0), axis=1)
        xj = tl.fdiv(cj, tl.full((128,), 1.0, tl.float32) * ljj, ieee_rounding=True)
        x = x + tl.where(e[None, :] == jj, xj[:, None], 0.0)
        cur = cur - xj[:, None] * tl.where(e > jj, lcol, 0.0)[None, :]
    return x


@triton.jit
def _dmean(diag):
    """Trace sum in ATen's reduction order: four accumulators over the
    reduction index modulo four, combined ((a0+a1)+a2)+a3."""
    a = tl.sum(tl.reshape(diag, (4, 4)), axis=0)
    ai = tl.arange(0, 4)
    a0 = tl.sum(tl.where(ai == 0, a, 0.0))
    a1 = tl.sum(tl.where(ai == 1, a, 0.0))
    a2 = tl.sum(tl.where(ai == 2, a, 0.0))
    a3 = tl.sum(tl.where(ai == 3, a, 0.0))
    return ((a0 + a1) + a2) + a3


@triton.jit
def _gbar(Lock, HH, Goal: tl.constexpr, HEAD_LOCAL: tl.constexpr):
    """Arrive-and-wait on a global or padded per-head counter."""
    tl.debug_barrier()
    one = tl.arange(0, 1)
    if HEAD_LOCAL:
        ptr = Lock + 64 + HH * 32 + one
    else:
        ptr = Lock + 8 + one
    c = tl.atomic_add(ptr, 1, sem="release", scope="gpu")
    v = tl.max(c) + 1
    while v < Goal:
        v = tl.max(tl.load(ptr, volatile=True))
    tl.debug_barrier()


@triton.jit
def _glast(Lock, HH, Goal: tl.constexpr):
    """Release each producer and identify the last per-head arrival."""
    tl.debug_barrier()
    one = tl.arange(0, 1)
    ptr = Lock + 64 + HH * 32 + one
    c = tl.atomic_add(ptr, 1, sem="acq_rel", scope="gpu")
    return tl.max(c) + 1 == Goal


@triton.jit
def _glast_stats(Lock, HH, Goal: tl.constexpr):
    """Last-producer election in a counter slot disjoint from Ritz barriers."""
    tl.debug_barrier()
    one = tl.arange(0, 1)
    ptr = Lock + 64 + HH * 32 + 16 + one
    c = tl.atomic_add(ptr, 1, sem="acq_rel", scope="gpu")
    return tl.max(c) + 1 == Goal


@triton.jit
def _fab(
    M,
    Src,
    SO: tl.constexpr,
    T,
    TO: tl.constexpr,
    Z,
    ZO: tl.constexpr,
    Lock,
    LKO: tl.constexpr,
    G,
    GO: tl.constexpr,
    RGO: tl.constexpr,
    XO: tl.constexpr,
    NC: tl.constexpr,
    H: tl.constexpr,
    MScale: tl.constexpr,
    FIRST: tl.constexpr,
    RM: tl.constexpr,
    WGRAM: tl.constexpr,
    SOLVE: tl.constexpr,
    STOREX: tl.constexpr,
    HL: tl.constexpr,
    XGO: tl.constexpr = -1,
):
    """t = mq @ u, grid barrier, z = mk @ t, optional grid barrier + Gram.

    With SOLVE the Cholesky back-substitution that produces u is applied in
    every CTA from the published factor, removing a separate solve launch."""
    hh = tl.program_id(0)
    p = tl.program_id(1)
    i = p * RM + tl.arange(0, RM)
    k = tl.arange(0, 128)
    e = tl.arange(0, 16)
    j = tl.arange(0, 16)
    em = e < 8
    if FIRST:
        u = tl.load(Src + SO + k[:, None] * 8 + e[None, :], em[None, :], 0.0)
    else:
        u0 = tl.load(
            Src + SO + hh * 1024 + k[:, None] * 8 + e[None, :], em[None, :], 0.0
        )
        if SOLVE:
            lo = tl.load(
                G + RGO + hh * 64 + e[:, None] * 8 + j[None, :],
                (e[:, None] < 8) & (j[None, :] < 8),
                0.0,
            )
            u = _rsolve(u0, lo, e, j)
            if STOREX:
                if p == 0:
                    tl.store(
                        Z + XO + hh * 1024 + k[:, None] * 8 + e[None, :], u, em[None, :]
                    )
        else:
            u = u0
    mq = tl.load(M + hh * 16384 + i[:, None] * 128 + k[None, :]) * MScale
    t = tl.dot(mq, u, input_precision="ieee")
    tl.store(T + TO + hh * 1024 + i[:, None] * 8 + e[None, :], t, em[None, :])
    _gbar(Lock, hh, LKO, HL)
    tt = tl.load(
        T + TO + hh * 1024 + k[:, None] * 8 + e[None, :],
        em[None, :],
        0.0,
        cache_modifier=".cg",
    )
    mk = tl.load(M + (H + hh) * 16384 + i[:, None] * 128 + k[None, :]) * MScale
    zz = tl.dot(mk, tt, input_precision="ieee")
    tl.store(Z + ZO + hh * 1024 + i[:, None] * 8 + e[None, :], zz, em[None, :])
    if WGRAM:
        if HL:
            do_gram = _glast(Lock, hh, LKO + (128 // RM))
        else:
            _gbar(Lock, hh, LKO + NC, False)
            do_gram = p == 0
        if do_gram:
            z2 = tl.load(
                Z + ZO + hh * 1024 + k[:, None] * 8 + e[None, :],
                em[None, :],
                0.0,
                cache_modifier=".cg",
            )
            vv = tl.load(
                T + TO + hh * 1024 + k[:, None] * 8 + e[None, :],
                em[None, :],
                0.0,
                cache_modifier=".cg",
            )
            gm = tl.dot(tl.trans(vv), z2, input_precision="ieee")
            s = (gm + tl.trans(gm)) * 0.5
            tl.store(
                G + GO + hh * 64 + e[:, None] * 8 + j[None, :],
                s,
                (e[:, None] < 8) & (j[None, :] < 8),
            )
            if XGO >= 0:
                # Second copy in the column-major slot the symmetric solve
                # factorizes in place, so no transposing copy is needed.
                tl.store(
                    G + XGO + hh * 64 + e[:, None] * 8 + j[None, :],
                    s,
                    (e[:, None] < 8) & (j[None, :] < 8),
                )


@triton.jit
def _fabng(
    M,
    Src,
    SO: tl.constexpr,
    T,
    TO: tl.constexpr,
    Z,
    ZO: tl.constexpr,
    Lock,
    LKO: tl.constexpr,
    G,
    GO: tl.constexpr,
    RGO: tl.constexpr,
    Basis,
    U,
    UO: tl.constexpr,
    NC: tl.constexpr,
    H: tl.constexpr,
    MScale: tl.constexpr,
    FIRST: tl.constexpr,
    RM: tl.constexpr,
    SOLVE: tl.constexpr,
    TCHOL: tl.constexpr,
    CH1: tl.constexpr,
    HL: tl.constexpr,
):
    """One power product and its normalization/regularized Gram in one launch."""
    hh = tl.program_id(0)
    p = tl.program_id(1)
    i = p * RM + tl.arange(0, RM)
    k = tl.arange(0, 128)
    e = tl.arange(0, 16)
    j = tl.arange(0, 16)
    em = e < 8
    m8 = (e[:, None] < 8) & (j[None, :] < 8)
    S: tl.constexpr = (128 // RM) if HL else NC
    mq = tl.load(M + hh * 16384 + i[:, None] * 128 + k[None, :]) * MScale
    b = tl.load(Basis + k[:, None] * 8 + e[None, :], em[None, :], 0.0)
    if FIRST:
        u = tl.load(Src + SO + k[:, None] * 8 + e[None, :], em[None, :], 0.0)
    else:
        u0 = tl.load(
            Src + SO + hh * 1024 + k[:, None] * 8 + e[None, :], em[None, :], 0.0
        )
        if SOLVE:
            lo = tl.load(G + RGO + hh * 64 + e[:, None] * 8 + j[None, :], m8, 0.0)
            u = _rsolve(u0, lo, e, j)
        else:
            u = u0
    t = tl.dot(mq, u, input_precision="ieee")
    tl.store(T + TO + hh * 1024 + i[:, None] * 8 + e[None, :], t, em[None, :])
    _gbar(Lock, hh, LKO, HL)
    tt = tl.load(
        T + TO + hh * 1024 + k[:, None] * 8 + e[None, :],
        em[None, :],
        0.0,
        cache_modifier=".cg",
    )
    mk = tl.load(M + (H + hh) * 16384 + i[:, None] * 128 + k[None, :]) * MScale
    zz = tl.dot(mk, tt, input_precision="ieee")
    tl.store(Z + ZO + hh * 1024 + i[:, None] * 8 + e[None, :], zz, em[None, :])
    _gbar(Lock, hh, LKO + S, HL)
    z = tl.load(
        Z + ZO + hh * 1024 + k[:, None] * 8 + e[None, :],
        em[None, :],
        0.0,
        cache_modifier=".cg",
    )
    ln = _vnorm(z)
    qq = tl.fdiv(z, tl.maximum(ln, 1e-12)[None, :], ieee_rounding=True)
    u2 = tl.where(ln[None, :] > 1e-12, qq, b)
    if p == 0:
        tl.store(U + UO + hh * 1024 + k[:, None] * 8 + e[None, :], u2, em[None, :])
    t2 = tl.dot(mq, u2, input_precision="ieee")
    tl.store(T + TO + hh * 1024 + i[:, None] * 8 + e[None, :], t2, em[None, :])
    if HL:
        do_gram = _glast(Lock, hh, LKO + 2 * S)
    else:
        _gbar(Lock, hh, LKO + 2 * S, False)
        do_gram = p == 0
    if do_gram:
        tt2 = tl.load(
            T + TO + hh * 1024 + k[:, None] * 8 + e[None, :],
            em[None, :],
            0.0,
            cache_modifier=".cg",
        )
        gm = tl.dot(tl.trans(u2), tt2, input_precision="ieee")
        sg = (gm + tl.trans(gm)) * 0.5
        diag = tl.sum(
            tl.where((e[:, None] == j[None, :]) & (e[:, None] < 8), gm, 0.0), axis=1
        )
        ridge = tl.maximum(_dmean(diag) * 0.125 * 1e-4, 1e-8)
        sg += tl.where(e[:, None] == j[None, :], ridge, 0.0)
        if not TCHOL:
            sg = _dchol(tl.where(m8, sg, 0.0), e, j, CH1)
        tl.store(G + GO + hh * 64 + e[:, None] * 8 + j[None, :], sg, m8)


@triton.jit
def _fng(
    M,
    Z,
    ZO: tl.constexpr,
    LN,
    LNO: tl.constexpr,
    Basis,
    U,
    UO: tl.constexpr,
    T,
    TO: tl.constexpr,
    REG,
    RO: tl.constexpr,
    Lock,
    LKO: tl.constexpr,
    NC: tl.constexpr,
    MScale: tl.constexpr,
    RM: tl.constexpr,
    TCHOL: tl.constexpr,
    CH1: tl.constexpr,
    HL: tl.constexpr,
):
    """Column norms, u = normalize(z), row-split t = mq @ u, barrier, Gram.

    The Gram owner also factors the 8x8 result when the in-kernel Cholesky
    reproduces the batched library order, so no separate solve launch is
    needed for the factor."""
    hh = tl.program_id(0)
    p = tl.program_id(1)
    i = p * RM + tl.arange(0, RM)
    k = tl.arange(0, 128)
    e = tl.arange(0, 16)
    j = tl.arange(0, 16)
    em = e < 8
    z = tl.load(Z + ZO + hh * 1024 + k[:, None] * 8 + e[None, :], em[None, :], 0.0)
    ln = _vnorm(z)
    b = tl.load(Basis + k[:, None] * 8 + e[None, :], em[None, :], 0.0)
    qq = tl.fdiv(z, tl.maximum(ln, 1e-12)[None, :], ieee_rounding=True)
    u = tl.where(ln[None, :] > 1e-12, qq, b)
    if p == 0:
        tl.store(U + UO + hh * 1024 + k[:, None] * 8 + e[None, :], u, em[None, :])
    mq = tl.load(M + hh * 16384 + i[:, None] * 128 + k[None, :]) * MScale
    t = tl.dot(mq, u, input_precision="ieee")
    tl.store(T + TO + hh * 1024 + i[:, None] * 8 + e[None, :], t, em[None, :])
    if HL:
        do_gram = _glast(Lock, hh, LKO)
    else:
        _gbar(Lock, hh, LKO, False)
        do_gram = p == 0
    if do_gram:
        tt = tl.load(
            T + TO + hh * 1024 + k[:, None] * 8 + e[None, :],
            em[None, :],
            0.0,
            cache_modifier=".cg",
        )
        gm = tl.dot(tl.trans(u), tt, input_precision="ieee")
        s = (gm + tl.trans(gm)) * 0.5
        diag = tl.sum(
            tl.where((e[:, None] == j[None, :]) & (e[:, None] < 8), gm, 0.0), axis=1
        )
        ridge = tl.maximum(_dmean(diag) * 0.125 * 1e-4, 1e-8)
        s += tl.where(e[:, None] == j[None, :], ridge, 0.0)
        m8 = (e[:, None] < 8) & (j[None, :] < 8)
        if not TCHOL:
            s = _dchol(tl.where(m8, s, 0.0), e, j, CH1)
        tl.store(REG + RO + hh * 64 + e[:, None] * 8 + j[None, :], s, m8)


@triton.jit
def _rtail(
    U,
    V,
    VO: tl.constexpr,
    Rot,
    AX,
    AXO: tl.constexpr,
    H: tl.constexpr,
    SR: tl.constexpr,
    SC: tl.constexpr,
):
    V = V + VO
    Axes = AX + AXO
    hh = tl.program_id(0)
    d = tl.arange(0, 128)
    j = tl.arange(0, 8)
    e = tl.arange(0, 8)
    u = tl.load(U + hh * 1024 + d[:, None] * 8 + e[None, :])
    v = tl.load(V + hh * 1024 + d[:, None] * 8 + e[None, :])
    r = tl.load(Rot + hh * 64 + e[:, None] * SR + (7 - j)[None, :] * SC)
    uu = tl.dot(u, r, input_precision="ieee")
    vv = tl.dot(v, r, input_precision="ieee")
    a = tl.abs(uu)
    idx = tl.argmax(a, 0)
    piv = tl.sum(tl.where(d[:, None] == idx[None, :], uu, 0.0), 0)
    sgn = tl.where(piv < 0, -1.0, 1.0)
    out = hh * 1024 + d[:, None] * 8 + j[None, :]
    tl.store(Axes + out, (uu * sgn[None, :]).to(tl.bfloat16))
    tl.store(Axes + H * 1024 + out, (vv * sgn[None, :]).to(tl.bfloat16))


# ---------------------------------------------------------------- pooling


@triton.jit
def _axps(
    X,
    WK,
    UOF: tl.constexpr,
    VOF: tl.constexpr,
    Rot,
    SR: tl.constexpr,
    SC: tl.constexpr,
    AX,
    AXO: tl.constexpr,
    PB,
    Stats,
    MeanO: tl.constexpr,
    VarO: tl.constexpr,
    Lock,
    Goal: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    Stride: tl.constexpr,
    NS: tl.constexpr,
    BT: tl.constexpr,
    B: tl.constexpr,
    SAMPLE: tl.constexpr,
    DOSTATS: tl.constexpr,
    PRECOMP_RS: tl.constexpr,
):
    """Rotation tail recomputed per CTA, then the projection, then - after one
    grid barrier - the global normalization statistics."""
    pid = tl.program_id(0)
    g = tl.program_id(1)
    part = g // H
    head = g % H
    d = tl.arange(0, 128)
    e = tl.arange(0, 8)
    j = tl.arange(0, 8)
    r = tl.load(Rot + head * 64 + e[:, None] * SR + (7 - j)[None, :] * SC)
    u = tl.load(WK + UOF + head * 1024 + d[:, None] * 8 + e[None, :])
    uu = tl.dot(u, r, input_precision="ieee")
    piv = tl.sum(tl.where(d[:, None] == tl.argmax(tl.abs(uu), 0)[None, :], uu, 0.0), 0)
    sgn = tl.where(piv < 0, -1.0, 1.0)
    if part == 0:
        ax = (uu * sgn[None, :]).to(tl.bfloat16)
    else:
        v = tl.load(WK + VOF + head * 1024 + d[:, None] * 8 + e[None, :])
        vv = tl.dot(v, r, input_precision="ieee")
        ax = (vv * sgn[None, :]).to(tl.bfloat16)
    if pid == 0:
        tl.store(AX + AXO + g * 1024 + d[:, None] * 8 + j[None, :], ax)
    t = pid * BT + tl.arange(0, BT)
    if SAMPLE:
        i = t * Stride
        msk = t < NS
    else:
        i = t
        msk = t < N
    x = tl.load(
        X + (((i * H + head) * 3 + part) * 128)[:, None] + d[None, :], msk[:, None], 0.0
    )
    p = tl.dot(x, ax).to(tl.bfloat16)
    if SAMPLE:
        tl.store(PB + ((g * NS + t) * 8)[:, None] + j[None, :], p, msk[:, None])
    else:
        tl.store(PB + ((g * N + t) * 8)[:, None] + j[None, :], p, msk[:, None])
    if DOSTATS:
        do_stats = _glast_stats(Lock, g, Goal)
        if do_stats:
            ss = tl.arange(0, B)
            valid = ss < NS
            if SAMPLE:
                si = ss
                sn = NS
            else:
                si = ss * Stride
                sn = N
            pp = tl.load(
                PB + (g * sn + si[:, None]) * 8 + j[None, :],
                valid[:, None],
                0.0,
                cache_modifier=".cg",
            ).to(tl.float32)
            mean = tl.sum(pp, axis=0) / NS
            delta = tl.where(valid[:, None], pp - mean[None, :], 0.0)
            var = tl.sum(delta * delta, axis=0) / NS
            tl.store(Stats + MeanO + g * 8 + j, mean)
            if PRECOMP_RS:
                tl.store(Stats + VarO + g * 8 + j, tl.rsqrt(tl.maximum(var, 1.0e-8)))
            else:
                tl.store(Stats + VarO + g * 8 + j, var)


@triton.jit
def _axps_persistent(
    X,
    WK,
    UOF: tl.constexpr,
    VOF: tl.constexpr,
    Rot,
    SR: tl.constexpr,
    SC: tl.constexpr,
    AX,
    AXO: tl.constexpr,
    PB,
    Stats,
    MeanO: tl.constexpr,
    VarO: tl.constexpr,
    Lock,
    N: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    NCH: tl.constexpr,
    PARTS: tl.constexpr,
    B: tl.constexpr,
    Stride: tl.constexpr,
    NS: tl.constexpr,
    PRECOMP_RS: tl.constexpr,
):
    """Persistent materialized projection with one Ritz rotation per CTA."""
    pid = tl.program_id(0)
    g = tl.program_id(1)
    part = g // H
    head = g % H
    d = tl.arange(0, 128)
    e = tl.arange(0, 8)
    j = tl.arange(0, 8)
    r = tl.load(Rot + head * 64 + e[:, None] * SR + (7 - j)[None, :] * SC)
    u = tl.load(WK + UOF + head * 1024 + d[:, None] * 8 + e[None, :])
    uu = tl.dot(u, r, input_precision="ieee")
    piv = tl.sum(tl.where(d[:, None] == tl.argmax(tl.abs(uu), 0)[None, :], uu, 0.0), 0)
    sgn = tl.where(piv < 0, -1.0, 1.0)
    if part == 0:
        ax = (uu * sgn[None, :]).to(tl.bfloat16)
    else:
        v = tl.load(WK + VOF + head * 1024 + d[:, None] * 8 + e[None, :])
        vv = tl.dot(v, r, input_precision="ieee")
        ax = (vv * sgn[None, :]).to(tl.bfloat16)
    if pid == 0:
        tl.store(AX + AXO + g * 1024 + d[:, None] * 8 + j[None, :], ax)
    for first in tl.static_range(0, NCH, PARTS):
        chunk = first + pid
        if chunk < NCH:
            t = chunk * BT + tl.arange(0, BT)
            msk = t < N
            x = tl.load(
                X + (((t * H + head) * 3 + part) * 128)[:, None] + d[None, :],
                msk[:, None],
                0.0,
            )
            p = tl.dot(x, ax).to(tl.bfloat16)
            tl.store(PB + ((g * N + t) * 8)[:, None] + j[None, :], p, msk[:, None])
    do_stats = _glast_stats(Lock, g, PARTS)
    if do_stats:
        ss = tl.arange(0, B)
        valid = ss < NS
        si = ss * Stride
        pp = tl.load(
            PB + (g * N + si[:, None]) * 8 + j[None, :],
            valid[:, None],
            0.0,
            cache_modifier=".cg",
        ).to(tl.float32)
        mean = tl.sum(pp, axis=0) / NS
        delta = tl.where(valid[:, None], pp - mean[None, :], 0.0)
        var = tl.sum(delta * delta, axis=0) / NS
        tl.store(Stats + MeanO + g * 8 + j, mean)
        if PRECOMP_RS:
            tl.store(Stats + VarO + g * 8 + j, tl.rsqrt(tl.maximum(var, 1.0e-8)))
        else:
            tl.store(Stats + VarO + g * 8 + j, var)


@triton.jit
def _proj_stats(
    PB,
    PO: tl.constexpr,
    Stats,
    MeanO: tl.constexpr,
    VarO: tl.constexpr,
    N: tl.constexpr,
    NS: tl.constexpr,
    Stride: tl.constexpr,
    B: tl.constexpr,
    PRECOMP_RS: tl.constexpr,
):
    P = PB + PO
    g = tl.program_id(0)
    d = tl.arange(0, 8)
    s = tl.arange(0, B)
    i = s * Stride
    valid = s < NS
    p = tl.load(P + (g * N + i[:, None]) * 8 + d[None, :], valid[:, None], 0.0).to(
        tl.float32
    )
    mean = tl.sum(p, axis=0) / NS
    delta = tl.where(valid[:, None], p - mean[None, :], 0.0)
    var = tl.sum(delta * delta, axis=0) / NS
    tl.store(Stats + MeanO + g * 8 + d, mean)
    if PRECOMP_RS:
        tl.store(Stats + VarO + g * 8 + d, tl.rsqrt(tl.maximum(var, 1.0e-8)))
    else:
        tl.store(Stats + VarO + g * 8 + d, var)


@triton.jit
def _sort32_order(code, valid, valid_n, W: tl.constexpr, LITE: tl.constexpr):
    """Exact stable order for a 24-bit code plus a 9-bit source offset.

    Sort the low 23 code bits and offset as one unique 32-bit unsigned key,
    then stably partition the contiguous valid prefix by code bit 23.  This
    is equivalent to sorting the original 33-bit pair; invalid tail lanes are
    masked at the stores.
    """
    off = tl.arange(0, W)
    pair = ((code & 0x7FFFFF) << 9) | off
    # Signed int32 sort in unsigned order.
    skey = pair ^ tl.full((W,), -2147483648, tl.int32)
    sorted_key = tl.sort(skey, dim=0)
    if LITE:
        # The sign-bit transform leaves the low source-offset bits unchanged.
        src = sorted_key & (W - 1)
        hi = tl.gather((code >> 23) & 1, src, axis=0)
        sv = src < valid_n
        b0 = sv & (hi == 0)
        i0 = tl.where(b0, 1, 0)
        i1 = sv.to(tl.int32) - i0
        r0 = tl.cumsum(i0, 0) - i0
        n0 = tl.sum(i0)
        r1 = n0 + tl.cumsum(i1, 0) - i1
        dst = tl.where(b0, r0, r1)
    else:
        sorted_pair = sorted_key ^ tl.full((W,), -2147483648, tl.int32)
        src = sorted_pair & (W - 1)
        hi = tl.gather((code >> 23) & 1, src, axis=0)
        sv = tl.gather(valid.to(tl.int32), src, axis=0) != 0
        b0 = sv & (hi == 0)
        b1 = sv & (hi != 0)
        b2 = ~sv
        i0 = tl.where(b0, 1, 0)
        i1 = tl.where(b1, 1, 0)
        i2 = tl.where(b2, 1, 0)
        r0 = tl.cumsum(i0, 0) - i0
        n0 = tl.sum(i0)
        r1 = n0 + tl.cumsum(i1, 0) - i1
        n1 = tl.sum(i1)
        r2 = n0 + n1 + tl.cumsum(i2, 0) - i2
        dst = tl.where(b0, r0, tl.where(b1, r1, r2))
    return src, dst, sv


@triton.jit
def _codesort(
    PB,
    PO: tl.constexpr,
    Stats,
    MeanO: tl.constexpr,
    VarO: tl.constexpr,
    OQ,
    OK,
    N: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    LITE: tl.constexpr,
):
    P = PB + PO
    start = tl.program_id(0) * W
    off = tl.arange(0, W)
    g = tl.program_id(1)
    i = start + off
    valid = i < N
    code = tl.zeros((W,), tl.int32)
    for d in tl.static_range(8):
        p = tl.load(P + (g * N + i) * 8 + d, valid, 0.0)
        mean = tl.load(Stats + MeanO + g * 8 + d)
        if LITE:
            rs = tl.load(Stats + VarO + g * 8 + d)
        else:
            rs = tl.rsqrt(tl.maximum(tl.load(Stats + VarO + g * 8 + d), 1.0e-8))
        z = (p - mean) * rs
        dig = tl.minimum(tl.maximum(z * (8.0 / 6.0) + 4.0, 0.0), 7.0).to(tl.int32)
        lane = 7 - d
        for bit in tl.static_range(3):
            code |= ((dig >> bit) & 1) << (8 * bit + lane)
    src, dst, sv = _sort32_order(code, valid, tl.minimum(W, N - start), W, LITE)
    value = start + src
    outi = start + dst
    tl.store(OQ + g * N + outi, value, sv & (g < H))
    tl.store(OK + (g - H) * N + outi, value, sv & (g >= H))


@triton.jit
def _pcchunk(
    X,
    aa,
    mean,
    rs,
    base,
    H: tl.constexpr,
    part,
    head,
    N: tl.constexpr,
    d,
    e,
    emask,
    lane,
):
    i = base + tl.arange(0, 128)
    v = i < N
    x = tl.load(
        X + (((i * H + head) * 3 + part) * 128)[:, None] + d[None, :], v[:, None], 0.0
    )
    p = tl.dot(x, aa).to(tl.bfloat16)
    z = (p - mean[None, :]) * rs[None, :]
    dig = tl.minimum(tl.maximum(z * (8.0 / 6.0) + 4.0, 0.0), 7.0).to(tl.int32)
    bits = tl.zeros((128, 16), tl.int32)
    for bit in tl.static_range(3):
        bits |= ((dig >> bit) & 1) << (8 * bit + lane[None, :])
    return tl.sum(tl.where(emask[None, :], bits, 0), axis=1), v


@triton.jit
def _proj_codesort(
    X,
    AX,
    AXO: tl.constexpr,
    Stats,
    MeanO: tl.constexpr,
    VarO: tl.constexpr,
    OQ,
    OK,
    N: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    LITE: tl.constexpr,
):
    """Project, BF16-round, form Morton codes and stable-sort one window.

    Four 128-row chunks keep the staged operand tile at 32 KB so several
    CTAs stay resident per SM and the strided QKV reads overlap."""
    start = tl.program_id(0) * W
    g = tl.program_id(1)
    part = g // H
    head = g % H
    d = tl.arange(0, 128)
    e = tl.arange(0, 16)
    emask = e < 8
    lane = 7 - e
    aa = tl.load(AX + AXO + g * 1024 + d[:, None] * 8 + e[None, :], emask[None, :], 0.0)
    mean = tl.load(Stats + MeanO + g * 8 + e, emask, 0.0)
    if LITE:
        rs = tl.load(Stats + VarO + g * 8 + e, emask, 1.0)
    else:
        rs = tl.rsqrt(tl.maximum(tl.load(Stats + VarO + g * 8 + e, emask, 1.0), 1.0e-8))
    c0, v0 = _pcchunk(X, aa, mean, rs, start, H, part, head, N, d, e, emask, lane)
    c1, v1 = _pcchunk(X, aa, mean, rs, start + 128, H, part, head, N, d, e, emask, lane)
    c2, v2 = _pcchunk(X, aa, mean, rs, start + 256, H, part, head, N, d, e, emask, lane)
    c3, v3 = _pcchunk(X, aa, mean, rs, start + 384, H, part, head, N, d, e, emask, lane)
    code = tl.cat(tl.cat(c0, c1), tl.cat(c2, c3))
    valid = tl.cat(tl.cat(v0, v1), tl.cat(v2, v3))
    src, dst, sv = _sort32_order(code, valid, tl.minimum(W, N - start), W, LITE)
    value = start + src
    outi = start + dst
    tl.store(OQ + g * N + outi, value, sv & (g < H))
    tl.store(OK + (g - H) * N + outi, value, sv & (g >= H))


# Cache compiled launchers only. Every invocation below still passes the
# current tensors and executes the full input-dependent computation.


_NK = 48
_Q1_NW = 4
_Q1_NS = 0
_Q1_BK = 64
_Q1P_NW = 4
_Q1P_NS = 3


class Runner:
    """Keep compiled launches, cuSOLVER handles and scratch state local to one device."""

    def __init__(self):
        self._CS = {}
        self._AS = {}
        self._LC = {}

    def _aux_stream(self, device):
        """Return a per-device work stream; callers order both edges explicitly
        against the invocation's currently selected stream."""
        dev = device.index
        if dev is None:
            dev = torch.cuda.current_device()
        stream = self._AS.get(dev)
        if stream is None:
            with torch.cuda.device(dev):
                stream = torch.cuda.Stream(device=dev)
            self._AS[dev] = stream
        return stream

    def _cusolver(self):
        """Lazy direct handle to the same cuSOLVER symmetric Jacobi solver the
        reference uses. Going through the library call directly keeps the exact
        numerical path while dropping the host-side info readback, which stalls
        the launch pipeline in the middle of the call."""
        if "s" in self._CS:
            return self._CS["s"]
        self._CS["s"] = None
        try:
            import ctypes
            import glob
            import os

            lib = None
            for nm in (
                "libcusolver.so.12",
                "libcusolver.so.13",
                "libcusolver.so.11",
                "libcusolver.so",
            ):
                try:
                    lib = ctypes.CDLL(nm)
                    break
                except OSError:
                    pass
            if lib is None:
                base = os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__)))
                for p in glob.glob(
                    os.path.join(base, "nvidia", "**", "libcusolver.so*"),
                    recursive=True,
                ):
                    try:
                        lib = ctypes.CDLL(p)
                        break
                    except OSError:
                        pass
            if lib is None:
                return None
            P, I = ctypes.c_void_p, ctypes.c_int
            lib.cusolverDnCreate.argtypes = [ctypes.POINTER(P)]
            lib.cusolverDnSetStream.argtypes = [P, P]
            lib.cusolverDnCreateSyevjInfo.argtypes = [ctypes.POINTER(P)]
            lib.cusolverDnXsyevjSetSortEig.argtypes = [P, I]
            lib.cusolverDnSsyevjBatched_bufferSize.argtypes = [
                P,
                I,
                I,
                I,
                P,
                I,
                P,
                ctypes.POINTER(I),
                P,
                I,
            ]
            lib.cusolverDnSsyevjBatched.argtypes = [P, I, I, I, P, I, P, P, I, P, P, I]
            lib.cusolverDnSsyevj_bufferSize.argtypes = [
                P,
                I,
                I,
                I,
                P,
                I,
                P,
                ctypes.POINTER(I),
                P,
            ]
            lib.cusolverDnSsyevj.argtypes = [P, I, I, I, P, I, P, P, I, P, P]
            lib.cusolverDnSsyevd_bufferSize.argtypes = [
                P,
                I,
                I,
                I,
                P,
                I,
                P,
                ctypes.POINTER(I),
            ]
            lib.cusolverDnSsyevd.argtypes = [P, I, I, I, P, I, P, P, I, P]
            hd = P()
            if lib.cusolverDnCreate(ctypes.byref(hd)) != 0:
                return None
            pj = P()
            if lib.cusolverDnCreateSyevjInfo(ctypes.byref(pj)) != 0:
                return None
            if lib.cusolverDnXsyevjSetSortEig(pj, 1) != 0:
                return None
            self._CS["s"] = (ctypes, lib, hd, pj)
        except Exception:
            self._CS["s"] = None
        return self._CS["s"]

    def _jacobi(self, st, a, w, info, n, batch):
        ctypes, lib, hd, pj = st
        key = (n, batch)
        lw = self._CS.get(key)
        P = ctypes.c_void_p
        ap = P(a.data_ptr())
        wp = P(w.data_ptr())
        if lw is None:
            c = ctypes.c_int(0)
            if batch > 1:
                r = lib.cusolverDnSsyevjBatched_bufferSize(
                    hd, 1, 0, n, ap, n, wp, ctypes.byref(c), pj, batch
                )
            else:
                r = lib.cusolverDnSsyevj_bufferSize(
                    hd, 1, 0, n, ap, n, wp, ctypes.byref(c), pj
                )
            if r != 0:
                return False
            lw = max(1, c.value)
            self._CS[key] = lw
        # iq is dead scratch until the later Morton sort writes its final indices.
        # Keep the Ritz/statistics counter slots intact and use the next 256-byte
        # boundary as this call's stream-local cuSOLVER workspace.
        bo = ((96 + 64 * batch + 63) // 64) * 64
        buf = None
        if info.numel() >= bo + lw:
            bp = P(info.data_ptr() + bo * 4)
        else:
            buf = torch.empty(lw, device=a.device, dtype=torch.float32)
            bp = P(buf.data_ptr())
        if (
            lib.cusolverDnSetStream(
                hd, P(torch.cuda.current_stream(a.device).cuda_stream)
            )
            != 0
        ):
            return False
        if batch > 1:
            r = lib.cusolverDnSsyevjBatched(
                hd, 1, 0, n, ap, n, wp, bp, lw, P(info.data_ptr()), pj, batch
            )
        else:
            r = lib.cusolverDnSsyevj(
                hd, 1, 0, n, ap, n, wp, bp, lw, P(info.data_ptr()), pj
            )
        return r == 0

    def _divide(self, st, a, w, info, n):
        """Direct single-matrix divide-and-conquer eigensolve used by ATen."""
        ctypes, lib, hd, _ = st
        key = ("d", n)
        lw = self._CS.get(key)
        P = ctypes.c_void_p
        ap = P(a.data_ptr())
        wp = P(w.data_ptr())
        if lw is None:
            c = ctypes.c_int(0)
            r = lib.cusolverDnSsyevd_bufferSize(hd, 1, 0, n, ap, n, wp, ctypes.byref(c))
            if r != 0:
                return False
            lw = max(1, c.value)
            self._CS[key] = lw
        bo = 192
        buf = None
        if info.numel() >= bo + lw:
            bp = P(info.data_ptr() + bo * 4)
        else:
            buf = torch.empty(lw, device=a.device, dtype=torch.float32)
            bp = P(buf.data_ptr())
        if (
            lib.cusolverDnSetStream(
                hd, P(torch.cuda.current_stream(a.device).cuda_stream)
            )
            != 0
        ):
            return False
        return (
            lib.cusolverDnSsyevd(hd, 1, 0, n, ap, n, wp, bp, lw, P(info.data_ptr()))
            == 0
        )

    def _SELW(self, BLK):
        return min(8, max(2, BLK // 512))

    def _lx(self, plan, kid, fn, grid, args, nw, ns=1, **meta):
        ent = plan[kid]
        if ent is None:
            ck = fn[grid](*args, num_warps=nw, num_stages=ns, **meta)
            g3 = (
                grid[0],
                grid[1] if len(grid) > 1 else 1,
                grid[2] if len(grid) > 2 else 1,
            )
            plan[kid] = ck[g3]
        else:
            ent(*args)

    def run(self, qkv, basis, keep, sq, sk, sv, iq, ik, ids, missed, lse):
        t, y, x, h = qkv.shape[:4]
        # Torch as_strided offsets are relative to storage, not to the logical
        # tensor data pointer. Rebase every scratch view for padded output views.
        sqoff = sq.storage_offset()
        sk32off = sk.storage_offset() // 2
        ikoff = ik.storage_offset()
        misbuf_off = missed.storage_offset()
        lseoff = lse.storage_offset()
        sig = (t, y, x, h, keep, qkv.device.type, qkv.device.index)
        plan = self._LC.get(sig)
        if plan is None:
            plan = [None] * _NK
            self._LC[sig] = plan
        geom = plan[47]
        if geom is None:
            n = t * y * x
            cb, c, h2 = n // 64, n // 16, 2 * h
            step = (n + 1023) // 1024
            ns = (n + step - 1) // step
            pf = y * x // 16
            axoff = h2 * c * 128
            sample_in_sq = h2 * ns <= h * n
            WK = h * 4176
            work_in_lse = n >= 4176
            ZO, UO, TO, VO = 0, h * 1024, h * 2048, h * 3072
            RSP = 16 if h == 1 or h == 3 or h == 4 or h == 6 else (8 if h == 2 else 4)
            tchol = h > 32
            ch1 = h == 1
            RM = 128 // RSP
            NC = h * RSP
            BSTEP = RSP if h == 1 or h == 2 or h == 3 or h == 4 or h == 6 else NC
            mscale = 1.0 / ns
            stride = (n + 4095) // 4096
            nstat = (n + stride - 1) // stride
            fused_proj = h2 * n <= 400000
            direct_codes = n >= 28672
            varoff, meanoff = 0, h2 * 8
            cc_major, _ = torch.cuda.get_device_capability(qkv.device)
            g0 = (
                n,
                cb,
                c,
                h2,
                step,
                ns,
                pf,
                axoff,
                sample_in_sq,
                WK,
                work_in_lse,
                ZO,
                UO,
                TO,
                VO,
                RSP,
                RM,
                NC,
                BSTEP,
                mscale,
                stride,
                nstat,
                fused_proj,
                direct_codes,
                varoff,
                meanoff,
                tchol,
                ch1,
                cc_major,
            )

            scratch_pad = 255 if (h2 * c * 2) & 255 else 0
            qpoff = (h2 * c * 2 + scratch_pad) & ~scratch_pad
            kmoff = qpoff + h * c * 128
            count = (c + 15) // 16
            res_start = (qpoff + 2 * h * c * 128 + scratch_pad) & ~scratch_pad
            res_elems = h * count * 16 * 256
            rows = count * 16
            split_cov = h == 1 and cb >= 768
            center_elems = 2 * h * cb * 128
            score_elems = h * cb * cb
            score_pad = ((score_elems + 63) // 64) * 64
            nmiss = cb - keep
            paired = (cb % 2 == 0) and h >= 3 and cb >= 512 and 2 * keep + 64 <= cb
            npair = cb // 2 if paired else 0
            ucap = ((cb + 63) // 64) * 64 if paired else 0
            miss_id_bf16 = 2 * h * max(cb * nmiss, npair * ucap)
            cov_elems = h * 128 * 256
            fused_cov = cb >= 768
            mid_cov = (cb >= 512) and not fused_cov
            covoff = (center_elems + miss_id_bf16 + scratch_pad) & ~scratch_pad
            vm64off = h * cb * 128
            missoff = center_elems
            score_start = (res_start + res_elems + scratch_pad) & ~scratch_pad
            score_in_missed = score_start + 2 * score_pad <= missed.numel()
            # Keep compact residual gathering out of every wide multi-head
            # reorder and overlap its covariance product with global scoring.
            separate_res = cb >= 128 and h != 1
            fuse_kv = h == 1 and cb >= 768
            overlap_cov = cb >= 128
            norm = 1.0 / (count * 16)
            flagoff = (covoff + cov_elems) // 2
            temp_base = covoff + cov_elems + (6 * h * cb if paired else 2 * h * cb)
            fp_temp = ((temp_base + 1) // 2) * 2
            temp_elems = (
                fp_temp + 4 * h * cb * 128
                if overlap_cov and separate_res
                else temp_base
            )
            ucnt_o = flagoff
            flg2_o = flagoff + 2 * h * npair
            g1 = (
                scratch_pad,
                qpoff,
                kmoff,
                count,
                res_start,
                res_elems,
                rows,
                split_cov,
                center_elems,
                score_pad,
                nmiss,
                cov_elems,
                fused_cov,
                mid_cov,
                covoff,
                vm64off,
                missoff,
                score_start,
                score_in_missed,
                separate_res,
                fuse_kv,
                overlap_cov,
                norm,
                flagoff,
                fp_temp // 2,
                temp_elems,
                paired,
                npair,
                ucap,
                ucnt_o,
                flg2_o,
            )

            BM = 256
            BN = 128 if cb >= 768 else 64
            score_stages = 2
            BLK = triton.next_power_of_2(cb)
            external_protect = cb >= 512
            pb = 8
            pg = triton.cdiv(cb, pb)
            scale_cov = fused_cov or mid_cov
            sb = triton.next_power_of_2(triton.cdiv(32768, pg)) if scale_cov else 1
            split_select = (external_protect and 4 * cb <= 3 * BLK) and not paired
            p = BLK // 2
            tail_block = triton.next_power_of_2(cb - p)
            inline_cov = 128 <= cb < 512
            prescaled_cov = cb >= 512 or inline_cov
            corr_norm = 1.0 if prescaled_cov else norm
            BQ, BK = 64, (128 if nmiss <= 128 and cc_major != 12 else _Q1_BK)
            q_stages = (
                _Q1_NS
                if _Q1_NS
                else (
                    1
                    if BK == 128
                    else (
                        2
                        if cc_major == 12
                        else (3 if 512 <= cb < 768 else (2 if cb < 768 else 6))
                    )
                )
            )
            g2 = (
                BM,
                BN,
                score_stages,
                BLK,
                external_protect,
                pb,
                pg,
                scale_cov,
                sb,
                split_select,
                p,
                tail_block,
                inline_cov,
                prescaled_cov,
                corr_norm,
                BQ,
                BK,
                q_stages,
            )
            geom = (g0, g1, g2)
            plan[47] = geom
        g0, g1, g2 = geom
        (
            n,
            cb,
            c,
            h2,
            step,
            ns,
            pf,
            axoff,
            sample_in_sq,
            WK,
            work_in_lse,
            ZO,
            UO,
            TO,
            VO,
            RSP,
            RM,
            NC,
            BSTEP,
            mscale,
            stride,
            nstat,
            fused_proj,
            direct_codes,
            varoff,
            meanoff,
            tchol,
            ch1,
            cc_major,
        ) = g0
        (
            scratch_pad,
            qpoff,
            kmoff,
            count,
            res_start,
            res_elems,
            rows,
            split_cov,
            center_elems,
            score_pad,
            nmiss,
            cov_elems,
            fused_cov,
            mid_cov,
            covoff,
            vm64off,
            missoff,
            score_start,
            score_in_missed,
            separate_res,
            fuse_kv,
            overlap_cov,
            norm,
            flagoff,
            fp_temp_off,
            temp_elems,
            paired,
            npair,
            ucap,
            ucnt_o,
            flg2_o,
        ) = g1
        (
            BM,
            BN,
            score_stages,
            BLK,
            external_protect,
            pb,
            pg,
            scale_cov,
            sb,
            split_select,
            p,
            tail_block,
            inline_cov,
            prescaled_cov,
            corr_norm,
            BQ,
            BK,
            q_stages,
        ) = g2
        fit_warps = 8 if RSP == 8 and (h == 2 or h == 6) else 4
        # The single-pass reference-order form saves the follow-up recovery launch
        # only while the compact missed list is short.  At longer lists its
        # repeated accumulator rescaling is substantially slower than the fixed
        # normalizer path, independent of the total block count.
        online_q1 = nmiss <= 191
        byte_flag = h != 1
        fix_span = 128 if h == 1 else 256
        q1_rem = nmiss % BK
        if q1_rem != 0 and q1_rem <= 16:
            q1_lead = 16
        elif q1_rem <= 32 and q1_rem != 0:
            q1_lead = 32
        else:
            q1_lead = 16 if nmiss >= 512 else 64
        q1_tail_skip = q1_rem != 0 and (q1_rem <= 32 or q1_lead == BK)
        inline_recovery = (not online_q1) and (h != 1 or cb < 2500)
        p_stages = 2 if cc_major == 12 else _Q1P_NS

        if sample_in_sq:
            samples = sq.as_strided((h2, ns, 128), (ns * 128, 128, 1), sqoff)
        else:
            samples = qkv.new_empty((h2, ns, 128))
        m = sk.view(torch.float32).as_strided((h2, 128, 128), (16384, 128, 1), sk32off)
        samp_bs = 64 if h == 1 else 128
        if plan[0] is None:
            self._lx(
                plan,
                0,
                _samp,
                (triton.cdiv(ns, samp_bs), h2),
                (qkv, samples, iq, h, step, ns, samp_bs),
                4,
            )
        else:
            plan[0](qkv, samples, iq, h, step, ns, samp_bs)
        torch.bmm(samples.transpose(1, 2), samples, out=m, out_dtype=torch.float32)
        if work_in_lse:
            work = lse
        else:
            work = torch.empty(WK, device=qkv.device, dtype=torch.float32)
        woff = lseoff if work_in_lse else 0
        reg = work.as_strided((h, 8, 8), (64, 8, 1), woff + h * 4096)

        # The grid barrier requires every CTA to be resident at once.
        coop = (
            NC
            <= min(
                128, torch.cuda.get_device_properties(qkv.device).multi_processor_count
            )
            and h < 8
        )
        if coop and (h == 1 or h == 2 or h == 3 or h == 4 or h == 6):
            if plan[44] is None:
                self._lx(
                    plan,
                    44,
                    _fabng,
                    (h, RSP),
                    (
                        m,
                        basis,
                        0,
                        work,
                        TO,
                        work,
                        ZO,
                        iq,
                        BSTEP,
                        work,
                        h * 4096,
                        h * 4096,
                        basis,
                        work,
                        UO,
                        NC,
                        h,
                        mscale,
                        True,
                        RM,
                        False,
                        tchol,
                        ch1,
                        True,
                    ),
                    fit_warps,
                )
            else:
                plan[44](
                    m,
                    basis,
                    0,
                    work,
                    TO,
                    work,
                    ZO,
                    iq,
                    BSTEP,
                    work,
                    h * 4096,
                    h * 4096,
                    basis,
                    work,
                    UO,
                    NC,
                    h,
                    mscale,
                    True,
                    RM,
                    False,
                    tchol,
                    ch1,
                    True,
                )
            if plan[45] is None:
                self._lx(
                    plan,
                    45,
                    _fabng,
                    (h, RSP),
                    (
                        m,
                        work,
                        UO,
                        work,
                        TO,
                        work,
                        ZO,
                        iq,
                        4 * BSTEP,
                        work,
                        h * 4096,
                        h * 4096,
                        basis,
                        work,
                        UO,
                        NC,
                        h,
                        mscale,
                        False,
                        RM,
                        True,
                        tchol,
                        ch1,
                        True,
                    ),
                    fit_warps,
                )
            else:
                plan[45](
                    m,
                    work,
                    UO,
                    work,
                    TO,
                    work,
                    ZO,
                    iq,
                    4 * BSTEP,
                    work,
                    h * 4096,
                    h * 4096,
                    basis,
                    work,
                    UO,
                    NC,
                    h,
                    mscale,
                    False,
                    RM,
                    True,
                    tchol,
                    ch1,
                    True,
                )
            if plan[25] is None:
                self._lx(
                    plan,
                    25,
                    _fab,
                    (h, RSP),
                    (
                        m,
                        work,
                        UO,
                        work,
                        VO,
                        work,
                        TO,
                        iq,
                        7 * BSTEP,
                        work,
                        h * 4096,
                        h * 4096,
                        ZO,
                        NC,
                        h,
                        mscale,
                        False,
                        RM,
                        True,
                        True,
                        True,
                        True,
                        UO,
                    ),
                    fit_warps,
                )
            else:
                plan[25](
                    m,
                    work,
                    UO,
                    work,
                    VO,
                    work,
                    TO,
                    iq,
                    7 * BSTEP,
                    work,
                    h * 4096,
                    h * 4096,
                    ZO,
                    NC,
                    h,
                    mscale,
                    False,
                    RM,
                    True,
                    True,
                    True,
                    True,
                    UO,
                )
        elif coop:
            if plan[18] is None:
                self._lx(
                    plan,
                    18,
                    _fab,
                    (h, RSP),
                    (
                        m,
                        basis,
                        0,
                        work,
                        TO,
                        work,
                        ZO,
                        iq,
                        BSTEP,
                        work,
                        h * 4096,
                        h * 4096,
                        ZO,
                        NC,
                        h,
                        mscale,
                        True,
                        RM,
                        False,
                        False,
                        False,
                        False,
                    ),
                    fit_warps,
                )
            else:
                plan[18](
                    m,
                    basis,
                    0,
                    work,
                    TO,
                    work,
                    ZO,
                    iq,
                    BSTEP,
                    work,
                    h * 4096,
                    h * 4096,
                    ZO,
                    NC,
                    h,
                    mscale,
                    True,
                    RM,
                    False,
                    False,
                    False,
                    False,
                )
            if plan[20] is None:
                self._lx(
                    plan,
                    20,
                    _fng,
                    (h, RSP),
                    (
                        m,
                        work,
                        ZO,
                        work,
                        h * 4160,
                        basis,
                        work,
                        UO,
                        work,
                        TO,
                        work,
                        h * 4096,
                        iq,
                        2 * BSTEP,
                        NC,
                        mscale,
                        RM,
                        tchol,
                        ch1,
                        False,
                    ),
                    fit_warps,
                )
            else:
                plan[20](
                    m,
                    work,
                    ZO,
                    work,
                    h * 4160,
                    basis,
                    work,
                    UO,
                    work,
                    TO,
                    work,
                    h * 4096,
                    iq,
                    2 * BSTEP,
                    NC,
                    mscale,
                    RM,
                    tchol,
                    ch1,
                    False,
                )
            if plan[21] is None:
                self._lx(
                    plan,
                    21,
                    _fab,
                    (h, RSP),
                    (
                        m,
                        work,
                        UO,
                        work,
                        TO,
                        work,
                        ZO,
                        iq,
                        3 * BSTEP,
                        work,
                        h * 4096,
                        h * 4096,
                        ZO,
                        NC,
                        h,
                        mscale,
                        False,
                        RM,
                        False,
                        True,
                        False,
                        False,
                    ),
                    fit_warps,
                )
            else:
                plan[21](
                    m,
                    work,
                    UO,
                    work,
                    TO,
                    work,
                    ZO,
                    iq,
                    3 * BSTEP,
                    work,
                    h * 4096,
                    h * 4096,
                    ZO,
                    NC,
                    h,
                    mscale,
                    False,
                    RM,
                    False,
                    True,
                    False,
                    False,
                )
            if plan[23] is None:
                self._lx(
                    plan,
                    23,
                    _fng,
                    (h, RSP),
                    (
                        m,
                        work,
                        ZO,
                        work,
                        h * 4160,
                        basis,
                        work,
                        UO,
                        work,
                        TO,
                        work,
                        h * 4096,
                        iq,
                        4 * BSTEP,
                        NC,
                        mscale,
                        RM,
                        tchol,
                        ch1,
                        False,
                    ),
                    fit_warps,
                )
            else:
                plan[23](
                    m,
                    work,
                    ZO,
                    work,
                    h * 4160,
                    basis,
                    work,
                    UO,
                    work,
                    TO,
                    work,
                    h * 4096,
                    iq,
                    4 * BSTEP,
                    NC,
                    mscale,
                    RM,
                    tchol,
                    ch1,
                    False,
                )
            if plan[25] is None:
                self._lx(
                    plan,
                    25,
                    _fab,
                    (h, RSP),
                    (
                        m,
                        work,
                        UO,
                        work,
                        VO,
                        work,
                        TO,
                        iq,
                        5 * BSTEP,
                        work,
                        h * 4096,
                        h * 4096,
                        ZO,
                        NC,
                        h,
                        mscale,
                        False,
                        RM,
                        True,
                        True,
                        True,
                        False,
                        UO,
                    ),
                    fit_warps,
                )
            else:
                plan[25](
                    m,
                    work,
                    UO,
                    work,
                    VO,
                    work,
                    TO,
                    iq,
                    5 * BSTEP,
                    work,
                    h * 4096,
                    h * 4096,
                    ZO,
                    NC,
                    h,
                    mscale,
                    False,
                    RM,
                    True,
                    True,
                    True,
                    False,
                    UO,
                )
        else:
            z = work.as_strided((h, 128, 8), (1024, 8, 1), woff + ZO)
            uu = work.as_strided((h, 128, 8), (1024, 8, 1), woff + UO)
            lnv = work.as_strided((h, 1, 8), (8, 8, 1), woff + h * 4160)
            info = ik.as_strided((h,), (1,), ikoff)
            self._lx(
                plan, 18, _mmA, (h, RSP), (m, basis, 0, work, TO, mscale, True, RM), 4
            )
            self._lx(
                plan, 19, _mmB, (h, RSP), (m, work, TO, work, ZO, h, mscale, RM), 4
            )
            torch.linalg.vector_norm(z, dim=1, keepdim=True, out=lnv)
            self._lx(
                plan,
                32,
                _rnorm,
                (h,),
                (work, ZO, basis, work, UO, work, h * 4160, False),
                4,
            )
            self._lx(
                plan,
                20,
                _mmA,
                (h, RSP),
                (m, work, UO, work, TO, mscale, False, RM),
                4,
            )
            self._lx(
                plan, 3, _gram, (h,), (work, UO, work, TO, work, h * 4096, True), 4
            )
            torch.linalg.cholesky_ex(reg, out=(reg, info))
            torch.linalg.solve_triangular(
                reg.transpose(1, 2), uu, upper=True, left=False, out=z
            )
            self._lx(
                plan, 21, _mmA, (h, RSP), (m, work, ZO, work, TO, mscale, False, RM), 4
            )
            self._lx(
                plan, 29, _mmB, (h, RSP), (m, work, TO, work, ZO, h, mscale, RM), 4
            )
            torch.linalg.vector_norm(z, dim=1, keepdim=True, out=lnv)
            self._lx(
                plan,
                33,
                _rnorm,
                (h,),
                (work, ZO, basis, work, UO, work, h * 4160, False),
                4,
            )
            self._lx(
                plan,
                23,
                _mmA,
                (h, RSP),
                (m, work, UO, work, TO, mscale, False, RM),
                4,
            )
            self._lx(
                plan, 5, _gram, (h,), (work, UO, work, TO, work, h * 4096, True), 4
            )
            torch.linalg.cholesky_ex(reg, out=(reg, info))
            torch.linalg.solve_triangular(
                reg.transpose(1, 2), uu, upper=True, left=False, out=z
            )
            self._lx(
                plan, 25, _mmA, (h, RSP), (m, work, ZO, work, VO, mscale, False, RM), 4
            )
            self._lx(
                plan, 26, _mmB, (h, RSP), (m, work, VO, work, TO, h, mscale, RM), 4
            )
            self._lx(
                plan, 27, _gram, (h,), (work, VO, work, TO, work, h * 4096, False), 4
            )
        eigvals = work.as_strided((h, 8), (8, 1), woff + TO)
        rot = work.as_strided((h, 8, 8), (64, 1, 8), woff + UO)
        st = self._cusolver() if coop else None
        solved = (
            self._jacobi(st, rot, eigvals, iq, 8, h)
            if st is not None and h > 1
            else self._divide(st, rot, eigvals, iq, 8)
            if st is not None
            else False
        )
        if not solved:
            torch.linalg.eigh(reg, out=(eigvals, rot))
        persist_proj = fused_proj and not direct_codes and n >= 8000 and h == 4
        sort_varoff = TO if persist_proj else varoff
        sort_meanoff = TO + h2 * 8 if persist_proj else meanoff
        if persist_proj:
            pp = 18
            nch = triton.cdiv(n, 256)
            if plan[46] is None:
                self._lx(
                    plan,
                    46,
                    _axps_persistent,
                    (pp, h2),
                    (
                        qkv,
                        work,
                        ZO,
                        VO,
                        rot,
                        rot.stride(1),
                        rot.stride(2),
                        sq,
                        axoff,
                        sq,
                        work,
                        sort_meanoff,
                        sort_varoff,
                        iq,
                        n,
                        h,
                        256,
                        nch,
                        pp,
                        4096,
                        stride,
                        nstat,
                        h != 1,
                    ),
                    8,
                    1,
                )
            else:
                plan[46](
                    qkv,
                    work,
                    ZO,
                    VO,
                    rot,
                    rot.stride(1),
                    rot.stride(2),
                    sq,
                    axoff,
                    sq,
                    work,
                    sort_meanoff,
                    sort_varoff,
                    iq,
                    n,
                    h,
                    256,
                    nch,
                    pp,
                    4096,
                    stride,
                    nstat,
                    h != 1,
                )
        elif direct_codes or fused_proj:
            # One kernel: per-CTA rotation tail feeding the (sampled) projection,
            # so the axes never round trip through memory behind a launch.
            gproj = triton.cdiv(nstat, 256) if direct_codes else triton.cdiv(n, 256)
            sm = 1 if direct_codes else 0
            if plan[16] is None:
                self._lx(
                    plan,
                    16,
                    _axps,
                    (gproj, h2),
                    (
                        qkv,
                        work,
                        ZO,
                        VO,
                        rot,
                        rot.stride(1),
                        rot.stride(2),
                        sq,
                        axoff,
                        sq,
                        work,
                        meanoff,
                        varoff,
                        iq,
                        gproj,
                        n,
                        h,
                        stride,
                        nstat,
                        256,
                        4096,
                        sm,
                        1,
                        h != 1,
                    ),
                    8,
                    3,
                )
            else:
                plan[16](
                    qkv,
                    work,
                    ZO,
                    VO,
                    rot,
                    rot.stride(1),
                    rot.stride(2),
                    sq,
                    axoff,
                    sq,
                    work,
                    meanoff,
                    varoff,
                    iq,
                    gproj,
                    n,
                    h,
                    stride,
                    nstat,
                    256,
                    4096,
                    sm,
                    1,
                    h != 1,
                )
        else:
            if plan[6] is None:
                self._lx(
                    plan,
                    6,
                    _rtail,
                    (h,),
                    (work, work, VO, rot, sq, axoff, h, rot.stride(1), rot.stride(2)),
                    4,
                )
            else:
                plan[6](work, work, VO, rot, sq, axoff, h, rot.stride(1), rot.stride(2))
        if not (direct_codes or fused_proj):
            axv = sq.as_strided((h2, 128, 8), (1024, 8, 1), sqoff + axoff)
            pv = sq.as_strided((h2, n, 8), (n * 8, 8, 1), sqoff)
            qk = qkv.view(n, h, 3, 128).permute(2, 1, 0, 3)
            torch.bmm(qk[0], axv[:h], out=pv[:h])
            torch.bmm(qk[1], axv[h:], out=pv[h:])
        if direct_codes:
            if plan[17] is None:
                self._lx(
                    plan,
                    17,
                    _proj_codesort,
                    (triton.cdiv(n, 512), h2),
                    (qkv, sq, axoff, work, meanoff, varoff, iq, ik, n, h, 512, h != 1),
                    4,
                    1,
                    enable_fp_fusion=False,
                )
            else:
                plan[17](
                    qkv, sq, axoff, work, meanoff, varoff, iq, ik, n, h, 512, h != 1
                )
        else:
            if not fused_proj:
                if plan[7] is None:
                    self._lx(
                        plan,
                        7,
                        _proj_stats,
                        (h2,),
                        (sq, 0, work, meanoff, varoff, n, nstat, stride, 4096, h != 1),
                        8,
                        enable_fp_fusion=False,
                    )
                else:
                    plan[7](
                        sq, 0, work, meanoff, varoff, n, nstat, stride, 4096, h != 1
                    )
            if plan[8] is None:
                self._lx(
                    plan,
                    8,
                    _codesort,
                    (triton.cdiv(n, 512), h2),
                    (sq, 0, work, sort_meanoff, sort_varoff, iq, ik, n, h, 512, h != 1),
                    4,
                    enable_fp_fusion=False,
                )
            else:
                plan[8](
                    sq, 0, work, sort_meanoff, sort_varoff, iq, ik, n, h, 512, h != 1
                )

        res = missed.as_strided(
            (h, rows, 256), (rows * 256, 256, 1), misbuf_off + res_start
        )
        if split_cov:
            dkt = missed.as_strided((2, 128, rows), (0, 1, 256), misbuf_off + res_start)
            resb = missed.as_strided(
                (2, rows, 128), (128, 256, 1), misbuf_off + res_start
            )
        else:
            dkt = missed.as_strided(
                (h, 128, rows), (rows * 256, 1, 256), misbuf_off + res_start
            )
        temp = qkv.new_empty(temp_elems)
        if split_cov:
            cov = temp.as_strided((2, 128, 128), (16384, 128, 1), covoff)
        else:
            cov = temp.as_strided((h, 128, 256), (32768, 256, 1), covoff)
        inv = lse
        if score_in_missed:
            sbase = missed
            soff = score_start // 2
        else:
            sbase = torch.empty(score_pad, device=qkv.device, dtype=torch.int32)
            soff = 0
        fpbase = temp if overlap_cov and separate_res else sbase
        fpo = fp_temp_off if overlap_cov and separate_res else soff
        if plan[9] is None:
            self._lx(
                plan,
                9,
                _reorder_kv64,
                (h * cb, 2 if fuse_kv else 3),
                (
                    qkv,
                    iq,
                    ik,
                    sq,
                    sk,
                    sv,
                    iq,
                    ik,
                    missed,
                    qpoff,
                    kmoff,
                    inv,
                    temp,
                    0,
                    vm64off,
                    covoff,
                    fpbase,
                    fpo,
                    res,
                    h,
                    c,
                    cb,
                    pf,
                    count,
                    0.12751743082459868,
                    separate_res,
                    fuse_kv,
                ),
                2,
            )
        else:
            plan[9](
                qkv,
                iq,
                ik,
                sq,
                sk,
                sv,
                iq,
                ik,
                missed,
                qpoff,
                kmoff,
                inv,
                temp,
                0,
                vm64off,
                covoff,
                fpbase,
                fpo,
                res,
                h,
                c,
                cb,
                pf,
                count,
                0.12751743082459868,
                separate_res,
                fuse_kv,
            )
        if separate_res and not overlap_cov:
            if plan[14] is None:
                self._lx(
                    plan,
                    14,
                    _sample_res,
                    (count, h),
                    (qkv, inv, fpbase, fpo, res, h, c, cb, pf, count),
                    4,
                )
            else:
                plan[14](qkv, inv, fpbase, fpo, res, h, c, cb, pf, count)

        cov_stream = None
        if overlap_cov:
            current = torch.cuda.current_stream(qkv.device)
            cov_stream = self._aux_stream(qkv.device)
            cov_stream.wait_stream(current)
            with torch.cuda.stream(cov_stream):
                if separate_res:
                    if plan[14] is None:
                        self._lx(
                            plan,
                            14,
                            _sample_res,
                            (count, h),
                            (qkv, inv, fpbase, fpo, res, h, c, cb, pf, count),
                            4,
                        )
                    else:
                        plan[14](qkv, inv, fpbase, fpo, res, h, c, cb, pf, count)
                torch.bmm(dkt, resb if split_cov else res, out=cov)
                cov_scale_b = 256 if h == 1 else 1024
                if plan[15] is None:
                    self._lx(
                        plan,
                        15,
                        _scale_cov,
                        (triton.cdiv(32768, cov_scale_b), h),
                        (temp, covoff, norm, h, cov_scale_b),
                        4,
                    )
                else:
                    plan[15](temp, covoff, norm, h, cov_scale_b)
        elif fused_cov:
            torch.bmm(dkt, resb if split_cov else res, out=cov)

        if plan[10] is None:
            self._lx(
                plan,
                10,
                _scoresk,
                (triton.cdiv(c, BM), triton.cdiv(c, BN), h),
                (missed, qpoff, kmoff, sbase, soff, c, cb, BM, BN),
                8,
                score_stages,
            )
        else:
            plan[10](missed, qpoff, kmoff, sbase, soff, c, cb, BM, BN)
        if mid_cov and not overlap_cov:
            torch.bmm(dkt, res, out=cov)
        if inline_cov and not overlap_cov:
            torch.bmm(dkt, res, out=cov)
        itemp = temp
        if external_protect:
            if plan[11] is None:
                self._lx(
                    plan,
                    11,
                    _protect_scores,
                    (pg, h),
                    (
                        sbase,
                        soff,
                        iq,
                        inv,
                        temp,
                        covoff,
                        temp,
                        c,
                        cb,
                        pf,
                        norm,
                        pb,
                        sb,
                        scale_cov and not overlap_cov,
                        False,
                        pb == 8,
                    ),
                    1,
                )
            else:
                plan[11](
                    sbase,
                    soff,
                    iq,
                    inv,
                    temp,
                    covoff,
                    temp,
                    c,
                    cb,
                    pf,
                    norm,
                    pb,
                    sb,
                    scale_cov and not overlap_cov,
                    False,
                    pb == 8,
                )
        if paired:
            if h == 3 and cb >= 1536:
                if plan[41] is None:
                    self._lx(
                        plan,
                        41,
                        _selectpf,
                        (cb, h),
                        (
                            sbase,
                            soff,
                            ids,
                            iq,
                            inv,
                            temp,
                            covoff,
                            norm,
                            keep,
                            c,
                            cb,
                            pf,
                            npair,
                            ucap,
                            BLK,
                            not external_protect,
                            BLK >= 256,
                            inline_cov and not overlap_cov,
                        ),
                        self._SELW(BLK),
                    )
                else:
                    plan[41](
                        sbase,
                        soff,
                        ids,
                        iq,
                        inv,
                        temp,
                        covoff,
                        norm,
                        keep,
                        c,
                        cb,
                        pf,
                        npair,
                        ucap,
                        BLK,
                        not external_protect,
                        BLK >= 256,
                        inline_cov and not overlap_cov,
                    )
                if plan[46] is None:
                    self._lx(
                        plan,
                        46,
                        _pairmerge,
                        (npair, h),
                        (
                            sbase,
                            soff,
                            itemp,
                            missoff // 2,
                            itemp,
                            ucnt_o,
                            cb,
                            nmiss,
                            npair,
                            ucap,
                            h,
                            BLK,
                        ),
                        self._SELW(BLK),
                    )
                else:
                    plan[46](
                        sbase,
                        soff,
                        itemp,
                        missoff // 2,
                        itemp,
                        ucnt_o,
                        cb,
                        nmiss,
                        npair,
                        ucap,
                        h,
                        BLK,
                    )
            else:
                if plan[41] is None:
                    self._lx(
                        plan,
                        41,
                        _selectp,
                        (npair, h),
                        (
                            sbase,
                            soff,
                            itemp,
                            missoff // 2,
                            itemp,
                            ucnt_o,
                            ids,
                            iq,
                            inv,
                            temp,
                            covoff,
                            norm,
                            keep,
                            c,
                            cb,
                            pf,
                            npair,
                            ucap,
                            h,
                            BLK,
                            not external_protect,
                            BLK >= 256,
                            inline_cov and not overlap_cov,
                        ),
                        min(8, max(2, BLK // 256)),
                    )
                else:
                    plan[41](
                        sbase,
                        soff,
                        itemp,
                        missoff // 2,
                        itemp,
                        ucnt_o,
                        ids,
                        iq,
                        inv,
                        temp,
                        covoff,
                        norm,
                        keep,
                        c,
                        cb,
                        pf,
                        npair,
                        ucap,
                        h,
                        BLK,
                        not external_protect,
                        BLK >= 256,
                        inline_cov and not overlap_cov,
                    )
        elif split_select:
            if plan[12] is None:
                self._lx(
                    plan,
                    12,
                    _select2,
                    (cb, h),
                    (
                        sbase,
                        soff,
                        itemp,
                        missoff // 2,
                        ids,
                        keep,
                        cb,
                        nmiss,
                        p,
                        tail_block,
                    ),
                    self._SELW(p),
                )
            else:
                plan[12](
                    sbase,
                    soff,
                    itemp,
                    missoff // 2,
                    ids,
                    keep,
                    cb,
                    nmiss,
                    p,
                    tail_block,
                )
        else:
            if plan[12] is None:
                self._lx(
                    plan,
                    12,
                    _select,
                    (cb, h),
                    (
                        sbase,
                        soff,
                        itemp,
                        missoff // 2,
                        ids,
                        iq,
                        inv,
                        temp,
                        covoff,
                        norm,
                        keep,
                        c,
                        cb,
                        pf,
                        nmiss,
                        BLK,
                        not external_protect,
                        BLK >= 256,
                        inline_cov and not overlap_cov,
                    ),
                    self._SELW(BLK),
                )
            else:
                plan[12](
                    sbase,
                    soff,
                    itemp,
                    missoff // 2,
                    ids,
                    iq,
                    inv,
                    temp,
                    covoff,
                    norm,
                    keep,
                    c,
                    cb,
                    pf,
                    nmiss,
                    BLK,
                    not external_protect,
                    BLK >= 256,
                    inline_cov and not overlap_cov,
                )
        if cov_stream is not None:
            current.wait_stream(cov_stream)
        if not fused_cov and not mid_cov and not inline_cov:
            torch.bmm(dkt, res, out=cov)
        if paired:
            if plan[42] is None:
                self._lx(
                    plan,
                    42,
                    _q1p,
                    (npair, h),
                    (
                        sq,
                        temp,
                        itemp,
                        0,
                        vm64off,
                        missoff // 2,
                        ucnt_o,
                        flg2_o,
                        covoff,
                        missed,
                        lse,
                        cb,
                        npair,
                        ucap,
                        h,
                        True,
                        128,
                        _Q1_BK,
                        prescaled_cov,
                        split_cov,
                        corr_norm,
                    ),
                    _Q1P_NW,
                    p_stages,
                )
            else:
                plan[42](
                    sq,
                    temp,
                    itemp,
                    0,
                    vm64off,
                    missoff // 2,
                    ucnt_o,
                    flg2_o,
                    covoff,
                    missed,
                    lse,
                    cb,
                    npair,
                    ucap,
                    h,
                    True,
                    128,
                    _Q1_BK,
                    prescaled_cov,
                    split_cov,
                    corr_norm,
                )
            return
        if plan[13] is None:
            if inline_recovery:
                self._lx(
                    plan,
                    13,
                    _q1_inline,
                    (triton.cdiv(cb * 64, BQ), h),
                    (
                        sq,
                        temp,
                        itemp,
                        0,
                        vm64off,
                        missoff // 2,
                        covoff,
                        missed,
                        lse,
                        cb,
                        nmiss,
                        True,
                        BQ,
                        BK,
                        prescaled_cov,
                        split_cov,
                        q1_lead,
                        q1_tail_skip,
                        corr_norm,
                    ),
                    _Q1_NW,
                    q_stages,
                )
            else:
                self._lx(
                    plan,
                    13,
                    _q1,
                    (triton.cdiv(cb * 64, BQ), h),
                    (
                        sq,
                        temp,
                        itemp,
                        0,
                        vm64off,
                        missoff // 2,
                        covoff,
                        missed,
                        lse,
                        flagoff,
                        cb,
                        nmiss,
                        True,
                        BQ,
                        BK,
                        True,
                        prescaled_cov,
                        split_cov,
                        online_q1,
                        q1_lead,
                        q1_tail_skip,
                        byte_flag,
                        corr_norm,
                    ),
                    _Q1_NW,
                    q_stages,
                )
        else:
            if inline_recovery:
                plan[13](
                    sq,
                    temp,
                    itemp,
                    0,
                    vm64off,
                    missoff // 2,
                    covoff,
                    missed,
                    lse,
                    cb,
                    nmiss,
                    True,
                    BQ,
                    BK,
                    prescaled_cov,
                    split_cov,
                    q1_lead,
                    q1_tail_skip,
                    corr_norm,
                )
            else:
                plan[13](
                    sq,
                    temp,
                    itemp,
                    0,
                    vm64off,
                    missoff // 2,
                    covoff,
                    missed,
                    lse,
                    flagoff,
                    cb,
                    nmiss,
                    True,
                    BQ,
                    BK,
                    True,
                    prescaled_cov,
                    split_cov,
                    online_q1,
                    q1_lead,
                    q1_tail_skip,
                    byte_flag,
                    corr_norm,
                )
        if not online_q1 and not inline_recovery:
            if plan[40] is None:
                self._lx(
                    plan,
                    40,
                    _q1fix,
                    (triton.cdiv(cb, fix_span), h),
                    (
                        sq,
                        temp,
                        itemp,
                        0,
                        vm64off,
                        missoff // 2,
                        covoff,
                        missed,
                        lse,
                        flagoff,
                        cb,
                        nmiss,
                        True,
                        BQ,
                        BK,
                        prescaled_cov,
                        split_cov,
                        byte_flag,
                        corr_norm,
                        fix_span,
                    ),
                    1,
                    1,
                )
            else:
                plan[40](
                    sq,
                    temp,
                    itemp,
                    0,
                    vm64off,
                    missoff // 2,
                    covoff,
                    missed,
                    lse,
                    flagoff,
                    cb,
                    nmiss,
                    True,
                    BQ,
                    BK,
                    prescaled_cov,
                    split_cov,
                    byte_flag,
                    corr_norm,
                    fix_span,
                )
