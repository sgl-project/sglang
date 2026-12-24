# SPDX-License-Identifier: Apache-2.0
"""SM103 SSA2 preprocessing for packed video QKV. See the parent package for the layout."""

import ctypes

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
    XK,
    XV,
    OQ,
    OK,
    SQ,
    SK,
    SV,
    ROUTE,
    TEMP,
    H: tl.constexpr,
    C: tl.constexpr,
    NB: tl.constexpr,
    NBP: tl.constexpr,
    PF: tl.constexpr,
    COUNT: tl.constexpr,
    QP_OFF: tl.constexpr,
    KM_OFF: tl.constexpr,
    RES_OFF: tl.constexpr,
    VM_OFF: tl.constexpr,
    Scale: tl.constexpr,
    PAD_CENTERS: tl.constexpr,
    USE_GDC: tl.constexpr,
    WIDE: tl.constexpr,
):
    row = tl.program_id(0)
    h = row // NB
    block = row - h * NB
    if WIDE:
        h = h.to(tl.int64)
    index_type: tl.constexpr = tl.int64 if WIDE else tl.int32
    d = tl.arange(0, 128)
    i = tl.arange(0, 64)
    lane = tl.arange(0, 4)
    outrow = (h * NB + block) * 64 + i
    out = outrow[:, None] * 128 + d[None, :]
    qtok = tl.load(OQ + outrow).to(index_type)
    qpos = ((qtok * H + h) * 3)[:, None] * 128 + d[None, :]
    qb = tl.load(X + qpos)
    tl.store(SQ + out, qb)
    q4 = tl.reshape(qb.to(tl.float32), (4, 16, 128))
    qm16 = tl.sum(q4, axis=1) * 0.0625
    tl.store(
        ROUTE + QP_OFF + (h * C + block * 4 + lane[:, None]) * 128 + d[None, :],
        qm16 * Scale,
    )

    tok = tl.load(OK + outrow).to(index_type)
    orig = tok // 16
    pos = ((tok * H + h) * 3)[:, None] * 128 + d[None, :]
    kb = tl.load(XK + pos + 128)
    tl.store(SK + out, kb, cache_modifier=".cs")

    k = kb.to(tl.float32)
    k4 = tl.reshape(k, (4, 16, 128))
    km16 = tl.sum(k4, axis=1) * 0.0625
    tl.store(
        ROUTE + KM_OFF + (h * C + block * 4 + lane[:, None]) * 128 + d[None, :], km16
    )
    km = tl.sum(km16, axis=0) * 0.25
    center_row = h * NBP + block
    # Round the unscaled FP32 K64 mean to BF16; scale the FP32 QK dot below.
    tl.store(TEMP + center_row * 128 + d, km)

    g = orig // 16
    s = g * 16
    rot = (5 * (s // PF) + 3 * ((s % PF) // 16) + 7 * h) % 16
    side = rot // 8
    chosen = s + (side * 8 + (rot + 3 * side) % 8) % tl.minimum(16, C - s)
    use = orig == chosen
    dst = ((h * COUNT + g) * 16 + tok % 16)[:, None] * 256 + d[None, :]
    tl.store(ROUTE + RES_OFF + dst, k - km[None, :], mask=use[:, None])

    vb = tl.load(XV + pos + 256)
    tl.store(SV + out, vb, cache_modifier=".cs")
    v = vb.to(tl.float32)
    vm = tl.sum(v, axis=0) * (1.0 / 64.0)
    tl.store(TEMP + VM_OFF + center_row * 128 + d, vm)
    tl.store(ROUTE + RES_OFF + dst + 128, v - vm[None, :], mask=use[:, None])
    if PAD_CENTERS:
        pad_block = NB + block
        if pad_block < NBP:
            pad_row = h * NBP + pad_block
            tl.store(TEMP + pad_row * 128 + d, 0.0)
            tl.store(TEMP + VM_OFF + pad_row * 128 + d, 0.0)
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _scores_cov(
    ROUTE,
    TEMP,
    S,
    C: tl.constexpr,
    CB: tl.constexpr,
    SP: tl.constexpr,
    ROWS,
    NORM: tl.constexpr,
    S_OFF: tl.constexpr,
    QP_OFF: tl.constexpr,
    KM_OFF: tl.constexpr,
    RES_OFF: tl.constexpr,
    COV_OFF: tl.constexpr,
    PM: tl.constexpr,
    PN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    USE_GDC: tl.constexpr,
    KEYED: tl.constexpr,
    FULL_M: tl.constexpr,
    FULL_N: tl.constexpr,
    STORE_FULL_N: tl.constexpr,
    FULL_ROWS: tl.constexpr,
    TAIL_ROWS: tl.constexpr,
    WIDE: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    h = tl.program_id(1)
    if WIDE:
        h = h.to(tl.int64)
    if pid >= 7:
        score_pid = pid - 7
        pm = score_pid // PN
        pn = score_pid - pm * PN
        on = pn * BN + tl.arange(0, BN)
        d = tl.arange(0, 128)
        if FULL_N:
            b = tl.load(ROUTE + KM_OFF + (h * C + on[:, None]) * 128 + d[None, :])
        else:
            b = tl.load(
                ROUTE + KM_OFF + (h * C + on[:, None]) * 128 + d[None, :],
                on[:, None] < C,
                0.0,
            )
        bt = tl.trans(b)
        if BM >= 512:
            # Four or more 128-row halves per CTA: software-pipeline the
            # Q-panel loads so the next half's tile is already in flight
            # while the current one reduces.  Two stages keep the CTA at
            # 96 KiB, which still hosts two blocks per SM; three stages
            # drop it to one and measured slower.  Shallower tile counts
            # keep the fully unrolled form, which measured faster there.
            for half in tl.range(0, BM // 128, num_stages=2):
                om = pm * BM + half * 128 + tl.arange(0, 128)
                if FULL_M:
                    a = tl.load(
                        ROUTE + QP_OFF + (h * C + om[:, None]) * 128 + d[None, :]
                    )
                else:
                    a = tl.load(
                        ROUTE + QP_OFF + (h * C + om[:, None]) * 128 + d[None, :],
                        om[:, None] < C,
                        0.0,
                    )
                z = tl.dot(a, bt)
                z5 = tl.reshape(z, (32, 4, 32, 2, 2))
                k0, k1 = tl.split(z5)
                c0, c2 = tl.split(k0)
                c1, c3 = tl.split(k1)
                m1 = tl.maximum(tl.maximum(c0, c1), tl.maximum(c2, c3))
                sq = m1 + tl.log2(
                    (tl.exp2(c0 - m1) + tl.exp2(c2 - m1))
                    + (tl.exp2(c1 - m1) + tl.exp2(c3 - m1))
                )
                sq4 = tl.reshape(tl.trans(sq, 0, 2, 1), (32, 32, 2, 2))
                q0, q1 = tl.split(sq4)
                s0, s2 = tl.split(q0)
                s1, s3 = tl.split(q1)
                m2 = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
                fs = (
                    (tl.exp2(s0 - m2) + tl.exp2(s1 - m2)) + tl.exp2(s2 - m2)
                ) + tl.exp2(s3 - m2)
                out = (m2 + tl.log2(fs)) * _LN2
                if KEYED:
                    bits = out.to(tl.int32, bitcast=True)
                    key = bits ^ ((bits >> 31) | (-2147483648))
                    out = key.to(tl.float32, bitcast=True)
                rm = pm * (BM // 4) + half * 32 + tl.arange(0, 32)
                rn = pn * 32 + tl.arange(0, 32)
                if FULL_M and STORE_FULL_N:
                    tl.store(S + S_OFF + (h * CB + rm[:, None]) * SP + rn[None, :], out)
                elif FULL_M:
                    tl.store(
                        S + S_OFF + (h * CB + rm[:, None]) * SP + rn[None, :],
                        out,
                        rn[None, :] < CB,
                    )
                elif STORE_FULL_N:
                    tl.store(
                        S + S_OFF + (h * CB + rm[:, None]) * SP + rn[None, :],
                        out,
                        rm[:, None] < CB,
                    )
                else:
                    tl.store(
                        S + S_OFF + (h * CB + rm[:, None]) * SP + rn[None, :],
                        out,
                        (rm[:, None] < CB) & (rn[None, :] < CB),
                    )
        elif BM >= 256:
            for half in tl.static_range(BM // 128):
                om = pm * BM + half * 128 + tl.arange(0, 128)
                if FULL_M:
                    a = tl.load(
                        ROUTE + QP_OFF + (h * C + om[:, None]) * 128 + d[None, :]
                    )
                else:
                    a = tl.load(
                        ROUTE + QP_OFF + (h * C + om[:, None]) * 128 + d[None, :],
                        om[:, None] < C,
                        0.0,
                    )
                z = tl.dot(a, bt)
                z5 = tl.reshape(z, (32, 4, 32, 2, 2))
                k0, k1 = tl.split(z5)
                c0, c2 = tl.split(k0)
                c1, c3 = tl.split(k1)
                m1 = tl.maximum(tl.maximum(c0, c1), tl.maximum(c2, c3))
                sq = m1 + tl.log2(
                    (tl.exp2(c0 - m1) + tl.exp2(c2 - m1))
                    + (tl.exp2(c1 - m1) + tl.exp2(c3 - m1))
                )
                sq4 = tl.reshape(tl.trans(sq, 0, 2, 1), (32, 32, 2, 2))
                q0, q1 = tl.split(sq4)
                s0, s2 = tl.split(q0)
                s1, s3 = tl.split(q1)
                m2 = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
                fs = (
                    (tl.exp2(s0 - m2) + tl.exp2(s1 - m2)) + tl.exp2(s2 - m2)
                ) + tl.exp2(s3 - m2)
                out = (m2 + tl.log2(fs)) * _LN2
                if KEYED:
                    bits = out.to(tl.int32, bitcast=True)
                    key = bits ^ ((bits >> 31) | (-2147483648))
                    out = key.to(tl.float32, bitcast=True)
                rm = pm * (BM // 4) + half * 32 + tl.arange(0, 32)
                rn = pn * 32 + tl.arange(0, 32)
                if FULL_M and STORE_FULL_N:
                    tl.store(S + S_OFF + (h * CB + rm[:, None]) * SP + rn[None, :], out)
                elif FULL_M:
                    tl.store(
                        S + S_OFF + (h * CB + rm[:, None]) * SP + rn[None, :],
                        out,
                        rn[None, :] < CB,
                    )
                elif STORE_FULL_N:
                    tl.store(
                        S + S_OFF + (h * CB + rm[:, None]) * SP + rn[None, :],
                        out,
                        rm[:, None] < CB,
                    )
                else:
                    tl.store(
                        S + S_OFF + (h * CB + rm[:, None]) * SP + rn[None, :],
                        out,
                        (rm[:, None] < CB) & (rn[None, :] < CB),
                    )

        else:
            s_0 = tl.zeros((BM // 4, BN // 4), tl.float32)
            s_1 = s_0
            s_2 = s_0
            s_3 = s_0
            for i in tl.static_range(4):
                om = pm * BM + i + 4 * tl.arange(0, BM // 4)
                if FULL_M:
                    a = tl.load(
                        ROUTE + QP_OFF + (h * C + om[:, None]) * 128 + d[None, :]
                    )
                else:
                    a = tl.load(
                        ROUTE + QP_OFF + (h * C + om[:, None]) * 128 + d[None, :],
                        om[:, None] < C,
                        0.0,
                    )
                z = tl.dot(a, bt)
                z4 = tl.reshape(z, (BM // 4, BN // 4, 2, 2))
                q0, q1 = tl.split(z4)
                c0, c2 = tl.split(q0)
                c1, c3 = tl.split(q1)
                m1 = tl.maximum(tl.maximum(c0, c1), tl.maximum(c2, c3))
                sx = m1 + tl.log2(
                    (tl.exp2(c0 - m1) + tl.exp2(c2 - m1))
                    + (tl.exp2(c1 - m1) + tl.exp2(c3 - m1))
                )
                if i == 0:
                    s_0 = sx
                elif i == 1:
                    s_1 = sx
                elif i == 2:
                    s_2 = sx
                else:
                    s_3 = sx
            m2 = tl.maximum(tl.maximum(s_0, s_1), tl.maximum(s_2, s_3))
            fs = (
                (tl.exp2(s_0 - m2) + tl.exp2(s_1 - m2)) + tl.exp2(s_2 - m2)
            ) + tl.exp2(s_3 - m2)
            out = (m2 + tl.log2(fs)) * _LN2
            if KEYED:
                bits = out.to(tl.int32, bitcast=True)
                key = bits ^ ((bits >> 31) | (-2147483648))
                out = key.to(tl.float32, bitcast=True)
            rm = pm * (BM // 4) + tl.arange(0, BM // 4)
            rn = pn * (BN // 4) + tl.arange(0, BN // 4)
            if FULL_M and STORE_FULL_N:
                tl.store(S + S_OFF + (h * CB + rm[:, None]) * SP + rn[None, :], out)
            elif FULL_M:
                tl.store(
                    S + S_OFF + (h * CB + rm[:, None]) * SP + rn[None, :],
                    out,
                    rn[None, :] < CB,
                )
            elif STORE_FULL_N:
                tl.store(
                    S + S_OFF + (h * CB + rm[:, None]) * SP + rn[None, :],
                    out,
                    rm[:, None] < CB,
                )
            else:
                tl.store(
                    S + S_OFF + (h * CB + rm[:, None]) * SP + rn[None, :],
                    out,
                    (rm[:, None] < CB) & (rn[None, :] < CB),
                )
    else:
        tile = pid
        if tile < 3:
            bm = tl.where(tile == 2, 1, 0)
            bn = tl.where(tile == 0, 0, 1)
        else:
            kv_tile = tile - 3
            bm = kv_tile // 2
            bn = 2 + kv_tile - bm * 2
        m = bm * 64 + tl.arange(0, 64)
        n = bn * 64 + tl.arange(0, 64)
        acc = tl.zeros((64, 64), tl.float32)
        if FULL_ROWS:
            for start in range(0, ROWS, 64):
                k = start + tl.arange(0, 64)
                cov_a = tl.load(
                    ROUTE + RES_OFF + (h * ROWS + k[:, None]) * 256 + m[None, :]
                )
                cov_b = tl.load(
                    ROUTE + RES_OFF + (h * ROWS + k[:, None]) * 256 + n[None, :]
                )
                acc += tl.dot(tl.trans(cov_a), cov_b)
        else:
            full_rows = ROWS - TAIL_ROWS
            for start in range(0, full_rows, 64):
                k = start + tl.arange(0, 64)
                cov_a = tl.load(
                    ROUTE + RES_OFF + (h * ROWS + k[:, None]) * 256 + m[None, :]
                )
                cov_b = tl.load(
                    ROUTE + RES_OFF + (h * ROWS + k[:, None]) * 256 + n[None, :]
                )
                acc += tl.dot(tl.trans(cov_a), cov_b)
            k = full_rows + tl.arange(0, 64)
            valid = tl.arange(0, 64) < TAIL_ROWS
            cov_tail_a = tl.load(
                ROUTE + RES_OFF + (h * ROWS + k[:, None]) * 256 + m[None, :],
                valid[:, None],
                0.0,
            )
            cov_tail_b = tl.load(
                ROUTE + RES_OFF + (h * ROWS + k[:, None]) * 256 + n[None, :],
                valid[:, None],
                0.0,
            )
            acc += tl.dot(tl.trans(cov_tail_a), cov_tail_b)
        scaled = (acc.to(tl.bfloat16).to(tl.float32) * NORM).to(tl.bfloat16)
        tl.store(TEMP + COV_OFF + (h * 128 + m[:, None]) * 256 + n[None, :], scaled)
        if tile == 1:
            tl.store(
                TEMP + COV_OFF + (h * 128 + n[:, None]) * 256 + m[None, :],
                tl.trans(scaled),
            )


@triton.jit(do_not_specialize=["Keep"])
def _select(
    S,
    Bias,
    Ids,
    OQ,
    Inv,
    Keep,
    C: tl.constexpr,
    CB: tl.constexpr,
    SSP: tl.constexpr,
    BSP: tl.constexpr,
    PF: tl.constexpr,
    S_OFF: tl.constexpr,
    B_OFF: tl.constexpr,
    BLOCK: tl.constexpr,
    COMPACT: tl.constexpr,
    TCMASK: tl.constexpr,
    SCATTER: tl.constexpr,
    USE_GDC: tl.constexpr,
    KEYED: tl.constexpr,
    WIDE: tl.constexpr,
):
    blk = tl.program_id(0)
    h = tl.program_id(1)
    if WIDE:
        h = h.to(tl.int64)
    idx = tl.arange(0, BLOCK)
    valid = idx < CB
    ob = h * C * 16
    lim = C * 16
    j = tl.arange(0, 16)
    anchor = tl.load(OQ + ob + blk * 64 + (j % 4) * 16 + 8, j < 12, 0).to(tl.int32)
    tgt = anchor + (j // 4 - 1) * (PF * 16)
    okm = (tgt >= 0) & (tgt < lim) & (j < 12)
    col = tl.load(Inv + ob + tgt, okm, -1.0).to(tl.int32, bitcast=True)
    if SCATTER:
        # This score row is private to the selector CTA.  Twelve protected
        # stores plus a CTA fence are cheaper than zeroing and reading a
        # BLOCK-bin histogram on multi-head wide selectors.
        tl.store(
            S + S_OFF + (h * CB + blk) * SSP + col,
            tl.full((16,), float("inf"), tl.float32),
            okm,
        )
        tl.debug_barrier()
    if KEYED:
        ukey = tl.load(S + S_OFF + (h * CB + blk) * SSP + idx, valid, 0.0).to(
            tl.uint32, bitcast=True
        )
    else:
        s = tl.load(S + S_OFF + (h * CB + blk) * SSP + idx, valid, -float("inf"))
    if not SCATTER:
        prot = tl.histogram(tl.where(okm, col, 0), BLOCK, mask=okm) > 0
    if KEYED:
        if not SCATTER:
            ukey = tl.where(prot, tl.full((), 0xFF800000, tl.uint32), ukey)
    else:
        if not SCATTER:
            s = tl.where(prot, float("inf"), s)
        bits = s.to(tl.int32, bitcast=True)
        key = bits ^ ((bits >> 31) | (-2147483648))
        ukey = key.to(tl.uint32, bitcast=True)
    ukey = tl.where(valid, ukey, 0)
    prefix = tl.zeros((), tl.uint32)
    if BLOCK == 256:
        ordered = tl.sort(ukey, dim=0)
        threshold_lane = BLOCK - Keep
        prefix = tl.sum(tl.where(idx == threshold_lane, ordered, 0))
    elif BLOCK == 512:
        active = valid
        rank_need = Keep
        bins = tl.arange(0, 16)
        done = tl.zeros((), tl.int1)
        for shift in tl.static_range(28, -1, -4):
            if not done:
                digit = ((ukey >> shift) & 15).to(tl.int32)
                hist = tl.histogram(digit, 16, mask=active)
                ge = tl.cumsum(hist, axis=0, reverse=True)
                chosen = tl.max(tl.where(ge >= rank_need, bins, -1), axis=0)
                above = tl.sum(tl.where(bins > chosen, hist, 0), axis=0)
                rank_need -= above
                chosen_count = tl.sum(tl.where(bins == chosen, hist, 0), axis=0)
                active &= digit == chosen
                prefix |= chosen.to(tl.uint32) << shift
                done = chosen_count == rank_need
    elif BLOCK < 1024:
        for bit in tl.static_range(31, -1, -1):
            cand = prefix | (tl.full((), 1, tl.uint32) << bit)
            cnt = tl.sum(tl.where(ukey >= cand, 1, 0))
            prefix = tl.where(cnt >= Keep, cand, prefix)
    else:
        active = valid
        rank_need = Keep
        bins = tl.arange(0, 256)
        done = tl.zeros((), tl.int1)
        for shift in tl.static_range(24, -1, -8):
            if not done:
                digit = ((ukey >> shift) & 255).to(tl.int32)
                hist = tl.histogram(digit, 256, mask=active)
                ge = tl.cumsum(hist, axis=0, reverse=True)
                chosen = tl.max(tl.where(ge >= rank_need, bins, -1), axis=0)
                above = tl.sum(tl.where(bins > chosen, hist, 0), axis=0)
                rank_need -= above
                chosen_count = tl.sum(tl.where(bins == chosen, hist, 0), axis=0)
                active &= digit == chosen
                prefix |= chosen.to(tl.uint32) << shift
                done = chosen_count == rank_need
    gt = (ukey > prefix) & valid
    eq = (ukey == prefix) & valid
    ngt = tl.sum(tl.where(gt, 1, 0))
    if BLOCK >= 256 and BLOCK < 32768:
        packed = tl.where(gt, 1, 0) + tl.where(eq, 65536, 0)
        excl = tl.cumsum(packed, 0) - packed
        cgt = excl & 65535
        rank = excl >> 16
        room = Keep - ngt
        sel = gt | (eq & (rank < room))
        pos = cgt + tl.minimum(rank, room)
        seli = tl.where(sel, 1, 0)
    elif BLOCK >= 32768:
        gti = tl.where(gt, 1, 0)
        eqi = tl.where(eq, 1, 0)
        cgt = tl.cumsum(gti, 0) - gti
        rank = tl.cumsum(eqi, 0) - eqi
        room = Keep - ngt
        sel = gt | (eq & (rank < room))
        pos = cgt + tl.minimum(rank, room)
        seli = tl.where(sel, 1, 0)
    else:
        rank = tl.cumsum(tl.where(eq, 1, 0), 0) - tl.where(eq, 1, 0)
        sel = gt | (eq & (rank < Keep - ngt))
        seli = tl.where(sel, 1, 0)
        pos = tl.cumsum(seli, 0) - seli
    tl.store(Ids + (h * CB + blk) * Keep + pos, idx, sel)
    if COMPACT:
        miss = valid & ~sel
        # `pos` already counts selected indices preceding each lane, so this
        # directly yields the ascending rank in the complement.
        mpos = idx - pos
        tl.store(
            S + S_OFF + (h * CB + blk) * SSP + mpos,
            idx.to(tl.float32, bitcast=True),
            miss,
        )
    elif TCMASK:
        # The Q1 mask MMA multiplies this finite BF16 value by two, producing
        # exact -inf for selected and padded columns while live columns add 0.
        bias = tl.where(sel | ~valid, -3.3895313892515355e38, 0.0)
        tl.store(
            Bias + B_OFF + (h * CB + blk) * BSP + idx,
            bias.to(tl.bfloat16),
            idx < BSP // 2,
        )
    else:
        if BLOCK < 32:
            packed = tl.sum(seli << idx)
            tl.store(
                S + S_OFF + (h * CB + blk) * SSP, packed.to(tl.float32, bitcast=True)
            )
        else:
            nw: tl.constexpr = BLOCK // 32
            word = tl.arange(0, nw)
            packed = tl.sum(tl.reshape(seli << (idx % 32), (nw, 32)), axis=1)
            tl.store(
                S + S_OFF + (h * CB + blk) * SSP + word,
                packed.to(tl.float32, bitcast=True),
                word < CB,
            )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["Keep"])
def _select576(
    S,
    Bias,
    Ids,
    OQ,
    Inv,
    Keep,
    C: tl.constexpr,
    CB: tl.constexpr,
    SSP: tl.constexpr,
    BSP: tl.constexpr,
    PF: tl.constexpr,
    S_OFF: tl.constexpr,
    B_OFF: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """Exact 512+64-lane selector for the CB546 dense-bias path."""
    blk = tl.program_id(0)
    h = tl.program_id(1)
    idx0 = tl.arange(0, 512)
    lane1 = tl.arange(0, 64)
    idx1 = 512 + lane1
    valid0 = idx0 < CB
    valid1 = idx1 < CB

    ob = h * C * 16
    lim = C * 16
    j = tl.arange(0, 16)
    anchor = tl.load(OQ + ob + blk * 64 + (j % 4) * 16 + 8, j < 12, 0).to(tl.int32)
    tgt = anchor + (j // 4 - 1) * (PF * 16)
    okm = (tgt >= 0) & (tgt < lim) & (j < 12)
    col = tl.load(Inv + ob + tgt, okm, -1.0).to(tl.int32, bitcast=True)
    # Each selector CTA owns its score row.  Protect the temporal anchors in
    # place, exactly as the wide direct-scatter selector does.
    score_row = S + S_OFF + (h * CB + blk) * SSP
    tl.store(score_row + col, tl.full((16,), float("inf"), tl.float32), okm)
    tl.debug_barrier()

    s0 = tl.load(score_row + idx0, valid0, -float("inf"))
    s1 = tl.load(score_row + idx1, valid1, -float("inf"))
    bits0 = s0.to(tl.int32, bitcast=True)
    bits1 = s1.to(tl.int32, bitcast=True)
    key0 = bits0 ^ ((bits0 >> 31) | (-2147483648))
    key1 = bits1 ^ ((bits1 >> 31) | (-2147483648))
    ukey0 = tl.where(valid0, key0.to(tl.uint32, bitcast=True), 0)
    ukey1 = tl.where(valid1, key1.to(tl.uint32, bitcast=True), 0)

    # One global radix threshold across both physical chunks.  The exact
    # early exit is valid when every key in the surviving byte bucket belongs
    # in the top-K; unprocessed low bytes may then remain zero in `prefix`.
    active0 = valid0
    active1 = valid1
    rank_need = Keep
    prefix = tl.zeros((), tl.uint32)
    bins = tl.arange(0, 256)
    done = tl.zeros((), tl.int1)
    for shift in tl.static_range(24, -1, -8):
        if not done:
            digit0 = ((ukey0 >> shift) & 255).to(tl.int32)
            digit1 = ((ukey1 >> shift) & 255).to(tl.int32)
            hist = tl.histogram(digit0, 256, mask=active0) + tl.histogram(
                digit1, 256, mask=active1
            )
            ge = tl.cumsum(hist, axis=0, reverse=True)
            chosen = tl.max(tl.where(ge >= rank_need, bins, -1), axis=0)
            above = tl.sum(tl.where(bins > chosen, hist, 0), axis=0)
            rank_need -= above
            chosen_count = tl.sum(tl.where(bins == chosen, hist, 0), axis=0)
            active0 &= digit0 == chosen
            active1 &= digit1 == chosen
            prefix |= chosen.to(tl.uint32) << shift
            done = chosen_count == rank_need

    gt0 = (ukey0 > prefix) & valid0
    eq0 = (ukey0 == prefix) & valid0
    gt1 = (ukey1 > prefix) & valid1
    eq1 = (ukey1 == prefix) & valid1
    ngt0 = tl.sum(tl.where(gt0, 1, 0))
    ngt1 = tl.sum(tl.where(gt1, 1, 0))
    neq0 = tl.sum(tl.where(eq0, 1, 0))
    room = Keep - ngt0 - ngt1

    # The two packed scans maintain independent counts of strictly-greater
    # and equal keys.  Chunk 1 is offset by chunk 0's totals, so selection and
    # output positions remain globally ascending across indices 0..545.
    packed0 = tl.where(gt0, 1, 0) + tl.where(eq0, 65536, 0)
    excl0 = tl.cumsum(packed0, axis=0) - packed0
    cgt0 = excl0 & 65535
    rank0 = excl0 >> 16
    sel0 = gt0 | (eq0 & (rank0 < room))
    pos0 = cgt0 + tl.minimum(rank0, room)

    packed1 = tl.where(gt1, 1, 0) + tl.where(eq1, 65536, 0)
    excl1 = tl.cumsum(packed1, axis=0) - packed1
    cgt1 = ngt0 + (excl1 & 65535)
    rank1 = neq0 + (excl1 >> 16)
    sel1 = gt1 | (eq1 & (rank1 < room))
    pos1 = cgt1 + tl.minimum(rank1, room)

    ids_row = Ids + (h * CB + blk) * Keep
    tl.store(ids_row + pos0, idx0, sel0)
    tl.store(ids_row + pos1, idx1, sel1)

    # Dense Q1 bias has physical width CBP=640.  Write every element,
    # including invalid score lanes 546..575 and padding lanes 576..639.
    bias_row = Bias + B_OFF + (h * CB + blk) * BSP
    neg = tl.full((), -3.3895313892515355e38, tl.float32)
    bias0 = tl.where(sel0 | ~valid0, neg, 0.0)
    bias1 = tl.where(sel1 | ~valid1, neg, 0.0)
    tl.store(bias_row + idx0, bias0.to(tl.bfloat16))
    tl.store(bias_row + idx1, bias1.to(tl.bfloat16))
    pad = 576 + tl.arange(0, 64)
    pad_bias = tl.full((64,), -3.3895313892515355e38, tl.float32).to(tl.bfloat16)
    tl.store(bias_row + pad, pad_bias)

    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["Keep"])
def _select_1280(
    S,
    Bias,
    Ids,
    OQ,
    Inv,
    Keep,
    C: tl.constexpr,
    CB: tl.constexpr,
    SSP: tl.constexpr,
    BSP: tl.constexpr,
    PF: tl.constexpr,
    S_OFF: tl.constexpr,
    B_OFF: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """Exact 1024+256-lane selector for CB=1260 padded to 1280."""
    blk = tl.program_id(0)
    h = tl.program_id(1)
    idx0 = tl.arange(0, 1024)
    idx1 = 1024 + tl.arange(0, 256)
    valid0 = idx0 < CB
    valid1 = idx1 < CB

    ob = h * C * 16
    lim = C * 16
    j = tl.arange(0, 16)
    anchor = tl.load(OQ + ob + blk * 64 + (j % 4) * 16 + 8, j < 12, 0).to(tl.int32)
    tgt = anchor + (j // 4 - 1) * (PF * 16)
    okm = (tgt >= 0) & (tgt < lim) & (j < 12)
    col = tl.load(Inv + ob + tgt, okm, -1.0).to(tl.int32, bitcast=True)
    tl.store(
        S + S_OFF + (h * CB + blk) * SSP + col,
        tl.full((16,), float("inf"), tl.float32),
        okm,
    )
    tl.debug_barrier()

    s0 = tl.load(S + S_OFF + (h * CB + blk) * SSP + idx0, valid0, -float("inf"))
    s1 = tl.load(S + S_OFF + (h * CB + blk) * SSP + idx1, valid1, -float("inf"))
    bits0 = s0.to(tl.int32, bitcast=True)
    bits1 = s1.to(tl.int32, bitcast=True)
    key0 = bits0 ^ ((bits0 >> 31) | (-2147483648))
    key1 = bits1 ^ ((bits1 >> 31) | (-2147483648))
    ukey0 = tl.where(valid0, key0.to(tl.uint32, bitcast=True), 0)
    ukey1 = tl.where(valid1, key1.to(tl.uint32, bitcast=True), 0)

    prefix = tl.zeros((), tl.uint32)
    active0 = valid0
    active1 = valid1
    rank_need = Keep
    bins = tl.arange(0, 256)
    done = tl.zeros((), tl.int1)
    for shift in tl.static_range(24, -1, -8):
        if not done:
            digit0 = ((ukey0 >> shift) & 255).to(tl.int32)
            digit1 = ((ukey1 >> shift) & 255).to(tl.int32)
            hist = tl.histogram(digit0, 256, mask=active0) + tl.histogram(
                digit1, 256, mask=active1
            )
            ge = tl.cumsum(hist, axis=0, reverse=True)
            chosen = tl.max(tl.where(ge >= rank_need, bins, -1), axis=0)
            above = tl.sum(tl.where(bins > chosen, hist, 0), axis=0)
            rank_need -= above
            chosen_count = tl.sum(tl.where(bins == chosen, hist, 0), axis=0)
            active0 &= digit0 == chosen
            active1 &= digit1 == chosen
            prefix |= chosen.to(tl.uint32) << shift
            done = chosen_count == rank_need

    gt0 = (ukey0 > prefix) & valid0
    eq0 = (ukey0 == prefix) & valid0
    gt1 = (ukey1 > prefix) & valid1
    eq1 = (ukey1 == prefix) & valid1
    ngt = tl.sum(tl.where(gt0, 1, 0), axis=0) + tl.sum(tl.where(gt1, 1, 0), axis=0)
    room = Keep - ngt

    packed0 = tl.where(gt0, 1, 0) + tl.where(eq0, 65536, 0)
    packed1 = tl.where(gt1, 1, 0) + tl.where(eq1, 65536, 0)
    excl0 = tl.cumsum(packed0, axis=0) - packed0
    chunk0_total = tl.sum(packed0, axis=0)
    excl1 = chunk0_total + tl.cumsum(packed1, axis=0) - packed1
    cgt0 = excl0 & 65535
    cgt1 = excl1 & 65535
    rank0 = excl0 >> 16
    rank1 = excl1 >> 16
    sel0 = gt0 | (eq0 & (rank0 < room))
    sel1 = gt1 | (eq1 & (rank1 < room))
    pos0 = cgt0 + tl.minimum(rank0, room)
    pos1 = cgt1 + tl.minimum(rank1, room)
    out_base = (h * CB + blk) * Keep
    tl.store(Ids + out_base + pos0, idx0, sel0)
    tl.store(Ids + out_base + pos1, idx1, sel1)

    # The 20 padded columns 1260..1279 must remain excluded in persistent Q1.
    bias0 = tl.where(sel0 | ~valid0, -3.3895313892515355e38, 0.0)
    bias1 = tl.where(sel1 | ~valid1, -3.3895313892515355e38, 0.0)
    tl.store(
        Bias + B_OFF + (h * CB + blk) * BSP + idx0,
        bias0.to(tl.bfloat16),
        idx0 < BSP // 2,
    )
    tl.store(
        Bias + B_OFF + (h * CB + blk) * BSP + idx1,
        bias1.to(tl.bfloat16),
        idx1 < BSP // 2,
    )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["Keep"])
def _select_3k(
    S,
    Bias,
    Ids,
    OQ,
    Inv,
    Keep,
    C: tl.constexpr,
    CB: tl.constexpr,
    SSP: tl.constexpr,
    BSP: tl.constexpr,
    PF: tl.constexpr,
    S_OFF: tl.constexpr,
    B_OFF: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """Exact 2048+1024-lane selector for the padded CB=2880 row.

    Combining the two byte histograms produces the same radix threshold as a
    single 4096-lane vector.  The second chunk's exclusive selected prefixes
    start at the first chunk's totals, preserving global ascending ID order
    and the smaller-ID rule for ties.
    """
    blk = tl.program_id(0)
    h = tl.program_id(1)
    idx0 = tl.arange(0, 2048)
    idx1 = 2048 + tl.arange(0, 1024)
    valid0 = idx0 < CB
    valid1 = idx1 < CB

    ob = h * C * 16
    lim = C * 16
    j = tl.arange(0, 16)
    anchor = tl.load(OQ + ob + blk * 64 + (j % 4) * 16 + 8, j < 12, 0).to(tl.int32)
    tgt = anchor + (j // 4 - 1) * (PF * 16)
    okm = (tgt >= 0) & (tgt < lim) & (j < 12)
    col = tl.load(Inv + ob + tgt, okm, -1.0).to(tl.int32, bitcast=True)
    # CB=2880 uses the established direct protected-column scatter.  The row
    # is private to this selector CTA, and the barrier orders the stores before
    # both score chunks are loaded.
    tl.store(
        S + S_OFF + (h * CB + blk) * SSP + col,
        tl.full((16,), float("inf"), tl.float32),
        okm,
    )
    tl.debug_barrier()

    s0 = tl.load(S + S_OFF + (h * CB + blk) * SSP + idx0, valid0, -float("inf"))
    s1 = tl.load(S + S_OFF + (h * CB + blk) * SSP + idx1, valid1, -float("inf"))
    bits0 = s0.to(tl.int32, bitcast=True)
    bits1 = s1.to(tl.int32, bitcast=True)
    key0 = bits0 ^ ((bits0 >> 31) | (-2147483648))
    key1 = bits1 ^ ((bits1 >> 31) | (-2147483648))
    ukey0 = tl.where(valid0, key0.to(tl.uint32, bitcast=True), 0)
    ukey1 = tl.where(valid1, key1.to(tl.uint32, bitcast=True), 0)

    prefix = tl.zeros((), tl.uint32)
    active0 = valid0
    active1 = valid1
    rank_need = Keep
    bins = tl.arange(0, 256)
    done = tl.zeros((), tl.int1)
    for shift in tl.static_range(24, -1, -8):
        if not done:
            digit0 = ((ukey0 >> shift) & 255).to(tl.int32)
            digit1 = ((ukey1 >> shift) & 255).to(tl.int32)
            hist = tl.histogram(digit0, 256, mask=active0) + tl.histogram(
                digit1, 256, mask=active1
            )
            ge = tl.cumsum(hist, axis=0, reverse=True)
            chosen = tl.max(tl.where(ge >= rank_need, bins, -1), axis=0)
            above = tl.sum(tl.where(bins > chosen, hist, 0), axis=0)
            rank_need -= above
            chosen_count = tl.sum(tl.where(bins == chosen, hist, 0), axis=0)
            active0 &= digit0 == chosen
            active1 &= digit1 == chosen
            prefix |= chosen.to(tl.uint32) << shift
            done = chosen_count == rank_need

    gt0 = (ukey0 > prefix) & valid0
    eq0 = (ukey0 == prefix) & valid0
    gt1 = (ukey1 > prefix) & valid1
    eq1 = (ukey1 == prefix) & valid1
    ngt = tl.sum(tl.where(gt0, 1, 0), axis=0) + tl.sum(tl.where(gt1, 1, 0), axis=0)
    room = Keep - ngt

    # Pack the two exclusive counters exactly as the generic selector does.
    # Counts are at most 2880, so the low/high 16-bit fields cannot carry.
    packed0 = tl.where(gt0, 1, 0) + tl.where(eq0, 65536, 0)
    packed1 = tl.where(gt1, 1, 0) + tl.where(eq1, 65536, 0)
    excl0 = tl.cumsum(packed0, axis=0) - packed0
    chunk0_total = tl.sum(packed0, axis=0)
    excl1 = chunk0_total + tl.cumsum(packed1, axis=0) - packed1
    cgt0 = excl0 & 65535
    cgt1 = excl1 & 65535
    rank0 = excl0 >> 16
    rank1 = excl1 >> 16
    sel0 = gt0 | (eq0 & (rank0 < room))
    sel1 = gt1 | (eq1 & (rank1 < room))
    pos0 = cgt0 + tl.minimum(rank0, room)
    pos1 = cgt1 + tl.minimum(rank1, room)
    out_base = (h * CB + blk) * Keep
    tl.store(Ids + out_base + pos0, idx0, sel0)
    tl.store(Ids + out_base + pos1, idx1, sel1)

    # Preserve the dense BF16 tensor-core mask consumed by persistent Q1.
    bias0 = tl.where(sel0 | ~valid0, -3.3895313892515355e38, 0.0)
    bias1 = tl.where(sel1 | ~valid1, -3.3895313892515355e38, 0.0)
    tl.store(
        Bias + B_OFF + (h * CB + blk) * BSP + idx0,
        bias0.to(tl.bfloat16),
        idx0 < BSP // 2,
    )
    tl.store(
        Bias + B_OFF + (h * CB + blk) * BSP + idx1,
        bias1.to(tl.bfloat16),
        idx1 < BSP // 2,
    )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["Keep"])
def _select_1792(
    S,
    Bias,
    Ids,
    OQ,
    Inv,
    Keep,
    C: tl.constexpr,
    CB: tl.constexpr,
    SSP: tl.constexpr,
    BSP: tl.constexpr,
    PF: tl.constexpr,
    S_OFF: tl.constexpr,
    B_OFF: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """Exact 1024+512+256-lane selector for CB=1792."""
    blk = tl.program_id(0)
    h = tl.program_id(1)
    idx0 = tl.arange(0, 1024)
    idx1 = 1024 + tl.arange(0, 512)
    idx2 = 1536 + tl.arange(0, 256)
    valid0 = idx0 < CB
    valid1 = idx1 < CB
    valid2 = idx2 < CB

    ob = h * C * 16
    lim = C * 16
    j = tl.arange(0, 16)
    anchor = tl.load(OQ + ob + blk * 64 + (j % 4) * 16 + 8, j < 12, 0).to(tl.int32)
    tgt = anchor + (j // 4 - 1) * (PF * 16)
    okm = (tgt >= 0) & (tgt < lim) & (j < 12)
    col = tl.load(Inv + ob + tgt, okm, -1.0).to(tl.int32, bitcast=True)
    score_row = S + S_OFF + (h * CB + blk) * SSP
    tl.store(score_row + col, tl.full((16,), float("inf"), tl.float32), okm)
    tl.debug_barrier()

    s0 = tl.load(score_row + idx0, valid0, -float("inf"))
    s1 = tl.load(score_row + idx1, valid1, -float("inf"))
    s2 = tl.load(score_row + idx2, valid2, -float("inf"))
    bits0 = s0.to(tl.int32, bitcast=True)
    bits1 = s1.to(tl.int32, bitcast=True)
    bits2 = s2.to(tl.int32, bitcast=True)
    key0 = bits0 ^ ((bits0 >> 31) | (-2147483648))
    key1 = bits1 ^ ((bits1 >> 31) | (-2147483648))
    key2 = bits2 ^ ((bits2 >> 31) | (-2147483648))
    ukey0 = tl.where(valid0, key0.to(tl.uint32, bitcast=True), 0)
    ukey1 = tl.where(valid1, key1.to(tl.uint32, bitcast=True), 0)
    ukey2 = tl.where(valid2, key2.to(tl.uint32, bitcast=True), 0)

    # Find one exact threshold across all three chunks.  When the surviving
    # byte bucket is needed in full, the remaining low bytes cannot change
    # membership, so the same exact early-exit rule as the wide selector
    # applies.
    prefix = tl.zeros((), tl.uint32)
    active0 = valid0
    active1 = valid1
    active2 = valid2
    rank_need = Keep
    bins = tl.arange(0, 256)
    done = tl.zeros((), tl.int1)
    for shift in tl.static_range(24, -1, -8):
        if not done:
            digit0 = ((ukey0 >> shift) & 255).to(tl.int32)
            digit1 = ((ukey1 >> shift) & 255).to(tl.int32)
            digit2 = ((ukey2 >> shift) & 255).to(tl.int32)
            hist = (
                tl.histogram(digit0, 256, mask=active0)
                + tl.histogram(digit1, 256, mask=active1)
                + tl.histogram(digit2, 256, mask=active2)
            )
            ge = tl.cumsum(hist, axis=0, reverse=True)
            chosen = tl.max(tl.where(ge >= rank_need, bins, -1), axis=0)
            above = tl.sum(tl.where(bins > chosen, hist, 0), axis=0)
            rank_need -= above
            chosen_count = tl.sum(tl.where(bins == chosen, hist, 0), axis=0)
            active0 &= digit0 == chosen
            active1 &= digit1 == chosen
            active2 &= digit2 == chosen
            prefix |= chosen.to(tl.uint32) << shift
            done = chosen_count == rank_need

    gt0 = (ukey0 > prefix) & valid0
    eq0 = (ukey0 == prefix) & valid0
    gt1 = (ukey1 > prefix) & valid1
    eq1 = (ukey1 == prefix) & valid1
    gt2 = (ukey2 > prefix) & valid2
    eq2 = (ukey2 == prefix) & valid2
    ngt = (
        tl.sum(tl.where(gt0, 1, 0), axis=0)
        + tl.sum(tl.where(gt1, 1, 0), axis=0)
        + tl.sum(tl.where(gt2, 1, 0), axis=0)
    )
    room = Keep - ngt

    # Packed scans count greater keys in the low 16 bits and ties in the high
    # bits.  Prefix each later chunk by the complete packed total of all prior
    # chunks, preserving smaller K64 IDs at the selection boundary.
    packed0 = tl.where(gt0, 1, 0) + tl.where(eq0, 65536, 0)
    packed1 = tl.where(gt1, 1, 0) + tl.where(eq1, 65536, 0)
    packed2 = tl.where(gt2, 1, 0) + tl.where(eq2, 65536, 0)
    total0 = tl.sum(packed0, axis=0)
    total1 = tl.sum(packed1, axis=0)
    excl0 = tl.cumsum(packed0, axis=0) - packed0
    excl1 = total0 + tl.cumsum(packed1, axis=0) - packed1
    excl2 = total0 + total1 + tl.cumsum(packed2, axis=0) - packed2
    cgt0 = excl0 & 65535
    cgt1 = excl1 & 65535
    cgt2 = excl2 & 65535
    rank0 = excl0 >> 16
    rank1 = excl1 >> 16
    rank2 = excl2 >> 16
    sel0 = gt0 | (eq0 & (rank0 < room))
    sel1 = gt1 | (eq1 & (rank1 < room))
    sel2 = gt2 | (eq2 & (rank2 < room))
    pos0 = cgt0 + tl.minimum(rank0, room)
    pos1 = cgt1 + tl.minimum(rank1, room)
    pos2 = cgt2 + tl.minimum(rank2, room)

    out_base = (h * CB + blk) * Keep
    tl.store(Ids + out_base + pos0, idx0, sel0)
    tl.store(Ids + out_base + pos1, idx1, sel1)
    tl.store(Ids + out_base + pos2, idx2, sel2)

    # CB1792 is already a complete 128-column center panel: initialize the
    # full dense BF16 bias without any unwritten padding.
    bias_base = B_OFF + (h * CB + blk) * BSP
    bias0 = tl.where(sel0 | ~valid0, -3.3895313892515355e38, 0.0)
    bias1 = tl.where(sel1 | ~valid1, -3.3895313892515355e38, 0.0)
    bias2 = tl.where(sel2 | ~valid2, -3.3895313892515355e38, 0.0)
    tl.store(Bias + bias_base + idx0, bias0.to(tl.bfloat16))
    tl.store(Bias + bias_base + idx1, bias1.to(tl.bfloat16))
    tl.store(Bias + bias_base + idx2, bias2.to(tl.bfloat16))
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["Keep"])
def _select_1920(
    S,
    Bias,
    Ids,
    OQ,
    Inv,
    Keep,
    C: tl.constexpr,
    CB: tl.constexpr,
    SSP: tl.constexpr,
    BSP: tl.constexpr,
    PF: tl.constexpr,
    S_OFF: tl.constexpr,
    B_OFF: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """Exact 1024+512+256+128-lane selector for CB=1920."""
    blk = tl.program_id(0)
    h = tl.program_id(1)
    idx0 = tl.arange(0, 1024)
    idx1 = 1024 + tl.arange(0, 512)
    idx2 = 1536 + tl.arange(0, 256)
    idx3 = 1792 + tl.arange(0, 128)
    valid0 = idx0 < CB
    valid1 = idx1 < CB
    valid2 = idx2 < CB
    valid3 = idx3 < CB

    ob = h * C * 16
    lim = C * 16
    j = tl.arange(0, 16)
    anchor = tl.load(OQ + ob + blk * 64 + (j % 4) * 16 + 8, j < 12, 0).to(tl.int32)
    tgt = anchor + (j // 4 - 1) * (PF * 16)
    okm = (tgt >= 0) & (tgt < lim) & (j < 12)
    col = tl.load(Inv + ob + tgt, okm, -1.0).to(tl.int32, bitcast=True)
    score_row = S + S_OFF + (h * CB + blk) * SSP
    tl.store(score_row + col, tl.full((16,), float("inf"), tl.float32), okm)
    tl.debug_barrier()

    s0 = tl.load(score_row + idx0, valid0, -float("inf"))
    s1 = tl.load(score_row + idx1, valid1, -float("inf"))
    s2 = tl.load(score_row + idx2, valid2, -float("inf"))
    s3 = tl.load(score_row + idx3, valid3, -float("inf"))
    bits0 = s0.to(tl.int32, bitcast=True)
    bits1 = s1.to(tl.int32, bitcast=True)
    bits2 = s2.to(tl.int32, bitcast=True)
    bits3 = s3.to(tl.int32, bitcast=True)
    key0 = bits0 ^ ((bits0 >> 31) | (-2147483648))
    key1 = bits1 ^ ((bits1 >> 31) | (-2147483648))
    key2 = bits2 ^ ((bits2 >> 31) | (-2147483648))
    key3 = bits3 ^ ((bits3 >> 31) | (-2147483648))
    ukey0 = tl.where(valid0, key0.to(tl.uint32, bitcast=True), 0)
    ukey1 = tl.where(valid1, key1.to(tl.uint32, bitcast=True), 0)
    ukey2 = tl.where(valid2, key2.to(tl.uint32, bitcast=True), 0)
    ukey3 = tl.where(valid3, key3.to(tl.uint32, bitcast=True), 0)

    prefix = tl.zeros((), tl.uint32)
    active0 = valid0
    active1 = valid1
    active2 = valid2
    active3 = valid3
    rank_need = Keep
    bins = tl.arange(0, 256)
    done = tl.zeros((), tl.int1)
    for shift in tl.static_range(24, -1, -8):
        if not done:
            digit0 = ((ukey0 >> shift) & 255).to(tl.int32)
            digit1 = ((ukey1 >> shift) & 255).to(tl.int32)
            digit2 = ((ukey2 >> shift) & 255).to(tl.int32)
            digit3 = ((ukey3 >> shift) & 255).to(tl.int32)
            hist = (
                tl.histogram(digit0, 256, mask=active0)
                + tl.histogram(digit1, 256, mask=active1)
                + tl.histogram(digit2, 256, mask=active2)
                + tl.histogram(digit3, 256, mask=active3)
            )
            ge = tl.cumsum(hist, axis=0, reverse=True)
            chosen = tl.max(tl.where(ge >= rank_need, bins, -1), axis=0)
            above = tl.sum(tl.where(bins > chosen, hist, 0), axis=0)
            rank_need -= above
            chosen_count = tl.sum(tl.where(bins == chosen, hist, 0), axis=0)
            active0 &= digit0 == chosen
            active1 &= digit1 == chosen
            active2 &= digit2 == chosen
            active3 &= digit3 == chosen
            prefix |= chosen.to(tl.uint32) << shift
            done = chosen_count == rank_need

    gt0 = (ukey0 > prefix) & valid0
    eq0 = (ukey0 == prefix) & valid0
    gt1 = (ukey1 > prefix) & valid1
    eq1 = (ukey1 == prefix) & valid1
    gt2 = (ukey2 > prefix) & valid2
    eq2 = (ukey2 == prefix) & valid2
    gt3 = (ukey3 > prefix) & valid3
    eq3 = (ukey3 == prefix) & valid3
    ngt = (
        tl.sum(tl.where(gt0, 1, 0), axis=0)
        + tl.sum(tl.where(gt1, 1, 0), axis=0)
        + tl.sum(tl.where(gt2, 1, 0), axis=0)
        + tl.sum(tl.where(gt3, 1, 0), axis=0)
    )
    room = Keep - ngt

    # Each packed prefix carries greater-key and equal-key counts.  Adding
    # complete earlier chunks makes tie selection and output positions match
    # one ascending scan over all 1,920 K64 IDs.
    packed0 = tl.where(gt0, 1, 0) + tl.where(eq0, 65536, 0)
    packed1 = tl.where(gt1, 1, 0) + tl.where(eq1, 65536, 0)
    packed2 = tl.where(gt2, 1, 0) + tl.where(eq2, 65536, 0)
    packed3 = tl.where(gt3, 1, 0) + tl.where(eq3, 65536, 0)
    total0 = tl.sum(packed0, axis=0)
    total1 = tl.sum(packed1, axis=0)
    total2 = tl.sum(packed2, axis=0)
    excl0 = tl.cumsum(packed0, axis=0) - packed0
    excl1 = total0 + tl.cumsum(packed1, axis=0) - packed1
    excl2 = total0 + total1 + tl.cumsum(packed2, axis=0) - packed2
    excl3 = total0 + total1 + total2 + tl.cumsum(packed3, axis=0) - packed3
    cgt0 = excl0 & 65535
    cgt1 = excl1 & 65535
    cgt2 = excl2 & 65535
    cgt3 = excl3 & 65535
    rank0 = excl0 >> 16
    rank1 = excl1 >> 16
    rank2 = excl2 >> 16
    rank3 = excl3 >> 16
    sel0 = gt0 | (eq0 & (rank0 < room))
    sel1 = gt1 | (eq1 & (rank1 < room))
    sel2 = gt2 | (eq2 & (rank2 < room))
    sel3 = gt3 | (eq3 & (rank3 < room))
    pos0 = cgt0 + tl.minimum(rank0, room)
    pos1 = cgt1 + tl.minimum(rank1, room)
    pos2 = cgt2 + tl.minimum(rank2, room)
    pos3 = cgt3 + tl.minimum(rank3, room)

    out_base = (h * CB + blk) * Keep
    tl.store(Ids + out_base + pos0, idx0, sel0)
    tl.store(Ids + out_base + pos1, idx1, sel1)
    tl.store(Ids + out_base + pos2, idx2, sel2)
    tl.store(Ids + out_base + pos3, idx3, sel3)

    # CB1920 exactly fills its dense center panel, so every bias element is
    # written once by one of the four chunks.
    bias_base = B_OFF + (h * CB + blk) * BSP
    bias0 = tl.where(sel0 | ~valid0, -3.3895313892515355e38, 0.0)
    bias1 = tl.where(sel1 | ~valid1, -3.3895313892515355e38, 0.0)
    bias2 = tl.where(sel2 | ~valid2, -3.3895313892515355e38, 0.0)
    bias3 = tl.where(sel3 | ~valid3, -3.3895313892515355e38, 0.0)
    tl.store(Bias + bias_base + idx0, bias0.to(tl.bfloat16))
    tl.store(Bias + bias_base + idx1, bias1.to(tl.bfloat16))
    tl.store(Bias + bias_base + idx2, bias2.to(tl.bfloat16))
    tl.store(Bias + bias_base + idx3, bias3.to(tl.bfloat16))
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["Keep"])
def _select_896(
    S,
    Bias,
    Ids,
    OQ,
    Inv,
    Keep,
    C: tl.constexpr,
    CB: tl.constexpr,
    SSP: tl.constexpr,
    BSP: tl.constexpr,
    PF: tl.constexpr,
    S_OFF: tl.constexpr,
    B_OFF: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """Exact 512+256+128 selector for a noncompact CB896 row."""
    blk = tl.program_id(0)
    h = tl.program_id(1)
    idx0 = tl.arange(0, 512)
    idx1 = 512 + tl.arange(0, 256)
    idx2 = 768 + tl.arange(0, 128)
    valid0 = idx0 < CB
    valid1 = idx1 < CB
    valid2 = idx2 < CB

    ob = h * C * 16
    lim = C * 16
    j = tl.arange(0, 16)
    anchor = tl.load(OQ + ob + blk * 64 + (j % 4) * 16 + 8, j < 12, 0).to(tl.int32)
    tgt = anchor + (j // 4 - 1) * (PF * 16)
    okm = (tgt >= 0) & (tgt < lim) & (j < 12)
    col = tl.load(Inv + ob + tgt, okm, -1.0).to(tl.int32, bitcast=True)
    score_row = S + S_OFF + (h * CB + blk) * SSP
    tl.store(score_row + col, tl.full((16,), float("inf"), tl.float32), okm)
    tl.debug_barrier()

    s0 = tl.load(score_row + idx0, valid0, -float("inf"))
    s1 = tl.load(score_row + idx1, valid1, -float("inf"))
    s2 = tl.load(score_row + idx2, valid2, -float("inf"))
    bits0 = s0.to(tl.int32, bitcast=True)
    bits1 = s1.to(tl.int32, bitcast=True)
    bits2 = s2.to(tl.int32, bitcast=True)
    key0 = bits0 ^ ((bits0 >> 31) | (-2147483648))
    key1 = bits1 ^ ((bits1 >> 31) | (-2147483648))
    key2 = bits2 ^ ((bits2 >> 31) | (-2147483648))
    ukey0 = tl.where(valid0, key0.to(tl.uint32, bitcast=True), 0)
    ukey1 = tl.where(valid1, key1.to(tl.uint32, bitcast=True), 0)
    ukey2 = tl.where(valid2, key2.to(tl.uint32, bitcast=True), 0)

    prefix = tl.zeros((), tl.uint32)
    active0 = valid0
    active1 = valid1
    active2 = valid2
    rank_need = Keep
    bins = tl.arange(0, 256)
    done = tl.zeros((), tl.int1)
    for shift in tl.static_range(24, -1, -8):
        if not done:
            digit0 = ((ukey0 >> shift) & 255).to(tl.int32)
            digit1 = ((ukey1 >> shift) & 255).to(tl.int32)
            digit2 = ((ukey2 >> shift) & 255).to(tl.int32)
            hist = (
                tl.histogram(digit0, 256, mask=active0)
                + tl.histogram(digit1, 256, mask=active1)
                + tl.histogram(digit2, 256, mask=active2)
            )
            ge = tl.cumsum(hist, axis=0, reverse=True)
            chosen = tl.max(tl.where(ge >= rank_need, bins, -1), axis=0)
            above = tl.sum(tl.where(bins > chosen, hist, 0), axis=0)
            rank_need -= above
            chosen_count = tl.sum(tl.where(bins == chosen, hist, 0), axis=0)
            active0 &= digit0 == chosen
            active1 &= digit1 == chosen
            active2 &= digit2 == chosen
            prefix |= chosen.to(tl.uint32) << shift
            done = chosen_count == rank_need

    gt0 = (ukey0 > prefix) & valid0
    eq0 = (ukey0 == prefix) & valid0
    gt1 = (ukey1 > prefix) & valid1
    eq1 = (ukey1 == prefix) & valid1
    gt2 = (ukey2 > prefix) & valid2
    eq2 = (ukey2 == prefix) & valid2
    ngt = (
        tl.sum(tl.where(gt0, 1, 0), axis=0)
        + tl.sum(tl.where(gt1, 1, 0), axis=0)
        + tl.sum(tl.where(gt2, 1, 0), axis=0)
    )
    room = Keep - ngt

    # Prefix later segments with the full packed greater/tie counts from all
    # earlier segments.  This is exactly one ascending scan over IDs 0..895.
    packed0 = tl.where(gt0, 1, 0) + tl.where(eq0, 65536, 0)
    packed1 = tl.where(gt1, 1, 0) + tl.where(eq1, 65536, 0)
    packed2 = tl.where(gt2, 1, 0) + tl.where(eq2, 65536, 0)
    total0 = tl.sum(packed0, axis=0)
    total1 = tl.sum(packed1, axis=0)
    excl0 = tl.cumsum(packed0, axis=0) - packed0
    excl1 = total0 + tl.cumsum(packed1, axis=0) - packed1
    excl2 = total0 + total1 + tl.cumsum(packed2, axis=0) - packed2
    cgt0 = excl0 & 65535
    cgt1 = excl1 & 65535
    cgt2 = excl2 & 65535
    rank0 = excl0 >> 16
    rank1 = excl1 >> 16
    rank2 = excl2 >> 16
    sel0 = gt0 | (eq0 & (rank0 < room))
    sel1 = gt1 | (eq1 & (rank1 < room))
    sel2 = gt2 | (eq2 & (rank2 < room))
    pos0 = cgt0 + tl.minimum(rank0, room)
    pos1 = cgt1 + tl.minimum(rank1, room)
    pos2 = cgt2 + tl.minimum(rank2, room)

    out_base = (h * CB + blk) * Keep
    tl.store(Ids + out_base + pos0, idx0, sel0)
    tl.store(Ids + out_base + pos1, idx1, sel1)
    tl.store(Ids + out_base + pos2, idx2, sel2)

    bias_base = B_OFF + (h * CB + blk) * BSP
    bias0 = tl.where(sel0 | ~valid0, -3.3895313892515355e38, 0.0)
    bias1 = tl.where(sel1 | ~valid1, -3.3895313892515355e38, 0.0)
    bias2 = tl.where(sel2 | ~valid2, -3.3895313892515355e38, 0.0)
    tl.store(Bias + bias_base + idx0, bias0.to(tl.bfloat16))
    tl.store(Bias + bias_base + idx1, bias1.to(tl.bfloat16))
    tl.store(Bias + bias_base + idx2, bias2.to(tl.bfloat16))
    # The BF16 scratch row has room beyond the 896 live entries.  Initialize
    # the complete requested power-of-two panel so no padding remains poison.
    pad = 896 + tl.arange(0, 128)
    pad_bias = tl.full((128,), -3.3895313892515355e38, tl.float32).to(tl.bfloat16)
    tl.store(Bias + bias_base + pad, pad_bias)
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _q1_mask(
    Q,
    TEMP,
    TEMPV,
    TEMPC,
    Mask,
    Out,
    Lse,
    NB,
    SP,
    VM_OFF,
    COV_OFF,
    MASK_OFF,
    CORRECT: tl.constexpr,
    BQ: tl.constexpr,
    COMBINED: tl.constexpr,
    USE_GDC: tl.constexpr,
    WIDE: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    g = tl.program_id(0)
    h = tl.program_id(1)
    if WIDE:
        h = h.to(tl.int64)
    qi = tl.arange(0, BQ)
    qlocal = g * BQ + qi
    qvalid = qlocal < NB * 64
    row = h * NB * 64 + qlocal
    d = tl.arange(0, 128)
    pos = row[:, None] * 128 + d[None, :]
    q = tl.load(Q + pos, qvalid[:, None], 0.0)
    m = tl.full((BQ,), -3.4028234663852886e38, tl.float32)
    l = tl.zeros((BQ,), tl.float32)
    a = tl.zeros((BQ, 128), tl.float32)
    for start in range(0, NB, 64):
        j = start + tl.arange(0, 64)
        off = (h * NB + j[:, None]) * 128 + d[None, :]
        k = tl.load(TEMP + off, j[:, None] < NB, 0.0)
        w00 = tl.load(
            Mask + MASK_OFF + (h * NB + g * 2) * SP + start // 32, g * 2 < NB, 0.0
        ).to(tl.int32, bitcast=True)
        w01 = tl.load(
            Mask + MASK_OFF + (h * NB + g * 2) * SP + start // 32 + 1,
            (g * 2 < NB) & (start + 32 < NB),
            0.0,
        ).to(tl.int32, bitcast=True)
        w10 = tl.load(
            Mask + MASK_OFF + (h * NB + g * 2 + 1) * SP + start // 32,
            g * 2 + 1 < NB,
            0.0,
        ).to(tl.int32, bitcast=True)
        w11 = tl.load(
            Mask + MASK_OFF + (h * NB + g * 2 + 1) * SP + start // 32 + 1,
            (g * 2 + 1 < NB) & (start + 32 < NB),
            0.0,
        ).to(tl.int32, bitcast=True)
        word0 = tl.where(j - start < 32, w00, w01)
        word1 = tl.where(j - start < 32, w10, w11)
        keep0 = ((word0 >> (j % 32)) & 1) != 0
        keep1 = ((word1 >> (j % 32)) & 1) != 0
        keep = tl.where(qi[:, None] < 64, keep0[None, :], keep1[None, :])
        excluded = keep | (j >= NB)[None, :]
        z = tl.where(excluded, -float("inf"), tl.dot(q, tl.trans(k)))
        peak = tl.maximum(m, tl.max(z, 1) * SCALE)
        p = tl.exp2(z * SCALE - peak[:, None])
        r = tl.exp2(m - peak)
        l = l * r + tl.sum(p, 1)
        v = tl.load(TEMPV + VM_OFF + off, j[:, None] < NB, 0.0)
        a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
        m = peak
    value = a * (1.0 / l)[:, None]
    weight = (m + tl.log2(l * 64.0)) * _LN2
    if CORRECT:
        if COMBINED:
            ptr = h * 32768 + d[:, None] * 256 + d[None, :]
            kv = tl.load(TEMPC + COV_OFF + ptr + 128)
            value = tl.dot(q, kv, value * 11.313708498984761) * _RD
            tl.store(Out + pos, value, qvalid[:, None])
            var = tl.zeros((BQ,), tl.float32)
            for c0 in tl.static_range(2):
                cs = c0 * 64 + tl.arange(0, 64)
                kk = tl.load(
                    TEMPC + COV_OFF + h * 32768 + d[:, None] * 256 + cs[None, :]
                )
                qs = tl.load(Q + row[:, None] * 128 + cs[None, :], qvalid[:, None], 0.0)
                var += tl.sum(tl.dot(q, kk) * qs.to(tl.float32), 1)
            var *= 1.0 / 128
        else:
            ptr = h * 16384 + d[:, None] * 128 + d[None, :]
            var = tl.sum(
                tl.dot(q, tl.load(TEMPC + COV_OFF + ptr)) * q.to(tl.float32), 1
            ) * (1.0 / 128)
            value += tl.dot(q, tl.load(TEMPC + COV_OFF + ptr)) * _RD
        weight += 0.5 * tl.minimum(6.0, tl.maximum(0.0, var))
    if not (CORRECT and COMBINED):
        tl.store(Out + pos, value, qvalid[:, None])
    tl.store(Lse + row, weight, qvalid)


@triton.jit
def _q1_persist6(
    Q,
    TEMP,
    TEMPV,
    TEMPC,
    Bias,
    Out,
    Lse,
    NB,
    NBP,
    SP,
    VM_OFF,
    COV_OFF,
    MASK_OFF,
    NT,
    H: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    FUSE_VALUE: tl.constexpr,
    MULTI_ACC: tl.constexpr,
    USE_GDC: tl.constexpr,
    FULL: tl.constexpr,
    WIDE: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    npr = tl.num_programs(0)
    qi = tl.arange(0, BQ)
    d = tl.arange(0, 128)
    r16 = tl.arange(0, 16)
    aone = tl.where(r16[None, :] == (qi // 64)[:, None], 2.0, 0.0).to(tl.bfloat16)
    for task in range(tl.program_id(0), NT * H, npr):
        h = task // NT
        g = task - h * NT
        if WIDE:
            h = h.to(tl.int64)
        qlocal = g * BQ + qi
        qvalid = qlocal < NB * 64
        row = h * NB * 64 + qlocal
        pos = row[:, None] * 128 + d[None, :]
        if FULL:
            q = tl.load(Q + pos)
        else:
            q = tl.load(Q + pos, qvalid[:, None], 0.0)
        brow = (h * NB + g * 2) * SP
        m = tl.full((BQ,), -3.4028234663852886e38, tl.float32)
        l = tl.zeros((BQ,), tl.float32)
        a = tl.zeros((BQ, 128), tl.float32)
        for start in tl.range(
            0, NBP, BK, warp_specialize=True, disallow_acc_multi_buffer=not MULTI_ACC
        ):
            j = start + tl.arange(0, BK)
            off = (h * NBP + j[:, None]) * 128 + d[None, :]
            k = tl.load(TEMP + off)
            if FULL:
                bb = tl.load(
                    Bias + MASK_OFF + brow + (r16 & 1)[:, None] * SP + j[None, :]
                ).to(tl.bfloat16)
            else:
                bb = tl.load(
                    Bias + MASK_OFF + brow + r16[:, None] * SP + j[None, :],
                    (r16[:, None] < 2) & (g * 2 + r16[:, None] < NB),
                    0.0,
                ).to(tl.bfloat16)
            zr = tl.dot(q, tl.trans(k), tl.dot(aone, bb))
            peak = tl.maximum(m, tl.max(zr, 1) * SCALE)
            p = tl.exp2(zr * SCALE - peak[:, None])
            r = tl.exp2(m - peak)
            l = l * r + tl.sum(p, 1)
            v = tl.load(TEMPV + VM_OFF + off)
            a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
            m = peak
        value = a * (1.0 / l)[:, None]
        weight = (m + tl.log2(l * 64.0)) * _LN2
        dd = tl.arange(0, 256)
        panel = tl.load(TEMPC + COV_OFF + h * 32768 + d[:, None] * 256 + dd[None, :])
        if FUSE_VALUE:
            corr_acc = tl.cat(
                tl.zeros((BQ, 128), tl.float32), value * 11.313708498984761, dim=1
            )
            both = tl.dot(q, panel, corr_acc)
        else:
            both = tl.dot(q, panel)
        kkq, kvq = tl.split(tl.trans(tl.reshape(both, (BQ, 2, 128)), 0, 2, 1))
        if FUSE_VALUE:
            value = kvq * _RD
        else:
            value += kvq * _RD
        if FULL:
            tl.store(Out + pos, value)
        else:
            tl.store(Out + pos, value, qvalid[:, None])
        var = tl.sum(kkq * q.to(tl.float32), 1) * (1.0 / 128)
        weight += 0.5 * tl.minimum(6.0, tl.maximum(0.0, var))
        if FULL:
            tl.store(Lse + row, weight)
        else:
            tl.store(Lse + row, weight, qvalid)


@triton.jit
def _q1_direct(
    Q,
    TEMP,
    TEMPV,
    TEMPC,
    Bias,
    Out,
    Lse,
    NB,
    NBP,
    SP,
    VM_OFF,
    COV_OFF,
    MASK_OFF,
    CORRECT: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    COMBINED: tl.constexpr,
    SINGLE_ACC: tl.constexpr,
    WARP_SCAN: tl.constexpr,
    USE_GDC: tl.constexpr,
    FULL: tl.constexpr,
    WIDE: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    g = tl.program_id(0)
    h = tl.program_id(1)
    if WIDE:
        h = h.to(tl.int64)
    qi = tl.arange(0, BQ)
    qlocal = g * BQ + qi
    qvalid = qlocal < NB * 64
    row = h * NB * 64 + qlocal
    d = tl.arange(0, 128)
    pos = row[:, None] * 128 + d[None, :]
    if FULL:
        q = tl.load(Q + pos)
    else:
        q = tl.load(Q + pos, qvalid[:, None], 0.0)
    NR: tl.constexpr = BQ // 64
    r16 = tl.arange(0, 16)
    aone = tl.where(r16[None, :] == (qi // 64)[:, None], 2.0, 0.0).to(tl.bfloat16)
    brow = (h * NB + g * NR) * SP
    m = tl.full((BQ,), -3.4028234663852886e38, tl.float32)
    l = tl.zeros((BQ,), tl.float32)
    a = tl.zeros((BQ, 128), tl.float32)
    if SINGLE_ACC:
        for start in tl.range(
            0, NBP, BK, warp_specialize=WARP_SCAN, disallow_acc_multi_buffer=True
        ):
            j = start + tl.arange(0, BK)
            off = (h * NBP + j[:, None]) * 128 + d[None, :]
            k = tl.load(TEMP + off)
            if FULL:
                bb = tl.load(
                    Bias + MASK_OFF + brow + (r16 % NR)[:, None] * SP + j[None, :]
                ).to(tl.bfloat16)
            else:
                bb = tl.load(
                    Bias + MASK_OFF + brow + r16[:, None] * SP + j[None, :],
                    (r16[:, None] < NR) & (g * NR + r16[:, None] < NB),
                    0.0,
                ).to(tl.bfloat16)
            zr = tl.dot(q, tl.trans(k), tl.dot(aone, bb))
            peak = tl.maximum(m, tl.max(zr, 1) * SCALE)
            p = tl.exp2(zr * SCALE - peak[:, None])
            r = tl.exp2(m - peak)
            l = l * r + tl.sum(p, 1)
            v = tl.load(TEMPV + VM_OFF + off)
            a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
            m = peak
    elif WARP_SCAN:
        for start in tl.range(0, NBP, BK, warp_specialize=True):
            j = start + tl.arange(0, BK)
            off = (h * NBP + j[:, None]) * 128 + d[None, :]
            k = tl.load(TEMP + off)
            if FULL:
                bb = tl.load(
                    Bias + MASK_OFF + brow + (r16 % NR)[:, None] * SP + j[None, :]
                ).to(tl.bfloat16)
            else:
                bb = tl.load(
                    Bias + MASK_OFF + brow + r16[:, None] * SP + j[None, :],
                    (r16[:, None] < NR) & (g * NR + r16[:, None] < NB),
                    0.0,
                ).to(tl.bfloat16)
            zr = tl.dot(q, tl.trans(k), tl.dot(aone, bb))
            peak = tl.maximum(m, tl.max(zr, 1) * SCALE)
            p = tl.exp2(zr * SCALE - peak[:, None])
            r = tl.exp2(m - peak)
            l = l * r + tl.sum(p, 1)
            v = tl.load(TEMPV + VM_OFF + off)
            a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
            m = peak
    else:
        for start in range(0, NBP, BK):
            j = start + tl.arange(0, BK)
            off = (h * NBP + j[:, None]) * 128 + d[None, :]
            k = tl.load(TEMP + off)
            if FULL:
                bb = tl.load(
                    Bias + MASK_OFF + brow + (r16 % NR)[:, None] * SP + j[None, :]
                ).to(tl.bfloat16)
            else:
                bb = tl.load(
                    Bias + MASK_OFF + brow + r16[:, None] * SP + j[None, :],
                    (r16[:, None] < NR) & (g * NR + r16[:, None] < NB),
                    0.0,
                ).to(tl.bfloat16)
            zr = tl.dot(q, tl.trans(k), tl.dot(aone, bb))
            peak = tl.maximum(m, tl.max(zr, 1) * SCALE)
            p = tl.exp2(zr * SCALE - peak[:, None])
            r = tl.exp2(m - peak)
            l = l * r + tl.sum(p, 1)
            v = tl.load(TEMPV + VM_OFF + off)
            a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
            m = peak
    value = a * (1.0 / l)[:, None]
    weight = (m + tl.log2(l * 64.0)) * _LN2
    if CORRECT:
        if COMBINED:
            dd = tl.arange(0, 256)
            panel = tl.load(
                TEMPC + COV_OFF + h * 32768 + d[:, None] * 256 + dd[None, :]
            )
            both = tl.dot(q, panel)
            kkq, kvq = tl.split(tl.trans(tl.reshape(both, (BQ, 2, 128)), 0, 2, 1))
            value += kvq * _RD
            if FULL:
                tl.store(Out + pos, value)
            else:
                tl.store(Out + pos, value, qvalid[:, None])
            var = tl.sum(kkq * q.to(tl.float32), 1) * (1.0 / 128)
        else:
            ptr = h * 16384 + d[:, None] * 128 + d[None, :]
            var = tl.sum(
                tl.dot(q, tl.load(TEMPC + COV_OFF + ptr)) * q.to(tl.float32), 1
            ) * (1.0 / 128)
            value += tl.dot(q, tl.load(TEMPC + COV_OFF + ptr)) * _RD
        weight += 0.5 * tl.minimum(6.0, tl.maximum(0.0, var))
    if FULL:
        if not (CORRECT and COMBINED):
            tl.store(Out + pos, value)
        tl.store(Lse + row, weight)
    else:
        if not (CORRECT and COMBINED):
            tl.store(Out + pos, value, qvalid[:, None])
        tl.store(Lse + row, weight, qvalid)


@triton.jit
def _q1_compact(
    Q,
    TEMP,
    TEMPV,
    TEMPC,
    List,
    Out,
    Lse,
    NB: tl.constexpr,
    Keep: tl.constexpr,
    SP,
    VM_OFF,
    COV_OFF,
    MASK_OFF,
    TAIL: tl.constexpr,
    BK: tl.constexpr,
    CORRECT: tl.constexpr,
    BQ: tl.constexpr,
    COMBINED: tl.constexpr,
    USE_GDC: tl.constexpr,
    WIDE: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    g = tl.program_id(0)
    h = tl.program_id(1)
    if WIDE:
        h = h.to(tl.int64)
    qi = tl.arange(0, BQ)
    qlocal = g * BQ + qi
    qvalid = qlocal < NB * 64
    row = h * NB * 64 + qlocal
    d = tl.arange(0, 128)
    pos = row[:, None] * 128 + d[None, :]
    q = tl.load(Q + pos, qvalid[:, None], 0.0)
    m = tl.full((BQ,), -3.4028234663852886e38, tl.float32)
    l = tl.zeros((BQ,), tl.float32)
    a = tl.zeros((BQ, 128), tl.float32)
    limit = NB - Keep
    full_limit = (limit // BK) * BK
    for start in range(0, full_limit, BK):
        slot = start + tl.arange(0, BK)
        j = tl.load(List + MASK_OFF + (h * NB + g) * SP + slot).to(
            tl.int32, bitcast=True
        )
        off = (h * NB + j[:, None]) * 128 + d[None, :]
        k = tl.load(TEMP + off)
        z = tl.dot(q, tl.trans(k))
        peak = tl.maximum(m, tl.max(z, 1) * SCALE)
        p = tl.exp2(z * SCALE - peak[:, None])
        r = tl.exp2(m - peak)
        l = l * r + tl.sum(p, 1)
        v = tl.load(TEMPV + VM_OFF + off)
        a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
        m = peak
    if full_limit < limit:
        slot = full_limit + tl.arange(0, TAIL)
        slot_valid = slot < limit
        j = tl.load(List + MASK_OFF + (h * NB + g) * SP + slot, slot_valid, 0.0).to(
            tl.int32, bitcast=True
        )
        off = (h * NB + j[:, None]) * 128 + d[None, :]
        k = tl.load(TEMP + off, slot_valid[:, None], 0.0)
        z = tl.where(slot_valid[None, :], tl.dot(q, tl.trans(k)), -float("inf"))
        peak = tl.maximum(m, tl.max(z, 1) * SCALE)
        p = tl.exp2(z * SCALE - peak[:, None])
        r = tl.exp2(m - peak)
        l = l * r + tl.sum(p, 1)
        v = tl.load(TEMPV + VM_OFF + off, slot_valid[:, None], 0.0)
        a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
        m = peak
    value = a * (1.0 / l)[:, None]
    weight = (m + tl.log2(l * 64.0)) * _LN2
    if CORRECT:
        if COMBINED:
            ptr = h * 32768 + d[:, None] * 256 + d[None, :]
            kv = tl.load(TEMPC + COV_OFF + ptr + 128)
            value = tl.dot(q, kv, value * 11.313708498984761) * _RD
            tl.store(Out + pos, value, qvalid[:, None])
            kk = tl.load(TEMPC + COV_OFF + h * 32768 + d[:, None] * 256 + d[None, :])
            var = tl.sum(tl.dot(q, kk) * q.to(tl.float32), 1) * (1.0 / 128)
        else:
            ptr = h * 16384 + d[:, None] * 128 + d[None, :]
            var = tl.sum(
                tl.dot(q, tl.load(TEMPC + COV_OFF + ptr)) * q.to(tl.float32), 1
            ) * (1.0 / 128)
            value += tl.dot(q, tl.load(TEMPC + COV_OFF + ptr)) * _RD
        weight += 0.5 * tl.minimum(6.0, tl.maximum(0.0, var))
    if not (CORRECT and COMBINED):
        tl.store(Out + pos, value, qvalid[:, None])
    tl.store(Lse + row, weight, qvalid)


@triton.jit
def _q1_compact_persist(
    Q,
    TEMP,
    TEMPV,
    TEMPC,
    List,
    Out,
    Lse,
    NB: tl.constexpr,
    Keep: tl.constexpr,
    SP,
    VM_OFF,
    COV_OFF,
    MASK_OFF,
    TAIL: tl.constexpr,
    BK: tl.constexpr,
    H: tl.constexpr,
    BQ: tl.constexpr,
    USE_GDC: tl.constexpr,
    WIDE: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    npr = tl.num_programs(0)
    qi = tl.arange(0, BQ)
    d = tl.arange(0, 128)
    limit: tl.constexpr = NB - Keep
    full_limit: tl.constexpr = (limit // BK) * BK
    for task in range(tl.program_id(0), NB * H, npr):
        h = task // NB
        g = task - h * NB
        if WIDE:
            h = h.to(tl.int64)
        qlocal = g * BQ + qi
        row = h * NB * 64 + qlocal
        pos = row[:, None] * 128 + d[None, :]
        q = tl.load(Q + pos)
        m = tl.full((BQ,), -3.4028234663852886e38, tl.float32)
        l = tl.zeros((BQ,), tl.float32)
        a = tl.zeros((BQ, 128), tl.float32)
        for start in range(0, full_limit, BK):
            slot = start + tl.arange(0, BK)
            j = tl.load(List + MASK_OFF + (h * NB + g) * SP + slot).to(
                tl.int32, bitcast=True
            )
            off = (h * NB + j[:, None]) * 128 + d[None, :]
            k = tl.load(TEMP + off)
            z = tl.dot(q, tl.trans(k))
            peak = tl.maximum(m, tl.max(z, 1) * SCALE)
            p = tl.exp2(z * SCALE - peak[:, None])
            r = tl.exp2(m - peak)
            l = l * r + tl.sum(p, 1)
            v = tl.load(TEMPV + VM_OFF + off)
            a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
            m = peak
        if full_limit < limit:
            slot = full_limit + tl.arange(0, TAIL)
            slot_valid = slot < limit
            j = tl.load(List + MASK_OFF + (h * NB + g) * SP + slot, slot_valid, 0.0).to(
                tl.int32, bitcast=True
            )
            off = (h * NB + j[:, None]) * 128 + d[None, :]
            k = tl.load(TEMP + off, slot_valid[:, None], 0.0)
            z = tl.where(slot_valid[None, :], tl.dot(q, tl.trans(k)), -float("inf"))
            peak = tl.maximum(m, tl.max(z, 1) * SCALE)
            p = tl.exp2(z * SCALE - peak[:, None])
            r = tl.exp2(m - peak)
            l = l * r + tl.sum(p, 1)
            v = tl.load(TEMPV + VM_OFF + off, slot_valid[:, None], 0.0)
            a = tl.dot(p.to(tl.bfloat16), v, a * r[:, None])
            m = peak
        value = a * (1.0 / l)[:, None]
        weight = (m + tl.log2(l * 64.0)) * _LN2
        ptr = h * 32768 + d[:, None] * 256 + d[None, :]
        kv = tl.load(TEMPC + COV_OFF + ptr + 128)
        value = tl.dot(q, kv, value * 11.313708498984761) * _RD
        tl.store(Out + pos, value)
        kk = tl.load(TEMPC + COV_OFF + h * 32768 + d[:, None] * 256 + d[None, :])
        var = tl.sum(tl.dot(q, kk) * q.to(tl.float32), 1) * (1.0 / 128)
        weight += 0.5 * tl.minimum(6.0, tl.maximum(0.0, var))
        tl.store(Lse + row, weight)


@triton.jit
def _samp(X, S, H, STEP, NS, NSP, BS: tl.constexpr, WIDE: tl.constexpr):
    pid = tl.program_id(0)
    g = tl.program_id(1)
    if WIDE:
        g = g.to(tl.int64)
    part = g // H
    head = g % H
    s = pid * BS + tl.arange(0, BS)
    if WIDE:
        s = s.to(tl.int64)
    valid = s < NS
    store = s < NSP
    d = tl.arange(0, 128)
    src = (((s * STEP) * H + head) * 3 + part) * 128
    val = tl.load(X + src[:, None] + d[None, :], valid[:, None], 0.0)
    tl.store(S + (g * NSP + s)[:, None] * 128 + d[None, :], val, store[:, None])


@triton.jit
def _moment(
    X,
    M,
    FLAG,
    H,
    STEP,
    NS,
    InvNs,
    FOFF: tl.constexpr,
    P: tl.constexpr,
    SYMMETRIC: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    FULL: tl.constexpr,
    WIDE: tl.constexpr,
):
    tile = tl.program_id(0)
    g = tl.program_id(1)
    if WIDE:
        g = g.to(tl.int64)
    # Only one scalar phase counter per live head participates in the fit.
    heads = tl.arange(0, 16)
    tl.store(
        FLAG + FOFF + heads * P,
        tl.zeros((16,), tl.int32),
        (tile == 0) & (g == 0) & (heads < H),
    )
    part = g // H
    head = g - part * H
    if SYMMETRIC:
        br = tile // 2
        bc = tile - br
    else:
        nt: tl.constexpr = 128 // BM
        br = tile // nt
        bc = tile - br * nt
    row = br * BM + tl.arange(0, BM)
    col = bc * BM + tl.arange(0, BM)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BM), tl.float32)
    for start in range(0, NS, BK):
        s = start + kk
        if WIDE:
            s = s.to(tl.int64)
        src = ((s * STEP * H + head) * 3 + part) * 128
        if FULL:
            a = tl.load(X + src[:, None] + row[None, :])
            b = tl.load(X + src[:, None] + col[None, :])
        else:
            a = tl.load(X + src[:, None] + row[None, :], s[:, None] < NS, 0.0)
            b = tl.load(X + src[:, None] + col[None, :], s[:, None] < NS, 0.0)
        acc = tl.dot(tl.trans(a), b, acc)
    tl.store(M + g * 16384 + row[:, None] * 128 + col[None, :], acc * InvNs)
    if SYMMETRIC and tile == 1:
        tl.store(
            M + g * 16384 + col[:, None] * 128 + row[None, :], tl.trans(acc) * InvNs
        )


@triton.jit
def _gwait(FB, pl, phase, P: tl.constexpr):
    """Rendezvous across the P resident fit CTAs that share one head.

    Each CTA contributes one release increment to a per-head phase counter,
    then spins on that scalar counter.  The spin is bounded so an
    over-subscribed launch can never wedge the stream."""
    # Even the P==1 fit uses four warps; synchronize its staging writes before
    # the following cross-warp reads.  P>1 additionally rendezvous globally.
    tl.debug_barrier()
    if P > 1:
        one = tl.arange(0, 1)
        tl.atomic_add(FB + one, 1, sem="release", scope="gpu")
        spins = 0
        f = tl.load(FB + one, volatile=True)
        while (tl.max(f) < P * phase) and (spins < 2000000):
            f = tl.load(FB + one, volatile=True)
            spins += 1
        if tl.max(f) < P * phase:
            # A timeout cannot authorize reads of incomplete staging.
            tl.inline_asm_elementwise(
                "trap; mov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
            )
    tl.debug_barrier()


@triton.jit
def _ritz_fit(
    M,
    Basis,
    REG,
    FLAG,
    H: tl.constexpr,
    P: tl.constexpr,
    RB: tl.constexpr,
    FOFF: tl.constexpr,
    CHOL_OFF: tl.constexpr,
    REG_OFF: tl.constexpr,
    FIT_OFF: tl.constexpr,
    UT_OFF: tl.constexpr,
    VV_OFF: tl.constexpr,
    BATCHED: tl.constexpr,
    NORM_U4: tl.constexpr,
):
    """Two-step Ritz fit, row-split over P CTAs per head.

    Every 128x128 by 128x8 product keeps its exact sequential-k FMA order;
    only the independent output rows are spread over CTAs, and the K axis is
    walked in two accumulator-chained 64-deep tiles.  The cheap
    [128,8] normalisation, 8x8 Cholesky and forward solve are replayed
    identically in each CTA so no partial reduction ever crosses a CTA.
    Each staging buffer is written once and read once, so the cross-CTA
    reads need no cache bypass."""
    pid = tl.program_id(0)
    hh = pid // P
    p = pid - hh * P
    ri = p * RB + tl.arange(0, RB)
    i = tl.arange(0, 128)
    kc = tl.arange(0, 64)
    e = tl.arange(0, 8)
    j = tl.arange(0, 8)
    r4 = tl.arange(0, 4)

    mrow = M + hh * 16384 + ri[:, None] * 128
    krow = M + (H + hh) * 16384 + ri[:, None] * 128
    mq0 = tl.load(mrow + (0 + kc)[None, :])
    mq1 = tl.load(mrow + (64 + kc)[None, :])
    buf = M + FIT_OFF + hh * 1024
    fb = FLAG + FOFF + hh * P
    rowo = ri[:, None] * 8 + e[None, :]
    colo = kc[:, None] * 8 + e[None, :]

    b0 = tl.load(Basis + colo + 0)
    b1 = tl.load(Basis + colo + 512)
    # K-side moment rows are invariant across the initial product and both
    # Ritz steps.  Issue them before the first cross-CTA rendezvous so their
    # latency overlaps the wait and retain them for the two later products.
    mk0 = tl.load(krow + (0 + kc)[None, :])
    mk1 = tl.load(krow + (64 + kc)[None, :])
    t = tl.dot(mq0, b0, input_precision="ieee")
    t = tl.dot(mq1, b1, t, input_precision="ieee")
    tl.store(buf + rowo, t)
    _gwait(fb, p, 1, P)
    f0 = tl.load(buf + colo + 0)
    f1 = tl.load(buf + colo + 512)
    z = tl.dot(mk0, f0, input_precision="ieee")
    z = tl.dot(mk1, f1, z, input_precision="ieee")
    tl.store(buf + H * 1024 + rowo, z)
    _gwait(fb, p, 2, P)

    u0 = b0
    v0 = b0
    u1 = b1
    v1 = b1
    # Keep the two Ritz steps sequential so the large scalar Cholesky/solve
    # body is fetched once rather than duplicated in the instruction stream.
    for step in tl.range(0, 2, loop_unroll_factor=1, disable_licm=True):
        zp = buf + (1 + 3 * step) * H * 1024
        acc = tl.zeros((4, 8), tl.float32)
        for mm in tl.range(
            0, 32, loop_unroll_factor=4 if NORM_U4 else 8, disable_licm=True
        ):
            x = tl.load(zp + (4 * mm + r4)[:, None] * 8 + e[None, :])
            acc = tl.inline_asm_elementwise(
                "fma.rn.f32 $0, $1, $2, $3;",
                "=f,f,f,f",
                [x, x, acc],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        a0 = tl.sum(tl.where(r4[:, None] == 0, acc, 0.0), axis=0)
        a1 = tl.sum(tl.where(r4[:, None] == 1, acc, 0.0), axis=0)
        a2 = tl.sum(tl.where(r4[:, None] == 2, acc, 0.0), axis=0)
        a3 = tl.sum(tl.where(r4[:, None] == 3, acc, 0.0), axis=0)
        ln = tl.sqrt_rn(((a0 + a1) + a2) + a3)
        lnc = tl.maximum(ln, 1e-12)[None, :]
        keep = ln[None, :] > 1e-12
        u0 = tl.where(
            keep, tl.fdiv(tl.load(zp + colo + 0), lnc, ieee_rounding=True), b0
        )
        u1 = tl.where(
            keep, tl.fdiv(tl.load(zp + colo + 512), lnc, ieee_rounding=True), b1
        )
        t = tl.dot(mq0, u0, input_precision="ieee")
        t = tl.dot(mq1, u1, t, input_precision="ieee")
        tp = buf + (2 + 3 * step) * H * 1024
        tl.store(tp + rowo, t)
        _gwait(fb, p, 3 + 3 * step, P)
        f0 = tl.load(tp + colo + 0)
        f1 = tl.load(tp + colo + 512)
        g = tl.dot(tl.trans(u0), f0, input_precision="ieee")
        g = tl.dot(tl.trans(u1), f1, g, input_precision="ieee")
        sm = (g + tl.trans(g)) * 0.5
        diag = tl.sum(tl.where(e[:, None] == j[None, :], g, 0.0), axis=1)
        xx = tl.sum(tl.reshape(diag, (4, 2)), axis=1)
        xx = tl.sum(tl.reshape(xx, (2, 2)), axis=1)
        xx = tl.sum(tl.reshape(xx, (1, 2)), axis=1)
        ridge = tl.maximum(tl.sum(xx) * 0.125 * 1e-4, 1e-8)
        aa = sm + tl.where(e[:, None] == j[None, :], ridge, 0.0)

        cp = M + CHOL_OFF + (pid * 2 + step) * 64
        tl.store(cp + e[:, None] * 8 + j[None, :], aa)
        tl.debug_barrier()
        # The 8x8 factorization and its triangular-solve coefficients are
        # block-uniform.  Replaying them on scalars read back from the staged
        # matrix removes one cross-lane reduction per column - and the CTA
        # barrier each of those reductions needs - from both 8-step loops,
        # while keeping every arithmetic operation and its order unchanged.
        a_0_0 = tl.load(cp + 0)
        a_1_0 = tl.load(cp + 8)
        a_1_1 = tl.load(cp + 9)
        a_2_0 = tl.load(cp + 16)
        a_2_1 = tl.load(cp + 17)
        a_2_2 = tl.load(cp + 18)
        a_3_0 = tl.load(cp + 24)
        a_3_1 = tl.load(cp + 25)
        a_3_2 = tl.load(cp + 26)
        a_3_3 = tl.load(cp + 27)
        a_4_0 = tl.load(cp + 32)
        a_4_1 = tl.load(cp + 33)
        a_4_2 = tl.load(cp + 34)
        a_4_3 = tl.load(cp + 35)
        a_4_4 = tl.load(cp + 36)
        a_5_0 = tl.load(cp + 40)
        a_5_1 = tl.load(cp + 41)
        a_5_2 = tl.load(cp + 42)
        a_5_3 = tl.load(cp + 43)
        a_5_4 = tl.load(cp + 44)
        a_5_5 = tl.load(cp + 45)
        a_6_0 = tl.load(cp + 48)
        a_6_1 = tl.load(cp + 49)
        a_6_2 = tl.load(cp + 50)
        a_6_3 = tl.load(cp + 51)
        a_6_4 = tl.load(cp + 52)
        a_6_5 = tl.load(cp + 53)
        a_6_6 = tl.load(cp + 54)
        a_7_0 = tl.load(cp + 56)
        a_7_1 = tl.load(cp + 57)
        a_7_2 = tl.load(cp + 58)
        a_7_3 = tl.load(cp + 59)
        a_7_4 = tl.load(cp + 60)
        a_7_5 = tl.load(cp + 61)
        a_7_6 = tl.load(cp + 62)
        a_7_7 = tl.load(cp + 63)
        if BATCHED:
            l_0_0 = tl.sqrt_rn(a_0_0)
            ip0 = tl.fdiv(1.0, l_0_0, ieee_rounding=True)
        else:
            ip0 = tl.rsqrt(a_0_0)
            l_0_0 = a_0_0 * ip0
        l_1_0 = a_1_0 * ip0
        l_2_0 = a_2_0 * ip0
        l_3_0 = a_3_0 * ip0
        l_4_0 = a_4_0 * ip0
        l_5_0 = a_5_0 * ip0
        l_6_0 = a_6_0 * ip0
        l_7_0 = a_7_0 * ip0
        a_1_1 = a_1_1 - l_1_0 * l_1_0
        a_2_1 = a_2_1 - l_2_0 * l_1_0
        a_3_1 = a_3_1 - l_3_0 * l_1_0
        a_4_1 = a_4_1 - l_4_0 * l_1_0
        a_5_1 = a_5_1 - l_5_0 * l_1_0
        a_6_1 = a_6_1 - l_6_0 * l_1_0
        a_7_1 = a_7_1 - l_7_0 * l_1_0
        a_2_2 = a_2_2 - l_2_0 * l_2_0
        a_3_2 = a_3_2 - l_3_0 * l_2_0
        a_4_2 = a_4_2 - l_4_0 * l_2_0
        a_5_2 = a_5_2 - l_5_0 * l_2_0
        a_6_2 = a_6_2 - l_6_0 * l_2_0
        a_7_2 = a_7_2 - l_7_0 * l_2_0
        a_3_3 = a_3_3 - l_3_0 * l_3_0
        a_4_3 = a_4_3 - l_4_0 * l_3_0
        a_5_3 = a_5_3 - l_5_0 * l_3_0
        a_6_3 = a_6_3 - l_6_0 * l_3_0
        a_7_3 = a_7_3 - l_7_0 * l_3_0
        a_4_4 = a_4_4 - l_4_0 * l_4_0
        a_5_4 = a_5_4 - l_5_0 * l_4_0
        a_6_4 = a_6_4 - l_6_0 * l_4_0
        a_7_4 = a_7_4 - l_7_0 * l_4_0
        a_5_5 = a_5_5 - l_5_0 * l_5_0
        a_6_5 = a_6_5 - l_6_0 * l_5_0
        a_7_5 = a_7_5 - l_7_0 * l_5_0
        a_6_6 = a_6_6 - l_6_0 * l_6_0
        a_7_6 = a_7_6 - l_7_0 * l_6_0
        a_7_7 = a_7_7 - l_7_0 * l_7_0
        if BATCHED:
            l_1_1 = tl.sqrt_rn(a_1_1)
            ip1 = tl.fdiv(1.0, l_1_1, ieee_rounding=True)
        else:
            ip1 = tl.rsqrt(a_1_1)
            l_1_1 = a_1_1 * ip1
        l_2_1 = a_2_1 * ip1
        l_3_1 = a_3_1 * ip1
        l_4_1 = a_4_1 * ip1
        l_5_1 = a_5_1 * ip1
        l_6_1 = a_6_1 * ip1
        l_7_1 = a_7_1 * ip1
        a_2_2 = a_2_2 - l_2_1 * l_2_1
        a_3_2 = a_3_2 - l_3_1 * l_2_1
        a_4_2 = a_4_2 - l_4_1 * l_2_1
        a_5_2 = a_5_2 - l_5_1 * l_2_1
        a_6_2 = a_6_2 - l_6_1 * l_2_1
        a_7_2 = a_7_2 - l_7_1 * l_2_1
        a_3_3 = a_3_3 - l_3_1 * l_3_1
        a_4_3 = a_4_3 - l_4_1 * l_3_1
        a_5_3 = a_5_3 - l_5_1 * l_3_1
        a_6_3 = a_6_3 - l_6_1 * l_3_1
        a_7_3 = a_7_3 - l_7_1 * l_3_1
        a_4_4 = a_4_4 - l_4_1 * l_4_1
        a_5_4 = a_5_4 - l_5_1 * l_4_1
        a_6_4 = a_6_4 - l_6_1 * l_4_1
        a_7_4 = a_7_4 - l_7_1 * l_4_1
        a_5_5 = a_5_5 - l_5_1 * l_5_1
        a_6_5 = a_6_5 - l_6_1 * l_5_1
        a_7_5 = a_7_5 - l_7_1 * l_5_1
        a_6_6 = a_6_6 - l_6_1 * l_6_1
        a_7_6 = a_7_6 - l_7_1 * l_6_1
        a_7_7 = a_7_7 - l_7_1 * l_7_1
        if BATCHED:
            l_2_2 = tl.sqrt_rn(a_2_2)
            ip2 = tl.fdiv(1.0, l_2_2, ieee_rounding=True)
        else:
            ip2 = tl.rsqrt(a_2_2)
            l_2_2 = a_2_2 * ip2
        l_3_2 = a_3_2 * ip2
        l_4_2 = a_4_2 * ip2
        l_5_2 = a_5_2 * ip2
        l_6_2 = a_6_2 * ip2
        l_7_2 = a_7_2 * ip2
        a_3_3 = a_3_3 - l_3_2 * l_3_2
        a_4_3 = a_4_3 - l_4_2 * l_3_2
        a_5_3 = a_5_3 - l_5_2 * l_3_2
        a_6_3 = a_6_3 - l_6_2 * l_3_2
        a_7_3 = a_7_3 - l_7_2 * l_3_2
        a_4_4 = a_4_4 - l_4_2 * l_4_2
        a_5_4 = a_5_4 - l_5_2 * l_4_2
        a_6_4 = a_6_4 - l_6_2 * l_4_2
        a_7_4 = a_7_4 - l_7_2 * l_4_2
        a_5_5 = a_5_5 - l_5_2 * l_5_2
        a_6_5 = a_6_5 - l_6_2 * l_5_2
        a_7_5 = a_7_5 - l_7_2 * l_5_2
        a_6_6 = a_6_6 - l_6_2 * l_6_2
        a_7_6 = a_7_6 - l_7_2 * l_6_2
        a_7_7 = a_7_7 - l_7_2 * l_7_2
        if BATCHED:
            l_3_3 = tl.sqrt_rn(a_3_3)
            ip3 = tl.fdiv(1.0, l_3_3, ieee_rounding=True)
        else:
            ip3 = tl.rsqrt(a_3_3)
            l_3_3 = a_3_3 * ip3
        l_4_3 = a_4_3 * ip3
        l_5_3 = a_5_3 * ip3
        l_6_3 = a_6_3 * ip3
        l_7_3 = a_7_3 * ip3
        a_4_4 = a_4_4 - l_4_3 * l_4_3
        a_5_4 = a_5_4 - l_5_3 * l_4_3
        a_6_4 = a_6_4 - l_6_3 * l_4_3
        a_7_4 = a_7_4 - l_7_3 * l_4_3
        a_5_5 = a_5_5 - l_5_3 * l_5_3
        a_6_5 = a_6_5 - l_6_3 * l_5_3
        a_7_5 = a_7_5 - l_7_3 * l_5_3
        a_6_6 = a_6_6 - l_6_3 * l_6_3
        a_7_6 = a_7_6 - l_7_3 * l_6_3
        a_7_7 = a_7_7 - l_7_3 * l_7_3
        if BATCHED:
            l_4_4 = tl.sqrt_rn(a_4_4)
            ip4 = tl.fdiv(1.0, l_4_4, ieee_rounding=True)
        else:
            ip4 = tl.rsqrt(a_4_4)
            l_4_4 = a_4_4 * ip4
        l_5_4 = a_5_4 * ip4
        l_6_4 = a_6_4 * ip4
        l_7_4 = a_7_4 * ip4
        a_5_5 = a_5_5 - l_5_4 * l_5_4
        a_6_5 = a_6_5 - l_6_4 * l_5_4
        a_7_5 = a_7_5 - l_7_4 * l_5_4
        a_6_6 = a_6_6 - l_6_4 * l_6_4
        a_7_6 = a_7_6 - l_7_4 * l_6_4
        a_7_7 = a_7_7 - l_7_4 * l_7_4
        if BATCHED:
            l_5_5 = tl.sqrt_rn(a_5_5)
            ip5 = tl.fdiv(1.0, l_5_5, ieee_rounding=True)
        else:
            ip5 = tl.rsqrt(a_5_5)
            l_5_5 = a_5_5 * ip5
        l_6_5 = a_6_5 * ip5
        l_7_5 = a_7_5 * ip5
        a_6_6 = a_6_6 - l_6_5 * l_6_5
        a_7_6 = a_7_6 - l_7_5 * l_6_5
        a_7_7 = a_7_7 - l_7_5 * l_7_5
        if BATCHED:
            l_6_6 = tl.sqrt_rn(a_6_6)
            ip6 = tl.fdiv(1.0, l_6_6, ieee_rounding=True)
        else:
            ip6 = tl.rsqrt(a_6_6)
            l_6_6 = a_6_6 * ip6
        l_7_6 = a_7_6 * ip6
        a_7_7 = a_7_7 - l_7_6 * l_7_6
        if BATCHED:
            l_7_7 = tl.sqrt_rn(a_7_7)
            ip7 = tl.fdiv(1.0, l_7_7, ieee_rounding=True)
        else:
            ip7 = tl.rsqrt(a_7_7)
            l_7_7 = a_7_7 * ip7
        colk = tl.where(
            e == 1,
            l_1_0,
            tl.where(
                e == 2,
                l_2_0,
                tl.where(
                    e == 3,
                    l_3_0,
                    tl.where(
                        e == 4,
                        l_4_0,
                        tl.where(
                            e == 5,
                            l_5_0,
                            tl.where(
                                e == 6,
                                l_6_0,
                                tl.where(e == 7, l_7_0, tl.full((8,), 0.0, tl.float32)),
                            ),
                        ),
                    ),
                ),
            ),
        )
        tk0 = tl.sum(tl.where(e[None, :] == 0, u0, 0.0), axis=1)
        wk0 = tl.fdiv(tk0, l_0_0, ieee_rounding=True)
        u0 = tl.where(
            e[None, :] == 0,
            wk0[:, None],
            tl.where(e[None, :] > 0, u0 - wk0[:, None] * colk[None, :], u0),
        )
        tk1 = tl.sum(tl.where(e[None, :] == 0, u1, 0.0), axis=1)
        wk1 = tl.fdiv(tk1, l_0_0, ieee_rounding=True)
        u1 = tl.where(
            e[None, :] == 0,
            wk1[:, None],
            tl.where(e[None, :] > 0, u1 - wk1[:, None] * colk[None, :], u1),
        )
        colk = tl.where(
            e == 2,
            l_2_1,
            tl.where(
                e == 3,
                l_3_1,
                tl.where(
                    e == 4,
                    l_4_1,
                    tl.where(
                        e == 5,
                        l_5_1,
                        tl.where(
                            e == 6,
                            l_6_1,
                            tl.where(e == 7, l_7_1, tl.full((8,), 0.0, tl.float32)),
                        ),
                    ),
                ),
            ),
        )
        tk0 = tl.sum(tl.where(e[None, :] == 1, u0, 0.0), axis=1)
        wk0 = tl.fdiv(tk0, l_1_1, ieee_rounding=True)
        u0 = tl.where(
            e[None, :] == 1,
            wk0[:, None],
            tl.where(e[None, :] > 1, u0 - wk0[:, None] * colk[None, :], u0),
        )
        tk1 = tl.sum(tl.where(e[None, :] == 1, u1, 0.0), axis=1)
        wk1 = tl.fdiv(tk1, l_1_1, ieee_rounding=True)
        u1 = tl.where(
            e[None, :] == 1,
            wk1[:, None],
            tl.where(e[None, :] > 1, u1 - wk1[:, None] * colk[None, :], u1),
        )
        colk = tl.where(
            e == 3,
            l_3_2,
            tl.where(
                e == 4,
                l_4_2,
                tl.where(
                    e == 5,
                    l_5_2,
                    tl.where(
                        e == 6,
                        l_6_2,
                        tl.where(e == 7, l_7_2, tl.full((8,), 0.0, tl.float32)),
                    ),
                ),
            ),
        )
        tk0 = tl.sum(tl.where(e[None, :] == 2, u0, 0.0), axis=1)
        wk0 = tl.fdiv(tk0, l_2_2, ieee_rounding=True)
        u0 = tl.where(
            e[None, :] == 2,
            wk0[:, None],
            tl.where(e[None, :] > 2, u0 - wk0[:, None] * colk[None, :], u0),
        )
        tk1 = tl.sum(tl.where(e[None, :] == 2, u1, 0.0), axis=1)
        wk1 = tl.fdiv(tk1, l_2_2, ieee_rounding=True)
        u1 = tl.where(
            e[None, :] == 2,
            wk1[:, None],
            tl.where(e[None, :] > 2, u1 - wk1[:, None] * colk[None, :], u1),
        )
        colk = tl.where(
            e == 4,
            l_4_3,
            tl.where(
                e == 5,
                l_5_3,
                tl.where(
                    e == 6,
                    l_6_3,
                    tl.where(e == 7, l_7_3, tl.full((8,), 0.0, tl.float32)),
                ),
            ),
        )
        tk0 = tl.sum(tl.where(e[None, :] == 3, u0, 0.0), axis=1)
        wk0 = tl.fdiv(tk0, l_3_3, ieee_rounding=True)
        u0 = tl.where(
            e[None, :] == 3,
            wk0[:, None],
            tl.where(e[None, :] > 3, u0 - wk0[:, None] * colk[None, :], u0),
        )
        tk1 = tl.sum(tl.where(e[None, :] == 3, u1, 0.0), axis=1)
        wk1 = tl.fdiv(tk1, l_3_3, ieee_rounding=True)
        u1 = tl.where(
            e[None, :] == 3,
            wk1[:, None],
            tl.where(e[None, :] > 3, u1 - wk1[:, None] * colk[None, :], u1),
        )
        colk = tl.where(
            e == 5,
            l_5_4,
            tl.where(
                e == 6, l_6_4, tl.where(e == 7, l_7_4, tl.full((8,), 0.0, tl.float32))
            ),
        )
        tk0 = tl.sum(tl.where(e[None, :] == 4, u0, 0.0), axis=1)
        wk0 = tl.fdiv(tk0, l_4_4, ieee_rounding=True)
        u0 = tl.where(
            e[None, :] == 4,
            wk0[:, None],
            tl.where(e[None, :] > 4, u0 - wk0[:, None] * colk[None, :], u0),
        )
        tk1 = tl.sum(tl.where(e[None, :] == 4, u1, 0.0), axis=1)
        wk1 = tl.fdiv(tk1, l_4_4, ieee_rounding=True)
        u1 = tl.where(
            e[None, :] == 4,
            wk1[:, None],
            tl.where(e[None, :] > 4, u1 - wk1[:, None] * colk[None, :], u1),
        )
        colk = tl.where(
            e == 6, l_6_5, tl.where(e == 7, l_7_5, tl.full((8,), 0.0, tl.float32))
        )
        tk0 = tl.sum(tl.where(e[None, :] == 5, u0, 0.0), axis=1)
        wk0 = tl.fdiv(tk0, l_5_5, ieee_rounding=True)
        u0 = tl.where(
            e[None, :] == 5,
            wk0[:, None],
            tl.where(e[None, :] > 5, u0 - wk0[:, None] * colk[None, :], u0),
        )
        tk1 = tl.sum(tl.where(e[None, :] == 5, u1, 0.0), axis=1)
        wk1 = tl.fdiv(tk1, l_5_5, ieee_rounding=True)
        u1 = tl.where(
            e[None, :] == 5,
            wk1[:, None],
            tl.where(e[None, :] > 5, u1 - wk1[:, None] * colk[None, :], u1),
        )
        colk = tl.where(e == 7, l_7_6, tl.full((8,), 0.0, tl.float32))
        tk0 = tl.sum(tl.where(e[None, :] == 6, u0, 0.0), axis=1)
        wk0 = tl.fdiv(tk0, l_6_6, ieee_rounding=True)
        u0 = tl.where(
            e[None, :] == 6,
            wk0[:, None],
            tl.where(e[None, :] > 6, u0 - wk0[:, None] * colk[None, :], u0),
        )
        tk1 = tl.sum(tl.where(e[None, :] == 6, u1, 0.0), axis=1)
        wk1 = tl.fdiv(tk1, l_6_6, ieee_rounding=True)
        u1 = tl.where(
            e[None, :] == 6,
            wk1[:, None],
            tl.where(e[None, :] > 6, u1 - wk1[:, None] * colk[None, :], u1),
        )
        colk = tl.full((8,), 0.0, tl.float32)
        tk0 = tl.sum(tl.where(e[None, :] == 7, u0, 0.0), axis=1)
        wk0 = tl.fdiv(tk0, l_7_7, ieee_rounding=True)
        u0 = tl.where(
            e[None, :] == 7,
            wk0[:, None],
            tl.where(e[None, :] > 7, u0 - wk0[:, None] * colk[None, :], u0),
        )
        tk1 = tl.sum(tl.where(e[None, :] == 7, u1, 0.0), axis=1)
        wk1 = tl.fdiv(tk1, l_7_7, ieee_rounding=True)
        u1 = tl.where(
            e[None, :] == 7,
            wk1[:, None],
            tl.where(e[None, :] > 7, u1 - wk1[:, None] * colk[None, :], u1),
        )

        v = tl.dot(mq0, u0, input_precision="ieee")
        v = tl.dot(mq1, u1, v, input_precision="ieee")
        vp = buf + (3 + 3 * step) * H * 1024
        tl.store(vp + rowo, v)
        _gwait(fb, p, 4 + 3 * step, P)
        v0 = tl.load(vp + colo + 0)
        v1 = tl.load(vp + colo + 512)
        z = tl.dot(mk0, v0, input_precision="ieee")
        z = tl.dot(mk1, v1, z, input_precision="ieee")
        zp2 = buf + (4 + 3 * step) * H * 1024
        tl.store(zp2 + rowo, z)
        _gwait(fb, p, 5 + 3 * step, P)

    if p == 0:
        zq = buf + 7 * H * 1024
        f0 = tl.load(zq + colo + 0)
        f1 = tl.load(zq + colo + 512)
        g2 = tl.dot(tl.trans(v0), f0, input_precision="ieee")
        g2 = tl.dot(tl.trans(v1), f1, g2, input_precision="ieee")
        s2 = (g2 + tl.trans(g2)) * 0.5
        tl.store(REG + REG_OFF + hh * 64 + e[:, None] * 8 + j[None, :], s2)

    # Every fit CTA holds the final factors.  Partition their disjoint stores
    # so they overlap CTA 0's final 8x8 Gram product instead of extending its
    # serial tail; P==1 naturally owns both halves.
    owner0 = (kc // RB) == p
    owner1 = (P // 2 + kc // RB) == p
    tl.store(
        M + UT_OFF + hh * 1024 + e[None, :] * 128 + (0 + kc)[:, None],
        u0,
        owner0[:, None],
    )
    tl.store(M + VV_OFF + hh * 1024 + colo + 0, v0, owner0[:, None])
    tl.store(
        M + UT_OFF + hh * 1024 + e[None, :] * 128 + (64 + kc)[:, None],
        u1,
        owner1[:, None],
    )
    tl.store(M + VV_OFF + hh * 1024 + colo + 512, v1, owner1[:, None])


@triton.jit
def _code_window(
    P,
    Stats,
    OQ,
    OK,
    Inv,
    N: tl.constexpr,
    H: tl.constexpr,
    VAR_OFF: tl.constexpr,
    W: tl.constexpr,
    WAIT_GDC: tl.constexpr,
    FULL: tl.constexpr,
    WIDE: tl.constexpr,
):
    if WAIT_GDC:
        tl.extra.cuda.gdc_wait()
    start = tl.program_id(0) * W
    g = tl.program_id(1)
    if WIDE:
        g = g.to(tl.int64)
    off = tl.arange(0, W)
    i = start + off
    code = tl.zeros((W,), tl.int32)
    for d in tl.static_range(8):
        if FULL:
            p = tl.load(P + (g * 8 + d) * N + i).to(tl.float32)
        else:
            valid = i < N
            p = tl.load(P + (g * 8 + d) * N + i, valid, 0.0).to(tl.float32)
        mean = tl.load(Stats + g * 8 + d)
        rs = tl.load(Stats + VAR_OFF + g * 8 + d)
        z = (p - mean) * rs
        dig = tl.minimum(tl.maximum(z * (8.0 / 6.0) + 4.0, 0.0), 7.0).to(tl.int32)
        lane = 7 - d
        for bit in tl.static_range(3):
            code |= ((dig >> bit) & 1) << (8 * bit + lane)
    low_pair = ((code & 0x7FFFFF).to(tl.uint32) << 9) | off.to(tl.uint32)
    if not FULL:
        invalid_pair = tl.full((W,), 0xFFFFFE00, tl.uint32) | off.to(tl.uint32)
        low_pair = tl.where(valid, low_pair, invalid_pair)
    low_sorted = tl.sort(low_pair, dim=0)
    orig = (low_sorted & (W - 1)).to(tl.int32)
    # Encode validity and the high Morton bit together so the stable high-bit
    # partition needs one gather instead of two.
    if FULL:
        tag = 1 + ((code >> 23) & 1)
    else:
        tag = tl.where(valid, 1 + ((code >> 23) & 1), 0)
    sorted_tag = tl.gather(tag, orig, axis=0)
    is_low = sorted_tag == 1
    low_i = is_low.to(tl.int32)
    low_prefix = tl.cumsum(low_i, axis=0)
    low_before = low_prefix - low_i
    if FULL:
        low_count = tl.gather(low_prefix, tl.full((1,), W - 1, tl.int32), axis=0)
    else:
        low_count = tl.sum(low_i, axis=0)
    dst = tl.where(is_low, low_before, low_count + off - low_before)
    order = start + orig
    if FULL:
        if g < H:
            tl.store(OQ + g * N + start + dst, order)
        else:
            kh = g - H
            tl.store(OK + kh * N + start + dst, order)
            sorted_block = (tl.program_id(0) * 8 + (dst >> 6)).to(
                tl.float32, bitcast=True
            )
            tl.store(Inv + kh * N + order, sorted_block)
    else:
        orig_valid = sorted_tag != 0
        if g < H:
            tl.store(OQ + g * N + start + dst, order, orig_valid)
        else:
            kh = g - H
            tl.store(OK + kh * N + start + dst, order, orig_valid)
            sorted_block = (tl.program_id(0) * 8 + (dst >> 6)).to(
                tl.float32, bitcast=True
            )
            tl.store(Inv + kh * N + order, sorted_block, orig_valid)


@triton.jit
def _project_stats(
    P,
    Stats,
    N: tl.constexpr,
    STEP: tl.constexpr,
    NS: tl.constexpr,
    VAR_OFF: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_GDC: tl.constexpr,
    WAIT_GDC: tl.constexpr,
    FULL: tl.constexpr,
    WIDE: tl.constexpr,
):
    if WAIT_GDC:
        tl.extra.cuda.gdc_wait()
    g = tl.program_id(0)
    if WIDE:
        g = g.to(tl.int64)
    e = tl.program_id(1)
    s = tl.arange(0, BLOCK)
    if FULL:
        x = tl.load(P + (g * 8 + e) * N + s * STEP).to(tl.float32)
    else:
        valid = s < NS
        x = tl.load(P + (g * 8 + e) * N + s * STEP, valid, 0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / NS
    if FULL:
        delta = x - mean
    else:
        delta = tl.where(valid, x - mean, 0.0)
    var = tl.sum(delta * delta, axis=0) / NS
    tl.store(Stats + g * 8 + e, mean)
    tl.store(Stats + VAR_OFF + g * 8 + e, tl.rsqrt(tl.maximum(var, 1.0e-8)))
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _axes_project_persistent(
    Fit,
    Rot,
    Axes,
    X,
    P,
    H: tl.constexpr,
    N: tl.constexpr,
    NTILES: tl.constexpr,
    UT_OFF: tl.constexpr,
    VV_OFF: tl.constexpr,
    ROT_OFF: tl.constexpr,
    AX_OFF: tl.constexpr,
    PCTA: tl.constexpr,
    SR: tl.constexpr,
    SC: tl.constexpr,
    B: tl.constexpr,
    FULL: tl.constexpr,
    USE_GDC: tl.constexpr,
    WIDE: tl.constexpr,
):
    g = tl.program_id(0)
    if WIDE:
        g = g.to(tl.int64)
    cta = tl.program_id(1)
    part = g // H
    head = g - part * H
    d = tl.arange(0, 128)
    e = tl.arange(0, 8)
    j = tl.arange(0, 8)
    r = tl.load(Rot + ROT_OFF + head * 64 + e[:, None] * SR + (7 - j)[None, :] * SC)
    u = tl.load(Fit + UT_OFF + head * 1024 + d[:, None] + e[None, :] * 128)
    qaxis = tl.dot(u, r, input_precision="ieee")
    pivot_row = tl.argmax(tl.abs(qaxis), 0)
    pivot = tl.sum(tl.where(d[:, None] == pivot_row[None, :], qaxis, 0.0), 0)
    sign = tl.where(pivot < 0, -1.0, 1.0)
    axis = qaxis
    if part == 1:
        v = tl.load(Fit + VV_OFF + head * 1024 + d[:, None] * 8 + e[None, :])
        axis = tl.dot(v, r, input_precision="ieee")
    axis = (axis * sign[None, :]).to(tl.bfloat16)
    if cta == 0:
        tl.store(Axes + AX_OFF + g * 1024 + d[:, None] * 8 + j[None, :], axis)
    axis16 = tl.cat(axis, tl.zeros((128, 8), tl.bfloat16), dim=1)
    j16 = tl.arange(0, 16)
    for block in tl.range(cta, NTILES, PCTA):
        s = block * B + tl.arange(0, B)
        if WIDE:
            s = s.to(tl.int64)
        src = ((s * H + head) * 3 + part) * 128
        if FULL:
            x = tl.load(X + src[:, None] + d[None, :])
        else:
            valid = s < N
            x = tl.load(X + src[:, None] + d[None, :], valid[:, None], 0.0)
        proj = tl.dot(x, axis16).to(tl.bfloat16).to(tl.float32)
        if FULL:
            tl.store(
                P + (g * 8 + j16[None, :]) * N + s[:, None], proj, j16[None, :] < 8
            )
        else:
            tl.store(
                P + (g * 8 + j16[None, :]) * N + s[:, None],
                proj,
                valid[:, None] & (j16[None, :] < 8),
            )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _project_axes_persistent(
    Axes,
    X,
    P,
    H: tl.constexpr,
    N: tl.constexpr,
    NTILES: tl.constexpr,
    AX_OFF: tl.constexpr,
    PCTA: tl.constexpr,
    B: tl.constexpr,
    FULL: tl.constexpr,
    USE_GDC: tl.constexpr,
    WIDE: tl.constexpr,
):
    """Project from already materialized BF16 axes for the exact-fit path."""
    g = tl.program_id(0)
    if WIDE:
        g = g.to(tl.int64)
    cta = tl.program_id(1)
    part = g // H
    head = g - part * H
    d = tl.arange(0, 128)
    e = tl.arange(0, 8)
    axis = tl.load(Axes + AX_OFF + g * 1024 + d[:, None] * 8 + e[None, :])
    axis16 = tl.cat(axis, tl.zeros((128, 8), tl.bfloat16), dim=1)
    j16 = tl.arange(0, 16)
    for block in tl.range(cta, NTILES, PCTA):
        s = block * B + tl.arange(0, B)
        if WIDE:
            s = s.to(tl.int64)
        src = ((s * H + head) * 3 + part) * 128
        if FULL:
            x = tl.load(X + src[:, None] + d[None, :])
        else:
            valid = s < N
            x = tl.load(X + src[:, None] + d[None, :], valid[:, None], 0.0)
        proj = tl.dot(x, axis16).to(tl.bfloat16).to(tl.float32)
        if FULL:
            tl.store(
                P + (g * 8 + j16[None, :]) * N + s[:, None], proj, j16[None, :] < 8
            )
        else:
            tl.store(
                P + (g * 8 + j16[None, :]) * N + s[:, None],
                proj,
                valid[:, None] & (j16[None, :] < 8),
            )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


# Cache only compiled Triton launchers. Every call still passes fresh tensor
# pointers and scalar values and executes the complete pipeline.
# The same tiny cuSOLVER eigensolve used by torch.linalg.eigh, issued directly
# so ATen does not copy the device-side info word back to the host mid-call.
_EIG_RESERVE = 8192


# CUDA dev-resource ABI v1: the SM union starts at byte 96 and occupies
# 40 bytes. Keep the trailing next-resource pointer for newer drivers.
class _DevResource(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int),
        ("reserved", ctypes.c_ubyte * 92),
        ("sm", ctypes.c_uint * 10),
        ("next", ctypes.c_void_p),
    ]


try:
    _RESOURCE_DRIVER = ctypes.CDLL("libcuda.so.1")
    _STREAM_GREEN = _RESOURCE_DRIVER.cuStreamGetGreenCtx
    _STREAM_GREEN.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    _STREAM_GREEN.restype = ctypes.c_int
    _STREAM_CONTEXT = _RESOURCE_DRIVER.cuStreamGetCtx
    _STREAM_CONTEXT.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    _STREAM_CONTEXT.restype = ctypes.c_int
    _GREEN_RESOURCE = _RESOURCE_DRIVER.cuGreenCtxGetDevResource
    _GREEN_RESOURCE.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_DevResource),
        ctypes.c_int,
    ]
    _GREEN_RESOURCE.restype = ctypes.c_int
    _CONTEXT_RESOURCE = _RESOURCE_DRIVER.cuCtxGetDevResource
    _CONTEXT_RESOURCE.argtypes = _GREEN_RESOURCE.argtypes
    _CONTEXT_RESOURCE.restype = ctypes.c_int
except (OSError, AttributeError):
    _STREAM_GREEN = None


_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


class Runner:
    """Keep compiled launches, cuSOLVER handles and scratch state local to one device."""

    def __init__(self):
        self._CUSOLVER = None
        self._CUSOLVER_X = None
        self._EIG_WORK = {}
        self._EIG_WORK_X = {}
        self._LAUNCH = {}
        self._PLAN = {}
        self._SMCOUNT = {}

    def _cusolver(self):
        if self._CUSOLVER is not None:
            return self._CUSOLVER
        import ctypes
        import glob
        import os

        lib = None
        names = ["libcusolver.so.12", "libcusolver.so.11", "libcusolver.so"]
        roots = [
            os.path.join(os.path.dirname(os.path.dirname(torch.__file__)), "nvidia")
        ]
        cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
        for root in roots:
            names.extend(
                sorted(
                    glob.glob(
                        os.path.join(root, "**", "lib", "libcusolver.so*"),
                        recursive=True,
                    )
                )
            )
        names.append(os.path.join(cuda_home, "lib64", "libcusolver.so"))
        for name in names:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            self._CUSOLVER = False
            return False
        try:
            handle = ctypes.c_void_p()
            if lib.cusolverDnCreate(ctypes.byref(handle)) != 0:
                raise OSError("cusolverDnCreate")
            params = ctypes.c_void_p()
            if lib.cusolverDnCreateSyevjInfo(ctypes.byref(params)) != 0:
                raise OSError("cusolverDnCreateSyevjInfo")
            if lib.cusolverDnXsyevjSetSortEig(params, ctypes.c_int(1)) != 0:
                raise OSError("cusolverDnXsyevjSetSortEig")
        except (OSError, AttributeError):
            self._CUSOLVER = False
            return False
        self._CUSOLVER = (lib, handle, params, ctypes, [0])
        return self._CUSOLVER

    def _eigh_rot(self, scratch, reg_off, h, base_ptr, eig_byte_off, stream):
        """Overwrite the symmetric matrices with ascending eigenvectors."""

        def torch_fallback():
            # The Triton consumers use the cuSOLVER column-major stride contract
            # (SR=1, SC=8).  Materialize PyTorch's row-major eigenvectors transposed
            # so the same launch remains correct on fallback paths.
            reg = torch.as_strided(scratch, (h, 8, 8), (64, 8, 1), reg_off)
            eigenvectors = (
                torch.linalg.eigh(reg).eigenvectors.transpose(-1, -2).contiguous()
            )
            reg.copy_(eigenvectors)
            return scratch

        if h > 20:
            return torch_fallback()
        cu = self._cusolver()
        if cu is False:
            return torch_fallback()
        lib, handle, params, ctypes, last = cu
        if last[0] != stream:
            lib.cusolverDnSetStream(handle, ctypes.c_void_p(stream))
            last[0] = stream
        a = ctypes.c_void_p(base_ptr + 4 * reg_off)
        wptr = base_ptr + eig_byte_off
        w = ctypes.c_void_p(wptr)
        info = ctypes.c_void_p(wptr + 32 * h)
        work = ctypes.c_void_p(wptr + 64 * h)
        # A batch of one follows the legacy single-matrix divide-and-conquer path.
        # It returns the same ascending column-major eigenvectors without the
        # caller-owned host workspace used by the generic X API.
        eig_state = self._EIG_WORK.get(h)
        if eig_state is None:
            one = ctypes.c_int(1)
            zero = ctypes.c_int(0)
            n = ctypes.c_int(8)
            bs = ctypes.c_int(h)
            size = ctypes.c_int()
            if h > 1:
                st = lib.cusolverDnSsyevjBatched_bufferSize(
                    handle, one, zero, n, a, n, w, ctypes.byref(size), params, bs
                )
            else:
                st = lib.cusolverDnSsyevd_bufferSize(
                    handle, one, zero, n, a, n, w, ctypes.byref(size)
                )
            if st != 0:
                return torch_fallback()
            lwork = size.value
            if lwork > _EIG_RESERVE:
                return torch_fallback()
            eig_state = (lwork, one, zero, n, bs, ctypes.c_int(lwork))
            self._EIG_WORK[h] = eig_state
        lwork, one, zero, n, bs, lwork_arg = eig_state
        if h > 1:
            st = lib.cusolverDnSsyevjBatched(
                handle, one, zero, n, a, n, w, work, lwork_arg, info, params, bs
            )
        else:
            st = lib.cusolverDnSsyevd(
                handle, one, zero, n, a, n, w, work, lwork_arg, info
            )
        if st != 0:
            return torch_fallback()
        return scratch

    def _fit_sm_count(self, stream):
        # Query on every call: a stream/green context may change or be destroyed
        # and its handle reused. Unknown resource availability uses the P=1 fit.
        if _STREAM_GREEN is None:
            return 1
        context = ctypes.c_void_p()
        if _STREAM_GREEN(stream, ctypes.byref(context)) != 0:
            return 1
        resource = _DevResource()
        if context.value:
            status = _GREEN_RESOURCE(context, ctypes.byref(resource), 1)
        else:
            if _STREAM_CONTEXT(stream, ctypes.byref(context)) != 0:
                return 1
            status = _CONTEXT_RESOURCE(context, ctypes.byref(resource), 1)
        return max(1, int(resource.sm[0])) if status == 0 and resource.kind == 1 else 1

    def _current_stream(self, device):
        if _RAW_STREAM is None:
            return torch.cuda.current_stream().cuda_stream
        return _RAW_STREAM(device)

    def _lk(
        self,
        kernel,
        key,
        grid,
        args,
        num_warps,
        num_stages=None,
        enable_fp_fusion=None,
        stream=None,
        maxnreg=None,
        launch_pdl=None,
    ):
        entry = self._LAUNCH.get(key)
        if entry is None:
            options = {"num_warps": num_warps}
            if num_stages is not None:
                options["num_stages"] = num_stages
            if enable_fp_fusion is not None:
                options["enable_fp_fusion"] = enable_fp_fusion
            if maxnreg is not None:
                options["maxnreg"] = maxnreg
            if launch_pdl is not None:
                options["launch_pdl"] = launch_pdl
            compiled = kernel[grid](*args, **options)
            launch_grid = grid + (1,) * (3 - len(grid))
            if hasattr(compiled, "run") and hasattr(compiled, "packed_metadata"):
                self._LAUNCH[key] = (
                    compiled.run,
                    launch_grid[0],
                    launch_grid[1],
                    launch_grid[2],
                    compiled.function,
                    compiled.packed_metadata,
                )
            else:
                self._LAUNCH[key] = (compiled[launch_grid],)
        elif len(entry) == 1:
            entry[0](*args)
        else:
            entry[0](
                entry[1],
                entry[2],
                entry[3],
                stream,
                entry[4],
                entry[5],
                None,
                None,
                None,
                *args,
            )

    def run(self, qkv, basis, keep, sq, sk, sv, iq, ik, ids, missed, lse):
        t, y, x, h, _, _ = qkv.shape
        dev = qkv.get_device()
        stream = self._current_stream(dev)
        sm_count = self._SMCOUNT.get(dev)
        if sm_count is None:
            sm_count = torch.cuda.get_device_properties(
                qkv.device
            ).multi_processor_count
            self._SMCOUNT[dev] = sm_count
        fit_sms = self._fit_sm_count(stream) if t * y * x > 4096 and h < 8 else sm_count
        launch_key = (t, y, x, h, sm_count, fit_sms)
        plan = self._PLAN.get(launch_key)
        if plan is None:
            n = t * y * x
            cb, c, h2 = n // 64, n // 16, 2 * h
            cbp = ((cb + 127) // 128) * 128
            step = (n + 1023) // 1024
            ns = (n + step - 1) // step
            base = h2 * c * 128
            axes_off = base
            var_off = h2 * 8
            fit_off = h2 * 16384
            ut_off = fit_off + 8 * h * 1024
            vv_off = ut_off + h * 1024
            reg_off = vv_off + h * 1024
            flag_off = reg_off + h * 64
            # The fit CTAs rendezvous through global flags.  Keep the complete
            # launch resident at the kernel's conservative one-CTA-per-SM bound;
            # this is safe on SM103.
            fit_p = (
                1
                if h > 20
                else (8 if h * 8 <= fit_sms else (4 if h * 4 <= fit_sms else 1))
            )
            fit_rb = 128 // fit_p
            # Private staging for each fit CTA's block-uniform 8x8 factorization,
            # one 64-float slot per fit step so the two steps never alias.
            chol_off = flag_off + 128 * h
            fit_elems = chol_off + 128 * h * fit_p
            center_elems = 2 * h * cbp * 128
            score_off = center_elems // 2
            score_elems = h * cb * cbp
            score_pad = ((score_elems + 63) // 64) * 64
            cov_elems = h * 128 * 256
            temp_elems = center_elems + 2 * score_pad + cov_elems
            fit_in_sq = False
            workspace_elems = (
                temp_elems if fit_in_sq else max(2 * fit_elems, temp_elems)
            )
            workspace_elems = (workspace_elems + 1) // 2 * 2
            eig_byte_off = 2 * workspace_elems
            workspace_elems += 2 * (64 + 16 * h + _EIG_RESERVE)
            stride = (n + 4095) // 4096
            nstat = (n + stride - 1) // stride
            route_start = h2 * c * 2
            km_off = route_start + h * c * 128
            count = (c + 15) // 16
            res_start = route_start + 2 * h * c * 128
            vm_off = h * cbp * 128
            score_pm = triton.cdiv(
                c,
                128
                if cb <= 160
                else (
                    384
                    if (
                        (cb == 896 and h == 3)
                        or (h == 1 and cb >= 1792)
                        or (cb == 546 and h == 6)
                    )
                    else (
                        512
                        if (
                            (cb == 546 and h == 3)
                            or (h > 3 and cb >= 768)
                            or (h > 1 and cb >= 960)
                        )
                        else 256
                    )
                ),
            )
            score_pn = triton.cdiv(c, 64 if cb <= 160 else 128)
            norm = 1.0 / (count * 16)
            cov_start = center_elems + 2 * score_pad
            rows = count * 16
            block = triton.next_power_of_2(cb)
            pf = y * x // 16
            project_b = 128
            project_warps = 8
            project_grid = triton.cdiv(n, project_b)
            window_grid = triton.cdiv(n, 512)
            q_grid = triton.cdiv(cb * 64, 128)
            select_warps = (
                2
                if (
                    cb == 144
                    or cb == 448
                    or (cb == 896 and h == 3)
                    or (cb == 896 and h == 6)
                    or (cb == 546 and h == 3)
                    or (cb == 546 and h == 6)
                    or (cb == 960 and h == 3)
                    or (cb == 1260 and h == 2)
                    or (cb == 208 and h == 4)
                )
                else (
                    4
                    if (block == 256 or block == 512 or 512 <= cb < 1024 or cb == 2880)
                    else min(32, max(2, block // 512))
                )
            )
            inv_ns = 1.0 / ns
            plan = (
                n,
                cb,
                cbp,
                c,
                h2,
                step,
                ns,
                base,
                axes_off,
                var_off,
                fit_off,
                ut_off,
                vv_off,
                flag_off,
                fit_p,
                fit_rb,
                chol_off,
                reg_off,
                fit_elems,
                center_elems,
                score_off,
                score_elems,
                cov_elems,
                temp_elems,
                stride,
                nstat,
                route_start,
                km_off,
                count,
                res_start,
                vm_off,
                score_pm,
                score_pn,
                norm,
                cov_start,
                rows,
                block,
                pf,
                project_b,
                project_warps,
                project_grid,
                window_grid,
                q_grid,
                select_warps,
                workspace_elems,
                inv_ns,
                fit_in_sq,
                eig_byte_off,
            )
        (
            n,
            cb,
            cbp,
            c,
            h2,
            step,
            ns,
            base,
            axes_off,
            var_off,
            fit_off,
            ut_off,
            vv_off,
            flag_off,
            fit_p,
            fit_rb,
            chol_off,
            reg_off,
            fit_elems,
            center_elems,
            score_off,
            score_elems,
            cov_elems,
            temp_elems,
            stride,
            nstat,
            route_start,
            km_off,
            count,
            res_start,
            vm_off,
            score_pm,
            score_pn,
            norm,
            cov_start,
            rows,
            BLK,
            pf,
            project_b,
            project_warps,
            project_grid,
            window_grid,
            q_grid,
            select_warps,
            workspace_elems,
            inv_ns,
            fit_in_sq,
            eig_byte_off,
        ) = plan

        # Both the packed input and the largest scratch plane must fit int32.
        # Small inputs retain the original int32 instructions in every kernel.
        wide = max(n * h * 384, workspace_elems) >= 2**31
        workspace = qkv.new_empty(workspace_elems)
        workspace_ptr = workspace.data_ptr()
        temp32 = workspace.view(torch.float32)
        fuse_axes = n * h2 <= 80000
        scratch = (
            temp32 if fuse_axes else (sq.view(torch.float32) if fit_in_sq else temp32)
        )
        scratch_i = scratch.view(torch.int32)
        projection_ctas_per_sm = 1 if cb == 144 else (2 if h <= 16 else 1)
        pcta = max(1, (projection_ctas_per_sm * sm_count) // h2)
        project_full = (n % project_b) == 0
        exact_fit = n <= 4096 or h >= 8
        project_gdc = cb >= 128
        if exact_fit:
            # Correctness-only exact-fit shapes still need fully initialized
            # library destinations for sanitizer coverage.
            samples = qkv.new_zeros((h2, ns, 128))
            self._lk(
                _samp,
                (launch_key, 0, "exact_samples"),
                (triton.cdiv(ns, 128), h2),
                (qkv, samples, h, step, ns, ns, 128, wide),
                4,
                stream=stream,
            )
            moment = torch.zeros((h2, 128, 128), device=qkv.device, dtype=torch.float32)
            torch.bmm(
                samples.transpose(1, 2), samples, out_dtype=torch.float32, out=moment
            )
            moment.mul_(inv_ns)
            mq, mk = moment.chunk(2, 0)
            u = basis.expand(h, -1, -1)
            eye = torch.eye(8, device=qkv.device, dtype=torch.float32)
            for _ in range(2):
                z = mk @ (mq @ u)
                length = z.norm(dim=1, keepdim=True)
                u = torch.where(length > 1e-12, z / length.clamp_min(1e-12), basis)
                gram = u.transpose(1, 2) @ (mq @ u)
                gram = (gram + gram.transpose(1, 2)) * 0.5
                ridge = (gram.diagonal(dim1=-2, dim2=-1).mean(-1) * 1e-4).clamp_min(
                    1e-8
                )
                chol = torch.linalg.cholesky_ex(gram + ridge[:, None, None] * eye).L
                u = torch.linalg.solve_triangular(
                    chol, u.transpose(1, 2), upper=False
                ).transpose(1, 2)
            vfit = mq @ u
            gram = vfit.transpose(1, 2) @ (mk @ vfit)
            if n > 4096 and h <= 16:
                # Preserve the original graph-compatible eigensolver for the
                # head range newly routed through the exact Ritz arithmetic.
                reg = torch.as_strided(scratch, (h, 8, 8), (64, 8, 1), reg_off)
                reg.copy_(0.5 * (gram + gram.transpose(1, 2)))
                eigenvectors = self._eigh_rot(
                    scratch, reg_off, h, workspace_ptr, eig_byte_off, stream
                )
                rot = torch.as_strided(
                    eigenvectors, (h, 8, 8), (64, 1, 8), reg_off
                ).flip(-1)
            else:
                rot = torch.linalg.eigh(
                    0.5 * (gram + gram.transpose(1, 2))
                ).eigenvectors.flip(-1)
            u, vfit = u @ rot, vfit @ rot
            pivot = u.gather(1, u.abs().argmax(dim=1, keepdim=True))
            sign = torch.where(pivot < 0, -1.0, 1.0)
            axes = torch.cat((u * sign, vfit * sign), 0).bfloat16()
            sq.view(-1)[axes_off : axes_off + h2 * 1024].view(h2, 128, 8).copy_(axes)
            self._lk(
                _project_axes_persistent,
                (launch_key, 3, "exact_axes", pcta, project_full, project_gdc),
                (h2, pcta),
                (
                    sq,
                    qkv,
                    sq,
                    h,
                    n,
                    project_grid,
                    axes_off,
                    pcta,
                    project_b,
                    project_full,
                    project_gdc,
                    wide,
                ),
                4,
                enable_fp_fusion=False,
                stream=stream,
                launch_pdl=project_gdc,
            )
        else:
            symmetric_moment = 1 < h <= 3
            moment_full = (ns % 256) == 0
            self._lk(
                _moment,
                (launch_key, 0, "moment", symmetric_moment, moment_full),
                (3 if symmetric_moment else 4, h2),
                (
                    qkv,
                    scratch,
                    scratch_i,
                    h,
                    step,
                    ns,
                    inv_ns,
                    flag_off,
                    fit_p,
                    symmetric_moment,
                    64,
                    256,
                    moment_full,
                    wide,
                ),
                4,
                stream=stream,
            )
            self._lk(
                _ritz_fit,
                (launch_key, 1, "fit", fit_p, cb == 144),
                (h * fit_p,),
                (
                    scratch,
                    basis,
                    scratch,
                    scratch_i,
                    h,
                    fit_p,
                    fit_rb,
                    flag_off,
                    chol_off,
                    reg_off,
                    fit_off,
                    ut_off,
                    vv_off,
                    h > 1,
                    cb == 144,
                ),
                4,
                stream=stream,
            )
            rot = self._eigh_rot(
                scratch, reg_off, h, workspace_ptr, eig_byte_off, stream
            )
            self._lk(
                _axes_project_persistent,
                (launch_key, 3, "persistent", pcta, project_full, project_gdc),
                (h2, pcta),
                (
                    scratch,
                    rot,
                    sq,
                    qkv,
                    sq,
                    h,
                    n,
                    project_grid,
                    ut_off,
                    vv_off,
                    reg_off,
                    axes_off,
                    pcta,
                    1,
                    8,
                    project_b,
                    project_full,
                    project_gdc,
                    wide,
                ),
                4,
                enable_fp_fusion=False,
                stream=stream,
                launch_pdl=project_gdc,
            )
        front_gdc = project_gdc
        stats_full = nstat == 4096
        stats_warps = 16 if (cb == 144 or (h <= 2 and cb >= 1260)) else 8
        self._lk(
            _project_stats,
            (launch_key, 4, "stats", stats_full, stats_warps, project_gdc),
            (h2, 8),
            (
                sq,
                temp32,
                n,
                stride,
                nstat,
                var_off,
                4096,
                front_gdc,
                project_gdc,
                stats_full,
                wide,
            ),
            stats_warps,
            enable_fp_fusion=False,
            stream=stream,
            launch_pdl=front_gdc,
        )
        window_work = n * h2
        window_warps = 4 if window_work <= 425000 else 2
        window_full = (n % 512) == 0
        self._lk(
            _code_window,
            (launch_key, 5, "window", window_warps, window_full),
            (window_grid, h2),
            (sq, temp32, iq, ik, lse, n, h, var_off, 512, front_gdc, window_full, wide),
            window_warps,
            enable_fp_fusion=False,
            stream=stream,
            launch_pdl=front_gdc,
        )
        oq, ok = iq, ik
        compact = (cb < 208 and (keep * 5 >= cb or cb - keep <= 144)) or (
            cb >= 768 and cb < 1260 and keep * 2 >= cb
        )
        tcmask = (not compact) and cb >= 208
        center_cb = cbp if tcmask else cb
        reorder_rmax = 160 if cb >= 208 else None
        reorder_gdc = cb >= 128
        self._lk(
            _reorder_kv64,
            (launch_key, 6, tcmask, reorder_rmax),
            (h * cb,),
            (
                qkv,
                qkv,
                qkv,
                oq,
                ok,
                sq,
                sk,
                sv,
                missed,
                workspace,
                h,
                c,
                cb,
                center_cb,
                pf,
                count,
                route_start,
                km_off,
                res_start,
                vm_off,
                0.12751743082459868,
                tcmask,
                reorder_gdc,
                wide,
            ),
            2,
            stream=stream,
            maxnreg=reorder_rmax,
            launch_pdl=reorder_gdc,
        )

        sp = cbp if tcmask else cb
        BM, BN = (
            (128, 64)
            if cb <= 160
            else (
                (384, 128)
                if (
                    (cb == 896 and h == 3)
                    or (h == 1 and cb >= 1792)
                    or (cb == 546 and h == 6)
                )
                else (
                    (512, 128)
                    if (
                        (cb == 546 and h == 3)
                        or (h > 3 and cb >= 768)
                        or (h > 1 and cb >= 960)
                    )
                    else (256, 128)
                )
            )
        )
        score_rmax = 76 if cb == 1920 and h == 3 else (64 if cb >= 208 else None)
        keyed_scores = False
        score_full_m = (c % BM) == 0
        score_full_n = (c % BN) == 0
        score_store_full_n = score_full_n or (tcmask and sp > cb)
        cov_tail_rows = rows % 64
        cov_full_rows = cov_tail_rows == 0
        score_stages = (
            3
            if (
                (h == 1 and cb >= 1792)
                or (h <= 3 and cb >= 512 and cb < 768 and not (cb == 546 and h == 3))
                or (cb == 546 and h == 6)
            )
            else (3 if cb <= 160 else 4)
        )
        self._lk(
            _scores_cov,
            (
                launch_key,
                7,
                "sym7",
                sp,
                score_rmax,
                keyed_scores,
                score_full_m,
                score_full_n,
                score_store_full_n,
                cov_full_rows,
                cov_tail_rows,
            ),
            (score_pm * score_pn + 7, h),
            (
                missed,
                workspace,
                temp32,
                c,
                cb,
                sp,
                rows,
                norm,
                score_off,
                route_start,
                km_off,
                res_start,
                cov_start,
                score_pm,
                score_pn,
                BM,
                BN,
                reorder_gdc,
                keyed_scores,
                score_full_m,
                score_full_n,
                score_store_full_n,
                cov_full_rows,
                cov_tail_rows,
                wide,
            ),
            4 if cb <= 160 else 8,
            score_stages,
            stream=stream,
            maxnreg=score_rmax,
            launch_pdl=reorder_gdc,
        )
        use_gdc = cb >= 128
        scatter_select = BLK >= 512 and not keyed_scores
        selector1280 = (
            cb == 1260
            and h == 2
            and not compact
            and tcmask
            and scatter_select
            and not keyed_scores
        )
        selector1792 = (
            cb == 1792
            and h == 3
            and not compact
            and tcmask
            and scatter_select
            and not keyed_scores
        )
        selector1920 = (
            cb == 1920
            and h == 3
            and not compact
            and tcmask
            and scatter_select
            and not keyed_scores
        )
        selector896 = (
            cb == 896
            and h == 6
            and not compact
            and tcmask
            and scatter_select
            and not keyed_scores
        )
        selector3k = (
            cb == 2880
            and h == 1
            and not compact
            and tcmask
            and scatter_select
            and not keyed_scores
        )
        if cb == 546 and h == 6:
            self._lk(
                _select576,
                (launch_key, 8, "segmented_576"),
                (cb, h),
                (
                    temp32,
                    workspace,
                    ids,
                    oq,
                    lse,
                    keep,
                    c,
                    cb,
                    sp,
                    2 * sp,
                    pf,
                    score_off,
                    2 * score_off,
                    use_gdc,
                ),
                select_warps,
                stream=stream,
                launch_pdl=use_gdc,
            )
        elif selector1280:
            self._lk(
                _select_1280,
                (launch_key, 8, "segmented_1280"),
                (cb, h),
                (
                    temp32,
                    workspace,
                    ids,
                    oq,
                    lse,
                    keep,
                    c,
                    cb,
                    sp,
                    2 * sp,
                    pf,
                    score_off,
                    2 * score_off,
                    use_gdc,
                ),
                select_warps,
                stream=stream,
                launch_pdl=use_gdc,
            )
        elif selector1792:
            self._lk(
                _select_1792,
                (launch_key, 8, "segmented_1792"),
                (cb, h),
                (
                    temp32,
                    workspace,
                    ids,
                    oq,
                    lse,
                    keep,
                    c,
                    cb,
                    sp,
                    2 * sp,
                    pf,
                    score_off,
                    2 * score_off,
                    use_gdc,
                ),
                select_warps,
                stream=stream,
                launch_pdl=use_gdc,
            )
        elif selector1920:
            self._lk(
                _select_1920,
                (launch_key, 8, "segmented_1920"),
                (cb, h),
                (
                    temp32,
                    workspace,
                    ids,
                    oq,
                    lse,
                    keep,
                    c,
                    cb,
                    sp,
                    2 * sp,
                    pf,
                    score_off,
                    2 * score_off,
                    use_gdc,
                ),
                select_warps,
                stream=stream,
                launch_pdl=use_gdc,
            )
        elif selector896:
            self._lk(
                _select_896,
                (launch_key, 8, "segmented_896"),
                (cb, h),
                (
                    temp32,
                    workspace,
                    ids,
                    oq,
                    lse,
                    keep,
                    c,
                    cb,
                    sp,
                    2 * sp,
                    pf,
                    score_off,
                    2 * score_off,
                    use_gdc,
                ),
                select_warps,
                stream=stream,
                launch_pdl=use_gdc,
            )
        elif selector3k:
            self._lk(
                _select_3k,
                (launch_key, 8, "segmented_3k"),
                (cb, h),
                (
                    temp32,
                    workspace,
                    ids,
                    oq,
                    lse,
                    keep,
                    c,
                    cb,
                    sp,
                    2 * sp,
                    pf,
                    score_off,
                    2 * score_off,
                    use_gdc,
                ),
                select_warps,
                stream=stream,
                launch_pdl=use_gdc,
            )
        else:
            self._lk(
                _select,
                (launch_key, 8, compact, tcmask, scatter_select, keyed_scores),
                (cb, h),
                (
                    temp32,
                    workspace,
                    ids,
                    oq,
                    lse,
                    keep,
                    c,
                    cb,
                    sp,
                    2 * sp,
                    pf,
                    score_off,
                    2 * score_off,
                    BLK,
                    compact,
                    tcmask,
                    scatter_select,
                    use_gdc,
                    keyed_scores,
                    wide,
                ),
                select_warps,
                stream=stream,
                launch_pdl=use_gdc,
            )
        if compact:
            BQ = 64
            compact_bk = 128 if cb - keep <= 256 else 64
            tail = (cb - keep) % compact_bk
            # Triton type-checks the statically dead tail branch.  Keep its dot
            # width legal even when the missed-list length is exactly divisible
            # by the phase width (tail == 0); the branch itself still folds away.
            tail_block = max(16, triton.next_power_of_2(max(1, tail)))
            compact_warps = 4 if cb - keep <= 256 else 8
            if cb < 256 or (cb >= 768 and cb - keep <= 256):
                compact_np = min(cb * h, 2 * sm_count)
                self._lk(
                    _q1_compact_persist,
                    (launch_key, 10, "compact_persist", keep, compact_bk, tail_block),
                    (compact_np,),
                    (
                        sq,
                        workspace,
                        workspace,
                        workspace,
                        temp32,
                        missed,
                        lse,
                        cb,
                        keep,
                        sp,
                        vm_off,
                        cov_start,
                        score_off,
                        tail_block,
                        compact_bk,
                        h,
                        BQ,
                        use_gdc,
                        wide,
                    ),
                    4,
                    1,
                    stream=stream,
                    launch_pdl=use_gdc,
                )
            else:
                self._lk(
                    _q1_compact,
                    (launch_key, 10, True, keep, compact_bk, tail_block),
                    (cb, h),
                    (
                        sq,
                        workspace,
                        workspace,
                        workspace,
                        temp32,
                        missed,
                        lse,
                        cb,
                        keep,
                        sp,
                        vm_off,
                        cov_start,
                        score_off,
                        tail_block,
                        compact_bk,
                        True,
                        BQ,
                        True,
                        use_gdc,
                        wide,
                    ),
                    compact_warps,
                    (3 if cb >= 1792 or (cb == 896 and h == 6) else 2),
                    stream=stream,
                    launch_pdl=use_gdc,
                )
        elif tcmask:
            BQ = 128
            BK = 128
            single_acc = (cb >= 768 and cb < 960) or cb >= 1200
            warp_scan = cb >= 768
            persist_q = (
                (h == 1 and (cb == 2040 or cb == 2880))
                or (h >= 3 and cb >= 448 and cb < 768)
                or (h >= 4 and cb >= 208 and cb < 256)
                or (h >= 6 and cb >= 768 and cb < 1260)
                or (h == 2 and cb >= 1200 and cb < 1400)
                or (
                    h == 3
                    and (
                        (cb >= 768 and cb < 1200)
                        or (cb >= 1400 and cb < 1850)
                        or cb == 1920
                    )
                )
            )
            if persist_q:
                q_np = min(
                    q_grid * h,
                    (
                        2 * sm_count
                        if h == 1 and cb == 2880
                        else (sm_count - 4 if q_grid * h == 2880 else sm_count)
                    ),
                )
                if h == 3 and cb == 546:
                    q_np = sm_count - 4
                if h > 1 and cb >= 768:
                    q_iters = triton.cdiv(q_grid * h, q_np)
                    q_np = triton.cdiv(q_grid * h, q_iters)
                    if h == 3:
                        q_np = max(q_np, sm_count - 4)
                if h == 3 and cb == 1920:
                    q_np = sm_count
                q_stages = 2 if cb < 256 else 3
                fuse_value = cb >= 208
                multi_acc = (cb == 960 and h == 3) or (
                    h == 3 and (cb == 448 or cb == 546 or cb == 896)
                )
                self._lk(
                    _q1_persist6,
                    (
                        launch_key,
                        10,
                        "persistent_flat",
                        BK,
                        single_acc,
                        fuse_value,
                        multi_acc,
                        cb * 64 % BQ == 0,
                    ),
                    (q_np,),
                    (
                        sq,
                        workspace,
                        workspace,
                        workspace,
                        workspace,
                        missed,
                        lse,
                        cb,
                        center_cb,
                        2 * sp,
                        vm_off,
                        cov_start,
                        2 * score_off,
                        q_grid,
                        h,
                        BQ,
                        BK,
                        fuse_value,
                        multi_acc,
                        True,
                        cb * 64 % BQ == 0,
                        wide,
                    ),
                    8,
                    q_stages,
                    stream=stream,
                    launch_pdl=True,
                )
            else:
                self._lk(
                    _q1_direct,
                    (
                        launch_key,
                        10,
                        "direct",
                        BK,
                        single_acc,
                        warp_scan,
                        cb * 64 % BQ == 0,
                    ),
                    (q_grid, h),
                    (
                        sq,
                        workspace,
                        workspace,
                        workspace,
                        workspace,
                        missed,
                        lse,
                        cb,
                        center_cb,
                        2 * sp,
                        vm_off,
                        cov_start,
                        2 * score_off,
                        True,
                        BQ,
                        BK,
                        True,
                        single_acc,
                        warp_scan,
                        True,
                        cb * 64 % BQ == 0,
                        wide,
                    ),
                    8,
                    3,
                    stream=stream,
                    launch_pdl=True,
                )
        else:
            BQ = 128
            self._lk(
                _q1_mask,
                (launch_key, 10, False, "mask"),
                (q_grid, h),
                (
                    sq,
                    workspace,
                    workspace,
                    workspace,
                    temp32,
                    missed,
                    lse,
                    cb,
                    sp,
                    vm_off,
                    cov_start,
                    score_off,
                    True,
                    BQ,
                    True,
                    use_gdc,
                    wide,
                ),
                4,
                1,
                stream=stream,
                launch_pdl=use_gdc,
            )
        self._PLAN[launch_key] = plan
