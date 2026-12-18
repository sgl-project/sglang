"""QSA11 FG: the QSA4 FS launch (fold_score.py) on a fixed grid of C CTAs per 4-row verify group.

The served FS launches 128 CTAs per group and scores 512 keys per CTA, so the CTAs that score grow with the context
(46 at 23k keys, 118 at 60k), and every CTA runs a chain of dependent loads before its PDL wait (lengths -> page
table -> keys; group locs -> positions -> cos/sin; positions -> cos/sin) that takes ~4 us under the qkv / idxq GEMMs.
CTAs that are resident late, or whose chain is long, finish it after the producer is done (QSA11 rig1 marks).

FG: C CTAs (C <= the SMs the GEMMs leave free) per group; CTA c scores the 128-key subtiles c, c + C, c + 2C, ...
(at most SMAX = ceil(512 / C); built for <= 65536 keys = 262k context, longer page tables fall back to fold_score).
Before the wait, every thread stalls only on loads that depend on no other load (lengths, write slots, page-table
entries: no length dependence, the subtile set is fixed by C; compress / q_prep inputs), then issues the next level
without consuming it: every key as 16 B cp.async chunks into shared memory (SW128 K-major, the layout of the index-Q
operand), ring rows, positions, q cos/sin, and the page-table entries of the NF newest keys (PV bit 0). After the wait,
those keys are checked against this step's write slots and patched from the CTA's own k_compress (as in the served
kernel), cos/sin are rounded, and the k cos/sin loads go out with the inserted rows (PV bit 1); q_prep issues its
eight loads first (HQ). PV 0 = rig2's v2 (full patch scan and cos/sin rounding before the wait).
The MMA is the served instruction (kind::f8f6f4, M128 N16, two K halves of 64 into a zeroed D) with the keys read
from shared memory (rig1: bitwise to the served TS form); NT threads (4 warpgroups at 512) share the epilogues.
q_prep, k_compress, the side stores and the epilogue are the served kernel's ops.
"""
from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from sglang.srt.layers.attention.qsa import fold_score as FS
from sglang.srt.layers.attention.qsa.fold_score import (
    BN, D, DESC_HI, IDESC, RATIO, RD, I32, I64, _epilogue, _x, add, ballot, bar_or, bf4, bsum8, clz, fence_proxy_async,
    gtime, ld32, ld64, ldf, ldsv4, ldv2, ldv4, lds32, mbar_init, mbar_wait, mul, norm_apply, pk, rbf, rope_e4, sel,
    shidx, smid, st32, st64, sts32, stv2, t_alloc, t_commit, t_dealloc, t_fence_after, t_fence_before, t_relinquish,
    t_mma, t_st16z, t_wait_st, bar)

C_DEFAULT = 48
NT_DEFAULT = 512
PV_DEFAULT = 3  # bit 0: patch scan over the NF newest keys after the wait; bit 1: cos / sin consumed after the wait;
# bit 2 (TSA, needs bit 0): warps 8-15 copy the landed keys into tensor memory before the MMA (served TS MMA);
# bit 3: dependents launch after the PDL wait, not at entry (LATE below)
NF = 4  # keys fresh .. fresh + 3 (fresh = L[0] - 2; a 4-row group's lengths differ by <= 1, so glen - fresh <= 3)
KEYS_MAX = 65536  # 262144-token context at compress ratio 4; longer page tables fall back to fold_score
SMAX_CAP = 13  # 13 x 16 KB key subtiles + 4 KB fit in 227 KB
SUB = BN * D  # bytes of one 128-key subtile
DSTR = 16  # TMEM columns of one subtile's D


def smax_for(ctas: int) -> int:
    return -(-((KEYS_MAX + BN - 1) // BN) // int(ctas))


def _ncol(smax: int, pv: int = 0) -> int:
    if pv & 4:
        return 512  # D of every subtile, then the keys (A) of the first ta(smax) subtiles
    n = 32
    while n < smax * DSTR:
        n *= 2
    return n


def ta_for(smax: int) -> int:
    """Subtiles whose keys fit in tensor memory beside every subtile's D (PV bit 2); the rest read shared memory."""
    return min(smax, (512 - DSTR * smax) // 32)


def cpa16(sa, ga, nbytes):
    _x("cp.async.cg.shared.global [$0], [$1], 16, $2;", "r,l,r", [I32(sa), I64(ga), I32(nbytes)])


def cpa_wait_all():
    _x("cp.async.wait_all;", "", [])


def stsv4(sa, v):
    _x("st.shared.v4.b32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", [I32(sa)] + [I32(x) for x in v])


def t_st16v(taddr, regs):
    ops = ", ".join(f"${i + 1}" for i in range(16))
    _x("tcgen05.st.sync.aligned.32x32b.x16.b32 [$0], {" + ops + "};", "r" + ",r" * 16,
       [I32(taddr)] + [I32(r) for r in regs])


def cpa_mbar_arrive(mbar):
    """The mbarrier gets this thread's arrival once all of its earlier cp.async have landed (count = threads)."""
    _x("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];", "r", [I32(mbar)])


def mbar_init_n(mbar, n):
    _x(f"mbarrier.init.shared::cta.b64 [$0], {int(n)}; fence.mbarrier_init.release.cluster;", "r", [I32(mbar)])


def t_mma_ss(dt, adesc, bdesc):
    _x("{ .reg .pred p; mov.pred p, -1; tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], $1, $2, $3, p; }",
       "r,l,l,r", [I32(dt), I64(adesc), I64(bdesc), I32(IDESC)])


def rope_cs_ax(cs, ax, pos3, lane, on, cvt=True):
    """fold_score.rope_cs with the axis_map words (ldv4 at (lane % 8) * 4) already loaded; on includes lane < 16.
    cvt False: the raw f32 loads (bf16 rounding left to the caller, so the loads stay in flight)."""
    p0 = (lane % 8) * 4
    cc, ss = [], []
    for i in range(4):
        pos = sel(ax[i] == 0, pos3[0], sel(ax[i] == 1, pos3[1], pos3[2]))
        row = cs + pos * (RD * 4)
        cc.append(ldf(row + I64(p0 + i) * 4, on))
        ss.append(ldf(row + I64(RD // 2 + p0 + i) * 4, on))
    if cvt:
        return [rbf(v) for v in cc], [rbf(v) for v in ss]
    return cc, ss


@cute.kernel
def _fg_kernel(
    qk: cutlass.Int64, cs: cutlass.Int64, amap: cutlass.Int64, posp: cutlass.Int64, cloc: cutlass.Int64,
    ring: cutlass.Int64, ropeb: cutlass.Int64, qwp: cutlass.Int64, kwp: cutlass.Int64, glocs: cutlass.Int64,
    wlocs: cutlass.Int64, ckb: cutlass.Int64, kc: cutlass.Int64, pt: cutlass.Int64, lenp: cutlass.Int64,
    outp: cutlass.Int64, dbgq: cutlass.Int64, dbgk: cutlass.Int64, tsp: cutlass.Int64,
    scale: cutlass.Float32, qeps: cutlass.Float32, keps: cutlass.Float32,
    qk_sr: cutlass.Int32, pos_sr: cutlass.Int32, pt_sr: cutlass.Int32, o_sr: cutlass.Int32,
    max_pages: cutlass.Int32, min_scored: cutlass.Int32, n_tok: cutlass.Int32, n_grp: cutlass.Int32,
    C: cutlass.Constexpr[int], PDL: cutlass.Constexpr[bool], NAX: cutlass.Constexpr[int],
    DBG: cutlass.Constexpr[bool], SMAX: cutlass.Constexpr[int], NT: cutlass.Constexpr[int],
    HQ: cutlass.Constexpr[bool], NCOL: cutlass.Constexpr[int], TS: cutlass.Constexpr[bool],
    PV: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    PS = (PV & 1) != 0  # patch scan over the <= NF newest keys only, decided after the wait
    TSA = (PV & 4) != 0  # warps 8-15 copy the keys into tensor memory once they land (no PDL wait); served TS MMA
    TA = min(SMAX, (512 - DSTR * SMAX) // 32) if TSA else 0
    AOFF = DSTR * SMAX  # first tensor-memory column of the keys (TSA)
    DF = (PV & 2) != 0  # cos / sin rounding and the k cos / sin loads after the wait (no pre-wait stall on them)
    # Dependents (the block top-k) launch once this grid is past its PDL wait: launched at entry, their CTAs sit
    # resident through FG's pre-wait phase beside the co-running GEMMs (slower in-server; QSA19 st2/st3 stamps).
    LATE = (PV & 8) != 0
    g, cta, _ = cute.arch.block_idx()
    NG = NT // 128  # warpgroups: subtile j's epilogue belongs to warpgroup j % NG
    CPT = 1024 // NT  # 16 B chunks of a subtile per thread
    RSTEP = NT // 8  # key rows between a thread's chunks of one subtile
    tsa = tsp + (I64(g) * C + I64(cta)) * 128
    if cutlass.const_expr(TS):
        if tidx == 0:
            st64(tsa, gtime(), tidx >= 0)
            st64(tsa + 48, I64(smid()), tidx >= 0)
    if cutlass.const_expr(PDL and not LATE):
        cute.arch.griddepcontrol_launch_dependents()
    warp = cute.arch.make_warp_uniform(tidx // 32)
    lane = tidx % 32
    wg = warp // 4
    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((SMAX * SUB,)), byte_alignment=1024)
    sB = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2048,)), byte_alignment=1024)
    sC = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((512,)), byte_alignment=128)
    sW = smem.allocate_tensor(cutlass.Int64, cute.make_layout((4,)), byte_alignment=16)  # TMEM base, MMA, keys
    bA = I32(sA.iterator.toint())
    bB = I32(sB.iterator.toint())
    bC = I32(sC.iterator.toint())
    bW = I32(sW.iterator.toint())  # [0]: TMEM base, [8]: mbarrier
    bM = bW + 8
    bK = bW + 16  # keys landed (TSA)
    base = g * 4
    is_c = warp < 4  # compress warps after the wait
    is_q = (warp >= 4) & (warp < 8)  # q_prep warps after the wait
    side = cta == 0
    mk = tidx // 8
    qc = tidx % 8
    swz = (mk // 8) * 1024 + (mk % 8) * 128 + ((qc ^ (mk % 8)) * 16)  # SW128 K-major row mk, chunk qc
    # ------------------------------------------------ level 1: loads that depend on no other load
    L = [ld32(lenp + I64(base + r) * 4, tidx >= 0) for r in range(4)]
    wl = [ld32(wlocs + I64(base + j) * 4, (base + j) < n_grp) for j in range(4)]
    pids = []
    for j in cutlass.range_constexpr(SMAX):
        for i in cutlass.range_constexpr(CPT):
            col = (cta + j * C) * BN + mk + RSTEP * i
            pg = cutlass.min(col // 16, max_pages - 1)
            pids.append(ld32(pt + (I64(base + 3) * I64(pt_sr) + I64(pg)) * 4, col < max_pages * 16))
    gi = base + sel(is_c, warp, I32(0))
    slot = sel(lane < n_tok, ld64(cloc + I64(lane) * 8, is_c & (lane < n_tok)), I64(-1))
    lrs = [ld32(glocs + I64(gi * RATIO + r) * 4, is_c) for r in range(RATIO)]
    axc = ldv4(amap + I64((lane % 8) * 4) * 4, is_c & (lane < 16))
    kw = bf4(ldv2(kwp + I64(lane * 4) * 2, is_c))
    tq = base + sel(is_q, warp - 4, I32(0))
    posq = []
    for a in cutlass.range_constexpr(3):
        ax = a if a < NAX else 0
        posq.append(ld64(posp + (I64(ax) * I64(pos_sr) + I64(tq)) * 8, is_q))
    axq = ldv4(amap + I64((lane % 8) * 4) * 4, is_q & (lane < 16))
    qw = bf4(ldv2(qwp + I64(lane * 4) * 2, is_q))
    clq = ld64(cloc + I64(tq) * 8, is_q & side)
    # ------------------------------------------------ level 2
    glen = L[3]
    fresh = L[0] - 2
    nsub = (glen + BN - 1) // BN
    cnt = sel(nsub > cta, (nsub - cta + C - 1) // C, I32(0))  # subtiles cta, cta + C, ... below nsub
    score_on = (glen > min_scored) & (cnt > 0)
    if score_on | side:
        if score_on:
            if warp == 0:
                t_alloc(bW, NCOL)
        wlm = sel(warp == 0, wl[0], sel(warp == 1, wl[1], sel(warp == 2, wl[2], wl[3])))
        live_c = is_c & (wlm != 0)
        locs, match, rk = [], [], []
        for r in cutlass.range_constexpr(RATIO):
            hm = ballot(slot == I64(lrs[r]))
            match.append(sel(hm != 0, 31 - clz(hm), I32(-1)))
            locs.append(lrs[r])
        for r in cutlass.range_constexpr(RATIO):
            rk.append(ldv2(ring + (I64(locs[r]) * D + I64(lane * 4)) * 2, live_c & (match[r] < 0)))
        pas, pbs = [], []
        for a in cutlass.range_constexpr(3):
            ax = a if a < NAX else 0
            pas.append(ld64(posp + (I64(ax) * I64(pos_sr) + I64(match[0])) * 8, live_c & (match[0] >= 0)))
            pbs.append(ld64(ropeb + (I64(locs[0]) * 3 + a) * 8, live_c & (match[0] < 0)))
        qcc, qss = rope_cs_ax(cs, axq, posq, lane, is_q & (lane < 16), not DF)
        # keys: cp.async into shared memory; the newest keys whose slot is a live write slot are patched later
        for j in cutlass.range_constexpr(SMAX):
            if score_on & (cnt > j):
                for i in cutlass.range_constexpr(CPT):
                    col = (cta + j * C) * BN + mk + RSTEP * i
                    kv = col < glen  # page-table entries past the row's length are not read
                    src = kc + I64(sel(kv, pids[CPT * j + i], I32(0))) * 2048 + I64(col % 16) * 128 + I64(qc * 16)
                    cpa16(bA + j * SUB + i * RSTEP * 128 + swz, src, sel(kv, I32(16), I32(0)))
        pjA, dA, pjB, dB = I32(-1), I32(0), I32(-1), I32(0)
        fpid, fown, fdst, fcol, fmine, fsub = [], [], [], [], [], []
        if cutlass.const_expr(PS):
            # only keys at or past fresh can sit in a live write slot: this thread's chunk of key fresh + f, if any
            for f in cutlass.range_constexpr(NF):
                col = fresh + f
                sf = col // BN
                rw = col % BN
                own = score_on & (col >= 0) & (col < glen) & ((sf % C) == cta)  # CTA-uniform
                fpid.append(ld32(pt + (I64(base + 3) * I64(pt_sr) + I64(col // 16)) * 4, own))
                fown.append(own)
                fmine.append((rw % RSTEP) == mk)  # this thread holds the key's 16 B chunk qc
                fsub.append(sf // C)
                fcol.append(col)
                fdst.append(bA + (sf // C) * SUB + (rw // RSTEP) * (RSTEP * 128) + swz)
        else:
            for j in cutlass.range_constexpr(SMAX):
                for i in cutlass.range_constexpr(CPT):
                    col = (cta + j * C) * BN + mk + RSTEP * i
                    on = score_on & (cnt > j) & (col >= fresh) & (col < glen)
                    ph = I64(pids[CPT * j + i]) * 16 + I64(col % 16)
                    pj = I32(-1)
                    for q in cutlass.range_constexpr(4):
                        hit = on & (wl[q] != 0) & (ph == I64(wl[q])) & (pj < 0)
                        pj = sel(hit, I32(q), pj)
                    dst = bA + j * SUB + i * RSTEP * 128 + swz
                    take_b = (pj >= 0) & (pjA >= 0)
                    take_a = (pj >= 0) & (pjA < 0)
                    pjB = sel(take_b, pj, pjB)
                    dB = sel(take_b, dst, dB)
                    pjA = sel(take_a, pj, pjA)
                    dA = sel(take_a, dst, dA)
        # ------------------------------------------------ level 3
        if cutlass.const_expr(not DF):
            pos0 = [sel(match[0] >= 0, pas[a], pbs[a]) for a in range(3)]
            kcc, kss = rope_cs_ax(cs, axc, pos0, lane, live_c & (lane < 16))
        if score_on:
            if tidx == 0:
                mbar_init(bM)
                if cutlass.const_expr(TSA):
                    mbar_init_n(bK, NT)
        if cutlass.const_expr(TS):
            if tidx == 0:
                st64(tsa + 56, gtime(), tidx >= 0)
        if cutlass.const_expr(PS):
            bar()
            need_c = live_c | side  # patched keys are known only after the wait: every scoring CTA compresses
        else:
            tail = bar_or(pjA >= 0)
            need_c = (tail != 0) | side
        taddr = cute.arch.make_warp_uniform(lds32(bW))
        loff = (warp % 4) * (32 << 16)  # this warp's 32 TMEM lanes
        if score_on:
            if warp == 0:
                t_relinquish()
            for jr in cutlass.range_constexpr((SMAX + NG - 1) // NG):
                jj = jr * NG + wg
                if jj < cnt:
                    t_st16z(taddr + loff + jj * DSTR)
            t_wait_st()
            if cutlass.const_expr(TSA):
                cpa_mbar_arrive(bK)
                if warp >= 8:  # key warps: shared -> tensor memory as soon as every chunk has landed
                    mbar_wait(bK, I32(0))
                    km = (warp % 4) * 32 + lane  # key row = tensor-memory lane
                    kg = (warp - 8) // 4  # bytes [64 kg, 64 kg + 64) of the row = columns [16 kg, 16 kg + 16)
                    for j in cutlass.range_constexpr(TA):
                        if j < cnt:
                            kv16 = []
                            for c4 in cutlass.range_constexpr(4):
                                q4 = kg * 4 + c4
                                kv16 += ldsv4(bA + j * SUB + (km // 8) * 1024 + (km % 8) * 128 + ((q4 ^ (km % 8)) * 16))
                            t_st16v(taddr + loff + AOFF + 32 * j + 16 * kg, kv16)
                    t_wait_st()
                    if cutlass.const_expr(TS):
                        if tidx == 256:
                            st64(tsa + 72, gtime(), tidx >= 0)
        if cutlass.const_expr(TS):
            if tidx == 0:
                st64(tsa + 8, gtime(), tidx >= 0)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(LATE):  # non-scoring CTAs exit without a wait, which also counts as their trigger
                cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(TS):
            if tidx == 0:
                st64(tsa + 16, gtime(), tidx >= 0)
        # ------------------------------------------------ after the wait
        if is_q:
            qrow = qk + I64(tq) * I64(qk_sr) * 2
            xws, xss = [], []
            if cutlass.const_expr(HQ):
                for h in cutlass.range_constexpr(4):
                    xws.append(ldv2(qrow + I64(h * D + lane * 4) * 2, score_on))
                    xss.append(ldv4(qrow + I64(h * D + lane * 8) * 2, score_on & (lane < 16)))
            kr = ldv2(qrow + I64(4 * D + lane * 4) * 2, side)
            if score_on:
                qc2, qs2 = qcc, qss
                if cutlass.const_expr(DF):
                    qc2 = [rbf(v) for v in qcc]
                    qs2 = [rbf(v) for v in qss]
                n0 = (warp - 4) * 4
                for h in cutlass.range_constexpr(4):
                    if cutlass.const_expr(HQ):
                        xw, xs = xws[h], xss[h]
                    else:
                        xw = ldv2(qrow + I64(h * D + lane * 4) * 2, tidx >= 0)
                        xs = ldv4(qrow + I64(h * D + lane * 8) * 2, lane < 16)
                    sq = bsum8(xs, lane)
                    yq = norm_apply(bf4(xw), sq, qeps, qw)
                    wq = rope_e4(yq, qc2, qs2, lane)
                    n = n0 + h
                    off = (n // 8) * 1024 + (n % 8) * 128 + (((lane // 4) ^ (n % 8)) * 16) + (lane % 4) * 4
                    sts32(bB + off, wq)
                    if cutlass.const_expr(DBG):
                        st32(dbgq + (I64(tq) * 4 + h) * D + I64(lane * 4), wq, side)
                fence_proxy_async()
            if side:
                stv2(ring + (clq * D + I64(lane * 4)) * 2, kr[0], kr[1], tidx >= 0)
                for aq in cutlass.range_constexpr(3):
                    st64(ropeb + (clq * 3 + aq) * 8, posq[aq], lane == aq)
        if is_c:
            if live_c & need_c:
                inss = []
                for rr in cutlass.range_constexpr(RATIO):
                    mr = match[rr]
                    inss.append(ldv2(qk + (I64(cutlass.max(mr, I32(0))) * I64(qk_sr) + I64(4 * D + lane * 4)) * 2,
                                     mr >= 0))
                if cutlass.const_expr(DF):  # k cos / sin loads in flight with the inserted rows
                    pz = [sel(match[0] >= 0, pas[a], pbs[a]) for a in range(3)]
                    kcr, ksr = rope_cs_ax(cs, axc, pz, lane, live_c & (lane < 16), False)
                rv = []
                for rr in cutlass.range_constexpr(RATIO):
                    mr = match[rr]
                    rv.append([sel(mr >= 0, inss[rr][0], rk[rr][0]), sel(mr >= 0, inss[rr][1], rk[rr][1])])
                if cutlass.const_expr(DF):
                    kc2 = [rbf(v) for v in kcr]
                    ks2 = [rbf(v) for v in ksr]
                else:
                    kc2, ks2 = kcc, kss
                acc = bf4(rv[0])
                for rr in cutlass.range_constexpr(1, RATIO):
                    fk = bf4(rv[rr])
                    acc = [add(acc[i], fk[i]) for i in range(4)]
                mf = [rbf(mul(acc[i], 0.25)) for i in range(4)]
                mw0, mw1 = pk(mf[0], mf[1]), pk(mf[2], mf[3])
                src2 = (lane * 2) % 32
                e = [shidx(mw0, src2), shidx(mw1, src2), shidx(mw0, src2 + 1), shidx(mw1, src2 + 1)]
                sk = bsum8(e, lane)
                yk = norm_apply(mf, sk, keps, kw)
                wk = rope_e4(yk, kc2, ks2, lane)
                sts32(bC + warp * 128 + lane * 4, wk)
                st32(ckb + I64(wlm) * D + I64(lane * 4), wk, side)
                if cutlass.const_expr(DBG):
                    st32(dbgk + I64(gi) * D + I64(lane * 4), wk, side)
        # ------------------------------------------------ score: keys in shared memory, one MMA pair per subtile
        if score_on:
            cpa_wait_all()
            fence_proxy_async()
            t_fence_before()
            if cutlass.const_expr(PS):
                pmask = I32(0)  # CTA-uniform: subtiles holding a patched key
                for f2 in cutlass.range_constexpr(NF):  # names unique to this branch (DSL joins by name)
                    phf = I64(fpid[f2]) * 16 + I64(fcol[f2] % 16)
                    pjf = I32(-1)
                    for q2 in cutlass.range_constexpr(4):
                        hitf = fown[f2] & (wl[q2] != 0) & (phf == I64(wl[q2])) & (pjf < 0)
                        pjf = sel(hitf, I32(q2), pjf)
                    pmask = pmask | sel(pjf >= 0, I32(1) << fsub[f2], I32(0))
                    tbf = (pjf >= 0) & fmine[f2] & (pjA >= 0)
                    taf = (pjf >= 0) & fmine[f2] & (pjA < 0)
                    pjB = sel(tbf, pjf, pjB)
                    dB = sel(tbf, fdst[f2], dB)
                    pjA = sel(taf, pjf, pjA)
                    dA = sel(taf, fdst[f2], dA)
                bar()
                tail2 = pmask
            else:
                bar()
                tail2 = tail
            if tail2 != 0:
                if pjA >= 0:
                    stsv4(dA, ldsv4(bC + pjA * 128 + qc * 16))
                if pjB >= 0:
                    stsv4(dB, ldsv4(bC + pjB * 128 + qc * 16))
                fence_proxy_async()
                bar()
            t_fence_after()
            if cutlass.const_expr(TS):
                if tidx == 0:
                    st64(tsa + 24, gtime(), tidx >= 0)
            bdesc = (I64((bB >> 4) & 0x3FFF)) | (I64(DESC_HI) << 32)
            adesc = (I64((bA >> 4) & 0x3FFF)) | (I64(DESC_HI) << 32)
            if tidx == 0:
                for j in cutlass.range_constexpr(SMAX):
                    if cnt > j:
                        if cutlass.const_expr(j < TA):
                            if ((tail2 >> j) & 1) == 0:  # keys in tensor memory (the served A-in-TMEM MMA)
                                t_mma(taddr + j * DSTR, taddr + AOFF + 32 * j, bdesc)
                                t_mma(taddr + j * DSTR, taddr + AOFF + 32 * j + 16, bdesc + 4)
                            else:  # a patched key: the patched shared-memory copy
                                t_mma_ss(taddr + j * DSTR, adesc + j * (SUB // 16), bdesc)
                                t_mma_ss(taddr + j * DSTR, adesc + j * (SUB // 16) + 4, bdesc + 4)
                        else:
                            t_mma_ss(taddr + j * DSTR, adesc + j * (SUB // 16), bdesc)
                            t_mma_ss(taddr + j * DSTR, adesc + j * (SUB // 16) + 4, bdesc + 4)
                t_commit(bM)
            mbar_wait(bM, I32(0))
            if cutlass.const_expr(TS):
                if tidx == 0:
                    st64(tsa + 40, gtime(), tidx >= 0)
            for jr in cutlass.range_constexpr((SMAX + NG - 1) // NG):
                jj = jr * NG + wg
                if jj < cnt:
                    _epilogue(taddr + loff + jj * DSTR, (cta + jj * C) * BN + 32 * (warp % 4) + lane, L, base, outp,
                              o_sr, scale)
            if cutlass.const_expr(TS):
                if tidx == 0:
                    st64(tsa + 32, gtime(), tidx >= 0)
            t_fence_before()
            bar()
            if warp == 0:
                t_dealloc(taddr, NCOL)


@cute.jit
def _fg_launch(
    qk: cutlass.Int64, cs: cutlass.Int64, amap: cutlass.Int64, posp: cutlass.Int64, cloc: cutlass.Int64,
    ring: cutlass.Int64, ropeb: cutlass.Int64, qwp: cutlass.Int64, kwp: cutlass.Int64, glocs: cutlass.Int64,
    wlocs: cutlass.Int64, ckb: cutlass.Int64, kc: cutlass.Int64, pt: cutlass.Int64, lenp: cutlass.Int64,
    outp: cutlass.Int64, dbgq: cutlass.Int64, dbgk: cutlass.Int64, tsp: cutlass.Int64,
    scale: cutlass.Float32, qeps: cutlass.Float32, keps: cutlass.Float32,
    qk_sr: cutlass.Int32, pos_sr: cutlass.Int32, pt_sr: cutlass.Int32, o_sr: cutlass.Int32,
    max_pages: cutlass.Int32, min_scored: cutlass.Int32, n_tok: cutlass.Int32, n_grp: cutlass.Int32,
    stream: cuda.CUstream,
    C: cutlass.Constexpr[int], PDL: cutlass.Constexpr[bool], NAX: cutlass.Constexpr[int],
    DBG: cutlass.Constexpr[bool], SMAX: cutlass.Constexpr[int], NT: cutlass.Constexpr[int],
    HQ: cutlass.Constexpr[bool], NCOL: cutlass.Constexpr[int], TS: cutlass.Constexpr[bool],
    PV: cutlass.Constexpr[int],
):
    _fg_kernel(qk, cs, amap, posp, cloc, ring, ropeb, qwp, kwp, glocs, wlocs, ckb, kc, pt, lenp, outp, dbgq, dbgk,
               tsp, scale, qeps, keps, qk_sr, pos_sr, pt_sr, o_sr, max_pages, min_scored, n_tok, n_grp,
               C, PDL, NAX, DBG, SMAX, NT, HQ, NCOL, TS, PV).launch(
        grid=(n_tok // 4, C, 1), block=(NT, 1, 1), smem=SMAX * SUB + 4096, stream=stream, use_pdl=PDL)


@functools.lru_cache(maxsize=None)
def _compiled(device_index: int, C: int, pdl: bool, nax: int, dbg: bool, nt: int, hq: bool, ts: bool, pv: int):
    cutlass.cuda.initialize_cuda_context(device_index)
    smax = smax_for(C)
    p = I64(1 << 20)
    i = I32(1)
    f = cutlass.Float32(1.0)
    return cute.compile(_fg_launch, *([p] * 19), f, f, f, *([i] * 8), make_fake_stream(), C, pdl, nax, dbg, smax,
                        nt, hq, _ncol(smax, pv), ts, pv, options="--enable-tvm-ffi")


def fits(ctas: int, max_pages: int, nt: int = NT_DEFAULT) -> bool:
    """The page table's longest row fits the build (else the caller runs fold_score)."""
    return (0 < ctas <= 132 and smax_for(ctas) <= SMAX_CAP and int(max_pages) * 16 <= KEYS_MAX
            and nt in (256, 512))


def warm(device_index: int, ctas: int = C_DEFAULT, nt: int = NT_DEFAULT, hq: bool = True, pv: int = PV_DEFAULT):
    """Compile the served variants (1-axis and 3-axis RoPE positions) ahead of graph capture."""
    for nax in (1, 3):
        _compiled(device_index, int(ctas), True, nax, False, int(nt), bool(hq), False, int(pv))


def fold_score(qk, positions, cos_sin_cache, axis_map, q_weight, cache_loc, key_state_buffer,
               rope_position_buffer, q_eps, group_locs, k_weight, write_locs, compressed_k_buffer, k_eps,
               k_cache, page_table, context_lens, logits, scale, min_scored_len, pdl=True, ctas=C_DEFAULT,
               dbg_q=None, dbg_k=None, ts=None, nt=NT_DEFAULT, hq=True, pv=PV_DEFAULT):
    """fold_score.fold_score's contract (same arguments, logits and stores bit for bit), C = ctas CTAs per group.
    ts: optional int64 [requests * ctas * 16] per-CTA %globaltimer marks (entry, before the wait, after the wait,
    before the MMA, after the epilogue, MMA done (slot 5), %smid (slot 6), before the pre-wait barrier (slot 7),
    keys in tensor memory (slot 9, TSA))."""
    n = qk.shape[0]
    if positions.dim() == 1:
        positions = positions.unsqueeze(0)
    dbg = dbg_q is not None
    assert not (pv & 4) or ((pv & 1) and nt == 512), pv  # TSA: post-wait patch check, 4 warpgroups
    fn = _compiled(qk.device.index, int(ctas), bool(pdl), int(positions.shape[0]), dbg, int(nt), bool(hq),
                   ts is not None, int(pv))
    fn(qk.data_ptr(), cos_sin_cache.data_ptr(), axis_map.data_ptr(), positions.data_ptr(), cache_loc.data_ptr(),
       key_state_buffer.data_ptr(), rope_position_buffer.data_ptr(), q_weight.data_ptr(), k_weight.data_ptr(),
       group_locs.data_ptr(), write_locs.data_ptr(), compressed_k_buffer.data_ptr(), k_cache.data_ptr(),
       page_table.data_ptr(), context_lens.data_ptr(), logits.data_ptr(),
       dbg_q.data_ptr() if dbg else 0, dbg_k.data_ptr() if dbg else 0, ts.data_ptr() if ts is not None else 0,
       float(scale), float(q_eps), float(k_eps),
       qk.stride(0), positions.stride(0), page_table.stride(0), logits.stride(0), page_table.shape[1],
       int(min_scored_len), n, write_locs.shape[0],
       torch.cuda.current_stream(qk.device).cuda_stream)
    return logits
