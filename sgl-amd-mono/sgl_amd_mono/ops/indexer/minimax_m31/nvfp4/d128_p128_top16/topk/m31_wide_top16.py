"""1-Launch Wide (IDX_BITS=16, 8256 slots) Coalesced-dwordx4 Index Top-16 v3: w4_vec4_c4, w4_vec4_c8_tail, and 1-Window-All-Lengths Adaptive.

Leaves v1 (job 2001304) and v2 (job 2001306) frozen and untouched.
Tests Codex's exact requested candidates + our 1-window-for-all-lengths breakthrough across 232/240/248/256 & 8K..1,048,719:
  1. `w4_vec4_c4_tail`: 4-wave dwordx4 c=4 (4,096 blks/win) + inline <=48-block tail fold
  2. `w4_vec4_c8_tail`: 4-wave dwordx4 c=8 (8,192 blks/win = FULL 1M TOKENS IN ONE WINDOW!) + inline <=48-block tail fold (recomputes blks on-the-fly for low VGPRs!)
  3. `adapt_vec4_pre1_s1k1`: 2001306 champion (<=1024 c1, <=2048 c2, >2048 c4 + tail fold)
  4. `adapt_vec4_c1_c4_c8`: 3-tier 1-window-at-EVERY-length (<=1024 c1, <=4096 c4, >4096 c8 + inline tail fold!)
  5. `w4_vec4_c4_raw`: exact v1 w4_vec4_c4 (no tail fold) for direct ablation vs c4_tail & c8_tail!
"""
import functools
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec
from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.common.tensor_shim import _run_compiled
from sgl_amd_mono.ops.common.warm_up import launcher
from sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.topk.prefill_kernel import (
    BOUND_BITS,
    CAP,
    INT_MIN,
    KEY_NEG_INF,
    KEY_POS_INF,
    SEL_DWORDS,
    TOPK,
    _ballot,
    _below,
    _comp,
    _fold_nan,
    _imax,
    _key,
    _one,
    _popc,
    _rsrc,
    _s32,
    cand_dwords,
    wave_sync,
)

IDX_BITS_WIDE = 16
CAND_DWORDS = cand_dwords(28)
PRELOAD_HINTS = {
    "llvm_options": {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
}


def row_top16_exact_wide(
    lane, score_row, width, nblk, cand_ptr, cand_total, sel_ptr, sel_total, out_row, sync
):
    STRIPS = 4
    COUNT_BITS = 3
    WIN = STRIPS * 64
    RANK_BLOCK = 8
    TRASH = CAP + RANK_BLOCK
    nlive = (nblk < width).select(nblk, width)
    live_end = ((nlive + 63) // 64) * 64
    live_end = (live_end < width).select(live_end, width)
    srs = _rsrc(score_row, live_end.to(fx.Int64) * 4)
    pos = ((lane & 3) << 4) | (lane >> 2)

    def view(ptr, n_dw, w):
        return fx.logical_divide(
            fx.make_view(fx.recast_iter(fx.Int32, ptr), fx.make_layout(n_dw, 1)),
            fx.make_layout(w, 1),
        )

    pairs = view(cand_ptr, cand_total, 2)
    quads = view(cand_ptr, cand_total, 4)
    atom64 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)
    atom128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)

    def lds_put(atom, v, w, vals):
        r = fx.make_rmem_tensor(fx.make_layout(w, 1), fx.Int32)
        r.store(Vec.from_elements(vals, fx.Int32))
        fx.copy(atom, r, v)

    def lds_get(atom, v, w):
        r = fx.make_rmem_tensor(fx.make_layout(w, 1), fx.Int32)
        fx.copy(atom, v, r)
        x = Vec(r.load())
        return [fx.Int32(x[e]) for e in range_constexpr(w)]

    def put_pair(p, i, k):
        lds_put(atom64, fx.slice(pairs, (None, p)), 2, [i, k])

    def wave_sum(c):
        t = fx.Int32(0)
        for b in range_constexpr(COUNT_BITS):
            t = t + (_popc(_ballot((c & (1 << b)) != 0)) << b)
        return t

    def compact(keys, wbase, base, pred):
        oks = [_one(pred(keys[j], wbase + (j * 64) + lane)) for j in range_constexpr(STRIPS)]
        cnt = oks[0]
        for j in range_constexpr(1, STRIPS):
            cnt = cnt + oks[j]
        p = fx.Int32(base)
        end = fx.Int32(base)
        for b in range_constexpr(6):
            bm = _ballot((cnt & (1 << b)) != 0)
            p = p + (_below(bm, 0) << b)
            end = end + (_popc(bm) << b)
        if end <= CAP:
            for j in range_constexpr(STRIPS):
                put_pair((oks[j] != 0).select(p, TRASH + lane), wbase + (j * 64) + lane, keys[j])
                p = p + oks[j]
        return end

    def exact_cut(keys, wbase):
        pe = fx.Int32(0)
        b = fx.Int32(31)
        while b >= 0:
            t = (pe | (fx.Int32(1) << b)) ^ INT_MIN
            c = fx.Int32(0)
            for j in range_constexpr(STRIPS):
                c = c + _one(keys[j] >= t)
            pe = (wave_sum(c) >= TOPK).select(t ^ INT_MIN, pe)
            b = b - 1
        v = pe ^ INT_MIN
        c = fx.Int32(0)
        for j in range_constexpr(STRIPS):
            c = c + _one(keys[j] > v)
        need = TOPK - wave_sum(c)
        ie = fx.Int32(0)
        b = fx.Int32(IDX_BITS_WIDE - 1)
        while b >= 0:
            t = ie | (fx.Int32(1) << b)
            c = fx.Int32(0)
            for j in range_constexpr(STRIPS):
                c = c + _one((keys[j] == v) & ((wbase + (j * 64) + lane) >= t))
            ie = (wave_sum(c) >= need).select(t, ie)
            b = b - 1
        return v, ie

    def lane_max_bound(m):
        p = fx.Int32(0)
        for d in range_constexpr(BOUND_BITS):
            t = p | _s32(1 << (31 - d))
            count = _popc(_ballot(m >= (t ^ INT_MIN)))
            p = (count >= TOPK).select(t, p)
        return p ^ INT_MIN

    nrun = fx.Int32(0)
    tprev = fx.Int32(INT_MIN + 1)
    wbase = fx.Int32(0)
    while (wbase == 0) | (wbase < nlive):
        fixed = []
        for j in range_constexpr(STRIPS):
            raw = fx.Int32(buffer_ops.buffer_load(srs, wbase + j * 64 + pos, vec_width=1, dtype=fx.Int32))
            live = (wbase + j * 64 + lane) < nlive
            fixed.append(live.select(_fold_nan(_key(raw)), fx.Int32(INT_MIN)))
        if lane < nrun:
            put_pair(lane, fx.Int32(sel_ptr[4 * lane]), fx.Int32(sel_ptr[4 * lane + 1]))
        wl = nlive - wbase
        total = fx.Int32(0)
        if wl <= CAP - nrun:
            put_pair((lane < wl).select(nrun + lane, TRASH + lane), wbase + lane, fixed[0])
            total = nrun + wl
        else:
            mf = fixed[0]
            for j in range_constexpr(1, STRIPS):
                mf = _imax(mf, fixed[j])
            tf = _imax(lane_max_bound(mf), tprev)
            total = compact(fixed, wbase, nrun, lambda k, i: k >= tf)
            if total > CAP:
                v, ie = exact_cut(fixed, wbase)
                total = compact(fixed, wbase, nrun, lambda k, i: (k > v) | ((k == v) & (i >= ie)))
        if lane < RANK_BLOCK:
            put_pair(total + lane, fx.Int32(0), fx.Int32(INT_MIN))
        sync()
        mi, mk = lds_get(atom64, fx.slice(pairs, (None, lane)), 2)
        mw = _comp(mk, mi)
        rank = fx.Int32(0)
        for g in range_constexpr(CAP // RANK_BLOCK):
            if total > RANK_BLOCK * g:
                es = [lds_get(atom128, fx.slice(quads, (None, g * (RANK_BLOCK // 2) + u)), 4) for u in range_constexpr(RANK_BLOCK // 2)]
                fx.rocdl.sched_barrier(0)
                for e in es:
                    rank = rank + _one(_comp(e[1], e[0]) > mw)
                    rank = rank + _one(_comp(e[3], e[2]) > mw)
        if (lane < total) & (rank < TOPK):
            sel_ptr[4 * rank] = mi
            sel_ptr[4 * rank + 1] = mk
        sync()
        nrun = (total < TOPK).select(total, fx.Int32(TOPK))
        tprev = (nrun >= TOPK).select(fx.Int32(sel_ptr[4 * (TOPK - 1) + 1]), fx.Int32(INT_MIN + 1))
        wbase = wbase + WIN
    if lane < TOPK:
        blk = (lane < nrun).select(fx.Int32(sel_ptr[4 * lane]), fx.Int32(-1))
        buffer_ops.buffer_store(blk, _rsrc(out_row, 64), lane)


row_top16_exact_wide = ASTRewriter.transform(row_top16_exact_wide)


def make_w4_vec4_fast(chunks_per_wave: int, use_tail_fold: bool = True):
    """Low-VGPR 4-wave coalesced-dwordx4 selector (recomputes block IDs on-the-fly so c=8 stays spill-free!)."""
    CHUNKS = chunks_per_wave
    ELEMS = CHUNKS * 4
    WIN_BLKS = 4 * CHUNKS * 256
    TAIL_FOLD = use_tail_fold

    def w4_vec4_fast(tx, score_row, width, nblk, cand, sel, tmp, out_row, pre_list):
        lane, wave = tx % 64, tx // 64
        nlive = (nblk < width).select(nblk, width)
        live_end = ((nlive + 63) // 64) * 64
        live_end = (live_end < width).select(live_end, width)
        srs = _rsrc(score_row, live_end.to(fx.Int64) * 4)

        strip_in_4 = lane >> 4
        r_rank = (lane >> 2) & 3
        j_base = (lane & 3) * 4
        # Base logical block offset for k=0; element k is blk_base + (k << 2)! (Only 1 VGPR instead of 32!)
        blk_base = strip_in_4 * 64 + (j_base << 2) + r_rank
        pos_tail = ((lane & 3) << 4) | (lane >> 2)

        def sync():
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()

        def view(ptr, n_dw, w):
            return fx.logical_divide(
                fx.make_view(fx.recast_iter(fx.Int32, ptr), fx.make_layout(n_dw, 1)),
                fx.make_layout(w, 1),
            )

        pairs = view(cand, CAND_DWORDS, 2)
        quads = view(cand, CAND_DWORDS, 4)
        atom64 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)
        atom128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)

        def pair_put(i, blk, key):
            r = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
            r.store(Vec.from_elements([blk, key], fx.Int32))
            fx.copy(atom64, r, fx.slice(pairs, (None, i)))

        def quad_get(i):
            r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
            fx.copy(atom128, fx.slice(quads, (None, i)), r)
            v = Vec(r.load())
            return [fx.Int32(v[e]) for e in range_constexpr(4)]

        nrun, tprev = fx.Int32(0), fx.Int32(INT_MIN + 1)
        wbase, bad, wrote = fx.Int32(0), fx.Int32(0), fx.Int32(0)

        while ((wbase == 0) | (wbase < nlive)) & (bad == 0) & (wrote == 0):
            rem = nlive - wbase
            if const_expr(TAIL_FOLD):
                if (wbase > 0) & (rem <= 48):
                    if wave == 0:
                        raw_t = fx.Int32(buffer_ops.buffer_load(srs, wbase + pos_tail, vec_width=1, dtype=fx.Int32, mask=lane < rem))
                        k_t = (lane < rem).select(_fold_nan(_key(raw_t)), fx.Int32(INT_MIN))
                        total_t = nrun + rem
                        if lane < nrun:
                            pair_put(lane, fx.Int32(sel[4 * lane]), fx.Int32(sel[4 * lane + 1]))
                        if lane < rem:
                            pair_put(nrun + lane, wbase + lane, k_t)
                        if lane < 8:
                            pair_put(total_t + lane, fx.Int32(0), fx.Int32(INT_MIN))
                        wave_sync()
                        mi, mk = fx.Int32(cand[2 * lane]), fx.Int32(cand[2 * lane + 1])
                        mw = _comp(mk, mi)
                        rank_t = fx.Int32(0)
                        for g in range_constexpr(8):
                            if total_t > g * 8:
                                es = [quad_get(g * 4 + u) for u in range_constexpr(4)]
                                fx.rocdl.sched_barrier(0)
                                for e in es:
                                    rank_t = rank_t + _one(_comp(e[1], e[0]) > mw)
                                    rank_t = rank_t + _one(_comp(e[3], e[2]) > mw)
                        if (lane < total_t) & (rank_t < 16):
                            buffer_ops.buffer_store(mi, _rsrc(out_row, 64), rank_t)
                    wrote = fx.Int32(1)
            if wrote == 0:
                keys = []
                for ch in range_constexpr(CHUNKS):
                    cbase = wbase + (ch * 4 + wave) * 256
                    if const_expr(ch < len(pre_list)):
                        v4 = Vec(buffer_ops.buffer_load(srs, cbase + lane * 4, vec_width=4, dtype=fx.Int32, mask=(wbase != 0) & (cbase < live_end)))
                        raw4 = [(wbase == 0).select(fx.Int32(pre_list[ch][k]), fx.Int32(v4[k])) for k in range_constexpr(4)]
                    else:
                        v4 = Vec(buffer_ops.buffer_load(srs, cbase + lane * 4, vec_width=4, dtype=fx.Int32, mask=cbase < live_end))
                        raw4 = [fx.Int32(v4[k]) for k in range_constexpr(4)]
                    for k in range_constexpr(4):
                        bi = cbase + blk_base + (k << 2)
                        keys.append((bi < nlive).select(_key(raw4[k]), fx.Int32(INT_MIN)))
                m = keys[0]
                for j in range_constexpr(1, ELEMS):
                    m = _imax(m, keys[j])
                tmp[tx] = m
                sync()
                m = _imax(
                    _imax(fx.Int32(tmp[lane]), fx.Int32(tmp[64 + lane])),
                    _imax(fx.Int32(tmp[128 + lane]), fx.Int32(tmp[192 + lane])),
                )
                tw = fx.Int32(INT_MIN)
                if nrun < 16:
                    p = fx.Int32(0)
                    for d in range_constexpr(BOUND_BITS):
                        t = p | _s32(1 << (31 - d))
                        p = (_popc(_ballot(m >= (t ^ INT_MIN))) >= 16).select(t, p)
                    tw = p ^ INT_MIN
                else:
                    if _popc(_ballot(m >= tprev)) >= 16:
                        p = fx.Int32(0)
                        bit = fx.Int32(31)
                        while bit >= 0:
                            t = p | (fx.Int32(1) << bit)
                            p = (_popc(_ballot(m >= (t ^ INT_MIN))) >= 16).select(t, p)
                            bit = bit - 1
                        tw = p ^ INT_MIN
                ta = _imax(tw, tprev)
                cnt = fx.Int32(0)
                for j in range_constexpr(ELEMS):
                    cnt = cnt + _one(keys[j] >= ta)
                prefix, wtotal = fx.Int32(0), fx.Int32(0)
                for b in range_constexpr(ELEMS.bit_length() + 1):
                    bm = _ballot((cnt & (1 << b)) != 0)
                    prefix = prefix + (_below(bm, 0) << b)
                    wtotal = wtotal + (_popc(bm) << b)
                if lane == 0:
                    tmp[256 + wave] = wtotal
                sync()
                offset, total = nrun + prefix, nrun
                for w in range_constexpr(4):
                    wt = fx.Int32(tmp[256 + w])
                    offset = offset + (wave > w).select(wt, fx.Int32(0))
                    total = total + wt
                nan_hi = _ballot(m > KEY_POS_INF) != fx.Int64(0)
                bad = ((total > CAP) | (ta <= KEY_NEG_INF) | nan_hi).select(fx.Int32(1), fx.Int32(0))
                if bad == 0:
                    if wave == 0:
                        if lane < nrun:
                            pair_put(lane, fx.Int32(sel[4 * lane]), fx.Int32(sel[4 * lane + 1]))
                        if lane < 8:
                            pair_put(total + lane, fx.Int32(0), fx.Int32(INT_MIN))
                    for ch in range_constexpr(CHUNKS):
                        cbase = wbase + (ch * 4 + wave) * 256
                        for k in range_constexpr(4):
                            kv = keys[ch * 4 + k]
                            if kv >= ta:
                                pair_put(offset, cbase + blk_base + (k << 2), kv)
                                offset = offset + 1
                    sync()
                    mi, mk = fx.Int32(cand[2 * lane]), fx.Int32(cand[2 * lane + 1])
                    mw = _comp(mk, mi)
                    rank = fx.Int32(0)
                    for g in range_constexpr(2):
                        start = wave * 8 + g * 32
                        if total > start:
                            es = [quad_get(start // 2 + u) for u in range_constexpr(4)]
                            fx.rocdl.sched_barrier(0)
                            for e in es:
                                rank = rank + _one(_comp(e[1], e[0]) > mw)
                                rank = rank + _one(_comp(e[3], e[2]) > mw)
                    tmp[tx] = rank
                    sync()
                    if wave == 0:
                        r = (
                            fx.Int32(tmp[lane]) + fx.Int32(tmp[64 + lane])
                            + fx.Int32(tmp[128 + lane]) + fx.Int32(tmp[192 + lane])
                        )
                        if (lane < total) & (r < 16):
                            sel[4 * r] = mi
                            sel[4 * r + 1] = mk
                    sync()
                    nrun = (total < 16).select(total, fx.Int32(16))
                    tprev = (nrun >= 16).select(fx.Int32(sel[4 * 15 + 1]), fx.Int32(INT_MIN + 1))
                wbase = wbase + WIN_BLKS
        if (bad == 0) & (wrote == 0):
            if tx < 16:
                blk = (tx < nrun).select(fx.Int32(sel[4 * tx]), fx.Int32(-1))
                buffer_ops.buffer_store(blk, _rsrc(out_row, 64), tx)
        return bad

    return ASTRewriter.transform(w4_vec4_fast)


_w4_c1 = make_w4_vec4_fast(1, use_tail_fold=False)
_w4_c2 = make_w4_vec4_fast(2, use_tail_fold=False)
_w4_c4_raw = make_w4_vec4_fast(4, use_tail_fold=False)
_w4_c4_tail = make_w4_vec4_fast(4, use_tail_fold=True)
_w4_c8_tail = make_w4_vec4_fast(8, use_tail_fold=True)


@functools.cache
@launcher
def compile_top16_v3(mode: str):
    """mode in ('c4_raw', 'c4_tail', 'c8_tail', 'adapt_c1_c2_c4', 'adapt_c1_c4_c8')."""
    assert mode in ("c4_raw", "c4_tail", "c8_tail", "adapt_c1_c2_c4", "adapt_c1_c4_c8")
    name = f"neon_index_top16_v3_{mode}_wide16"

    @fx.struct
    class Shared:
        cand: fx.Array[fx.Int32, CAND_DWORDS, 16]
        sel: fx.Array[fx.Int32, SEL_DWORDS, 16]
        tmp: fx.Array[fx.Int32, 260, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        arg_score: fx.Int64, s_head: fx.Int64, s_row: fx.Int64, width: fx.Int32,
        arg_seq: fx.Int64, ql: fx.Int32, arg_topk: fx.Int64, t_head: fx.Int64, t_row: fx.Int64,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        n, h, tx = fx.block_idx.x, fx.block_idx.y, fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        score_row = arg_score + (h.to(fx.Int64) * s_head + n.to(fx.Int64) * s_row) * 4
        out_row = arg_topk + (h.to(fx.Int64) * t_head + n.to(fx.Int64) * t_row) * 4

        pre_span = (width < 1024).select(width, fx.Int32(1024))
        prs = _rsrc(score_row, pre_span.to(fx.Int64) * 4)
        pre_list = [Vec(buffer_ops.buffer_load(prs, wave * 256 + lane * 4, vec_width=4, dtype=fx.Int32))]

        seq = fx.Int32(buffer_ops.buffer_load(_rsrc(arg_seq + (n // ql).to(fx.Int64) * 4, 4), fx.Int32(0), vec_width=1, is_scalar=True))
        kv0 = seq - ql + n % ql + 1
        nblk = ((kv0 > 0).select(kv0, fx.Int32(0)) + 127) // 128
        nlive = (nblk < width).select(nblk, width)

        bad = fx.Int32(0)
        if const_expr(mode == "c4_raw"):
            bad = _w4_c4_raw(tx, score_row, width, nblk, smem.cand.ptr, smem.sel.ptr, smem.tmp.ptr, out_row, pre_list)
        elif const_expr(mode == "c4_tail"):
            bad = _w4_c4_tail(tx, score_row, width, nblk, smem.cand.ptr, smem.sel.ptr, smem.tmp.ptr, out_row, pre_list)
        elif const_expr(mode == "c8_tail"):
            bad = _w4_c8_tail(tx, score_row, width, nblk, smem.cand.ptr, smem.sel.ptr, smem.tmp.ptr, out_row, pre_list)
        elif const_expr(mode == "adapt_c1_c2_c4"):
            if nlive <= 1024:
                bad = _w4_c1(tx, score_row, width, nblk, smem.cand.ptr, smem.sel.ptr, smem.tmp.ptr, out_row, pre_list)
            elif nlive <= 2048:
                bad = _w4_c2(tx, score_row, width, nblk, smem.cand.ptr, smem.sel.ptr, smem.tmp.ptr, out_row, pre_list)
            else:
                bad = _w4_c4_tail(tx, score_row, width, nblk, smem.cand.ptr, smem.sel.ptr, smem.tmp.ptr, out_row, pre_list)
        else:  # adapt_c1_c4_c8
            if nlive <= 1024:
                bad = _w4_c1(tx, score_row, width, nblk, smem.cand.ptr, smem.sel.ptr, smem.tmp.ptr, out_row, pre_list)
            elif nlive <= 4096:
                bad = _w4_c4_tail(tx, score_row, width, nblk, smem.cand.ptr, smem.sel.ptr, smem.tmp.ptr, out_row, pre_list)
            else:
                bad = _w4_c8_tail(tx, score_row, width, nblk, smem.cand.ptr, smem.sel.ptr, smem.tmp.ptr, out_row, pre_list)

        if bad != 0:
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if tx < 64:
                row_top16_exact_wide(
                    tx, score_row, width, nblk, smem.cand.ptr, CAND_DWORDS, smem.sel.ptr, SEL_DWORDS, out_row, wave_sync
                )

    @flyc.jit
    def launch(
        arg_score: fx.Int64, s_head: fx.Int64, s_row: fx.Int64, width: fx.Int32,
        arg_seq: fx.Int64, ql: fx.Int32, arg_topk: fx.Int64, t_head: fx.Int64, t_row: fx.Int64,
        rows: fx.Int32, heads: fx.Int32, stream: fx.Stream,
    ):
        kernel(arg_score, s_head, s_row, width, arg_seq, ql, arg_topk, t_head, t_row).launch(
            grid=(fx.Int64(rows), fx.Int64(heads), 1), block=(256, 1, 1), stream=stream
        )

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


def run_wide_top16(exe, scores, topk_out, seq_lens, width_blocks, query_len=1):
    heads, rows, _ = scores.shape
    _run_compiled(
        exe,
        scores.data_ptr(), scores.stride(0), scores.stride(1), width_blocks,
        seq_lens.data_ptr(), query_len,
        topk_out.data_ptr(), topk_out.stride(0), topk_out.stride(1),
        rows, heads, torch.cuda.current_stream(scores.device),
    )