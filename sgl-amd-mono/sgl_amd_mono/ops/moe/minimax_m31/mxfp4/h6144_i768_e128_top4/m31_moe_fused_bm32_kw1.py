# SPDX-License-Identifier: Apache-2.0
"""V45 Pure-FlyDSL 1-Launch 4-Class Fused MoE across BS=2..96 (n=16..768, gfx950).

Extends V32/V42 ``m31_moe_fused_bm32_kw1.py`` with:
- ``kw1 in {1, 2, 4}`` for routed GEMM1 (kw1=4/2 lowers critical-path K-loop latency at low BS).
- ``sh_kw in {1, 2, 4}`` and ``sh_bm in {16, 32}`` for shared GEMM1/GEMM2 (independent of routed kw1).
- Linear XCD-balanced shared dispatch when ``n_sh_mb < 8`` (eliminates the XCD-0 shared straggler pileup
  and empty no-op WGs for n <= 256).
- ``tn2 in {256, 512}`` (1-pass D4 epilogue for mr=1..2 at tn2=512, 2-half N-split for mr=3..4).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.common.warm_up import launcher
from sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.add_rmsnorm.common import (
    PRELOAD_HINTS,
    pk_bf16,
    swap_xor1,
)

from .a16w4_utils import (
    READY_STRIDE,
    SC1,
    global_atomic_add_agent,
    poll_ready,
    wait_ready_from,
)
from .common.launch import _run_compiled
from .gemm1_a4w4_small import E, H, I, _lds_ptr, _raw
from .m31_moe_fused_bm32 import (
    _fused_ready_counters,
    _load8_cm,
    _mfma_fp4_nat,
    _mfma_fp8_nat,
    _swiglu_quant_store_routed_sc1,
    _swiglu_quant_store_shared_sc1,
    _ubfe8,
)


def _d4_pack_store_bm(base, flat_vec, w_rows, row_base_mi: int, tn: int, wave, j, l16, q16, has_weight: bool):
    odd = (l16 & 1) == 1
    v = Vec(flat_vec)
    if const_expr(has_weight):
        x = [fx.Float32(v[ii]) * w_rows[ii] for ii in range_constexpr(4)]
    else:
        x = [fx.Float32(v[ii]) for ii in range_constexpr(4)]
    s0 = odd.select(x[0], x[2]).bitcast(fx.Int32)
    s1 = odd.select(x[1], x[3]).bitcast(fx.Int32)
    r0_i, r1_i = swap_xor1([s0, s1])
    r0_f, r1_f = r0_i.bitcast(fx.Float32), r1_i.bitcast(fx.Float32)
    lo0 = odd.select(r0_f, x[0])
    hi0 = odd.select(x[2], r0_f)
    lo1 = odd.select(r1_f, x[1])
    hi1 = odd.select(x[3], r1_f)
    pk0 = pk_bf16(lo0, hi0)
    pk1 = pk_bf16(lo1, hi1)
    r_even = q16 * 4 + (l16 & 1) * 2
    swz = ((r_even >> 1) & 3) * 8
    ni = tn // 64
    row_dw = tn // 2
    col_dw = (wave * (ni * 8) + j * 8 + (l16 >> 1)) ^ swz
    off0 = ((row_base_mi + r_even) * row_dw + col_dw) * 4
    off1 = ((row_base_mi + r_even + 1) * row_dw + col_dw) * 4
    llvm.StoreOp(_raw(pk0), _lds_ptr(base, off0), alignment=4)
    llvm.StoreOp(_raw(pk1), _lds_ptr(base, off1), alignment=4)


@functools.cache
@launcher
def compile_fused_bm32_kw(
    *,
    kw1: int = 1,
    tn2: int = 256,
    w_cm: int = 2,
    ws_cm: int = 2,
    sh_cm: int = 0,
    out_cm: int = 2,
    pf2_g1: bool = True,
    pf2_g2: bool = True,
    w4_cm: int = 0,
    sh_kw: int | None = None,
    sh_bm: int = 32,
    sh_tn2: int | None = None,
    sh_spread: bool = False,
):
    if sh_kw is None:
        sh_kw = kw1
    if sh_tn2 is None:
        sh_tn2 = tn2
    assert kw1 in (1, 2, 4) and tn2 in (256, 512)
    assert sh_kw in (1, 2, 4) and sh_bm in (16, 32) and sh_tn2 in (256, 512)
    bm = 32
    nw1 = 4 // kw1
    tn1 = nw1 * 32  # 128 / 64 / 32
    kt1 = 48 // kw1  # 48 / 24 / 12
    nt1 = I // tn1  # 6 / 12 / 24
    ni2 = tn2 // 64  # 4 / 8
    nt2 = H // tn2  # 24 / 12

    sh_nw1 = 4 // sh_kw
    sh_tn1 = sh_nw1 * 32
    sh_kt1 = 48 // sh_kw
    sh_nt1 = I // sh_tn1
    sh_mr = sh_bm // 16
    sh_ni2 = sh_tn2 // 64
    sh_nt2 = H // sh_tn2

    # 32 KiB fits: D4 (32*512*2=32KiB), kw1=2 mr=4 (4*2*4*64*16=32KiB), kw1=4 mr<=2 (2*3*4*64*16=24KiB);
    # for kw1=4 mr=3..4 we do 2-pass LDS reduction (2*3*4*64*16=24KiB <= 32KiB!).
    lds_bytes = 32768
    name = (
        f"m31_moe_fused_bm32_kw{kw1}_tn{tn2}_sk{sh_kw}_sb{sh_bm}_st{sh_tn2}_sp{int(sh_spread)}"
        f"_p{int(pf2_g1)}{int(pf2_g2)}_w{w_cm}_w4{w4_cm}_ws{ws_cm}_sh{sh_cm}_o{out_cm}_v45"
    )

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    # ---------- Class 0: Shared GEMM1 (sh_bm in {16, 32}, sh_kw in {1, 2, 4}, SC1) ----------
    @flyc.jit
    def run_sh_g1(base, sb_idx, A8, AS8, W13_8, WS13_8, Q8, S8, ready_base, m, n_sh_mb):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        nk, kk = wave % sh_nw1, wave // sh_nw1
        if const_expr(sh_spread):
            sh_mb = sb_idx // sh_nt1
            nb = sb_idx % sh_nt1
        else:
            xcd = sb_idx % 8
            pos = sb_idx // 8
            sh_per_xcd = (n_sh_mb + 7) // 8
            nb = pos // sh_per_xcd
            sh_mb = xcd * sh_per_xcd + (pos % sh_per_xcd)
        if (nb < sh_nt1) & (sh_mb < n_sh_mb):
            col = nb * sh_tn1 + nk * 32
            ar = buffer_ops.create_buffer_resource(A8, max_size=False, num_records_bytes=m * H)
            sr = buffer_ops.create_buffer_resource(AS8, max_size=False, num_records_bytes=m * (H // 32))
            wr = buffer_ops.create_buffer_resource(W13_8, max_size=False, num_records_bytes=2 * I * H)
            ws = buffer_ops.create_buffer_resource(WS13_8, max_size=False, num_records_bytes=I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q8, max_size=False, num_records_bytes=m * I)
            ss = buffer_ops.create_buffer_resource(S8, max_size=False, num_records_bytes=m * (I // 32))
            tok = [sh_mb * sh_bm + mi * 16 + l16 for mi in range_constexpr(sh_mr)]
            ad = [(tok[mi] * H + kk * (sh_kt1 * 128) + q16 * 16) // 4 for mi in range_constexpr(sh_mr)]
            sd = [tok[mi] * 48 + kk * sh_kt1 for mi in range_constexpr(sh_mr)]
            wd = [
                [((col // 16 + ni + gu * 48) * 48 * 2048 + q16 * 256 + l16 * 16) // 4 + kk * sh_kt1 * 512
                 for gu in range_constexpr(2)]
                for ni in range_constexpr(2)
            ]
            swd = [((col // 32 + gu * 24) * 24) * 64 + q16 * 16 + l16 + kk * (sh_kt1 // 2) * 64 for gu in range_constexpr(2)]
            q16_8 = q16 * 8

            def load_bb(k_idx):
                return [
                    [_load8_cm(wr, wd[ni][gu], k_idx * 2048, 256, cm=sh_cm) for gu in range_constexpr(2)]
                    for ni in range_constexpr(2)
                ]

            def load_sb(c2):
                return [
                    buffer_ops.buffer_load(ws, swd[gu], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256)
                    for gu in range_constexpr(2)
                ]

            acc = [[[None] * 2 for _ in range(2)] for _ in range(sh_mr)]
            bb_cur = load_bb(0)
            aa_next0 = _load8_cm(ar, ad[0], 0, 16, cm=0)
            sb_cur, sb_nxt = load_sb(0), load_sb(1)
            sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0)) for mi in range_constexpr(sh_mr)]
            for k in range_constexpr(sh_kt1):
                if const_expr(k > 0 and k % 2 == 0):
                    sb_cur = sb_nxt
                    if const_expr((k // 2) + 1 < sh_kt1 // 2):
                        sb_nxt = load_sb((k // 2) + 1)
                aa_cur = aa_next0
                for mi in range_constexpr(sh_mr):
                    if const_expr(mi + 1 < sh_mr):
                        aa_step = _load8_cm(ar, ad[mi + 1], k * 128, 16, cm=0)
                    elif const_expr(k + 1 < sh_kt1):
                        aa_next0 = _load8_cm(ar, ad[0], (k + 1) * 128, 16, cm=0)
                    sa = _ubfe8(sa_v4[mi][k % 4], q16_8)
                    if const_expr(k % 4 == 3 and k + 1 < sh_kt1):
                        sa_v4[mi] = Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=((k + 1) // 4) * 16))
                    for ni in range_constexpr(2):
                        for gu in range_constexpr(2):
                            acc[mi][ni][gu] = _mfma_fp8_nat(aa_cur, bb_cur[ni][gu], acc[mi][ni][gu], sa, sb_cur[gu], (k % 2) * 2 + ni, True)
                            if const_expr(mi == sh_mr - 1 and k + 1 < sh_kt1):
                                bb_cur[ni][gu] = _load8_cm(wr, wd[ni][gu], (k + 1) * 2048, 256, cm=sh_cm)
                    if const_expr(mi + 1 < sh_mr):
                        aa_cur = aa_step

            if const_expr(sh_kw == 1):
                for mi in range_constexpr(sh_mr):
                    flat = [acc[mi][ni][gu] for ni in range(2) for gu in range(2)]
                    _swiglu_quant_store_shared_sc1(flat, sh_mb * sh_bm + mi * 16, col, l16, q16, tok[mi], m, qr, ss)
            elif const_expr(sh_kw == 2):
                if kk != 0:
                    for mi in range_constexpr(sh_mr):
                        flat = [acc[mi][ni][gu] for ni in range(2) for gu in range(2)]
                        for j in range_constexpr(4):
                            llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, (((nk * sh_mr + mi) * 4 + j) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                if kk == 0:
                    for mi in range_constexpr(sh_mr):
                        flat = [acc[mi][ni][gu] for ni in range(2) for gu in range(2)]
                        vals = [
                            Vec(flat[j]) + Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (((nk * sh_mr + mi) * 4 + j) * 64 + lane) * 16), alignment=16))
                            for j in range_constexpr(4)
                        ]
                        _swiglu_quant_store_shared_sc1(vals, sh_mb * sh_bm + mi * 16, col, l16, q16, tok[mi], m, qr, ss)
            else:
                # sh_kw == 4: 4 waves reduce per mi (fits 3*4*64*16 = 12 KiB per mi, 24 KiB for sh_mr=2!)
                if kk != 0:
                    for mi in range_constexpr(sh_mr):
                        flat = [acc[mi][ni][gu] for ni in range(2) for gu in range(2)]
                        slot_w = (kk - 1) * sh_mr + mi
                        for j in range_constexpr(4):
                            llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((slot_w * 4 + j) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                if kk == 0:
                    for mi in range_constexpr(sh_mr):
                        vals = [Vec(acc[mi][ni][gu]) for ni in range(2) for gu in range(2)]
                        for k_w in range_constexpr(1, 4):
                            slot_r = (k_w - 1) * sh_mr + mi
                            for j in range_constexpr(4):
                                other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((slot_r * 4 + j) * 64 + lane) * 16), alignment=16))
                                vals[j] = vals[j] + other
                        _swiglu_quant_store_shared_sc1(vals, sh_mb * sh_bm + mi * 16, col, l16, q16, tok[mi], m, qr, ss)
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            if tx == 0:
                global_atomic_add_agent(ready_base + fx.Int64(1024 + sh_mb) * READY_STRIDE, 1)

    # ---------- Class 1: Routed GEMM1 (active_mr in {1,2,3,4}, kw1 in {1,2,4}, compact_pair, SC1) ----------
    def _make_routed_g1(active_mr: int):
        eff_w_cm = w4_cm if active_mr == 4 else w_cm
        @flyc.jit
        def run_rg1(base, mb, nb, expert, A, AS, W13, WS13, Q, S, IDS, ready_base, m, rows):
            tx = fx.thread_idx.x
            lane, wave = tx % 64, tx // 64
            l16, q16 = lane % 16, lane // 16
            nk, kk = wave % nw1, wave // nw1
            col = nb * tn1 + nk * 32
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * (H // 2))
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
            wr = buffer_ops.create_buffer_resource(
                W13, max_size=False, num_records_bytes=I * H,
                base_byte_offset=fx.Int64(expert) * (I * H),
            )
            ws = buffer_ops.create_buffer_resource(WS13, max_size=False, num_records_bytes=E * I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * (I // 2))
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
            wd0 = (((col // 16) * 2) * 48 * 1024 + q16 * 256 + l16 * 16) // 4 + kk * kt1 * 256
            swd0 = ((expert * 48 + col // 16) * 24) * 64 + q16 * 16 + l16 + kk * (kt1 // 2) * 64
            q16_8 = q16 * 8

            def load_w(k_idx):
                return [
                    [
                        buffer_ops.buffer_load(
                            wr, wd0, vec_width=4, dtype=fx.Int32,
                            soffset_bytes=(ni * 2 + gu) * (48 * 1024) + k_idx * 1024, cache_modifier=eff_w_cm,
                        )
                        for gu in range_constexpr(2)
                    ]
                    for ni in range_constexpr(2)
                ]

            def load_sb(c2):
                return [
                    buffer_ops.buffer_load(
                        ws, swd0, vec_width=1, dtype=fx.Int32,
                        soffset_bytes=ni * 6144 + c2 * 256, cache_modifier=ws_cm,
                    )
                    for ni in range_constexpr(2)
                ]

            bb_cur = load_w(0)
            bb_nxt = load_w(1) if const_expr(pf2_g1) else None
            sb_cur, sb_nxt = load_sb(0), load_sb(1)
            tok = [fx.Int32(IDS[mb * bm + mi * 16 + l16]) & 0xFFFFFF for mi in range_constexpr(active_mr)]
            ad = [(tok[mi] * (H // 2) + kk * (kt1 * 64) + q16 * 16) // 4 for mi in range_constexpr(active_mr)]
            sd = [tok[mi] * 48 + kk * kt1 for mi in range_constexpr(active_mr)]
            aa_next0 = buffer_ops.buffer_load(ar, ad[0], vec_width=4, dtype=fx.Int32, soffset_bytes=0)
            sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0)) for mi in range_constexpr(active_mr)]
            acc = [[[None] * 2 for _ in range(2)] for _ in range(active_mr)]

            for k in range_constexpr(kt1):
                if const_expr(k > 0 and k % 2 == 0):
                    sb_cur = sb_nxt
                    if const_expr((k // 2) + 1 < kt1 // 2):
                        sb_nxt = load_sb((k // 2) + 1)
                aa_cur = aa_next0
                for mi in range_constexpr(active_mr):
                    if const_expr(mi + 1 < active_mr):
                        aa_step = buffer_ops.buffer_load(ar, ad[mi + 1], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64)
                    elif const_expr(k + 1 < kt1):
                        aa_next0 = buffer_ops.buffer_load(ar, ad[0], vec_width=4, dtype=fx.Int32, soffset_bytes=(k + 1) * 64)
                    sa = _ubfe8(sa_v4[mi][k % 4], q16_8)
                    if const_expr(k % 4 == 3 and k + 1 < kt1):
                        sa_v4[mi] = Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=((k + 1) // 4) * 16))
                    for ni in range_constexpr(2):
                        for gu in range_constexpr(2):
                            acc[mi][ni][gu] = _mfma_fp4_nat(aa_cur, bb_cur[ni][gu], acc[mi][ni][gu], sa, sb_cur[ni], (k % 2) * 2 + gu, True)
                            if const_expr(pf2_g1 and mi == active_mr - 1 and k + 2 < kt1):
                                bb_cur[ni][gu] = buffer_ops.buffer_load(
                                    wr, wd0, vec_width=4, dtype=fx.Int32,
                                    soffset_bytes=(ni * 2 + gu) * (48 * 1024) + (k + 2) * 1024, cache_modifier=eff_w_cm,
                                )
                            elif const_expr((not pf2_g1) and mi == active_mr - 1 and k + 1 < kt1):
                                bb_cur[ni][gu] = buffer_ops.buffer_load(
                                    wr, wd0, vec_width=4, dtype=fx.Int32,
                                    soffset_bytes=(ni * 2 + gu) * (48 * 1024) + (k + 1) * 1024, cache_modifier=eff_w_cm,
                                )
                    if const_expr(mi + 1 < active_mr):
                        aa_cur = aa_step
                if const_expr(pf2_g1 and k + 1 < kt1):
                    bb_cur, bb_nxt = bb_nxt, bb_cur

            if const_expr(kw1 == 1):
                for mi in range_constexpr(active_mr):
                    flat = [acc[mi][ni][gu] for ni in range(2) for gu in range(2)]
                    _swiglu_quant_store_routed_sc1(flat, mb * bm + mi * 16, col, l16, q16, tok[mi], m, qr, ss)
            elif const_expr(kw1 == 2):
                if kk != 0:
                    for mi in range_constexpr(active_mr):
                        flat = [acc[mi][ni][gu] for ni in range(2) for gu in range(2)]
                        for j in range_constexpr(4):
                            llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, (((nk * active_mr + mi) * 4 + j) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                if kk == 0:
                    for mi in range_constexpr(active_mr):
                        flat = [acc[mi][ni][gu] for ni in range(2) for gu in range(2)]
                        vals = [
                            Vec(flat[j]) + Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (((nk * active_mr + mi) * 4 + j) * 64 + lane) * 16), alignment=16))
                            for j in range_constexpr(4)
                        ]
                        _swiglu_quant_store_routed_sc1(vals, mb * bm + mi * 16, col, l16, q16, tok[mi], m, qr, ss)
            else:
                # kw1 == 4: 4-wave K-reduction in chunks of <=2 mi (24 KiB <= 32 KiB LDS)
                n_chunks = 1 if active_mr <= 2 else 2
                for ch in range_constexpr(n_chunks):
                    if const_expr(ch > 0):
                        fx.gpu.barrier()
                    mi0 = ch * 2
                    c_mr = active_mr - mi0 if ch == n_chunks - 1 else 2
                    if kk != 0:
                        for loc in range_constexpr(c_mr):
                            mi = mi0 + loc
                            flat = [acc[mi][ni][gu] for ni in range(2) for gu in range(2)]
                            slot_w = (kk - 1) * c_mr + loc
                            for j in range_constexpr(4):
                                llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((slot_w * 4 + j) * 64 + lane) * 16), alignment=16)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    if kk == 0:
                        for loc in range_constexpr(c_mr):
                            mi = mi0 + loc
                            vals = [Vec(acc[mi][ni][gu]) for ni in range(2) for gu in range(2)]
                            for k_w in range_constexpr(1, 4):
                                slot_r = (k_w - 1) * c_mr + loc
                                for j in range_constexpr(4):
                                    other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((slot_r * 4 + j) * 64 + lane) * 16), alignment=16))
                                    vals[j] = vals[j] + other
                            _swiglu_quant_store_routed_sc1(vals, mb * bm + mi * 16, col, l16, q16, tok[mi], m, qr, ss)
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            if tx == 0:
                global_atomic_add_agent(ready_base + fx.Int64(mb) * READY_STRIDE, 1)

        return run_rg1

    run_rg1_r1 = _make_routed_g1(1)
    run_rg1_r2 = _make_routed_g1(2)
    run_rg1_r3 = _make_routed_g1(3)
    run_rg1_r4 = _make_routed_g1(4)

    # ---------- Class 2: Shared GEMM2 (sh_bm in {16, 32}, sh_tn2 in {256, 512}, pre-wait W2) ----------
    @flyc.jit
    def run_sh_g2(base, sb_idx, Q8, S8, W2_8, WS2_8, OUT8, ready_base, m, n_sh_mb):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        if const_expr(sh_spread):
            sh_mb = sb_idx // sh_nt2
            nb = sb_idx % sh_nt2
        else:
            xcd = sb_idx % 8
            pos = sb_idx // 8
            sh_per_xcd = (n_sh_mb + 7) // 8
            nb = pos // sh_per_xcd
            sh_mb = xcd * sh_per_xcd + (pos % sh_per_xcd)
        if (nb < sh_nt2) & (sh_mb < n_sh_mb):
            sh_addr = ready_base + fx.Int64(1024 + sh_mb) * READY_STRIDE
            got0 = poll_ready(sh_addr)
            ar = buffer_ops.create_buffer_resource(Q8, max_size=False, num_records_bytes=m * I)
            sr = buffer_ops.create_buffer_resource(S8, max_size=False, num_records_bytes=m * (I // 32))
            wr = buffer_ops.create_buffer_resource(W2_8, max_size=False, num_records_bytes=H * I)
            sw = buffer_ops.create_buffer_resource(WS2_8, max_size=False, num_records_bytes=H * (I // 32))
            out = buffer_ops.create_buffer_resource(OUT8, max_size=False, num_records_bytes=m * H * 2)
            ad = [((sh_mb * sh_bm + mi * 16 + l16) * I + q16 * 16) // 4 for mi in range_constexpr(sh_mr)]
            sd = [(sh_mb * sh_bm + mi * 16 + l16) * 6 for mi in range_constexpr(sh_mr)]
            wd = [((nb * (sh_tn2 // 16) + wave * sh_ni2 + j) * 6 * 2048 + q16 * 256 + l16 * 16) // 4 for j in range_constexpr(sh_ni2)]
            swd_u = [((nb * (sh_tn2 // 32) + wave * (sh_ni2 // 2) + jp) * 3) * 64 + q16 * 16 + l16 for jp in range_constexpr(sh_ni2 // 2)]
            q16_8 = q16 * 8
            sb_all = [
                [buffer_ops.buffer_load(sw, swd_u[jp], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256)
                 for jp in range_constexpr(sh_ni2 // 2)]
                for c2 in range_constexpr(3)
            ]
            bb_cur = [_load8_cm(wr, wd[j], 0, 256, sh_cm) for j in range_constexpr(sh_ni2)]
            wait_ready_from(sh_addr, sh_nt1, sh_nt2, got0)
            sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0)) for mi in range_constexpr(sh_mr)]
            sa_v2 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=2, dtype=fx.Int32, soffset_bytes=16)) for mi in range_constexpr(sh_mr)]
            sa_words = [[sa_v4[mi][0], sa_v4[mi][1], sa_v4[mi][2], sa_v4[mi][3], sa_v2[mi][0], sa_v2[mi][1]] for mi in range_constexpr(sh_mr)]
            acc = [[None] * sh_ni2 for _ in range(sh_mr)]
            aa_next0 = _load8_cm(ar, ad[0], 0, 16, 0)
            for k in range_constexpr(6):
                sb_cur = sb_all[k // 2]
                aa_cur = aa_next0
                for mi in range_constexpr(sh_mr):
                    if const_expr(mi + 1 < sh_mr):
                        aa_step = _load8_cm(ar, ad[mi + 1], k * 128, 16, 0)
                    elif const_expr(k + 1 < 6):
                        aa_next0 = _load8_cm(ar, ad[0], (k + 1) * 128, 16, 0)
                    sa_m = _ubfe8(sa_words[mi][k], q16_8)
                    for j in range_constexpr(sh_ni2):
                        acc[mi][j] = _mfma_fp8_nat(aa_cur, bb_cur[j], acc[mi][j], sa_m, sb_cur[j // 2], (k % 2) * 2 + j % 2, False)
                        if const_expr(mi == sh_mr - 1 and k + 1 < 6):
                            bb_cur[j] = _load8_cm(wr, wd[j], (k + 1) * 2048, 256, sh_cm)
                    if const_expr(mi + 1 < sh_mr):
                        aa_cur = aa_step
            for mi in range_constexpr(sh_mr):
                for j in range_constexpr(sh_ni2):
                    _d4_pack_store_bm(base, acc[mi][j], None, mi * 16, sh_tn2, wave, j, l16, q16, False)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            row, t16 = tx // 16, tx % 16
            swz_r = ((row >> 1) & 3) * 8
            row_dw = sh_tn2 // 2
            chunks = sh_tn2 // 128
            for mi in range_constexpr(sh_mr):
                token = sh_mb * sh_bm + mi * 16 + row
                for c in range_constexpr(chunks):
                    col_dw = t16 * 4 + c * 64
                    col_sw = col_dw ^ swz_r
                    pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, ((mi * 16 + row) * row_dw + col_sw) * 4), alignment=16))
                    buffer_ops.buffer_store(pk4, out, (token * H + nb * sh_tn2 + t16 * 8 + c * 128) // 2, mask=token < m, cache_modifier=out_cm)

    # ---------- Class 3: Routed GEMM2 ----------
    def _make_routed_g2(active_mr: int):
        eff_w_cm = w4_cm if active_mr == 4 else w_cm
        if tn2 == 512 and active_mr >= 3:
            @flyc.jit
            def run_rg2_nsplit(base, mb, nb, expert, Q, S, W2, WS2, OUT, IDS, WT, ready_base, m, rows):
                tx = fx.thread_idx.x
                lane, wave = tx % 64, tx // 64
                l16, q16 = lane % 16, lane // 16
                ready_addr = ready_base + fx.Int64(mb) * READY_STRIDE
                got0 = poll_ready(ready_addr)
                ar = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * (I // 2))
                sr = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
                wr = buffer_ops.create_buffer_resource(
                    W2, max_size=False, num_records_bytes=H * I // 2,
                    base_byte_offset=fx.Int64(expert) * (H * I // 2),
                )
                sw = buffer_ops.create_buffer_resource(WS2, max_size=False, num_records_bytes=E * H * (I // 32))
                out = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * 4 * H * 2)
                ad0 = ((mb * bm + l16) * (I // 2) + q16 * 16) // 4
                sd0 = (mb * bm + l16) * 6
                q16_8 = q16 * 8
                row, t16 = tx // 16, tx % 16
                swz_r = ((row >> 1) & 3) * 8
                tn_sub = 256
                ni_sub = 4
                row_dw = tn_sub // 2
                chunks = tn_sub // 128

                nb_sub0 = nb * 2
                wd_h0 = ((nb_sub0 * 16 + wave * ni_sub) * 6 * 1024 + q16 * 256 + l16 * 16) // 4
                swd_h0 = ((expert * (H // 32) + nb_sub0 * 8 + wave * 2) * 3) * 64 + q16 * 16 + l16
                sb_h0 = [
                    [buffer_ops.buffer_load(sw, swd_h0, vec_width=1, dtype=fx.Int32, soffset_bytes=jp * 768 + c2 * 256, cache_modifier=ws_cm)
                     for jp in range_constexpr(2)]
                    for c2 in range_constexpr(3)
                ]
                bb_h0 = [
                    buffer_ops.buffer_load(wr, wd_h0, vec_width=4, dtype=fx.Int32, soffset_bytes=j * 6144, cache_modifier=eff_w_cm)
                    for j in range_constexpr(ni_sub)
                ]
                wait_ready_from(ready_addr, nt1, nt2, got0)

                w_rows_pref = [
                    [fx.Float32(WT[mb * bm + mi * 16 + q16 * 4 + ii]) for ii in range_constexpr(4)]
                    for mi in range_constexpr(active_mr)
                ]
                packed_all = [fx.Int32(IDS[mb * bm + mi * 16 + row]) for mi in range_constexpr(active_mr)]
                sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd0, vec_width=4, dtype=fx.Int32, soffset_bytes=mi * 384)) for mi in range_constexpr(active_mr)]
                sa_v2 = [Vec(buffer_ops.buffer_load(sr, sd0, vec_width=2, dtype=fx.Int32, soffset_bytes=mi * 384 + 16)) for mi in range_constexpr(active_mr)]

                nb_sub1 = nb * 2 + 1
                wd_h1 = ((nb_sub1 * 16 + wave * ni_sub) * 6 * 1024 + q16 * 256 + l16 * 16) // 4
                swd_h1 = ((expert * (H // 32) + nb_sub1 * 8 + wave * 2) * 3) * 64 + q16 * 16 + l16
                sb_next = None
                bb_next = None
                for half in range_constexpr(2):
                    nb_sub = nb * 2 + half
                    if const_expr(half == 0):
                        wd_h = wd_h0
                        sb_all = sb_h0
                        bb_cur = bb_h0
                    else:
                        fx.gpu.barrier()
                        wd_h = wd_h1
                        sb_all = sb_next
                        bb_cur = bb_next
                    bb_nxt = [
                        buffer_ops.buffer_load(wr, wd_h, vec_width=4, dtype=fx.Int32, soffset_bytes=j * 6144 + 1024, cache_modifier=eff_w_cm)
                        for j in range_constexpr(ni_sub)
                    ] if const_expr(pf2_g2) else None
                    aa_next0 = buffer_ops.buffer_load(ar, ad0, vec_width=4, dtype=fx.Int32, soffset_bytes=0)
                    acc = [[None] * ni_sub for _ in range(active_mr)]
                    for k in range_constexpr(6):
                        sb_u = sb_all[k // 2]
                        aa_cur = aa_next0
                        for mi in range_constexpr(active_mr):
                            if const_expr(mi + 1 < active_mr):
                                aa_step = buffer_ops.buffer_load(ar, ad0, vec_width=4, dtype=fx.Int32, soffset_bytes=(mi + 1) * 6144 + k * 64)
                            elif const_expr(k + 1 < 6):
                                aa_next0 = buffer_ops.buffer_load(ar, ad0, vec_width=4, dtype=fx.Int32, soffset_bytes=(k + 1) * 64)
                            sa = _ubfe8(sa_v4[mi][k] if const_expr(k < 4) else sa_v2[mi][k - 4], q16_8)
                            for j in range_constexpr(ni_sub):
                                acc[mi][j] = _mfma_fp4_nat(aa_cur, bb_cur[j], acc[mi][j], sa, sb_u[j // 2], (k % 2) * 2 + j % 2, False)
                                if const_expr(pf2_g2 and mi == active_mr - 1 and k + 2 < 6):
                                    bb_cur[j] = buffer_ops.buffer_load(
                                        wr, wd_h, vec_width=4, dtype=fx.Int32,
                                        soffset_bytes=j * 6144 + (k + 2) * 1024, cache_modifier=eff_w_cm,
                                    )
                                elif const_expr((not pf2_g2) and mi == active_mr - 1 and k + 1 < 6):
                                    bb_cur[j] = buffer_ops.buffer_load(
                                        wr, wd_h, vec_width=4, dtype=fx.Int32,
                                        soffset_bytes=j * 6144 + (k + 1) * 1024, cache_modifier=eff_w_cm,
                                    )
                            if const_expr(mi + 1 < active_mr):
                                aa_cur = aa_step
                        if const_expr(pf2_g2 and k + 1 < 6):
                            bb_cur, bb_nxt = bb_nxt, bb_cur
                    if const_expr(half == 0):
                        sb_next = [
                            [buffer_ops.buffer_load(sw, swd_h1, vec_width=1, dtype=fx.Int32, soffset_bytes=jp * 768 + c2 * 256, cache_modifier=ws_cm)
                             for jp in range_constexpr(2)]
                            for c2 in range_constexpr(3)
                        ]
                        bb_next = [
                            buffer_ops.buffer_load(wr, wd_h1, vec_width=4, dtype=fx.Int32, soffset_bytes=j * 6144, cache_modifier=eff_w_cm)
                            for j in range_constexpr(ni_sub)
                        ]
                    for mi in range_constexpr(active_mr):
                        for j in range_constexpr(ni_sub):
                            _d4_pack_store_bm(base, acc[mi][j], w_rows_pref[mi], mi * 16, tn_sub, wave, j, l16, q16, True)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    for mi in range_constexpr(active_mr):
                        packed = packed_all[mi]
                        token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                        for c in range_constexpr(chunks):
                            col_dw = t16 * 4 + c * 64
                            col_sw = col_dw ^ swz_r
                            pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, ((mi * 16 + row) * row_dw + col_sw) * 4), alignment=16))
                            buffer_ops.buffer_store(pk4, out, ((token * 4 + slot) * H + nb_sub * tn_sub + t16 * 8 + c * 128) // 2, mask=token < m, cache_modifier=out_cm)

            return run_rg2_nsplit

        @flyc.jit
        def run_rg2(base, mb, nb, expert, Q, S, W2, WS2, OUT, IDS, WT, ready_base, m, rows):
            tx = fx.thread_idx.x
            lane, wave = tx % 64, tx // 64
            l16, q16 = lane % 16, lane // 16
            ready_addr = ready_base + fx.Int64(mb) * READY_STRIDE
            got0 = poll_ready(ready_addr)
            ar = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * (I // 2))
            sr = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
            wr = buffer_ops.create_buffer_resource(
                W2, max_size=False, num_records_bytes=H * I // 2,
                base_byte_offset=fx.Int64(expert) * (H * I // 2),
            )
            sw = buffer_ops.create_buffer_resource(WS2, max_size=False, num_records_bytes=E * H * (I // 32))
            out = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * 4 * H * 2)
            ad0 = ((mb * bm + l16) * (I // 2) + q16 * 16) // 4
            sd0 = (mb * bm + l16) * 6
            wd0 = ((nb * (tn2 // 16) + wave * ni2) * 6 * 1024 + q16 * 256 + l16 * 16) // 4
            swd0 = ((expert * (H // 32) + nb * (tn2 // 32) + wave * (ni2 // 2)) * 3) * 64 + q16 * 16 + l16
            q16_8 = q16 * 8

            sb_all = [
                [buffer_ops.buffer_load(sw, swd0, vec_width=1, dtype=fx.Int32, soffset_bytes=jp * 768 + c2 * 256, cache_modifier=ws_cm)
                 for jp in range_constexpr(ni2 // 2)]
                for c2 in range_constexpr(3)
            ]
            bb_cur = [
                buffer_ops.buffer_load(wr, wd0, vec_width=4, dtype=fx.Int32, soffset_bytes=j * 6144, cache_modifier=eff_w_cm)
                for j in range_constexpr(ni2)
            ]
            bb_nxt = [
                buffer_ops.buffer_load(wr, wd0, vec_width=4, dtype=fx.Int32, soffset_bytes=j * 6144 + 1024, cache_modifier=eff_w_cm)
                for j in range_constexpr(ni2)
            ] if const_expr(pf2_g2) else None
            wait_ready_from(ready_addr, nt1, nt2, got0)

            sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd0, vec_width=4, dtype=fx.Int32, soffset_bytes=mi * 384)) for mi in range_constexpr(active_mr)]
            sa_v2 = [None] * active_mr
            aa_next0 = buffer_ops.buffer_load(ar, ad0, vec_width=4, dtype=fx.Int32, soffset_bytes=0)
            acc = [[None] * ni2 for _ in range(active_mr)]
            w_rows_pref = None
            for k in range_constexpr(6):
                sb_u = sb_all[k // 2]
                aa_cur = aa_next0
                if const_expr(k == 5):
                    w_rows_pref = [
                        [fx.Float32(WT[mb * bm + mi * 16 + q16 * 4 + ii]) for ii in range_constexpr(4)]
                        for mi in range_constexpr(active_mr)
                    ]
                for mi in range_constexpr(active_mr):
                    if const_expr(mi + 1 < active_mr):
                        aa_step = buffer_ops.buffer_load(ar, ad0, vec_width=4, dtype=fx.Int32, soffset_bytes=(mi + 1) * 6144 + k * 64)
                    elif const_expr(k + 1 < 6):
                        aa_next0 = buffer_ops.buffer_load(ar, ad0, vec_width=4, dtype=fx.Int32, soffset_bytes=(k + 1) * 64)
                    sa = _ubfe8(sa_v4[mi][k] if const_expr(k < 4) else sa_v2[mi][k - 4], q16_8)
                    if const_expr(k == 3):
                        sa_v2[mi] = Vec(buffer_ops.buffer_load(sr, sd0, vec_width=2, dtype=fx.Int32, soffset_bytes=mi * 384 + 16))
                    for j in range_constexpr(ni2):
                        acc[mi][j] = _mfma_fp4_nat(aa_cur, bb_cur[j], acc[mi][j], sa, sb_u[j // 2], (k % 2) * 2 + j % 2, False)
                        if const_expr(pf2_g2 and mi == active_mr - 1 and k + 2 < 6):
                            bb_cur[j] = buffer_ops.buffer_load(
                                wr, wd0, vec_width=4, dtype=fx.Int32,
                                soffset_bytes=j * 6144 + (k + 2) * 1024, cache_modifier=eff_w_cm,
                            )
                        elif const_expr((not pf2_g2) and mi == active_mr - 1 and k + 1 < 6):
                            bb_cur[j] = buffer_ops.buffer_load(
                                wr, wd0, vec_width=4, dtype=fx.Int32,
                                soffset_bytes=j * 6144 + (k + 1) * 1024, cache_modifier=eff_w_cm,
                            )
                    if const_expr(mi + 1 < active_mr):
                        aa_cur = aa_step
                if const_expr(pf2_g2 and k + 1 < 6):
                    bb_cur, bb_nxt = bb_nxt, bb_cur

            row, t16 = tx // 16, tx % 16
            swz_r = ((row >> 1) & 3) * 8
            row_dw = tn2 // 2
            chunks = tn2 // 128

            if const_expr(tn2 == 256 or active_mr <= 2):
                for mi in range_constexpr(active_mr):
                    for j in range_constexpr(ni2):
                        _d4_pack_store_bm(base, acc[mi][j], w_rows_pref[mi], mi * 16, tn2, wave, j, l16, q16, True)
                packed_all = [fx.Int32(IDS[mb * bm + mi * 16 + row]) for mi in range_constexpr(active_mr)]
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                for mi in range_constexpr(active_mr):
                    packed = packed_all[mi]
                    token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                    for c in range_constexpr(chunks):
                        col_dw = t16 * 4 + c * 64
                        col_sw = col_dw ^ swz_r
                        pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, ((mi * 16 + row) * row_dw + col_sw) * 4), alignment=16))
                        buffer_ops.buffer_store(pk4, out, ((token * 4 + slot) * H + nb * tn2 + t16 * 8 + c * 128) // 2, mask=token < m, cache_modifier=out_cm)
            else:
                for mi in range_constexpr(2):
                    for j in range_constexpr(ni2):
                        _d4_pack_store_bm(base, acc[mi][j], w_rows_pref[mi], mi * 16, tn2, wave, j, l16, q16, True)
                packed0 = [fx.Int32(IDS[mb * bm + mi * 16 + row]) for mi in range_constexpr(2)]
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                for mi in range_constexpr(2):
                    packed = packed0[mi]
                    token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                    for c in range_constexpr(chunks):
                        col_dw = t16 * 4 + c * 64
                        col_sw = col_dw ^ swz_r
                        pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, ((mi * 16 + row) * row_dw + col_sw) * 4), alignment=16))
                        buffer_ops.buffer_store(pk4, out, ((token * 4 + slot) * H + nb * tn2 + t16 * 8 + c * 128) // 2, mask=token < m, cache_modifier=out_cm)
                fx.gpu.barrier()
                for mi in range_constexpr(active_mr - 2):
                    for j in range_constexpr(ni2):
                        _d4_pack_store_bm(base, acc[2 + mi][j], w_rows_pref[2 + mi], mi * 16, tn2, wave, j, l16, q16, True)
                packed1 = [fx.Int32(IDS[mb * bm + (2 + mi) * 16 + row]) for mi in range_constexpr(active_mr - 2)]
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                for mi in range_constexpr(active_mr - 2):
                    packed = packed1[mi]
                    token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                    for c in range_constexpr(chunks):
                        col_dw = t16 * 4 + c * 64
                        col_sw = col_dw ^ swz_r
                        pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, ((mi * 16 + row) * row_dw + col_sw) * 4), alignment=16))
                        buffer_ops.buffer_store(pk4, out, ((token * 4 + slot) * H + nb * tn2 + t16 * 8 + c * 128) // 2, mask=token < m, cache_modifier=out_cm)

        return run_rg2

    run_rg2_r1 = _make_routed_g2(1)
    run_rg2_r2 = _make_routed_g2(2)
    run_rg2_r3 = _make_routed_g2(3)
    run_rg2_r4 = _make_routed_g2(4)

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        A: fx.Tensor, AS: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
        W2: fx.Tensor, WS2: fx.Tensor, OUT: fx.Tensor,
        IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W13_8: fx.Tensor, WS13_8: fx.Tensor, Q8: fx.Tensor, S8: fx.Tensor,
        W2_8: fx.Tensor, WS2_8: fx.Tensor, OUT8: fx.Tensor,
        ready_base: fx.Int64, m: fx.Int32, rows: fx.Int32, n_sh_mb: fx.Int32, b_pad: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        if const_expr(sh_spread):
            nsh1_pad = n_sh_mb * sh_nt1
            nsh2_pad = n_sh_mb * sh_nt2
        else:
            sh_per_xcd = (n_sh_mb + 7) // 8
            nsh1_pad = 8 * sh_nt1 * sh_per_xcd
            nsh2_pad = 8 * sh_nt2 * sh_per_xcd
        nr1 = b_pad * nt1
        c0_end = nsh1_pad
        c1_end = c0_end + nr1
        c2_end = c1_end + nsh2_pad

        if bid < c0_end:
            run_sh_g1(base, bid, A8, AS8, W13_8, WS13_8, Q8, S8, ready_base, m, n_sh_mb)
        elif bid < c1_end:
            rb = bid - c0_end
            xcd = rb % 8
            pos = rb // 8
            total_p = fx.Int32(NV[1])
            mb_local = pos // nt1
            nb = pos % nt1
            pair_idx = mb_local * 8 + xcd
            if pair_idx < total_p:
                meta = fx.Int32(EIDS[pair_idx])
                exp_p = meta & 0xFF
                mb = (meta >> 8) & 0xFFF
                mr = (meta >> 20) & 0x7
                if mr == 4:
                    run_rg1_r4(base, mb, nb, exp_p, A, AS, W13, WS13, Q, S, IDS, ready_base, m, rows)
                elif mr == 3:
                    run_rg1_r3(base, mb, nb, exp_p, A, AS, W13, WS13, Q, S, IDS, ready_base, m, rows)
                elif mr == 2:
                    run_rg1_r2(base, mb, nb, exp_p, A, AS, W13, WS13, Q, S, IDS, ready_base, m, rows)
                else:
                    run_rg1_r1(base, mb, nb, exp_p, A, AS, W13, WS13, Q, S, IDS, ready_base, m, rows)
        elif bid < c2_end:
            run_sh_g2(base, bid - c1_end, Q8, S8, W2_8, WS2_8, OUT8, ready_base, m, n_sh_mb)
        else:
            rb = bid - c2_end
            xcd = rb % 8
            pos = rb // 8
            total_p = fx.Int32(NV[1])
            mb_local = pos // nt2
            nb = pos % nt2
            pair_idx = mb_local * 8 + xcd
            if pair_idx < total_p:
                meta = fx.Int32(EIDS[pair_idx])
                exp_p = meta & 0xFF
                mb = (meta >> 8) & 0xFFF
                mr = (meta >> 20) & 0x7
                if mr == 4:
                    run_rg2_r4(base, mb, nb, exp_p, Q, S, W2, WS2, OUT, IDS, WT, ready_base, m, rows)
                elif mr == 3:
                    run_rg2_r3(base, mb, nb, exp_p, Q, S, W2, WS2, OUT, IDS, WT, ready_base, m, rows)
                elif mr == 2:
                    run_rg2_r2(base, mb, nb, exp_p, Q, S, W2, WS2, OUT, IDS, WT, ready_base, m, rows)
                else:
                    run_rg2_r1(base, mb, nb, exp_p, Q, S, W2, WS2, OUT, IDS, WT, ready_base, m, rows)

    @flyc.jit
    def launch_fused_bm32_kw(
        A: fx.Tensor, AS: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
        W2: fx.Tensor, WS2: fx.Tensor, OUT: fx.Tensor,
        IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W13_8: fx.Tensor, WS13_8: fx.Tensor, Q8: fx.Tensor, S8: fx.Tensor,
        W2_8: fx.Tensor, WS2_8: fx.Tensor, OUT8: fx.Tensor,
        ready_base: fx.Int64, m: fx.Int32, rows: fx.Int32, n_sh_mb: fx.Int32, b_pad: fx.Int32,
        stream: fx.Stream,
    ):
        if const_expr(sh_spread):
            nsh1_pad = n_sh_mb * sh_nt1
            nsh2_pad = n_sh_mb * sh_nt2
        else:
            sh_per_xcd = (n_sh_mb + 7) // 8
            nsh1_pad = 8 * sh_nt1 * sh_per_xcd
            nsh2_pad = 8 * sh_nt2 * sh_per_xcd
        grid_x = nsh1_pad + b_pad * nt1 + nsh2_pad + b_pad * nt2
        kernel(
            A, AS, W13, WS13, Q, S, W2, WS2, OUT, IDS, WT, EIDS, NV,
            A8, AS8, W13_8, WS13_8, Q8, S8, W2_8, WS2_8, OUT8,
            ready_base, m, rows, n_sh_mb, b_pad,
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    launch_fused_bm32_kw.kernel_name = name
    launch_fused_bm32_kw.compile_hints = PRELOAD_HINTS
    return launch_fused_bm32_kw


def a4w4_experts_fused_kw(
    xq, xs, w13, w2, scales, ids, wt, eids, nv, q8, s8, sw, *,
    rows: int, q, s, out, hq, hs, sh_out, stream,
    kw1: int = 1, tn2: int = 256, w_cm: int = 2, ws_cm: int = 2, sh_cm: int = 0,
    pf2_g1: bool = True, pf2_g2: bool = True, w4_cm: int = 0,
    sh_kw: int | None = None, sh_bm: int = 32, sh_tn2: int | None = None, sh_spread: bool = False,
):
    n = xq.shape[0]
    n_sh_mb = (n + sh_bm - 1) // sh_bm
    ready_ptr = _fused_ready_counters(xq.device).data_ptr()
    out_cm = 2 if n >= 384 else 1
    _act = min(E, n * 4)
    _p_max = _act + (n * 4 - _act) // 64
    b_pad = ((_p_max + 7) // 8) * 8
    fn = compile_fused_bm32_kw(
        kw1=kw1, tn2=tn2, w_cm=w_cm, ws_cm=ws_cm, sh_cm=sh_cm, out_cm=out_cm,
        pf2_g1=pf2_g1, pf2_g2=pf2_g2, w4_cm=w4_cm,
        sh_kw=sh_kw, sh_bm=sh_bm, sh_tn2=sh_tn2, sh_spread=sh_spread,
    )
    _run_compiled(
        fn,
        xq.view(-1), xs.view(torch.uint8).view(-1), w13.view(-1), scales.w13.view(-1), q.view(-1), s.view(-1),
        w2.view(-1), scales.w2.view(-1), out.view(-1),
        ids, wt, eids, nv,
        q8.view(-1), s8.view(-1), sw.w13.view(-1), sw.s13.view(-1), hq.view(-1), hs.view(-1),
        sw.w2.view(-1), sw.s2.view(-1), sh_out.view(-1),
        ready_ptr, int(n), int(rows), int(n_sh_mb), int(b_pad), stream,
    )
    return out, sh_out
