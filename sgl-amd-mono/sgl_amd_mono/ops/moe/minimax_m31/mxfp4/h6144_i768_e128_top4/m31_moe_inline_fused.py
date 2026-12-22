# SPDX-License-Identifier: Apache-2.0
"""V28 Pure-FlyDSL 1-Launch 4-Class Fused Inline-Sort MoE for BS=1..2 (`m <= 16`, gfx950).

Replaces the 2-launch `gemm1_a4w4_inline_sort` + `gemm2_a4w4_inline_sort` path (`m <= 16`):
- Zero inline-ASM `_hold` (`3x s_nop 7`) stalls: pure native `fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4`.
- `multi_block=False` in `inline_sort_table` (exact for `m <= 16 == bm`).
- Eliminates 2x/4x redundant weight-scale (`sb`) loads in both GEMM1 and GEMM2.
- Supports `kw=2` (`12` producers/mb, 8 KiB LDS, 2x fewer inline-sort barriers, 2-wave parallel epilogue)
  and `kw=4` (`24` producers/mb).
- Overlaps GEMM2 W2/S2/WT streaming with `poll_ready` + `inline_sort_table` before `wait_ready_from`.
- 1-barrier swizzled 128-bit `D4` epilogue (`4x` fewer global stores than scalar epilogue).
"""
import functools
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.common.warm_up import launcher
from sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.add_rmsnorm.common import PRELOAD_HINTS

from .a16w4_utils import (
    READY_STRIDE, SC1, global_atomic_add_agent, inline_sort_table, poll_ready, wait_ready_from,
)
from .common.launch import _run_compiled
from .gemm1_a4w4_small import E, H, I, _lds_ptr, _raw
from .m31_moe_fused_bm32 import (
    _d4_pack_and_store_lds, _fused_ready_counters, _load8_cm, _mfma_fp4_nat, _mfma_fp8_nat,
    _swiglu_quant_store_routed_sc1, _swiglu_quant_store_shared_sc1, _ubfe8,
)


@functools.cache
@launcher
def compile_fused_inline(
    *,
    kw: int = 2,
    tn2: int = 256,
    pf1: int = 3,
    pf2: int = 2,
    w_cm: int = 2,
    ws_cm: int = 0,
    sh_cm: int = 0,
    out_cm: int = 1,
):
    assert kw in (1, 2, 4) and tn2 in (256, 512)
    nw = 4 // kw
    tn1 = nw * 32
    kt1 = 48 // kw
    n_nb1 = I // tn1
    n_nb2 = H // tn2
    ni2 = tn2 // 64
    lds_bytes = 16384  # >= max(16*512*2 D4 = 16 KiB, 3*4*64*16 G1 = 12 KiB)
    name = f"m31_v28_moe_inline_fused_kw{kw}_tn{tn2}_p{pf1}{pf2}_w{w_cm}_ws{ws_cm}_sh{sh_cm}_o{out_cm}"

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]
        tab: fx.Array[fx.Int32, 33]

    # ---------- Class 0: Shared GEMM1 (sh_bm=16, 24 WGs, SC1 -> ready[1024]) ----------
    @flyc.jit
    def run_sh_g1(base, nb, A8, AS8, W13_8, WS13_8, Q8, S8, ready_base, m):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        col = nb * 32
        ar = buffer_ops.create_buffer_resource(A8, max_size=False, num_records_bytes=m * H)
        sr = buffer_ops.create_buffer_resource(AS8, max_size=False, num_records_bytes=m * (H // 32))
        wr = buffer_ops.create_buffer_resource(W13_8, max_size=False, num_records_bytes=2 * I * H)
        ws = buffer_ops.create_buffer_resource(WS13_8, max_size=False, num_records_bytes=I * (H // 16))
        qr = buffer_ops.create_buffer_resource(Q8, max_size=False, num_records_bytes=m * I)
        ss = buffer_ops.create_buffer_resource(S8, max_size=False, num_records_bytes=m * (I // 32))
        tok0 = l16
        ad = (tok0 * H + kk * 1536 + q16 * 16) // 4
        sd = tok0 * 48 + kk * 12
        wd = [[((col // 16 + ni + gu * 48) * 48 * 2048 + q16 * 256 + l16 * 16) // 4 + kk * 12 * 512
               for gu in range_constexpr(2)] for ni in range_constexpr(2)]
        swd = [((col // 32 + gu * 24) * 24) * 64 + q16 * 16 + l16 + kk * 6 * 64 for gu in range_constexpr(2)]
        q16_8 = q16 * 8

        sa_v4s = [Vec(buffer_ops.buffer_load(sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=g4 * 16))
                  for g4 in range_constexpr(3)]
        sb_all = [[buffer_ops.buffer_load(ws, swd[gu], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256)
                   for gu in range_constexpr(2)] for c2 in range_constexpr(6)]

        def load_step(k_idx):
            bb = [[_load8_cm(wr, wd[ni][gu], k_idx * 2048, 256, cm=sh_cm)
                   for gu in range_constexpr(2)] for ni in range_constexpr(2)]
            aa = _load8_cm(ar, ad, k_idx * 128, 16, cm=0)
            return aa, bb

        acc = [[None] * 2 for _ in range(2)]
        ring = [load_step(k) for k in range_constexpr(2)]
        for k in range_constexpr(12):
            if const_expr(k + 2 < 12):
                ring.append(load_step(k + 2))
            aa, bb = ring.pop(0)
            sb = sb_all[k // 2]
            sa = _ubfe8(sa_v4s[k // 4][k % 4], q16_8)
            for ni in range_constexpr(2):
                for gu in range_constexpr(2):
                    acc[ni][gu] = _mfma_fp8_nat(aa, bb[ni][gu], acc[ni][gu], sa, sb[gu], (k % 2) * 2 + ni, True)

        flat = [acc[ni][gu] for ni in range(2) for gu in range(2)]
        if kk != 0:
            for j in range_constexpr(4):
                llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, (((wave - 1) * 4 + j) * 64 + lane) * 16), alignment=16)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if kk == 0:
            vals = [Vec(v) for v in flat]
            for k_w in range_constexpr(1, 4):
                for j in range_constexpr(4):
                    other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (((k_w - 1) * 4 + j) * 64 + lane) * 16), alignment=16))
                    vals[j] = vals[j] + other
            _swiglu_quant_store_shared_sc1(vals, fx.Int32(0), col, l16, q16, tok0, m, qr, ss)
            fx.rocdl.s_waitcnt(vmcnt=0)
            if tx == 0:
                global_atomic_add_agent(ready_base + fx.Int64(1024) * READY_STRIDE, 1)

    # ---------- Class 1: Routed GEMM1 (inline_sort multi_block=False, SC1 -> ready[mb]) ----------
    @flyc.jit
    def run_rg1(base, tab, rb, A, AS, W13, WS13, Q, S, IDS, ready_base, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        nk, kk = wave % nw, wave // nw
        mb, nb = rb // n_nb1, rb % n_nb1
        expert, owner, count, build_tab = inline_sort_table(
            IDS, m, 4, mb, lane, tab, max_pairs=64, bm=16, multi_block=False
        )
        if owner:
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
            wd = [[(((col // 16 + ni) * 2 + gu) * 48 * 1024 + q16 * 256 + l16 * 16) // 4 + kk * kt1 * 256
                   for gu in range_constexpr(2)] for ni in range_constexpr(2)]
            swd = [((expert * 48 + col // 16 + ni) * 24) * 64 + q16 * 16 + l16 + kk * (kt1 // 2) * 64
                   for ni in range_constexpr(2)]
            q16_8 = q16 * 8

            # Overlap first W13 & S13 HBM loads with inline_sort_table's barriers
            bpre = [[buffer_ops.buffer_load(wr, wd[ni][gu], vec_width=4, dtype=fx.Int32, cache_modifier=w_cm)
                     for gu in range_constexpr(2)] for ni in range_constexpr(2)]
            spre0 = [buffer_ops.buffer_load(ws, swd[ni], vec_width=1, dtype=fx.Int32, cache_modifier=ws_cm)
                     for ni in range_constexpr(2)]
            build_tab()
            tok0 = fx.Int32(tab[l16]) & 0xFFFFFF
            ad = (tok0 * (H // 2) + kk * (kt1 * 64) + q16 * 16) // 4
            sd = tok0 * 48 + kk * kt1

            def load_sb(c2):
                if const_expr(c2 == 0):
                    return spre0
                return [buffer_ops.buffer_load(ws, swd[ni], vec_width=1, dtype=fx.Int32,
                                               soffset_bytes=c2 * 256, cache_modifier=ws_cm)
                        for ni in range_constexpr(2)]

            def load_step(k_idx):
                bb = bpre if k_idx == 0 else [
                    [buffer_ops.buffer_load(wr, wd[ni][gu], vec_width=4, dtype=fx.Int32,
                                            soffset_bytes=k_idx * 1024, cache_modifier=w_cm)
                     for gu in range_constexpr(2)] for ni in range_constexpr(2)
                ]
                aa = buffer_ops.buffer_load(ar, ad, vec_width=4, dtype=fx.Int32, soffset_bytes=k_idx * 64)
                return aa, bb

            sa_v4 = Vec(buffer_ops.buffer_load(sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=0))
            sb_cur = load_sb(0)
            sb_nxt = load_sb(1)
            acc = [[None] * 2 for _ in range(2)]
            ring = [load_step(k) for k in range_constexpr(pf1)]
            for k in range_constexpr(kt1):
                if const_expr(k > 0 and k % 2 == 0):
                    sb_cur = sb_nxt
                    if const_expr((k // 2) + 1 < kt1 // 2):
                        sb_nxt = load_sb((k // 2) + 1)
                if const_expr(k + pf1 < kt1):
                    ring.append(load_step(k + pf1))
                aa, bb = ring.pop(0)
                sa = _ubfe8(sa_v4[k % 4], q16_8)
                if const_expr(k % 4 == 3 and k + 1 < kt1):
                    sa_v4 = Vec(buffer_ops.buffer_load(sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=((k + 1) // 4) * 16))
                for ni in range_constexpr(2):
                    for gu in range_constexpr(2):
                        acc[ni][gu] = _mfma_fp4_nat(aa, bb[ni][gu], acc[ni][gu], sa, sb_cur[ni], (k % 2) * 2 + gu, True)

            flat = [acc[ni][gu] for ni in range(2) for gu in range(2)]
            if const_expr(kw > 1):
                if kk != 0:
                    slot_w = (kk - 1) * nw + nk
                    for j in range_constexpr(4):
                        llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((slot_w * 4 + j) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
            if kk == 0:
                vals = [Vec(v) for v in flat]
                for k_w in range_constexpr(1, kw):
                    slot_r = (k_w - 1) * nw + nk
                    for j in range_constexpr(4):
                        other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((slot_r * 4 + j) * 64 + lane) * 16), alignment=16))
                        vals[j] = vals[j] + other
                _swiglu_quant_store_routed_sc1(vals, mb * 16, col, l16, q16, tok0, m, qr, ss)
                fx.rocdl.s_waitcnt(vmcnt=0)
            if const_expr(nw > 1):
                fx.gpu.barrier()
            if tx == 0:
                global_atomic_add_agent(ready_base + fx.Int64(mb) * READY_STRIDE, 1)

    # ---------- Class 2: Shared GEMM2 (sh_bm=16, 24 WGs, pre-wait W2, 1-barrier D4) ----------
    @flyc.jit
    def run_sh_g2(base, nb, Q8, S8, W2_8, WS2_8, OUT8, ready_base, m):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        sh_addr = ready_base + fx.Int64(1024) * READY_STRIDE
        got0 = poll_ready(sh_addr)
        ar = buffer_ops.create_buffer_resource(Q8, max_size=False, num_records_bytes=m * I)
        sr = buffer_ops.create_buffer_resource(S8, max_size=False, num_records_bytes=m * (I // 32))
        wr = buffer_ops.create_buffer_resource(W2_8, max_size=False, num_records_bytes=H * I)
        sw = buffer_ops.create_buffer_resource(WS2_8, max_size=False, num_records_bytes=H * (I // 32))
        out = buffer_ops.create_buffer_resource(OUT8, max_size=False, num_records_bytes=m * H * 2)
        ad = (l16 * I + q16 * 16) // 4
        sd = l16 * 6
        wd = [((nb * 16 + wave * 4 + j) * 6 * 2048 + q16 * 256 + l16 * 16) // 4 for j in range_constexpr(4)]
        swd_u = [((nb * 8 + wave * 2 + jp) * 3) * 64 + q16 * 16 + l16 for jp in range_constexpr(2)]
        q16_8 = q16 * 8

        sb_all = [[buffer_ops.buffer_load(sw, swd_u[jp], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256)
                   for jp in range_constexpr(2)] for c2 in range_constexpr(3)]
        bb_ring = [[_load8_cm(wr, wd[j], k * 2048, 256, sh_cm) for j in range_constexpr(4)]
                   for k in range_constexpr(2)]
        wait_ready_from(sh_addr, 24, 24, got0)
        sa_v4 = Vec(buffer_ops.buffer_load(sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=0))
        sa_v2 = Vec(buffer_ops.buffer_load(sr, sd, vec_width=2, dtype=fx.Int32, soffset_bytes=16))
        sa_words = [sa_v4[0], sa_v4[1], sa_v4[2], sa_v4[3], sa_v2[0], sa_v2[1]]
        aa_ring = [_load8_cm(ar, ad, k * 128, 16, 0) for k in range_constexpr(2)]
        acc = [None] * 4
        for k in range_constexpr(6):
            if const_expr(k + 2 < 6):
                bb_ring.append([_load8_cm(wr, wd[j], (k + 2) * 2048, 256, sh_cm) for j in range_constexpr(4)])
                aa_ring.append(_load8_cm(ar, ad, (k + 2) * 128, 16, 0))
            bb = bb_ring.pop(0)
            aa = aa_ring.pop(0)
            sb_cur = sb_all[k // 2]
            sa_m = _ubfe8(sa_words[k], q16_8)
            for j in range_constexpr(4):
                acc[j] = _mfma_fp8_nat(aa, bb[j], acc[j], sa_m, sb_cur[j // 2], (k % 2) * 2 + j % 2, False)

        for j in range_constexpr(4):
            _d4_pack_and_store_lds(base, acc[j], None, 0, wave, j, l16, q16, False)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        row, t16 = tx // 16, tx % 16
        swz_r = ((row >> 1) & 3) * 8
        for c in range_constexpr(2):
            col_dw = t16 * 4 + c * 64
            col_sw = col_dw ^ swz_r
            pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, (row * 128 + col_sw) * 4), alignment=16))
            buffer_ops.buffer_store(pk4, out, (row * H + nb * 256 + t16 * 8 + c * 128) // 2, mask=row < m, cache_modifier=out_cm)

    # ---------- Class 3: Routed GEMM2 (inline_sort multi_block=False, pre-wait W2/S2/WT, 1-barrier D4) ----------
    @flyc.jit
    def run_rg2(base, tab, rb, Q, S, W2, WS2, OUT, IDS, WT, ready_base, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb, nb = rb // n_nb2, rb % n_nb2
        ready_addr = ready_base + fx.Int64(mb) * READY_STRIDE
        expert, owner, count, build_tab = inline_sort_table(
            IDS, m, 4, mb, lane, tab, max_pairs=64, bm=16, multi_block=False
        )
        if owner:
            got0 = poll_ready(ready_addr)
            ar = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * (I // 2))
            sr = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
            wr = buffer_ops.create_buffer_resource(
                W2, max_size=False, num_records_bytes=H * I // 2,
                base_byte_offset=fx.Int64(expert) * (H * I // 2),
            )
            sw = buffer_ops.create_buffer_resource(WS2, max_size=False, num_records_bytes=E * H * (I // 32))
            out = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * 4 * H * 2)
            ad = ((mb * 16 + l16) * (I // 2) + q16 * 16) // 4
            sd = (mb * 16 + l16) * 6
            wd = [((nb * (tn2 // 16) + wave * ni2 + j) * 6 * 1024 + q16 * 256 + l16 * 16) // 4 for j in range_constexpr(ni2)]
            swd_u = [((expert * 192 + nb * (tn2 // 32) + wave * (ni2 // 2) + jp) * 3) * 64 + q16 * 16 + l16
                     for jp in range_constexpr(ni2 // 2)]
            q16_8 = q16 * 8

            # Pre-wait streaming of W2 & S2 before build_tab + wait_ready_from (0 touches to Q/S!)
            sb_all = [[buffer_ops.buffer_load(sw, swd_u[jp], vec_width=1, dtype=fx.Int32,
                                              soffset_bytes=c2 * 256, cache_modifier=ws_cm)
                       for jp in range_constexpr(ni2 // 2)] for c2 in range_constexpr(3)]
            bb_ring = [[buffer_ops.buffer_load(wr, wd[j], vec_width=4, dtype=fx.Int32,
                                               soffset_bytes=k * 1024, cache_modifier=w_cm)
                        for j in range_constexpr(ni2)] for k in range_constexpr(pf2)]
            build_tab()
            w_rows = []
            for ii in range_constexpr(4):
                p_row = fx.Int32(tab[q16 * 4 + ii])
                tk_r, sl_r = p_row & 0xFFFFFF, p_row.shrui(fx.Int32(24))
                pair_r = (tk_r < m).select(tk_r * 4 + sl_r, fx.Int32(0))
                w_rows.append(fx.Float32(WT[pair_r]))

            wait_ready_from(ready_addr, n_nb1, n_nb2, got0)
            sa_v4 = Vec(buffer_ops.buffer_load(sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=0))
            sa_v2 = Vec(buffer_ops.buffer_load(sr, sd, vec_width=2, dtype=fx.Int32, soffset_bytes=16))
            sa_words = [sa_v4[0], sa_v4[1], sa_v4[2], sa_v4[3], sa_v2[0], sa_v2[1]]
            aa_ring = [buffer_ops.buffer_load(ar, ad, vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64)
                       for k in range_constexpr(pf2)]
            acc = [None] * ni2
            for k in range_constexpr(6):
                if const_expr(k + pf2 < 6):
                    bb_ring.append([buffer_ops.buffer_load(wr, wd[j], vec_width=4, dtype=fx.Int32,
                                                           soffset_bytes=(k + pf2) * 1024, cache_modifier=w_cm)
                                    for j in range_constexpr(ni2)])
                    aa_ring.append(buffer_ops.buffer_load(ar, ad, vec_width=4, dtype=fx.Int32,
                                                          soffset_bytes=(k + pf2) * 64))
                bb = bb_ring.pop(0)
                aa = aa_ring.pop(0)
                sb_cur = sb_all[k // 2]
                sa_m = _ubfe8(sa_words[k], q16_8)
                for j in range_constexpr(ni2):
                    acc[j] = _mfma_fp4_nat(aa, bb[j], acc[j], sa_m, sb_cur[j // 2], (k % 2) * 2 + j % 2, False)

            if const_expr(tn2 == 256):
                for j in range_constexpr(4):
                    _d4_pack_and_store_lds(base, acc[j], w_rows, 0, wave, j, l16, q16, True)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                row, t16 = tx // 16, tx % 16
                swz_r = ((row >> 1) & 3) * 8
                packed = fx.Int32(tab[row])
                token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                dst_base = (token * 4 + slot) * H + nb * 256
                for c in range_constexpr(2):
                    col_dw = t16 * 4 + c * 64
                    col_sw = col_dw ^ swz_r
                    pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, (row * 128 + col_sw) * 4), alignment=16))
                    buffer_ops.buffer_store(pk4, out, (dst_base + t16 * 8 + c * 128) // 2, mask=token < m, cache_modifier=out_cm)
            else:
                # tn2 == 512: two 256-col halves reusing the exact 8 KiB D4 swizzled LDS layout (still 2 halves = 16 KiB flat!)
                from sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.add_rmsnorm.common import pk_bf16, swap_xor1
                odd = (l16 & 1) == 1
                r_even = q16 * 4 + (l16 & 1) * 2
                swz = ((r_even >> 1) & 3) * 8
                for j in range_constexpr(8):
                    v = Vec(acc[j])
                    x = [fx.Float32(v[ii]) * w_rows[ii] for ii in range_constexpr(4)]
                    s0 = odd.select(x[0], x[2]).bitcast(fx.Int32)
                    s1 = odd.select(x[1], x[3]).bitcast(fx.Int32)
                    r0_i, r1_i = swap_xor1([s0, s1])
                    r0_f, r1_f = r0_i.bitcast(fx.Float32), r1_i.bitcast(fx.Float32)
                    pk0 = pk_bf16(odd.select(r0_f, x[0]), odd.select(x[2], r0_f))
                    pk1 = pk_bf16(odd.select(r1_f, x[1]), odd.select(x[3], r1_f))
                    col_dw = (wave * 64 + j * 8 + (l16 >> 1)) ^ swz
                    llvm.StoreOp(_raw(pk0), _lds_ptr(base, (r_even * 256 + col_dw) * 4), alignment=4)
                    llvm.StoreOp(_raw(pk1), _lds_ptr(base, ((r_even + 1) * 256 + col_dw) * 4), alignment=4)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                row, t16 = tx // 16, tx % 16
                swz_r = ((row >> 1) & 3) * 8
                packed = fx.Int32(tab[row])
                token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                dst_base = (token * 4 + slot) * H + nb * 512
                for c in range_constexpr(4):
                    col_dw = t16 * 4 + c * 64
                    col_sw = col_dw ^ swz_r
                    pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, (row * 256 + col_sw) * 4), alignment=16))
                    buffer_ops.buffer_store(pk4, out, (dst_base + t16 * 8 + c * 128) // 2, mask=token < m, cache_modifier=out_cm)

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        A: fx.Tensor, AS: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor,
        W2: fx.Tensor, WS2: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
        OUT: fx.Tensor, IDS: fx.Int64, WT: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W13_8: fx.Tensor, WS13_8: fx.Tensor,
        W2_8: fx.Tensor, WS2_8: fx.Tensor, Q8: fx.Tensor, S8: fx.Tensor,
        OUT8: fx.Tensor, READY: fx.Int64,
        m: fx.Int32, rows: fx.Int32, nr1: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        c1_end = fx.Int32(24) + nr1
        c2_end = c1_end + fx.Int32(24)
        if bid < fx.Int32(24):
            run_sh_g1(base, bid, A8, AS8, W13_8, WS13_8, Q8, S8, READY, m)
        else:
            if bid < c1_end:
                run_rg1(base, smem.tab.ptr, bid - fx.Int32(24), A, AS, W13, WS13, Q, S, IDS, READY, m, rows)
            else:
                if bid < c2_end:
                    run_sh_g2(base, bid - c1_end, Q8, S8, W2_8, WS2_8, OUT8, READY, m)
                else:
                    run_rg2(base, smem.tab.ptr, bid - c2_end, Q, S, W2, WS2, OUT, IDS, WT, READY, m, rows)

    @flyc.jit
    def launch(
        A: fx.Tensor, AS: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor,
        W2: fx.Tensor, WS2: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
        OUT: fx.Tensor, IDS: fx.Int64, WT: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W13_8: fx.Tensor, WS13_8: fx.Tensor,
        W2_8: fx.Tensor, WS2_8: fx.Tensor, Q8: fx.Tensor, S8: fx.Tensor,
        OUT8: fx.Tensor, READY: fx.Int64,
        m: fx.Int32, rows: fx.Int32, nr1: fx.Int32, nr2: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            A, AS, W13, WS13, W2, WS2, Q, S, OUT, IDS, WT,
            A8, AS8, W13_8, WS13_8, W2_8, WS2_8, Q8, S8, OUT8, READY,
            m, rows, nr1,
        ).launch(grid=(fx.Int32(48) + nr1 + nr2, 1, 1), block=(256, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


@torch.no_grad()
def a4w4_experts_inline_fused(
    xq, xs, w13, w2, scales, topk_ids, wt, q8, s8, sw, *,
    rows, q, s, out, hq, hs, sh_out, stream,
    kw: int = 2, tn2: int = 256, pf1: int = 3, pf2: int = 2, w_cm: int = 0, ws_cm: int = 0, sh_cm: int = 0,
):
    n = xq.shape[0]
    assert 0 < n <= 16
    n_pairs = n * 4
    n_nb1 = I // (32 * (4 // kw))
    n_nb2 = H // tn2
    nr1 = n_pairs * n_nb1
    nr2 = n_pairs * n_nb2
    ready = _fused_ready_counters(xq.device)
    exe = compile_fused_inline(kw=kw, tn2=tn2, pf1=pf1, pf2=pf2, w_cm=w_cm, ws_cm=ws_cm, sh_cm=sh_cm)
    _run_compiled(
        exe,
        xq.view(-1), xs.view(torch.uint8).view(-1),
        w13.view(-1), scales.w13.view(-1),
        w2.view(-1), scales.w2.view(-1),
        q.view(-1), s.view(-1), out.view(-1),
        topk_ids.data_ptr(), wt.view(-1),
        q8.view(-1), s8.view(-1),
        sw.w13.view(-1), sw.s13.view(-1),
        sw.w2.view(-1), sw.s2.view(-1),
        hq.view(-1), hs.view(-1), sh_out.view(-1),
        ready.data_ptr(), n, rows, nr1, nr2, stream,
    )
    return out, sh_out
