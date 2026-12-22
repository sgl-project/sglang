# SPDX-License-Identifier: Apache-2.0
"""Mega-Stack V16.2: 1-Launch 4-Class Fused MoE (Shared nb-major L2 + Routed G8/D4 BM16/BM32 dyn_skip).

Classes in grid order (all multiples of 24 -> exact 8-XCD alignment):
  Class 0 [0, nsh1):                         Shared GEMM1 (MXFP8 sh_bm=32, nb-major XCD L2 reuse, SC1 stores)
  Class 1 [nsh1, nsh1+nr1):                  Routed GEMM1 (MXFP4 bm=16/32 dyn_skip, XCD-balanced mb, SC1 stores)
  Class 2 [nsh1+nr1, nsh1+nr1+nsh2):         Shared GEMM2 (MXFP8 sh_bm=32, nb-major XCD L2 reuse, pre-wait W2)
  Class 3 [nsh1+nr1+nsh2, ...):              Routed GEMM2 (MXFP4 bm=16/32 dyn_skip, pre-wait W2/S2/WT, 1-barrier D4)

Synchronization:
  - Per-m-block agent-scope ready counters (256 B stride, 24 producers == 24 consumers, self-resetting to 0):
    * Routed block `mb` (< 1024):   ready_base + mb * 256
    * Shared block `sh_mb` (< 1024): ready_base + (1024 + sh_mb) * 256
  - Padded routed grid `B_pad = ((rows // bm + 7) // 8) * 8` guarantees every active `(mb, nb)` on every XCD
    is dispatched in both Class 1 and Class 3 (0 dropped blocks, 0 deadlocks).
  - Pure native gfx950 `fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4` across all 4 classes (0 inline asm `_hold`
    `s_nop`s, 0 AGPRs, 24 KiB unified LDS).
"""
import functools
import os
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.add_rmsnorm.common import PRELOAD_HINTS, pk_bf16, swap_xor1
from sgl_amd_mono.ops.common.warm_up import launcher
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .a16w4_utils import READY_STRIDE, SC1, global_atomic_add_agent, poll_ready, wait_ready_from
from .common.launch import _run_compiled
from .gemm1_a4w4_small import E, H, I, _fp4, _lds_ptr, _raw, _swiglu
from .shared_quant import _e8m0_fp8, _fp8

_FUSED_READY: dict = {}


def _fused_ready_counters(device) -> torch.Tensor:
    dev = torch.device(device)
    key = torch.cuda.current_device() if dev.index is None else dev.index
    buf = _FUSED_READY.get(key)
    if buf is None:
        # 2048 blocks x 256 B = 512 KiB (slots 0..1023 routed, 1024..2047 shared)
        buf = _FUSED_READY[key] = torch.zeros((2048, READY_STRIDE // 4), dtype=torch.int32, device=dev)
    return buf


def _ubfe8(word, shift_bits):
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.ubfe.i32",
            [_raw(fx.Int32(word)), _raw(fx.Int32(shift_bits)), _raw(fx.Int32(8))],
            [],
            [],
        )
    )


def _load8_cm(rsrc, off, soff, plane=16, cm=0):
    lo = Vec(buffer_ops.buffer_load(rsrc, off, vec_width=4, dtype=fx.Int32, soffset_bytes=soff, cache_modifier=cm))
    hi = Vec(buffer_ops.buffer_load(rsrc, off + plane, vec_width=4, dtype=fx.Int32, soffset_bytes=soff, cache_modifier=cm))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


def _mfma_fp4_nat(a, b, acc, sa, sb, b_byte, transpose: bool):
    va, vb = Vec(a), Vec(b)
    z = fx.Int32(0)
    a8 = Vec.from_elements([va[0], va[1], va[2], va[3], z, z, z, z], fx.Int32)
    b8 = Vec.from_elements([vb[0], vb[1], vb[2], vb[3], z, z, z, z], fx.Int32)
    c = Vec.filled(4, 0.0, fx.Float32) if acc is None else acc
    if transpose:
        args = [fx.as_ir_value(b8), fx.as_ir_value(a8), fx.as_ir_value(c), 4, 4, b_byte, fx.as_ir_value(sb), 0, fx.as_ir_value(sa)]
    else:
        args = [fx.as_ir_value(a8), fx.as_ir_value(b8), fx.as_ir_value(c), 4, 4, 0, fx.as_ir_value(sa), b_byte, fx.as_ir_value(sb)]
    return Vec(fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(T.vec(4, T.f32), args))


def _mfma_fp8_nat(a, b, acc, sa, sb, b_byte, transpose: bool):
    c = Vec.filled(4, 0.0, fx.Float32) if acc is None else acc
    if transpose:
        args = [fx.as_ir_value(b), fx.as_ir_value(a), fx.as_ir_value(c), 0, 0, b_byte, fx.as_ir_value(sb), 0, fx.as_ir_value(sa)]
    else:
        args = [fx.as_ir_value(a), fx.as_ir_value(b), fx.as_ir_value(c), 0, 0, 0, fx.as_ir_value(sa), b_byte, fx.as_ir_value(sb)]
    return Vec(fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(T.vec(4, T.f32), args))


def _swiglu_quant_store_shared_sc1(vals, row0, col, l16, q16, tok0, m, qr, ss):
    y = [
        [_swiglu(fx.Float32(vals[ni * 2][v]), fx.Float32(vals[ni * 2 + 1][v])) for v in range_constexpr(4)]
        for ni in range_constexpr(2)
    ]
    amax = fx.math.absf(y[0][0])
    for ni in range_constexpr(2):
        for v in range_constexpr(4):
            z = fx.math.absf(y[ni][v])
            amax = (amax > z).select(amax, z)
    for sh in range_constexpr(2):
        z = amax.shuffle_xor(16 << sh, 64)
        amax = (amax > z).select(amax, z)
    e = _e8m0_fp8(amax)
    scale = (e << 23).bitcast(fx.Float32)
    row = row0 + l16
    for ni in range_constexpr(2):
        pk = _fp8(fx.Int32(0), y[ni][0], y[ni][1], scale, False)
        pk = _fp8(pk, y[ni][2], y[ni][3], scale, True)
        off = row * I + col + ni * 16 + q16 * 4
        buffer_ops.buffer_store(pk, qr, off // 4, mask=tok0 < m, cache_modifier=SC1)
    buffer_ops.buffer_store(
        e.to(fx.Int8), ss, row * (I // 32) + col // 32,
        offset_is_bytes=True, mask=(tok0 < m) & (q16 == 0), cache_modifier=SC1,
    )


def _swiglu_quant_store_routed_sc1(vals, row0, col, l16, q16, tok0, m, qr, ss):
    y = [
        [_swiglu(fx.Float32(vals[ni * 2][v]), fx.Float32(vals[ni * 2 + 1][v])) for v in range_constexpr(4)]
        for ni in range_constexpr(2)
    ]
    amax = fx.math.absf(y[0][0])
    for ni in range_constexpr(2):
        for v in range_constexpr(4):
            z = fx.math.absf(y[ni][v])
            amax = (amax > z).select(amax, z)
    for sh in range_constexpr(2):
        z = amax.shuffle_xor(16 << sh, 64)
        amax = (amax > z).select(amax, z)
    e = (amax.bitcast(fx.Int32) - fx.Int32(0xE00000)) >> 23
    e = (e > 1).select(e, fx.Int32(1))
    scale = (e << 23).bitcast(fx.Float32)
    row = row0 + l16
    for ni in range_constexpr(2):
        pk = _fp4(fx.Int32(0), y[ni][0], y[ni][1], scale, 0)
        pk = _fp4(pk, y[ni][2], y[ni][3], scale, 1)
        off = row * (I // 2) + col // 2 + ni * 8 + q16 * 2
        buffer_ops.buffer_store(pk.to(fx.Int16), qr, off, offset_is_bytes=True, mask=tok0 < m, cache_modifier=SC1)
    buffer_ops.buffer_store(
        e.to(fx.Int8), ss, row * (I // 32) + col // 32,
        offset_is_bytes=True, mask=(tok0 < m) & (q16 == 0), cache_modifier=SC1,
    )


def _d4_pack_and_store_lds(base, flat_vec, w_rows, row_base_mi, wave, j, l16, q16, has_weight: bool):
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
    col_dw = (wave * 32 + j * 8 + (l16 >> 1)) ^ swz
    off0 = ((row_base_mi + r_even) * 128 + col_dw) * 4
    off1 = ((row_base_mi + r_even + 1) * 128 + col_dw) * 4
    llvm.StoreOp(_raw(pk0), _lds_ptr(base, off0), alignment=4)
    llvm.StoreOp(_raw(pk1), _lds_ptr(base, off1), alignment=4)


@functools.cache
@launcher
def compile_fused_bm32(
    *,
    bm: int = 32,
    sh_bm: int = 32,
    pf1_r1: int = 3,
    pf1_r2: int = 2,
    pf2_r1: int = 2,
    pf2_r2: int = 2,
    w_cm: int = 2,
    ws_cm: int = 2,
    sh_cm: int = 0,
    inc_bb: bool = True,
    pair_mb: bool = True,
    compact_pair: bool = True,
    pf2_pair: bool = True,
    lds48: bool = True,
    out_cm: int = 1,
    dyn_skip: bool = True,
    nb_outer: bool = False,
    wcm_mode: str = "fixed",
):
    assert bm in (16, 32) and sh_bm == 32
    use_cp = bool(compact_pair and pair_mb and dyn_skip and bm == 32 and wcm_mode == "fixed")
    use_lds48 = bool(lds48 and pair_mb and bm == 32)
    ds_tag = "_ds" if (dyn_skip and bm == 32) else ""
    nb_tag = "_nbo" if nb_outer else ""
    wm_tag = f"_{wcm_mode}" if wcm_mode != "fixed" else ""
    ib_tag = "_ib" if inc_bb else ""
    pm_tag = ("_cpm" if use_cp else "_pm") if (pair_mb and bm == 32) else ""
    pf_tag = "_pf2" if (pf2_pair and pair_mb and bm == 32) else ""
    l_tag = "_l48" if use_lds48 else ""
    name = f"m31_moe_fused_bm{bm}_sh{sh_bm}{ds_tag}{nb_tag}{wm_tag}{ib_tag}{pm_tag}{pf_tag}{l_tag}_p{pf1_r1}{pf1_r2}{pf2_r1}{pf2_r2}_w{w_cm}_ws{ws_cm}_sh{sh_cm}_o{out_cm}_v186"
    lds_bytes = 49152 if use_lds48 else 24576  # 3*48=144 <= 160 KiB MI350X LDS/CU (0 occ loss at Occ=3)

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    # ---------- Class 0: Shared GEMM1 (sh_bm=32, nb-major per-XCD L2 reuse, SC1) ----------
    @flyc.jit
    def run_sh_g1(base, bid, A8, AS8, W13_8, WS13_8, Q8, S8, ready_base, m, n_sh_mb):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        xcd = bid % 8
        pos = bid // 8
        nb_local = pos // n_sh_mb
        sh_mb = pos % n_sh_mb
        nb = xcd * 3 + nb_local
        col = nb * 32
        ar = buffer_ops.create_buffer_resource(A8, max_size=False, num_records_bytes=m * H)
        sr = buffer_ops.create_buffer_resource(AS8, max_size=False, num_records_bytes=m * (H // 32))
        wr = buffer_ops.create_buffer_resource(W13_8, max_size=False, num_records_bytes=2 * I * H)
        ws = buffer_ops.create_buffer_resource(WS13_8, max_size=False, num_records_bytes=I * (H // 16))
        qr = buffer_ops.create_buffer_resource(Q8, max_size=False, num_records_bytes=m * I)
        ss = buffer_ops.create_buffer_resource(S8, max_size=False, num_records_bytes=m * (I // 32))
        tok = [sh_mb * 32 + mi * 16 + l16 for mi in range_constexpr(2)]
        ad = [(tok[mi] * H + kk * 1536 + q16 * 16) // 4 for mi in range_constexpr(2)]
        sd = [tok[mi] * 48 + kk * 12 for mi in range_constexpr(2)]
        wd = [[((col // 16 + ni + gu * 48) * 48 * 2048 + q16 * 256 + l16 * 16) // 4 + kk * 12 * 512
               for gu in range_constexpr(2)] for ni in range_constexpr(2)]
        swd = [((col // 32 + gu * 24) * 24) * 64 + q16 * 16 + l16 + kk * 6 * 64 for gu in range_constexpr(2)]
        q16_8 = q16 * 8

        def load_bb(k_idx):
            return [[_load8_cm(wr, wd[ni][gu], k_idx * 2048, 256, cm=sh_cm) for gu in range_constexpr(2)] for ni in range_constexpr(2)]

        def load_sb(c2):
            return [buffer_ops.buffer_load(ws, swd[gu], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256) for gu in range_constexpr(2)]

        acc = [[[None] * 2 for _ in range(2)] for _ in range(2)]
        bb_cur = load_bb(0)
        aa_next0 = _load8_cm(ar, ad[0], 0, 16, cm=0)
        sb_cur, sb_nxt = load_sb(0), load_sb(1)
        sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0)) for mi in range_constexpr(2)]
        for k in range_constexpr(12):
            if const_expr(not inc_bb):
                bb = bb_cur
                if const_expr(k + 1 < 12):
                    bb_cur = load_bb(k + 1)
            if const_expr(k > 0 and k % 2 == 0):
                sb_cur = sb_nxt
                if const_expr((k // 2) + 1 < 6):
                    sb_nxt = load_sb((k // 2) + 1)
            sb = sb_cur
            aa_cur = aa_next0
            for mi in range_constexpr(2):
                if const_expr(mi == 0):
                    aa_step = _load8_cm(ar, ad[1], k * 128, 16, cm=0)
                elif const_expr(k + 1 < 12):
                    aa_next0 = _load8_cm(ar, ad[0], (k + 1) * 128, 16, cm=0)
                sa = _ubfe8(sa_v4[mi][k % 4], q16_8)
                if const_expr(k % 4 == 3 and k + 1 < 12):
                    sa_v4[mi] = Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=((k + 1) // 4) * 16))
                for ni in range_constexpr(2):
                    for gu in range_constexpr(2):
                        b_op = bb_cur[ni][gu] if const_expr(inc_bb) else bb[ni][gu]
                        acc[mi][ni][gu] = _mfma_fp8_nat(aa_cur, b_op, acc[mi][ni][gu], sa, sb[gu], (k % 2) * 2 + ni, True)
                        if const_expr(inc_bb and mi == 1 and k + 1 < 12):
                            bb_cur[ni][gu] = _load8_cm(wr, wd[ni][gu], (k + 1) * 2048, 256, cm=sh_cm)
                if const_expr(mi == 0):
                    aa_cur = aa_step

        flat = [acc[mi][ni][gu] for mi in range(2) for ni in range(2) for gu in range(2)]
        if kk != 0:
            s0 = kk - 1
            for j in range_constexpr(4):
                llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((s0 * 4 + j) * 64 + lane) * 16), alignment=16)
        if kk != 1:
            s1 = 3 + (kk < 1).select(kk, kk - 1)
            for j in range_constexpr(4):
                llvm.StoreOp(_raw(flat[4 + j]), _lds_ptr(base, ((s1 * 4 + j) * 64 + lane) * 16), alignment=16)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if kk == 0:
            vals = [Vec(flat[j]) for j in range_constexpr(4)]
            for k_w in range_constexpr(1, 4):
                for j in range_constexpr(4):
                    other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (((k_w - 1) * 4 + j) * 64 + lane) * 16), alignment=16))
                    vals[j] = vals[j] + other
            _swiglu_quant_store_shared_sc1(vals, sh_mb * 32, col, l16, q16, tok[0], m, qr, ss)
        if kk == 1:
            vals = []
            for j in range_constexpr(4):
                t0 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((3 * 4 + j) * 64 + lane) * 16), alignment=16))
                t1 = Vec(flat[4 + j])
                t2 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((4 * 4 + j) * 64 + lane) * 16), alignment=16))
                t3 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((5 * 4 + j) * 64 + lane) * 16), alignment=16))
                vals.append(((t0 + t1) + t2) + t3)
            _swiglu_quant_store_shared_sc1(vals, sh_mb * 32 + 16, col, l16, q16, tok[1], m, qr, ss)
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        if tx == 0:
            global_atomic_add_agent(ready_base + fx.Int64(1024 + sh_mb) * READY_STRIDE, 1)

    # ---------- Class 1: Routed GEMM1 (mr=1 and mr=2, SC1 stores + signal) ----------
    def _make_routed_g1(active_mr: int, pf: int, wcm: int = w_cm):
        @flyc.jit
        def run_rg1(base, mb, nb, expert_in, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows):
            tx = fx.thread_idx.x
            lane, wave = tx % 64, tx // 64
            l16, q16 = lane % 16, lane // 16
            kk = wave
            expert = expert_in if const_expr(use_cp) else fx.Int32(EIDS[mb])
            col = nb * 32
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * (H // 2))
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
            wr = buffer_ops.create_buffer_resource(
                W13, max_size=False, num_records_bytes=I * H,
                base_byte_offset=fx.Int64(expert) * (I * H),
            )
            ws = buffer_ops.create_buffer_resource(WS13, max_size=False, num_records_bytes=E * I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * (I // 2))
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
            tok = [fx.Int32(IDS[mb * bm + mi * 16 + l16]) & 0xFFFFFF for mi in range_constexpr(active_mr)]
            ad = [(tok[mi] * (H // 2) + kk * 768 + q16 * 16) // 4 for mi in range_constexpr(active_mr)]
            sd = [tok[mi] * 48 + kk * 12 for mi in range_constexpr(active_mr)]
            wd = [[(((col // 16 + ni) * 2 + gu) * 48 * 1024 + q16 * 256 + l16 * 16) // 4 + kk * 12 * 256
                   for gu in range_constexpr(2)] for ni in range_constexpr(2)]
            swd = [((expert * 48 + col // 16 + ni) * 24) * 64 + q16 * 16 + l16 + kk * 6 * 64 for ni in range_constexpr(2)]
            q16_8 = q16 * 8

            def load_step(k_idx):
                bb = [[buffer_ops.buffer_load(wr, wd[ni][gu], vec_width=4, dtype=fx.Int32, soffset_bytes=k_idx * 1024, cache_modifier=wcm)
                       for gu in range_constexpr(2)] for ni in range_constexpr(2)]
                aa = [buffer_ops.buffer_load(ar, ad[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=k_idx * 64)
                      for mi in range_constexpr(active_mr)]
                return aa, bb

            def load_sb(c2):
                return [buffer_ops.buffer_load(ws, swd[ni], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256, cache_modifier=ws_cm)
                        for ni in range_constexpr(2)]

            acc = [[[None] * 2 for _ in range(2)] for _ in range(active_mr)]
            if const_expr(active_mr == 1):
                sa_v4s = [Vec(buffer_ops.buffer_load(sr, sd[0], vec_width=4, dtype=fx.Int32, soffset_bytes=g4 * 16))
                          for g4 in range_constexpr(3)]
                sb_all = [load_sb(c2) for c2 in range_constexpr(6)]
                ring = [load_step(k) for k in range_constexpr(pf)]
                for k in range_constexpr(12):
                    if const_expr(k + pf < 12):
                        ring.append(load_step(k + pf))
                    aa, bb = ring.pop(0)
                    sb = sb_all[k // 2]
                    sa = _ubfe8(sa_v4s[k // 4][k % 4], q16_8)
                    for ni in range_constexpr(2):
                        for gu in range_constexpr(2):
                            acc[0][ni][gu] = _mfma_fp4_nat(aa[0], bb[ni][gu], acc[0][ni][gu], sa, sb[ni], (k % 2) * 2 + gu, True)
                flat = [acc[0][ni][gu] for ni in range(2) for gu in range(2)]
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
                    _swiglu_quant_store_routed_sc1(vals, mb * bm, col, l16, q16, tok[0], m, qr, ss)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    if tx == 0:
                        global_atomic_add_agent(ready_base + fx.Int64(mb) * READY_STRIDE, 1)
            else:
                sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0))
                         for mi in range_constexpr(2)]
                sb_cur, sb_nxt = load_sb(0), load_sb(1)
                ring = [load_step(k) for k in range_constexpr(pf)]
                for k in range_constexpr(12):
                    if const_expr(k > 0 and k % 2 == 0):
                        sb_cur = sb_nxt
                        if const_expr((k // 2) + 1 < 6):
                            sb_nxt = load_sb((k // 2) + 1)
                    if const_expr(k + pf < 12):
                        ring.append(load_step(k + pf))
                    aa, bb = ring.pop(0)
                    sb = sb_cur
                    for mi in range_constexpr(2):
                        sa = _ubfe8(sa_v4[mi][k % 4], q16_8)
                        if const_expr(k % 4 == 3 and k + 1 < 12):
                            sa_v4[mi] = Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=((k + 1) // 4) * 16))
                        for ni in range_constexpr(2):
                            for gu in range_constexpr(2):
                                acc[mi][ni][gu] = _mfma_fp4_nat(aa[mi], bb[ni][gu], acc[mi][ni][gu], sa, sb[ni], (k % 2) * 2 + gu, True)
                flat = [acc[mi][ni][gu] for mi in range(2) for ni in range(2) for gu in range(2)]
                if kk != 0:
                    s0 = kk - 1
                    for j in range_constexpr(4):
                        llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((s0 * 4 + j) * 64 + lane) * 16), alignment=16)
                if kk != 1:
                    s1 = 3 + (kk < 1).select(kk, kk - 1)
                    for j in range_constexpr(4):
                        llvm.StoreOp(_raw(flat[4 + j]), _lds_ptr(base, ((s1 * 4 + j) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                if kk == 0:
                    vals = [Vec(flat[j]) for j in range_constexpr(4)]
                    for k_w in range_constexpr(1, 4):
                        for j in range_constexpr(4):
                            other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (((k_w - 1) * 4 + j) * 64 + lane) * 16), alignment=16))
                            vals[j] = vals[j] + other
                    _swiglu_quant_store_routed_sc1(vals, mb * bm, col, l16, q16, tok[0], m, qr, ss)
                if kk == 1:
                    vals = []
                    for j in range_constexpr(4):
                        t0 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((3 * 4 + j) * 64 + lane) * 16), alignment=16))
                        t1 = Vec(flat[4 + j])
                        t2 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((4 * 4 + j) * 64 + lane) * 16), alignment=16))
                        t3 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((5 * 4 + j) * 64 + lane) * 16), alignment=16))
                        vals.append(((t0 + t1) + t2) + t3)
                    _swiglu_quant_store_routed_sc1(vals, mb * bm + 16, col, l16, q16, tok[1], m, qr, ss)
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.gpu.barrier()
                if tx == 0:
                    global_atomic_add_agent(ready_base + fx.Int64(mb) * READY_STRIDE, 1)

        return run_rg1

    def _make_routed_g1_paired(active_mr: int, wcm: int = w_cm):
        assert active_mr in (3, 4)

        @flyc.jit
        def run_rg1_p(base, mb, nb, expert_in, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows):
            tx = fx.thread_idx.x
            lane, wave = tx % 64, tx // 64
            l16, q16 = lane % 16, lane // 16
            kk = wave
            expert = expert_in if const_expr(use_cp) else fx.Int32(EIDS[mb])
            col = nb * 32
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * (H // 2))
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
            wr = buffer_ops.create_buffer_resource(
                W13, max_size=False, num_records_bytes=I * H,
                base_byte_offset=fx.Int64(expert) * (I * H),
            )
            ws = buffer_ops.create_buffer_resource(WS13, max_size=False, num_records_bytes=E * I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * (I // 2))
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
            wd0 = (((col // 16) * 2) * 48 * 1024 + q16 * 256 + l16 * 16) // 4 + kk * 12 * 256
            swd0 = ((expert * 48 + col // 16) * 24) * 64 + q16 * 16 + l16 + kk * 6 * 64
            q16_8 = q16 * 8

            def load_w(k_idx):
                return [[buffer_ops.buffer_load(
                    wr, wd0, vec_width=4, dtype=fx.Int32,
                    soffset_bytes=(ni * 2 + gu) * (48 * 1024) + k_idx * 1024, cache_modifier=wcm,
                ) for gu in range_constexpr(2)] for ni in range_constexpr(2)]

            def load_sb(c2):
                return [buffer_ops.buffer_load(
                    ws, swd0, vec_width=1, dtype=fx.Int32,
                    soffset_bytes=ni * 6144 + c2 * 256, cache_modifier=ws_cm,
                ) for ni in range_constexpr(2)]

            # Issue W13[0..1] + S13[0..1] before IDS loads to overlap weight HBM latency with token lookup
            bb_cur = load_w(0)
            bb_nxt = load_w(1) if const_expr(pf2_pair) else None
            sb_cur, sb_nxt = load_sb(0), load_sb(1)
            tok = [fx.Int32(IDS[mb * bm + mi * 16 + l16]) & 0xFFFFFF for mi in range_constexpr(active_mr)]
            ad = [(tok[mi] * (H // 2) + kk * 768 + q16 * 16) // 4 for mi in range_constexpr(active_mr)]
            sd = [tok[mi] * 48 + kk * 12 for mi in range_constexpr(active_mr)]
            aa_next0 = buffer_ops.buffer_load(ar, ad[0], vec_width=4, dtype=fx.Int32, soffset_bytes=0)
            sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0))
                     for mi in range_constexpr(active_mr)]
            acc = [[[None] * 2 for _ in range(2)] for _ in range(active_mr)]
            for k in range_constexpr(12):
                if const_expr(k > 0 and k % 2 == 0):
                    sb_cur = sb_nxt
                    if const_expr((k // 2) + 1 < 6):
                        sb_nxt = load_sb((k // 2) + 1)
                sb = sb_cur
                aa_cur = aa_next0
                for mi in range_constexpr(active_mr):
                    if const_expr(mi + 1 < active_mr):
                        aa_step = buffer_ops.buffer_load(ar, ad[mi + 1], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64)
                    elif const_expr(k + 1 < 12):
                        aa_next0 = buffer_ops.buffer_load(ar, ad[0], vec_width=4, dtype=fx.Int32, soffset_bytes=(k + 1) * 64)
                    sa = _ubfe8(sa_v4[mi][k % 4], q16_8)
                    if const_expr(k % 4 == 3 and k + 1 < 12):
                        sa_v4[mi] = Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=((k + 1) // 4) * 16))
                    for ni in range_constexpr(2):
                        for gu in range_constexpr(2):
                            acc[mi][ni][gu] = _mfma_fp4_nat(aa_cur, bb_cur[ni][gu], acc[mi][ni][gu], sa, sb[ni], (k % 2) * 2 + gu, True)
                            if const_expr(pf2_pair and mi == active_mr - 1 and k + 2 < 12):
                                bb_cur[ni][gu] = buffer_ops.buffer_load(
                                    wr, wd0, vec_width=4, dtype=fx.Int32,
                                    soffset_bytes=(ni * 2 + gu) * (48 * 1024) + (k + 2) * 1024, cache_modifier=wcm,
                                )
                            elif const_expr((not pf2_pair) and mi == active_mr - 1 and k + 1 < 12):
                                bb_cur[ni][gu] = buffer_ops.buffer_load(
                                    wr, wd0, vec_width=4, dtype=fx.Int32,
                                    soffset_bytes=(ni * 2 + gu) * (48 * 1024) + (k + 1) * 1024, cache_modifier=wcm,
                                )
                    if const_expr(mi + 1 < active_mr):
                        aa_cur = aa_step
                if const_expr(pf2_pair and k + 1 < 12):
                    bb_cur, bb_nxt = bb_nxt, bb_cur

            if const_expr(use_lds48):
                # 1-Pass 4-Wave Parallel K-split Reduce (36/48 KiB LDS, bit-exact (((w0+w1)+w2)+w3))
                for mi in range_constexpr(active_mr):
                    if kk != mi:
                        s_slot = mi * 3 + (kk < mi).select(kk, kk - 1)
                        for ni in range_constexpr(2):
                            for gu in range_constexpr(2):
                                j = ni * 2 + gu
                                llvm.StoreOp(_raw(acc[mi][ni][gu]), _lds_ptr(base, ((s_slot * 4 + j) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                for mi in range_constexpr(active_mr):
                    if kk == mi:
                        vals_m = []
                        for ni in range_constexpr(2):
                            for gu in range_constexpr(2):
                                j = ni * 2 + gu
                                w_terms = []
                                for kw_i in range_constexpr(4):
                                    if const_expr(kw_i == mi):
                                        w_terms.append(Vec(acc[mi][ni][gu]))
                                    else:
                                        s_k = mi * 3 + (kw_i if kw_i < mi else kw_i - 1)
                                        w_terms.append(Vec(llvm.load(
                                            T.vec(4, T.f32),
                                            _lds_ptr(base, ((s_k * 4 + j) * 64 + lane) * 16),
                                            alignment=16,
                                        )))
                                vals_m.append(((w_terms[0] + w_terms[1]) + w_terms[2]) + w_terms[3])
                        _swiglu_quant_store_routed_sc1(vals_m, mb * bm + mi * 16, col, l16, q16, tok[mi], m, qr, ss)
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.gpu.barrier()
                if tx == 0:
                    global_atomic_add_agent(ready_base + fx.Int64(mb) * READY_STRIDE, 1)
            else:
                # 2-Pass 24 KiB LDS fallback
                flat0 = [acc[mi][ni][gu] for mi in range(2) for ni in range(2) for gu in range(2)]
                if kk != 0:
                    s0 = kk - 1
                    for j in range_constexpr(4):
                        llvm.StoreOp(_raw(flat0[j]), _lds_ptr(base, ((s0 * 4 + j) * 64 + lane) * 16), alignment=16)
                if kk != 1:
                    s1 = 3 + (kk < 1).select(kk, kk - 1)
                    for j in range_constexpr(4):
                        llvm.StoreOp(_raw(flat0[4 + j]), _lds_ptr(base, ((s1 * 4 + j) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                if kk == 0:
                    vals0 = [Vec(flat0[j]) for j in range_constexpr(4)]
                    for k_w in range_constexpr(1, 4):
                        for j in range_constexpr(4):
                            other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (((k_w - 1) * 4 + j) * 64 + lane) * 16), alignment=16))
                            vals0[j] = vals0[j] + other
                    _swiglu_quant_store_routed_sc1(vals0, mb * bm, col, l16, q16, tok[0], m, qr, ss)
                if kk == 1:
                    vals1 = []
                    for j in range_constexpr(4):
                        t0 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((3 * 4 + j) * 64 + lane) * 16), alignment=16))
                        t1 = Vec(flat0[4 + j])
                        t2 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((4 * 4 + j) * 64 + lane) * 16), alignment=16))
                        t3 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((5 * 4 + j) * 64 + lane) * 16), alignment=16))
                        vals1.append(((t0 + t1) + t2) + t3)
                    _swiglu_quant_store_routed_sc1(vals1, mb * bm + 16, col, l16, q16, tok[1], m, qr, ss)
                fx.gpu.barrier()
                if const_expr(active_mr == 3):
                    flat2 = [acc[2][ni][gu] for ni in range(2) for gu in range(2)]
                    if kk != 0:
                        for j in range_constexpr(4):
                            llvm.StoreOp(_raw(flat2[j]), _lds_ptr(base, (((wave - 1) * 4 + j) * 64 + lane) * 16), alignment=16)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    if kk == 0:
                        vals2 = [Vec(v) for v in flat2]
                        for k_w in range_constexpr(1, 4):
                            for j in range_constexpr(4):
                                other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (((k_w - 1) * 4 + j) * 64 + lane) * 16), alignment=16))
                                vals2[j] = vals2[j] + other
                        _swiglu_quant_store_routed_sc1(vals2, mb * bm + 32, col, l16, q16, tok[2], m, qr, ss)
                else:
                    flat2 = [acc[mi][ni][gu] for mi in range(2, 4) for ni in range(2) for gu in range(2)]
                    if kk != 0:
                        s0b = kk - 1
                        for j in range_constexpr(4):
                            llvm.StoreOp(_raw(flat2[j]), _lds_ptr(base, ((s0b * 4 + j) * 64 + lane) * 16), alignment=16)
                    if kk != 1:
                        s1b = 3 + (kk < 1).select(kk, kk - 1)
                        for j in range_constexpr(4):
                            llvm.StoreOp(_raw(flat2[4 + j]), _lds_ptr(base, ((s1b * 4 + j) * 64 + lane) * 16), alignment=16)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    if kk == 0:
                        vals2 = [Vec(flat2[j]) for j in range_constexpr(4)]
                        for k_w in range_constexpr(1, 4):
                            for j in range_constexpr(4):
                                other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (((k_w - 1) * 4 + j) * 64 + lane) * 16), alignment=16))
                                vals2[j] = vals2[j] + other
                        _swiglu_quant_store_routed_sc1(vals2, mb * bm + 32, col, l16, q16, tok[2], m, qr, ss)
                    if kk == 1:
                        vals3 = []
                        for j in range_constexpr(4):
                            t0 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((3 * 4 + j) * 64 + lane) * 16), alignment=16))
                            t1 = Vec(flat2[4 + j])
                            t2 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((4 * 4 + j) * 64 + lane) * 16), alignment=16))
                            t3 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((5 * 4 + j) * 64 + lane) * 16), alignment=16))
                            vals3.append(((t0 + t1) + t2) + t3)
                        _swiglu_quant_store_routed_sc1(vals3, mb * bm + 48, col, l16, q16, tok[3], m, qr, ss)
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.gpu.barrier()
                if tx == 0:
                    global_atomic_add_agent(ready_base + fx.Int64(mb) * READY_STRIDE, 1)

        return run_rg1_p

    run_rg1_r1 = _make_routed_g1(1, pf1_r1, w_cm)
    run_rg1_r2 = _make_routed_g1(2, pf1_r2, w_cm) if bm == 32 else None
    run_rg1_r3 = _make_routed_g1_paired(3, w_cm) if (pair_mb and bm == 32) else None
    run_rg1_r4 = _make_routed_g1_paired(4, w_cm) if (pair_mb and bm == 32) else None
    run_rg1_r1_c0 = _make_routed_g1(1, pf1_r1, 0) if wcm_mode == "cond" else None
    run_rg1_r2_c0 = _make_routed_g1(2, pf1_r2, 0) if (wcm_mode == "cond" and bm == 32) else None

    # ---------- Class 2: Shared GEMM2 (sh_bm=32, nb-major per-XCD L2 reuse, pre-wait W2, 1-barrier D4) ----------
    @flyc.jit
    def run_sh_g2(base, sb_bid, Q8, S8, W2_8, WS2_8, OUT8, ready_base, m, n_sh_mb):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        xcd = sb_bid % 8
        pos = sb_bid // 8
        nb_local = pos // n_sh_mb
        sh_mb = pos % n_sh_mb
        nb = xcd * 3 + nb_local
        sh_addr = ready_base + fx.Int64(1024 + sh_mb) * READY_STRIDE
        got0 = poll_ready(sh_addr)
        ar = buffer_ops.create_buffer_resource(Q8, max_size=False, num_records_bytes=m * I)
        sr = buffer_ops.create_buffer_resource(S8, max_size=False, num_records_bytes=m * (I // 32))
        wr = buffer_ops.create_buffer_resource(W2_8, max_size=False, num_records_bytes=H * I)
        sw = buffer_ops.create_buffer_resource(WS2_8, max_size=False, num_records_bytes=H * (I // 32))
        out = buffer_ops.create_buffer_resource(OUT8, max_size=False, num_records_bytes=m * H * 2)
        ad = [((sh_mb * 32 + mi * 16 + l16) * I + q16 * 16) // 4 for mi in range_constexpr(2)]
        sd = [(sh_mb * 32 + mi * 16 + l16) * 6 for mi in range_constexpr(2)]
        wd = [((nb * 16 + wave * 4 + j) * 6 * 2048 + q16 * 256 + l16 * 16) // 4 for j in range_constexpr(4)]
        swd_u = [((nb * 8 + wave * 2 + jp) * 3) * 64 + q16 * 16 + l16 for jp in range_constexpr(2)]
        q16_8 = q16 * 8
        # Pre-wait weight & scale streaming (0 touches to Q8/S8!)
        sb_all = [[buffer_ops.buffer_load(sw, swd_u[jp], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256)
                   for jp in range_constexpr(2)] for c2 in range_constexpr(3)]
        bb_cur = [_load8_cm(wr, wd[j], 0, 256, sh_cm) for j in range_constexpr(4)]
        wait_ready_from(sh_addr, 24, 24, got0)
        sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0)) for mi in range_constexpr(2)]
        sa_v2 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=2, dtype=fx.Int32, soffset_bytes=16)) for mi in range_constexpr(2)]
        sa_words = [[sa_v4[mi][0], sa_v4[mi][1], sa_v4[mi][2], sa_v4[mi][3], sa_v2[mi][0], sa_v2[mi][1]] for mi in range_constexpr(2)]
        acc = [[None] * 4 for _ in range(2)]
        aa_next0 = _load8_cm(ar, ad[0], 0, 16, 0)
        for k in range_constexpr(6):
            if const_expr(not inc_bb):
                bb = bb_cur
                if const_expr(k + 1 < 6):
                    bb_cur = [_load8_cm(wr, wd[j], (k + 1) * 2048, 256, sh_cm) for j in range_constexpr(4)]
            sb_cur = sb_all[k // 2]
            aa_cur = aa_next0
            for mi in range_constexpr(2):
                if const_expr(mi == 0):
                    aa_step = _load8_cm(ar, ad[1], k * 128, 16, 0)
                elif const_expr(k + 1 < 6):
                    aa_next0 = _load8_cm(ar, ad[0], (k + 1) * 128, 16, 0)
                sa_m = _ubfe8(sa_words[mi][k], q16_8)
                for j in range_constexpr(4):
                    b_op = bb_cur[j] if const_expr(inc_bb) else bb[j]
                    acc[mi][j] = _mfma_fp8_nat(aa_cur, b_op, acc[mi][j], sa_m, sb_cur[j // 2], (k % 2) * 2 + j % 2, False)
                    if const_expr(inc_bb and mi == 1 and k + 1 < 6):
                        bb_cur[j] = _load8_cm(wr, wd[j], (k + 1) * 2048, 256, sh_cm)
                if const_expr(mi == 0):
                    aa_cur = aa_step
        for mi in range_constexpr(2):
            for j in range_constexpr(4):
                _d4_pack_and_store_lds(base, acc[mi][j], None, mi * 16, wave, j, l16, q16, False)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        row, t16 = tx // 16, tx % 16
        swz_r = ((row >> 1) & 3) * 8
        for mi in range_constexpr(2):
            token = sh_mb * 32 + mi * 16 + row
            for c in range_constexpr(2):
                col_dw = t16 * 4 + c * 64
                col_sw = col_dw ^ swz_r
                pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, ((mi * 16 + row) * 128 + col_sw) * 4), alignment=16))
                buffer_ops.buffer_store(pk4, out, (token * H + nb * 256 + t16 * 8 + c * 128) // 2, mask=token < m, cache_modifier=out_cm)

    # ---------- Class 3: Routed GEMM2 (mr=1 and mr=2, pre-wait W2/S2/WT, 1-barrier D4 -> slots4) ----------
    def _make_routed_g2(active_mr: int, pf: int, wcm: int = w_cm):
        @flyc.jit
        def run_rg2(base, mb, nb, expert_in, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows):
            tx = fx.thread_idx.x
            lane, wave = tx % 64, tx // 64
            l16, q16 = lane % 16, lane // 16
            ready_addr = ready_base + fx.Int64(mb) * READY_STRIDE
            got0 = poll_ready(ready_addr)
            expert = expert_in if const_expr(use_cp) else fx.Int32(EIDS[mb])
            ar = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * (I // 2))
            sr = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
            wr = buffer_ops.create_buffer_resource(
                W2, max_size=False, num_records_bytes=H * I // 2,
                base_byte_offset=fx.Int64(expert) * (H * I // 2),
            )
            sw = buffer_ops.create_buffer_resource(WS2, max_size=False, num_records_bytes=E * H * (I // 32))
            out = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * 4 * H * 2)
            ad = [((mb * bm + mi * 16 + l16) * (I // 2) + q16 * 16) // 4 for mi in range_constexpr(active_mr)]
            sd = [(mb * bm + mi * 16 + l16) * 6 for mi in range_constexpr(active_mr)]
            wd = [((nb * 16 + wave * 4 + j) * 6 * 1024 + q16 * 256 + l16 * 16) // 4 for j in range_constexpr(4)]
            swd_u = [((expert * 192 + nb * 8 + wave * 2 + jp) * 3) * 64 + q16 * 16 + l16 for jp in range_constexpr(2)]
            q16_8 = q16 * 8

            # Pre-wait streaming of W2, S2, WT (ZERO touches to Q/S before wait_ready_from!)
            sb_all = [[buffer_ops.buffer_load(sw, swd_u[jp], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256, cache_modifier=ws_cm)
                       for jp in range_constexpr(2)] for c2 in range_constexpr(3)]
            w_rows = [[fx.Float32(WT[mb * bm + mi * 16 + q16 * 4 + ii]) for ii in range_constexpr(4)]
                      for mi in range_constexpr(active_mr)]
            bb_ring = [
                [buffer_ops.buffer_load(wr, wd[j], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 1024, cache_modifier=wcm)
                 for j in range_constexpr(4)]
                for k in range_constexpr(pf)
            ]
            wait_ready_from(ready_addr, 24, 24, got0)

            sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0)) for mi in range_constexpr(active_mr)]
            sa_v2 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=2, dtype=fx.Int32, soffset_bytes=16)) for mi in range_constexpr(active_mr)]
            sa_words = [[sa_v4[mi][0], sa_v4[mi][1], sa_v4[mi][2], sa_v4[mi][3], sa_v2[mi][0], sa_v2[mi][1]]
                        for mi in range_constexpr(active_mr)]
            aa_ring = [
                [buffer_ops.buffer_load(ar, ad[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64)
                 for mi in range_constexpr(active_mr)]
                for k in range_constexpr(pf)
            ]
            acc = [[None] * 4 for _ in range(active_mr)]
            for k in range_constexpr(6):
                if const_expr(k + pf < 6):
                    bb_ring.append([buffer_ops.buffer_load(wr, wd[j], vec_width=4, dtype=fx.Int32, soffset_bytes=(k + pf) * 1024, cache_modifier=wcm)
                                    for j in range_constexpr(4)])
                    aa_ring.append([buffer_ops.buffer_load(ar, ad[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=(k + pf) * 64)
                                    for mi in range_constexpr(active_mr)])
                bb = bb_ring.pop(0)
                aa = aa_ring.pop(0)
                sb_u = sb_all[k // 2]
                for mi in range_constexpr(active_mr):
                    sa = _ubfe8(sa_words[mi][k], q16_8)
                    for j in range_constexpr(4):
                        acc[mi][j] = _mfma_fp4_nat(aa[mi], bb[j], acc[mi][j], sa, sb_u[j // 2], (k % 2) * 2 + j % 2, False)

            for mi in range_constexpr(active_mr):
                for j in range_constexpr(4):
                    _d4_pack_and_store_lds(base, acc[mi][j], w_rows[mi], mi * 16, wave, j, l16, q16, True)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            row, t16 = tx // 16, tx % 16
            swz_r = ((row >> 1) & 3) * 8
            for mi in range_constexpr(active_mr):
                packed = fx.Int32(IDS[mb * bm + mi * 16 + row])
                token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                for c in range_constexpr(2):
                    col_dw = t16 * 4 + c * 64
                    col_sw = col_dw ^ swz_r
                    pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, ((mi * 16 + row) * 128 + col_sw) * 4), alignment=16))
                    buffer_ops.buffer_store(pk4, out, ((token * 4 + slot) * H + nb * 256 + t16 * 8 + c * 128) // 2, mask=token < m, cache_modifier=out_cm)

        return run_rg2

    def _make_routed_g2_paired(active_mr: int, wcm: int = w_cm):
        assert active_mr in (3, 4)

        @flyc.jit
        def run_rg2_p(base, mb, nb, expert_in, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows):
            tx = fx.thread_idx.x
            lane, wave = tx % 64, tx // 64
            l16, q16 = lane % 16, lane // 16
            ready_addr = ready_base + fx.Int64(mb) * READY_STRIDE
            got0 = poll_ready(ready_addr)
            expert = expert_in if const_expr(use_cp) else fx.Int32(EIDS[mb])
            ar = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * (I // 2))
            sr = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
            wr = buffer_ops.create_buffer_resource(
                W2, max_size=False, num_records_bytes=H * I // 2,
                base_byte_offset=fx.Int64(expert) * (H * I // 2),
            )
            sw = buffer_ops.create_buffer_resource(WS2, max_size=False, num_records_bytes=E * H * (I // 32))
            out = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * 4 * H * 2)
            # Single base VGPRs + constant soffset_bytes (-10 VGPRs vs arrays)
            ad0 = ((mb * bm + l16) * (I // 2) + q16 * 16) // 4
            sd0 = (mb * bm + l16) * 6
            wd0 = ((nb * 16 + wave * 4) * 6 * 1024 + q16 * 256 + l16 * 16) // 4
            swd0 = ((expert * 192 + nb * 8 + wave * 2) * 3) * 64 + q16 * 16 + l16
            q16_8 = q16 * 8

            # Pre-wait streaming of S2 + W2[k=0, k=1] (0 touches to Q/S before wait_ready_from!)
            sb_all = [[buffer_ops.buffer_load(
                sw, swd0, vec_width=1, dtype=fx.Int32, soffset_bytes=jp * 768 + c2 * 256, cache_modifier=ws_cm,
            ) for jp in range_constexpr(2)] for c2 in range_constexpr(3)]
            bb_cur = [buffer_ops.buffer_load(
                wr, wd0, vec_width=4, dtype=fx.Int32, soffset_bytes=j * 6144, cache_modifier=wcm,
            ) for j in range_constexpr(4)]
            bb_nxt = [buffer_ops.buffer_load(
                wr, wd0, vec_width=4, dtype=fx.Int32, soffset_bytes=j * 6144 + 1024, cache_modifier=wcm,
            ) for j in range_constexpr(4)] if const_expr(pf2_pair) else None
            wait_ready_from(ready_addr, 24, 24, got0)

            # Deferred sa_v2 (-8 VGPRs): load only sa_v4 initially, reload sa_v2 in-place at k==3!
            sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd0, vec_width=4, dtype=fx.Int32, soffset_bytes=mi * 384))
                     for mi in range_constexpr(active_mr)]
            sa_v2 = [None] * active_mr
            aa_next0 = buffer_ops.buffer_load(ar, ad0, vec_width=4, dtype=fx.Int32, soffset_bytes=0)
            acc = [[None] * 4 for _ in range(active_mr)]
            w_rows_pref = None
            for k in range_constexpr(6):
                sb_u = sb_all[k // 2]
                aa_cur = aa_next0
                if const_expr(k == 5):
                    # bb_nxt is dead -> issue WT loads with 0 peak VGPR increase, overlapped with k=5 MFMAs
                    w_rows_pref = [[fx.Float32(WT[mb * bm + mi * 16 + q16 * 4 + ii]) for ii in range_constexpr(4)]
                                   for mi in range_constexpr(active_mr)]
                for mi in range_constexpr(active_mr):
                    if const_expr(mi + 1 < active_mr):
                        aa_step = buffer_ops.buffer_load(ar, ad0, vec_width=4, dtype=fx.Int32, soffset_bytes=(mi + 1) * 6144 + k * 64)
                    elif const_expr(k + 1 < 6):
                        aa_next0 = buffer_ops.buffer_load(ar, ad0, vec_width=4, dtype=fx.Int32, soffset_bytes=(k + 1) * 64)
                    sa = _ubfe8(sa_v4[mi][k] if const_expr(k < 4) else sa_v2[mi][k - 4], q16_8)
                    if const_expr(k == 3):
                        sa_v2[mi] = Vec(buffer_ops.buffer_load(sr, sd0, vec_width=2, dtype=fx.Int32, soffset_bytes=mi * 384 + 16))
                    for j in range_constexpr(4):
                        acc[mi][j] = _mfma_fp4_nat(aa_cur, bb_cur[j], acc[mi][j], sa, sb_u[j // 2], (k % 2) * 2 + j % 2, False)
                        if const_expr(pf2_pair and mi == active_mr - 1 and k + 2 < 6):
                            bb_cur[j] = buffer_ops.buffer_load(
                                wr, wd0, vec_width=4, dtype=fx.Int32,
                                soffset_bytes=j * 6144 + (k + 2) * 1024, cache_modifier=wcm,
                            )
                        elif const_expr((not pf2_pair) and mi == active_mr - 1 and k + 1 < 6):
                            bb_cur[j] = buffer_ops.buffer_load(
                                wr, wd0, vec_width=4, dtype=fx.Int32,
                                soffset_bytes=j * 6144 + (k + 1) * 1024, cache_modifier=wcm,
                            )
                    if const_expr(mi + 1 < active_mr):
                        aa_cur = aa_step
                if const_expr(pf2_pair and k + 1 < 6):
                    bb_cur, bb_nxt = bb_nxt, bb_cur

            row, t16 = tx // 16, tx % 16
            swz_r = ((row >> 1) & 3) * 8

            if const_expr(use_lds48):
                # 1-Pass D4 epilogue (24/32 KiB LDS, 1 barrier instead of 3!) + pre-barrier IDS load
                for mi in range_constexpr(active_mr):
                    for j in range_constexpr(4):
                        _d4_pack_and_store_lds(base, acc[mi][j], w_rows_pref[mi], mi * 16, wave, j, l16, q16, True)
                packed_all = [fx.Int32(IDS[mb * bm + mi * 16 + row]) for mi in range_constexpr(active_mr)]
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                for mi in range_constexpr(active_mr):
                    packed = packed_all[mi]
                    token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                    for c in range_constexpr(2):
                        col_dw = t16 * 4 + c * 64
                        col_sw = col_dw ^ swz_r
                        pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, ((mi * 16 + row) * 128 + col_sw) * 4), alignment=16))
                        buffer_ops.buffer_store(pk4, out, ((token * 4 + slot) * H + nb * 256 + t16 * 8 + c * 128) // 2, mask=token < m, cache_modifier=out_cm)
            else:
                for mi in range_constexpr(2):
                    for j in range_constexpr(4):
                        _d4_pack_and_store_lds(base, acc[mi][j], w_rows_pref[mi], mi * 16, wave, j, l16, q16, True)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                for mi in range_constexpr(2):
                    packed = fx.Int32(IDS[mb * bm + mi * 16 + row])
                    token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                    for c in range_constexpr(2):
                        col_dw = t16 * 4 + c * 64
                        col_sw = col_dw ^ swz_r
                        pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, ((mi * 16 + row) * 128 + col_sw) * 4), alignment=16))
                        buffer_ops.buffer_store(pk4, out, ((token * 4 + slot) * H + nb * 256 + t16 * 8 + c * 128) // 2, mask=token < m, cache_modifier=out_cm)
                fx.gpu.barrier()
                for mi in range_constexpr(active_mr - 2):
                    for j in range_constexpr(4):
                        _d4_pack_and_store_lds(base, acc[2 + mi][j], w_rows_pref[2 + mi], mi * 16, wave, j, l16, q16, True)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                for mi in range_constexpr(active_mr - 2):
                    packed = fx.Int32(IDS[mb * bm + (2 + mi) * 16 + row])
                    token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                    for c in range_constexpr(2):
                        col_dw = t16 * 4 + c * 64
                        col_sw = col_dw ^ swz_r
                        pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, ((mi * 16 + row) * 128 + col_sw) * 4), alignment=16))
                        buffer_ops.buffer_store(pk4, out, ((token * 4 + slot) * H + nb * 256 + t16 * 8 + c * 128) // 2, mask=token < m, cache_modifier=out_cm)

        return run_rg2_p

    run_rg2_r1 = _make_routed_g2(1, pf2_r1, w_cm)
    run_rg2_r2 = _make_routed_g2(2, pf2_r2, w_cm) if bm == 32 else None
    run_rg2_r3 = _make_routed_g2_paired(3, w_cm) if (pair_mb and bm == 32) else None
    run_rg2_r4 = _make_routed_g2_paired(4, w_cm) if (pair_mb and bm == 32) else None
    run_rg2_r1_c0 = _make_routed_g2(1, pf2_r1, 0) if wcm_mode == "cond" else None
    run_rg2_r2_c0 = _make_routed_g2(2, pf2_r2, 0) if (wcm_mode == "cond" and bm == 32) else None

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
        nsh = n_sh_mb * 24
        nr = b_pad * 24
        if bid < nsh:
            run_sh_g1(base, bid, A8, AS8, W13_8, WS13_8, Q8, S8, ready_base, m, n_sh_mb)
        if (bid >= nsh) & (bid < nsh + nr):
            rb = bid - nsh
            xcd = rb % 8
            pos = rb // 8
            if const_expr(use_cp):
                total_p = fx.Int32(NV[1])
                mb_local = pos // 24
                nb = pos % 24
                pair_idx = mb_local * 8 + xcd
                if pair_idx < total_p:
                    meta = fx.Int32(EIDS[pair_idx])
                    exp_p = meta & 0xFF
                    mb = (meta >> 8) & 0xFFF
                    mr = (meta >> 20) & 0x7
                    if mr == 4:
                        run_rg1_r4(base, mb, nb, exp_p, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                    elif mr == 3:
                        run_rg1_r3(base, mb, nb, exp_p, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                    elif mr == 2:
                        run_rg1_r2(base, mb, nb, exp_p, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                    else:
                        run_rg1_r1(base, mb, nb, exp_p, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
            else:
                total_b = fx.Int32(NV[0]) // bm
                base_b = total_b // 8
                rem = total_b % 8
                my_b = base_b + (xcd < rem).select(fx.Int32(1), fx.Int32(0))
                if const_expr(nb_outer):
                    active_c1 = (my_b > 0) & (pos < my_b * 24)
                    safe_b = (my_b > 0).select(my_b, fx.Int32(1))
                    nb = pos // safe_b
                    mb_local = pos - nb * safe_b
                else:
                    mb_local = pos // 24
                    nb = pos % 24
                    active_c1 = mb_local < my_b
                if active_c1:
                    mb = xcd * base_b + (xcd < rem).select(xcd, rem) + mb_local
                    z0 = fx.Int32(0)
                    if const_expr(wcm_mode == "cond"):
                        e_cur = fx.Int32(EIDS[mb])
                        has_p = (mb > 0) & (fx.Int32(EIDS[(mb > 0).select(mb - 1, z0)]) == e_cur)
                        has_n = (mb + 1 < total_b) & (fx.Int32(EIDS[(mb + 1 < total_b).select(mb + 1, mb)]) == e_cur)
                        is_multi = has_p | has_n
                        if const_expr(dyn_skip and bm == 32):
                            tok16 = fx.Int32(IDS[mb * 32 + 16]) & 0xFFFFFF
                            if tok16 < m:
                                if is_multi:
                                    run_rg1_r2_c0(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                                else:
                                    run_rg1_r2(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                            else:
                                if is_multi:
                                    run_rg1_r1_c0(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                                else:
                                    run_rg1_r1(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                        elif const_expr(bm == 32):
                            if is_multi:
                                run_rg1_r2_c0(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                            else:
                                run_rg1_r2(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                        else:
                            if is_multi:
                                run_rg1_r1_c0(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                            else:
                                run_rg1_r1(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                    elif const_expr(pair_mb and dyn_skip and bm == 32):
                        e_cur1 = fx.Int32(EIDS[mb])
                        prev_same1 = fx.Int32(0)
                        p_idx1 = mb - fx.Int32(1)
                        keep1 = p_idx1 >= 0
                        while keep1:
                            same1 = fx.Int32(EIDS[p_idx1]) == e_cur1
                            prev_same1 = prev_same1 + same1.select(fx.Int32(1), fx.Int32(0))
                            p_idx1 = p_idx1 - fx.Int32(1)
                            keep1 = same1 & (p_idx1 >= 0)
                        if (prev_same1 & fx.Int32(1)) == 0:
                            nxt1 = (mb + 1 < total_b).select(mb + 1, mb)
                            if (mb + 1 < total_b) & (fx.Int32(EIDS[nxt1]) == e_cur1):
                                if (fx.Int32(IDS[(mb + 1) * 32 + 16]) & 0xFFFFFF) < m:
                                    run_rg1_r4(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                                else:
                                    run_rg1_r3(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                            else:
                                if (fx.Int32(IDS[mb * 32 + 16]) & 0xFFFFFF) < m:
                                    run_rg1_r2(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                                else:
                                    run_rg1_r1(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                    elif const_expr(dyn_skip and bm == 32):
                        tok16 = fx.Int32(IDS[mb * 32 + 16]) & 0xFFFFFF
                        if tok16 < m:
                            run_rg1_r2(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                        else:
                            run_rg1_r1(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                    elif const_expr(bm == 32):
                        run_rg1_r2(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
                    else:
                        run_rg1_r1(base, mb, nb, z0, A, AS, W13, WS13, Q, S, IDS, EIDS, ready_base, m, rows)
        if (bid >= nsh + nr) & (bid < nsh + nr + nsh):
            run_sh_g2(base, bid - nsh - nr, Q8, S8, W2_8, WS2_8, OUT8, ready_base, m, n_sh_mb)
        if bid >= nsh + nr + nsh:
            rb = bid - nsh - nr - nsh
            xcd = rb % 8
            pos = rb // 8
            if const_expr(use_cp):
                total_p = fx.Int32(NV[1])
                mb_local = pos // 24
                nb = pos % 24
                pair_idx = mb_local * 8 + xcd
                if pair_idx < total_p:
                    meta = fx.Int32(EIDS[pair_idx])
                    exp_p = meta & 0xFF
                    mb = (meta >> 8) & 0xFFF
                    mr = (meta >> 20) & 0x7
                    if mr == 4:
                        run_rg2_r4(base, mb, nb, exp_p, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                    elif mr == 3:
                        run_rg2_r3(base, mb, nb, exp_p, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                    elif mr == 2:
                        run_rg2_r2(base, mb, nb, exp_p, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                    else:
                        run_rg2_r1(base, mb, nb, exp_p, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
            else:
                total_b = fx.Int32(NV[0]) // bm
                base_b = total_b // 8
                rem = total_b % 8
                my_b = base_b + (xcd < rem).select(fx.Int32(1), fx.Int32(0))
                if const_expr(nb_outer):
                    active_c3 = (my_b > 0) & (pos < my_b * 24)
                    safe_b = (my_b > 0).select(my_b, fx.Int32(1))
                    nb = pos // safe_b
                    mb_local = pos - nb * safe_b
                else:
                    mb_local = pos // 24
                    nb = pos % 24
                    active_c3 = mb_local < my_b
                if active_c3:
                    mb = xcd * base_b + (xcd < rem).select(xcd, rem) + mb_local
                    z0 = fx.Int32(0)
                    if const_expr(wcm_mode == "cond"):
                        e_cur = fx.Int32(EIDS[mb])
                        has_p = (mb > 0) & (fx.Int32(EIDS[(mb > 0).select(mb - 1, z0)]) == e_cur)
                        has_n = (mb + 1 < total_b) & (fx.Int32(EIDS[(mb + 1 < total_b).select(mb + 1, mb)]) == e_cur)
                        is_multi = has_p | has_n
                        if const_expr(dyn_skip and bm == 32):
                            tok16 = fx.Int32(IDS[mb * 32 + 16]) & 0xFFFFFF
                            if tok16 < m:
                                if is_multi:
                                    run_rg2_r2_c0(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                                else:
                                    run_rg2_r2(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                            else:
                                if is_multi:
                                    run_rg2_r1_c0(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                                else:
                                    run_rg2_r1(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                        elif const_expr(bm == 32):
                            if is_multi:
                                run_rg2_r2_c0(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                            else:
                                run_rg2_r2(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                        else:
                            if is_multi:
                                run_rg2_r1_c0(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                            else:
                                run_rg2_r1(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                    elif const_expr(pair_mb and dyn_skip and bm == 32):
                        e_cur3 = fx.Int32(EIDS[mb])
                        prev_same3 = fx.Int32(0)
                        p_idx3 = mb - fx.Int32(1)
                        keep3 = p_idx3 >= 0
                        while keep3:
                            same3 = fx.Int32(EIDS[p_idx3]) == e_cur3
                            prev_same3 = prev_same3 + same3.select(fx.Int32(1), fx.Int32(0))
                            p_idx3 = p_idx3 - fx.Int32(1)
                            keep3 = same3 & (p_idx3 >= 0)
                        if (prev_same3 & fx.Int32(1)) == 0:
                            nxt3 = (mb + 1 < total_b).select(mb + 1, mb)
                            if (mb + 1 < total_b) & (fx.Int32(EIDS[nxt3]) == e_cur3):
                                if (fx.Int32(IDS[(mb + 1) * 32 + 16]) & 0xFFFFFF) < m:
                                    run_rg2_r4(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                                else:
                                    run_rg2_r3(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                            else:
                                if (fx.Int32(IDS[mb * 32 + 16]) & 0xFFFFFF) < m:
                                    run_rg2_r2(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                                else:
                                    run_rg2_r1(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                    elif const_expr(dyn_skip and bm == 32):
                        tok16 = fx.Int32(IDS[mb * 32 + 16]) & 0xFFFFFF
                        if tok16 < m:
                            run_rg2_r2(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                        else:
                            run_rg2_r1(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                    elif const_expr(bm == 32):
                        run_rg2_r2(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)
                    else:
                        run_rg2_r1(base, mb, nb, z0, Q, S, W2, WS2, OUT, IDS, WT, EIDS, ready_base, m, rows)

    @flyc.jit
    def launch_fused_bm32(
        A: fx.Tensor, AS: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
        W2: fx.Tensor, WS2: fx.Tensor, OUT: fx.Tensor,
        IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W13_8: fx.Tensor, WS13_8: fx.Tensor, Q8: fx.Tensor, S8: fx.Tensor,
        W2_8: fx.Tensor, WS2_8: fx.Tensor, OUT8: fx.Tensor,
        ready_base: fx.Int64, m: fx.Int32, rows: fx.Int32, n_sh_mb: fx.Int32, b_pad: fx.Int32,
        stream: fx.Stream,
    ):
        grid_x = 2 * (n_sh_mb * 24 + b_pad * 24)
        kernel(
            A, AS, W13, WS13, Q, S, W2, WS2, OUT, IDS, WT, EIDS, NV,
            A8, AS8, W13_8, WS13_8, Q8, S8, W2_8, WS2_8, OUT8,
            ready_base, m, rows, n_sh_mb, b_pad,
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    launch_fused_bm32.kernel_name = name
    launch_fused_bm32.compile_hints = PRELOAD_HINTS
    return launch_fused_bm32


def a4w4_experts_fused(xq, xs, w13, w2, scales, ids, wt, eids, nv, q8, s8, sw, *, bm: int, rows: int,
                       q, s, out, hq, hs, sh_out, stream):
    n = xq.shape[0]
    n_sh_mb = (n + 31) // 32
    ready_ptr = _fused_ready_counters(xq.device).data_ptr()
    _nb_outer = os.getenv("M31_V18_MOE_NB_OUTER", "0") != "0"
    _wcm_env = os.getenv("M31_V18_MOE_WCM", "2")
    if _wcm_env == "cond":
        _w_cm, _wcm_mode = 2, "cond"
    else:
        _w_cm, _wcm_mode = int(_wcm_env), "fixed"
    _ws_cm = int(os.getenv("M31_V18_MOE_WSCM", "0"))
    _sh_cm = int(os.getenv("M31_V18_MOE_SHCM", "0"))
    _inc_bb = os.getenv("M31_V18_MOE_INC_BB", "1") != "0"
    _pair_mb = os.getenv("M31_V18_MOE_PAIR", "1") != "0"
    _compact_pair = os.getenv("M31_V18_MOE_COMPACT_PAIR", "1") != "0"
    _pf2_pair = os.getenv("M31_V18_MOE_PF2_PAIR", "0") != "0"
    _lds48 = os.getenv("M31_V18_MOE_LDS48", "0") != "0"
    _out_cm = int(os.getenv("M31_V18_MOE_OUTCM_384", "2")) if n >= 384 else 1
    _use_cp = bool(_compact_pair and _pair_mb and bm == 32 and _wcm_mode == "fixed")
    if _use_cp:
        _act = min(E, n * 4)
        _p_max = _act + (n * 4 - _act) // 64
        b_pad = ((_p_max + 7) // 8) * 8
    else:
        b_pad = ((rows // bm + 7) // 8) * 8
    fn = compile_fused_bm32(
        bm=bm, sh_bm=32, dyn_skip=(bm == 32), w_cm=_w_cm, ws_cm=_ws_cm, sh_cm=_sh_cm,
        inc_bb=_inc_bb, pair_mb=_pair_mb, compact_pair=_compact_pair, pf2_pair=_pf2_pair,
        lds48=_lds48, out_cm=_out_cm, nb_outer=_nb_outer, wcm_mode=_wcm_mode,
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
