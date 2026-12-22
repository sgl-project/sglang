"""Frozen MXFP4 routed+shared down projection (gemm2 + shared_gemm2) for MI350X (129..256 rows, BM16 sorted path).

Adapted from pinned Inferact/amd-kernels (f52494c360b71e2fcc7f759e8dbf8d3ef1717b6d):
- Routed down tile (bm=16, tn=256, pf=2, occ=4 = 16 waves/CU):
  1. Deduplicates WS weight scale loads 4x (24 -> 6 unique dwords: swd[0]==swd[1], swd[2]==swd[3], k//2 in 0..2),
     hoisted before k=0 alongside 1x vec4 + 1x vec2 AS loads (6 -> 2 loads) + ubfe8 unpack.
  2. Issues W2 loads before Q loads (bb-first), contiguous per-XCD nb swizzle ((nb % 8)*3 + nb // 8).
  3. Zero-bank-conflict XOR-16 LDS transpose ((q16 & 1) * 16) + 16 threads/row epilogue (eliminates outer rr loop
     and 2nd IDS/WT load) + 128-bit ds_read_b128 + coalesced 16B dwordx4 (8x BF16, 4x fewer stores!) with sc0=1.
- Shared down tile (sh_bm=32, sh_tn=256, nsh=2x fewer WGs & 2x less W2_shared HBM traffic than stock sh_bm=16):
  1. Streaming pf=0 double-buffered aa across mi=0..1, hoisted vec4+vec2 sa + 6 deduplicated sb, sc0=1 on W8.
  2. Reuses the exact same 16 KiB LDS buffer sequentially across mi=0..1 with XOR-16 + dwordx4 stores -> keeps occ=4!
- Also includes exact G5 bbf preceding gate (`compile_g5_bbf_gate`) per Codex's assignment.
"""
import functools
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.common.warm_up import launcher
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.gemm1_a4w4_small import (
    H, I, E, _raw, _mfma as _mfma4, _hold as _hold4, _lds_ptr, _fp4, _swiglu,
)
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.shared_gemm1_a8w8 import (
    _mfma as _mfma8, _hold as _hold8, _load8, _swiglu_quant_store,
)
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.gemm2_a4w4_small import (
    compile_gemm2_shared_first as get_stock_gemm2_sf,
)
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.sort_a16w4 import moe_sort_a16w4
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.common.launch import _run_compiled

PRELOAD_HINTS = {
    "llvm_options": {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
}

G5_GATE_NAME = "neon_g5_bbf_moe_gemm1_a4w4_swiglu_quant_h6144_i768_bm16_tn32_kw4_pf3_shared_a8w8_bm64_pf1_first"
NEON_DOWN_NAME = "neon_d3_moe_gemm2_a4w4_partials_h6144_i768_bm16_tn256_pf2_shared_a8w8_bm32_tn256_first"


def _ubfe8(word, shift_bits):
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32, "llvm.amdgcn.ubfe.i32",
            [_raw(fx.Int32(word)), _raw(fx.Int32(shift_bits)), _raw(fx.Int32(8))],
            [], [],
        )
    )


def _load8_cm(rsrc, off, soff, plane=16, cm=0):
    lo = Vec(buffer_ops.buffer_load(rsrc, off, vec_width=4, dtype=fx.Int32, soffset_bytes=soff, cache_modifier=cm))
    hi = Vec(buffer_ops.buffer_load(rsrc, off + plane, vec_width=4, dtype=fx.Int32, soffset_bytes=soff, cache_modifier=cm))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


@functools.cache
def compile_routed_down_neon():
    tn, bm, pf = 256, 16, 2
    ni, n_sb, n_nb = 4, 2, 24

    @flyc.jit
    def routed_tile(base, rb, A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb = rb // n_nb
        nb_raw = rb % n_nb
        nb = (nb_raw % 8) * 3 + (nb_raw // 8)
        nr = fx.Int32(NV[0])
        if mb * bm < nr:
            expert = fx.Int32(EIDS[mb])
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=rows * (I // 2))
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=rows * (I // 32))
            wr = buffer_ops.create_buffer_resource(
                W, max_size=False, num_records_bytes=H * I // 2,
                base_byte_offset=fx.Int64(expert) * (H * I // 2),
            )
            sw = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=E * H * (I // 32))
            out = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * 4 * H * 2)

            ad = ((mb * bm + l16) * (I // 2) + q16 * 16) // 4
            sd = (mb * bm + l16) * (I // 32) // 4
            wd = [((nb * 16 + wave * ni + j) * 6 * 1024 + q16 * 256 + l16 * 16) // 4 for j in range_constexpr(ni)]
            swd_u = [
                ((expert * (H // 32) + nb * 8 + wave * 2 + jp) * 3) * 64 + q16 * 16 + l16
                for jp in range_constexpr(n_sb)
            ]
            q16_8 = q16 * 8

            sa_v4 = Vec(buffer_ops.buffer_load(sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=0))
            sa_v2 = Vec(buffer_ops.buffer_load(sr, sd, vec_width=2, dtype=fx.Int32, soffset_bytes=16))
            sa_words = [sa_v4[0], sa_v4[1], sa_v4[2], sa_v4[3], sa_v2[0], sa_v2[1]]

            sb_all = [
                [
                    buffer_ops.buffer_load(sw, swd_u[jp], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256)
                    for jp in range_constexpr(n_sb)
                ]
                for c2 in range_constexpr(3)
            ]

            def load(k):
                bb = [
                    buffer_ops.buffer_load(wr, wd[j], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 1024, cache_modifier=2)
                    for j in range_constexpr(ni)
                ]
                aa = buffer_ops.buffer_load(ar, ad, vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64)
                return aa, bb, sb_all[k // 2]

            acc = [None] * ni
            ring = [load(k) for k in range_constexpr(pf)]
            for k in range_constexpr(6):
                if const_expr(k + pf < 6):
                    ring.append(load(k + pf))
                aa, bb, sb_u = ring.pop(0)
                sa = _ubfe8(sa_words[k], q16_8)
                for j in range_constexpr(ni):
                    acc[j] = _mfma4(aa, bb[j], acc[j], sa, sb_u[j // 2], (k % 2) * 2 + j % 2)

            flat = _hold4([acc[j] for j in range(ni)])
            swz_w = (q16 & 1) * 16
            for j in range_constexpr(ni):
                v = Vec(flat[j])
                col_sw = (wave * 64 + j * 16 + l16) ^ swz_w
                for ii in range_constexpr(4):
                    off = ((q16 * 4 + ii) * tn + col_sw) * 4
                    llvm.StoreOp(_raw(v[ii]), _lds_ptr(base, off))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            row = tx // 16
            t16 = tx % 16
            packed = fx.Int32(IDS[mb * bm + row])
            token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
            weight = fx.Float32(WT[mb * bm + row])
            swz_r = ((row // 4) & 1) * 16
            for c in range_constexpr(2):
                col = t16 * 8 + c * 128
                col_sw = col ^ swz_r
                v0 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (row * tn + col_sw) * 4), alignment=16))
                v1 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (row * tn + col_sw + 4) * 4), alignment=16))
                p0 = Vec((v0 * weight).to(fx.BFloat16).bitcast(fx.Int32))
                p1 = Vec((v1 * weight).to(fx.BFloat16).bitcast(fx.Int32))
                pk4 = Vec.from_elements([p0[0], p0[1], p1[0], p1[1]], fx.Int32)
                buffer_ops.buffer_store(
                    pk4, out, ((token * 4 + slot) * H + nb * tn + col) // 2,
                    mask=token < m, cache_modifier=1,
                )

    return routed_tile


@functools.cache
def compile_shared_down_neon():
    sh_bm, sh_tn, mr = 32, 256, 2
    ni, n_sb, n_nb = 4, 2, 24

    @flyc.jit
    def tile(base, bid, A, AS, W, WS, OUT, m):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb = bid // n_nb
        nb_raw = bid % n_nb
        nb = (nb_raw % 8) * 3 + (nb_raw // 8)
        if mb * sh_bm < m:
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * I)
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (I // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=H * I)
            sw = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=H * (I // 32))
            out = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * H * 2)
            ad = [((mb * sh_bm + mi * 16 + l16) * I + q16 * 16) // 4 for mi in range_constexpr(mr)]
            sd = [(mb * sh_bm + mi * 16 + l16) * (I // 32) // 4 for mi in range_constexpr(mr)]
            wd = [((nb * 16 + wave * ni + j) * 6 * 2048 + q16 * 256 + l16 * 16) // 4 for j in range_constexpr(ni)]
            swd_u = [((nb * 8 + wave * 2 + jp) * 3) * 64 + q16 * 16 + l16 for jp in range_constexpr(n_sb)]
            q16_8 = q16 * 8

            sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0)) for mi in range_constexpr(mr)]
            sa_v2 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=2, dtype=fx.Int32, soffset_bytes=16)) for mi in range_constexpr(mr)]
            sa_words = [[sa_v4[mi][0], sa_v4[mi][1], sa_v4[mi][2], sa_v4[mi][3], sa_v2[mi][0], sa_v2[mi][1]] for mi in range_constexpr(mr)]
            sb_all = [
                [buffer_ops.buffer_load(sw, swd_u[jp], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256) for jp in range_constexpr(n_sb)]
                for c2 in range_constexpr(3)
            ]

            acc = [[None] * ni for _ in range(mr)]
            for k in range_constexpr(6):
                sb_cur = sb_all[k // 2]
                bb = [_load8_cm(wr, wd[j], k * 2048, 256, 1) for j in range_constexpr(ni)]
                aa_next = _load8_cm(ar, ad[0], k * 128, 16, 0)
                for mi in range_constexpr(mr):
                    aa_m = aa_next
                    if const_expr(mi + 1 < mr):
                        aa_next = _load8_cm(ar, ad[mi + 1], k * 128, 16, 0)
                    sa_m = _ubfe8(sa_words[mi][k], q16_8)
                    for j in range_constexpr(ni):
                        acc[mi][j] = _mfma8(aa_m, bb[j], acc[mi][j], sa_m, sb_cur[j // 2], (k % 2) * 2 + j % 2)

            flat = _hold8([acc[mi][j] for mi in range(mr) for j in range(ni)])
            for mi in range_constexpr(mr):
                swz_w = (q16 & 1) * 16
                for j in range_constexpr(ni):
                    v = Vec(flat[mi * ni + j])
                    col_sw = (wave * 64 + j * 16 + l16) ^ swz_w
                    for ii in range_constexpr(4):
                        off = ((q16 * 4 + ii) * sh_tn + col_sw) * 4
                        llvm.StoreOp(_raw(v[ii]), _lds_ptr(base, off))
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                row = tx // 16
                t16 = tx % 16
                token = mb * sh_bm + mi * 16 + row
                swz_r = ((row // 4) & 1) * 16
                for c in range_constexpr(2):
                    col = t16 * 8 + c * 128
                    col_sw = col ^ swz_r
                    v0 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (row * sh_tn + col_sw) * 4), alignment=16))
                    v1 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (row * sh_tn + col_sw + 4) * 4), alignment=16))
                    p0 = Vec(v0.to(fx.BFloat16).bitcast(fx.Int32))
                    p1 = Vec(v1.to(fx.BFloat16).bitcast(fx.Int32))
                    pk4 = Vec.from_elements([p0[0], p0[1], p1[0], p1[1]], fx.Int32)
                    buffer_ops.buffer_store(
                        pk4, out, (token * H + nb * sh_tn + col) // 2,
                        mask=token < m, cache_modifier=1,
                    )
                if const_expr(mi + 1 < mr):
                    fx.gpu.barrier()

    return tile


@functools.cache
@launcher
def compile_neon_down_shared_first():
    bm = 16
    lds = 16 * 256 * 4
    sh_tile = compile_shared_down_neon()
    routed_tile = compile_routed_down_neon()

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=NEON_DOWN_NAME, known_block_size=[256, 1, 1])
    def kernel(
        A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
        OUT: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W8: fx.Tensor, WS8: fx.Tensor, OUT8: fx.Tensor,
        m: fx.Int32, rows: fx.Int32, nsh: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        if bid < nsh:
            sh_tile(base, bid, A8, AS8, W8, WS8, OUT8, m)
        if bid >= nsh:
            routed_tile(base, bid - nsh, A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows)

    @flyc.jit
    def launch_fn(
        A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
        OUT: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W8: fx.Tensor, WS8: fx.Tensor, OUT8: fx.Tensor,
        m: fx.Int32, rows: fx.Int32, nsh: fx.Int32, stream: fx.Stream,
    ):
        kernel(A, AS, W, WS, OUT, IDS, WT, EIDS, NV, A8, AS8, W8, WS8, OUT8, m, rows, nsh).launch(
            grid=(rows // bm * 24 + nsh, 1, 1), block=(256, 1, 1), stream=stream
        )

    launch_fn.kernel_name = NEON_DOWN_NAME
    launch_fn.compile_hints = PRELOAD_HINTS
    return launch_fn


@functools.cache
@launcher
def compile_g5_bbf_gate():
    """Exact G5 bbf preceding gate."""
    kt, bm, tn, pf = 12, 16, 32, 3
    sh_bm, mr = 64, 4
    lds = 4 * 4 * 64 * 16

    @flyc.jit
    def sh_tile(base, bid, A, AS, W, WS, Q, S, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        mb, nb = bid // (I // tn), bid % (I // tn)
        if mb * sh_bm < m:
            col = nb * tn
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * H)
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=2 * I * H)
            ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=m * I)
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=m * (I // 32))
            tok = [mb * sh_bm + mi * 16 + l16 for mi in range_constexpr(mr)]
            ad = [(tok[mi] * H + kk * (kt * 128) + q16 * 16) // 4 for mi in range_constexpr(mr)]
            sd = [tok[mi] * (H // 32) // 4 + kk * kt for mi in range_constexpr(mr)]
            wd = [[((col // 16 + ni + gu * 48) * 48 * 2048 + q16 * 256 + l16 * 16) // 4 + kk * kt * 512
                   for gu in range_constexpr(2)] for ni in range_constexpr(2)]
            swd = [((col // 32 + gu * 24) * 24) * 64 + q16 * 16 + l16 + kk * (kt // 2) * 64 for gu in range_constexpr(2)]
            sb_all = [[buffer_ops.buffer_load(ws, swd[gu], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256)
                       for gu in range_constexpr(2)] for c2 in range_constexpr(6)]

            def load(k):
                aa = [_load8(ar, ad[mi], k * 128) for mi in range_constexpr(mr)]
                sa = [(fx.Int32(buffer_ops.buffer_load(sr, sd[mi], vec_width=1, dtype=fx.Int32, soffset_bytes=k * 4)) >> (q16 * 8)) & 255
                      for mi in range_constexpr(mr)]
                bb = [[_load8(wr, wd[ni][gu], k * 2048, 256) for gu in range_constexpr(2)] for ni in range_constexpr(2)]
                return aa, sa, bb, sb_all[k // 2]

            acc = [[[None] * 2 for _ in range(2)] for _ in range(mr)]
            ring = [load(0)]
            for k in range_constexpr(kt):
                if const_expr(k + 1 < kt):
                    ring.append(load(k + 1))
                aa, sa, bb, sb = ring.pop(0)
                for mi in range_constexpr(mr):
                    for ni in range_constexpr(2):
                        for gu in range_constexpr(2):
                            acc[mi][ni][gu] = _mfma8(aa[mi], bb[ni][gu], acc[mi][ni][gu], sa[mi], sb[gu], (k % 2) * 2 + ni, True)
            flat = _hold8([acc[mi][ni][gu] for mi in range(mr) for ni in range(2) for gu in range(2)])
            for mi in range_constexpr(mr):
                for j in range_constexpr(4):
                    llvm.StoreOp(_raw(flat[mi * 4 + j]), _lds_ptr(base, ((wave * 4 + j) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                if kk == 0:
                    vals = [Vec(flat[mi * 4 + j]) for j in range_constexpr(4)]
                    for k_w in range_constexpr(1, 4):
                        for j in range_constexpr(4):
                            other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((k_w * 4 + j) * 64 + lane) * 16), alignment=16))
                            vals[j] = vals[j] + other
                    _swiglu_quant_store(vals, 1, mb * sh_bm + mi * 16, col, l16, q16, [tok[mi]], m, qr, ss)
                if const_expr(mi + 1 < mr):
                    fx.gpu.barrier()

    @flyc.jit
    def routed_tile(base, rb, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        mb, nb = rb // 24, rb % 24
        nr = fx.Int32(NV[0])
        if mb * bm < nr:
            expert = fx.Int32(EIDS[mb])
            col = nb * tn
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * (H // 2))
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=I * H, base_byte_offset=fx.Int64(expert) * (I * H))
            ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=E * I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * (I // 2))
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
            tok = fx.Int32(IDS[mb * bm + l16]) & 0xFFFFFF
            ad = (tok * (H // 2) + kk * (kt * 64) + q16 * 16) // 4
            sd = tok * (H // 32) // 4 + kk * kt
            wd = [[(((col // 16 + ni) * 2 + gu) * 48 * 1024 + q16 * 256 + l16 * 16) // 4 + kk * kt * 256
                   for gu in range_constexpr(2)] for ni in range_constexpr(2)]
            swd = [((expert * 48 + col // 16 + ni) * 24) * 64 + q16 * 16 + l16 + kk * (kt // 2) * 64 for ni in range_constexpr(2)]
            sa_all = [buffer_ops.buffer_load(sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=c4 * 16) for c4 in range_constexpr(3)]
            sb_all = [[buffer_ops.buffer_load(ws, swd[ni], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256)
                       for ni in range_constexpr(2)] for c2 in range_constexpr(6)]

            def load(k):
                bb = [[buffer_ops.buffer_load(wr, wd[ni][gu], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 1024, cache_modifier=2)
                       for gu in range_constexpr(2)] for ni in range_constexpr(2)]
                aa = buffer_ops.buffer_load(ar, ad, vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64)
                return aa, bb, sb_all[k // 2]

            acc = [[None] * 2 for _ in range(2)]
            ring = [load(k) for k in range_constexpr(pf)]
            for k in range_constexpr(kt):
                if const_expr(k + pf < kt):
                    ring.append(load(k + pf))
                aa, bb, sb = ring.pop(0)
                sa = (fx.Int32(Vec(sa_all[k // 4])[k % 4]) >> (q16 * 8)) & 255
                for ni in range_constexpr(2):
                    for gu in range_constexpr(2):
                        acc[ni][gu] = _mfma4(aa, bb[ni][gu], acc[ni][gu], sa, sb[ni], (k % 2) * 2 + gu, True)
            flat = _hold4([acc[ni][gu] for ni in range(2) for gu in range(2)])
            for j in range_constexpr(4):
                llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((wave * 4 + j) * 64 + lane) * 16), alignment=16)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if kk == 0:
                vals = [Vec(v) for v in flat]
                for k_w in range_constexpr(1, 4):
                    for j in range_constexpr(4):
                        other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((k_w * 4 + j) * 64 + lane) * 16), alignment=16))
                        vals[j] = vals[j] + other
                y = [[_swiglu(fx.Float32(vals[ni * 2][v]), fx.Float32(vals[ni * 2 + 1][v])) for v in range_constexpr(4)] for ni in range_constexpr(2)]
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
                row = mb * bm + l16
                for ni in range_constexpr(2):
                    pk = _fp4(fx.Int32(0), y[ni][0], y[ni][1], scale, 0)
                    pk = _fp4(pk, y[ni][2], y[ni][3], scale, 1)
                    off = row * (I // 2) + col // 2 + ni * 8 + q16 * 2
                    buffer_ops.buffer_store(pk.to(fx.Int16), qr, off, offset_is_bytes=True, mask=tok < m)
                buffer_ops.buffer_store(e.to(fx.Int8), ss, row * (I // 32) + col // 32, offset_is_bytes=True, mask=(tok < m) & (q16 == 0))

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=G5_GATE_NAME, known_block_size=[256, 1, 1])
    def kernel(
        A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
        Q: fx.Tensor, S: fx.Tensor, IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W8: fx.Tensor, WS8: fx.Tensor, Q8: fx.Tensor, S8: fx.Tensor,
        m: fx.Int32, rows: fx.Int32, nsh: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        if bid < nsh:
            sh_tile(base, bid, A8, AS8, W8, WS8, Q8, S8, m, m)
        if bid >= nsh:
            routed_tile(base, bid - nsh, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows)

    @flyc.jit
    def launch_fn(
        A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
        Q: fx.Tensor, S: fx.Tensor, IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W8: fx.Tensor, WS8: fx.Tensor, Q8: fx.Tensor, S8: fx.Tensor,
        m: fx.Int32, rows: fx.Int32, nsh: fx.Int32, stream: fx.Stream,
    ):
        kernel(A, AS, W, WS, Q, S, IDS, EIDS, NV, A8, AS8, W8, WS8, Q8, S8, m, rows, nsh).launch(
            grid=(rows // bm * 24 + nsh, 1, 1), block=(256, 1, 1), stream=stream
        )

    launch_fn.kernel_name = G5_GATE_NAME
    return launch_fn


def a4w4_experts(x_quant, w13, w2, scales, topk_weights, topk_ids, *, shared, arm="neon_down"):
    xq, xs = x_quant
    n = xq.shape[0]
    if not (129 <= n <= 256):
        raise ValueError(f"Expected folded sorted BM16 expert path 129 <= n <= 256, got {n}")
    bm = 16
    sh_bm_g1 = 64
    ids, wt, eids, nv = moe_sort_a16w4(topk_ids, topk_weights, 128, bm)
    rows = ids.numel()
    q = torch.empty((rows, 384), device=xq.device, dtype=torch.uint8)
    s = torch.empty((rows, 24), device=xq.device, dtype=torch.uint8)
    out = torch.empty((n, 4, 6144), device=xq.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream()
    q8, s8, sw = shared
    hq = torch.empty((n, 768), device=xq.device, dtype=torch.uint8)
    hs = torch.empty((n, 24), device=xq.device, dtype=torch.uint8)
    nsh1 = (n + sh_bm_g1 - 1) // sh_bm_g1 * 24
    _run_compiled(
        compile_g5_bbf_gate(),
        xq.view(-1), xs.view(torch.uint8).view(-1), w13.view(-1), scales.w13.view(-1),
        q.view(-1), s.view(-1), ids, eids, nv,
        q8.view(-1), s8.view(-1), sw.w13.view(-1), sw.s13.view(-1), hq.view(-1), hs.view(-1),
        n, rows, nsh1, stream,
    )
    sh_out = torch.empty((n, 6144), device=xq.device, dtype=torch.bfloat16)
    if arm == "neon_down":
        sh_bm_g2 = 32
        g2_exe = compile_neon_down_shared_first()
    else:
        sh_bm_g2 = 16
        g2_exe = get_stock_gemm2_sf(tn=256, bm=bm, sh_tn=256, sh_bm=sh_bm_g2)
    nsh2 = (n + sh_bm_g2 - 1) // sh_bm_g2 * 24
    _run_compiled(
        g2_exe,
        q.view(-1), s.view(-1), w2.view(-1), scales.w2.view(-1), out.view(-1),
        ids, wt, eids, nv, hq.view(-1), hs.view(-1), sw.w2.view(-1), sw.s2.view(-1), sh_out.view(-1),
        n, rows, nsh2, stream,
    )
    return out, sh_out
