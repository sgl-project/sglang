"""Frozen Drop-In Bit-Exact (`0` raw byte diffs) MXFP4 MoE Small-M Kernels (gfx950, FlyDSL).

Drop-in replacements for `amd_kernels/moe/mxfp4_h6144_i768_e128_top4/{gemm1_a4w4_small.py, gemm2_a4w4_small.py}`
targeting 29-32 reqs x QL8 (M = 232..256, 57 layers/step, stock gemm1+gemm2 = 9.71 ms/step):

  1. `compile_gemm1_shared_first`:
     - Eliminates stock `occ=1` bottleneck (`v=228, a=64, tot=296, lds=64KB`) caused by folded `sh_bm=64`:
       uses `sh_bm=32, sh_kw=4, sh_pf=1` + native `fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4` (0 `_hold` `s_nop`s,
       `v=182, a=0, tot=184, occ=2, lds=32KB`, 0 spills; or `sh_bm=16 -> occ=3, lds=16KB`).
     - Eliminates 2x redundant `sb` weight-scale loads (`k % 2 == 0`, preserving L2 cache-line sharing `sb_cm=0`).
     - Bit-exact dynamic-skip `bm=32` (`dyn_skip=True` when `bm=32`): uniform scalar check `IDS[mb*32+16] < m`
       runs `mr=1` (16 rows, zero wasted compute) on <=16-token experts and `mr=2` (32 rows sharing 1 `W13`+`WS13`
       HBM read) on 17..32-token experts.
     - Exact same 18-argument kernel & launch signature as stock `gemm1_a4w4_small.compile_gemm1_shared_first`.

  2. `compile_gemm2_shared_first`:
     - 4x fewer `sb` weight-scale loads (`24 -> 6` per 256-col tile, `sb_cm=0`), 0-bank-conflict `stride=260` LDS,
       128-bit `buffer_store_dwordx4` BF16 stores (4x fewer stores), padded-row skip (`if tok < m`),
       hoisted `IDS`/`WT` loads overlapping K-loop, `pf=3`, `sh_pf=1`, selectable `out_cm` (`0` or `2`).
     - Bit-exact dynamic-skip `bm=32` (`dyn_skip=True` when `bm=32`): uniform scalar check `IDS[mb*32+16] < m`
       reuses the same 16.6 KB LDS across both 16-row sub-tiles on 17..32-token experts (2x fewer `W2`+`WS2` HBM reads).
     - Exact same 17-argument kernel & launch signature as stock `gemm2_a4w4_small.compile_gemm2_shared_first`.

  3. Supports BOTH:
     - Primary `bm=32` dynamic-skip path (`small_config_for(n) -> (4, 32)` for `129 <= n <= 512`):
       `-0.76..-1.11 ms/step` with consumer `reduce_slots_shared` (`-0.93..-1.36 ms/step` standalone), 0 byte diffs.
     - Zero-`bm`-change `bm=16` drop-in path (`bm=16` for `97 <= n <= 256`):
       `-0.43..-0.68 ms/step` with consumer `reduce_slots_shared`, 0 byte diffs.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.gemm1_a4w4_small import (
    _fp4,
    _hold,
    _lds_ptr,
    _mfma as _mfma_fp4_asm,
    _raw,
    _swiglu,
)
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.shared_gemm1_a8w8 import (
    _load8,
    _mfma as _mfma_fp8_asm,
    _swiglu_quant_store,
)
from sgl_amd_mono.ops.common.warm_up import launcher
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

H, I, E = 6144, 768, 128


def _mfma_fp4_nat_t(a, b, acc, sa, sb, b_byte):
    """Native gfx950 FP4 scaled MFMA with transpose=True (GEMM1 C layout, 0 `_hold` `s_nop`s)."""
    va, vb = Vec(a), Vec(b)
    z = fx.Int32(0)
    a8 = Vec.from_elements([va[0], va[1], va[2], va[3], z, z, z, z], fx.Int32)
    b8 = Vec.from_elements([vb[0], vb[1], vb[2], vb[3], z, z, z, z], fx.Int32)
    c = Vec.filled(4, 0.0, fx.Float32) if acc is None else acc
    return Vec(
        fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32),
            [fx.as_ir_value(b8), fx.as_ir_value(a8), fx.as_ir_value(c), 4, 4, b_byte, fx.as_ir_value(sb), 0, fx.as_ir_value(sa)],
        )
    )


def _mfma_fp8_nat_t(a, b, acc, sa, sb, b_byte):
    """Native gfx950 FP8 scaled MFMA with transpose=True (GEMM1 C layout, 0 `_hold` `s_nop`s)."""
    c = Vec.filled(4, 0.0, fx.Float32) if acc is None else acc
    return Vec(
        fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32),
            [fx.as_ir_value(b), fx.as_ir_value(a), fx.as_ir_value(c), 0, 0, b_byte, fx.as_ir_value(sb), 0, fx.as_ir_value(sa)],
        )
    )


def _compile_shared_g1_tile(*, sh_bm=32, sh_pf=1):
    """Bit-exact (`kw=4`, `tn=32`) shared MXFP8 gate/up + SwiGLU + MXFP8 quant tile."""
    assert sh_bm in (16, 32) and sh_pf in (1, 2)
    mr = sh_bm // 16
    kt = 12  # 48 // 4

    @flyc.jit
    def sh_tile(base, bid, A, AS, W, WS, Q, S, m):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        mb, nb = bid // 24, bid % 24
        if mb * sh_bm < m:
            col = nb * 32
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
            swd = [((col // 32 + gu * 24) * 24) * 64 + q16 * 16 + l16 + kk * (kt // 2) * 64
                   for gu in range_constexpr(2)]

            def load(k):
                aa = [_load8(ar, ad[mi], k * 128) for mi in range_constexpr(mr)]
                sa = [(fx.Int32(buffer_ops.buffer_load(sr, sd[mi], vec_width=1, dtype=fx.Int32,
                                                       soffset_bytes=k * 4)) >> (q16 * 8)) & 255
                      for mi in range_constexpr(mr)]
                bb = [[_load8(wr, wd[ni][gu], k * 2048, 256)
                       for gu in range_constexpr(2)] for ni in range_constexpr(2)]
                sb = [buffer_ops.buffer_load(ws, swd[gu], vec_width=1, dtype=fx.Int32,
                                             soffset_bytes=(k // 2) * 256)
                      for gu in range_constexpr(2)] if const_expr(k % 2 == 0) else None
                return aa, sa, bb, sb

            acc = [[[None] * 2 for _ in range(2)] for _ in range(mr)]
            ring = [load(k) for k in range_constexpr(sh_pf)]
            cur_sb = None
            for k in range_constexpr(kt):
                if const_expr(k + sh_pf < kt):
                    ring.append(load(k + sh_pf))
                aa, sa, bb, sb = ring.pop(0)
                if const_expr(k % 2 == 0):
                    cur_sb = sb
                for mi in range_constexpr(mr):
                    for ni in range_constexpr(2):
                        for gu in range_constexpr(2):
                            acc[mi][ni][gu] = _mfma_fp8_nat_t(
                                aa[mi], bb[ni][gu], acc[mi][ni][gu], sa[mi], cur_sb[gu], (k % 2) * 2 + ni
                            )
            flat = [acc[mi][ni][gu] for mi in range(mr) for ni in range(2) for gu in range(2)]
            for j in range_constexpr(mr * 4):
                llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((wave * mr * 4 + j) * 64 + lane) * 16), alignment=16)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if kk == 0:
                vals = [Vec(v) for v in flat]
                for k in range_constexpr(1, 4):
                    for j in range_constexpr(mr * 4):
                        other = Vec(llvm.load(
                            T.vec(4, T.f32),
                            _lds_ptr(base, ((k * mr * 4 + j) * 64 + lane) * 16),
                            alignment=16,
                        ))
                        vals[j] = vals[j] + other
                _swiglu_quant_store(vals, mr, mb * sh_bm, col, l16, q16, tok, m, qr, ss)

    sh_tile.lds_bytes = 4 * mr * 4 * 64 * 16
    return sh_tile


@functools.cache
@launcher
def compile_gemm1_shared_first(
    *,
    kw: int = 4,
    pf: int = 3,
    bm: int = 32,
    sh_bm: int = 32,
    sh_kw: int = 4,
    sh_pf: int = 1,
    dyn_skip: bool | None = None,
):
    """Drop-in bit-exact replacement for `gemm1_a4w4_small.compile_gemm1_shared_first`."""
    assert kw == 4 and sh_kw == 4 and bm in (16, 32) and sh_bm in (16, 32) and pf in (2, 3)
    if dyn_skip is None:
        dyn_skip = bm == 32
    kt = 12
    mr = bm // 16
    ds_tag = "_ds" if (dyn_skip and bm == 32) else ""
    name = f"moe_gemm1_a4w4_swiglu_quant_h6144_i768_bm{bm}_tn32_kw4_pf{pf}{ds_tag}_shared_a8w8_bm{sh_bm}_pf{sh_pf}_nat_first"
    sh_tile = _compile_shared_g1_tile(sh_bm=sh_bm, sh_pf=sh_pf)
    lds = max(4 * mr * 4 * 64 * 16, sh_tile.lds_bytes)

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    def _make_routed(active_mr):
        @flyc.jit
        def run_routed(base, mb, nb, A, AS, W, WS, Q, S, IDS, EIDS, m, rows):
            tx = fx.thread_idx.x
            lane, wave = tx % 64, tx // 64
            l16, q16 = lane % 16, lane // 16
            kk = wave
            expert = fx.Int32(EIDS[mb])
            col = nb * 32
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * (H // 2))
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
            wr = buffer_ops.create_buffer_resource(
                W, max_size=False, num_records_bytes=I * H,
                base_byte_offset=fx.Int64(expert) * (I * H),
            )
            ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=E * I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * (I // 2))
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
            tok = [fx.Int32(IDS[mb * bm + mi * 16 + l16]) & 0xFFFFFF for mi in range_constexpr(active_mr)]
            ad = [(tok[mi] * (H // 2) + kk * (kt * 64) + q16 * 16) // 4 for mi in range_constexpr(active_mr)]
            sd = [tok[mi] * (H // 32) // 4 + kk * kt for mi in range_constexpr(active_mr)]
            wd = [[(((col // 16 + ni) * 2 + gu) * 48 * 1024 + q16 * 256 + l16 * 16) // 4 + kk * kt * 256
                   for gu in range_constexpr(2)] for ni in range_constexpr(2)]
            swd = [((expert * 48 + col // 16 + ni) * 24) * 64 + q16 * 16 + l16 + kk * (kt // 2) * 64
                   for ni in range_constexpr(2)]

            def load(k):
                aa = [buffer_ops.buffer_load(ar, ad[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64)
                      for mi in range_constexpr(active_mr)]
                sa = [(fx.Int32(buffer_ops.buffer_load(sr, sd[mi], vec_width=1, dtype=fx.Int32,
                                                       soffset_bytes=k * 4)) >> (q16 * 8)) & 255
                      for mi in range_constexpr(active_mr)]
                bb = [[buffer_ops.buffer_load(wr, wd[ni][gu], vec_width=4, dtype=fx.Int32,
                                              soffset_bytes=k * 1024, cache_modifier=2)
                       for gu in range_constexpr(2)] for ni in range_constexpr(2)]
                sb = [buffer_ops.buffer_load(ws, swd[ni], vec_width=1, dtype=fx.Int32,
                                             soffset_bytes=(k // 2) * 256)
                      for ni in range_constexpr(2)] if const_expr(k % 2 == 0) else None
                return aa, sa, bb, sb

            acc = [[[None] * 2 for _ in range(2)] for _ in range(active_mr)]
            ring = [load(k) for k in range_constexpr(pf)]
            cur_sb = None
            for k in range_constexpr(kt):
                if const_expr(k + pf < kt):
                    ring.append(load(k + pf))
                aa, sa, bb, sb = ring.pop(0)
                if const_expr(k % 2 == 0):
                    cur_sb = sb
                for mi in range_constexpr(active_mr):
                    for ni in range_constexpr(2):
                        for gu in range_constexpr(2):
                            acc[mi][ni][gu] = _mfma_fp4_nat_t(
                                aa[mi], bb[ni][gu], acc[mi][ni][gu], sa[mi], cur_sb[ni], (k % 2) * 2 + gu
                            )
            flat = [acc[mi][ni][gu] for mi in range(active_mr) for ni in range(2) for gu in range(2)]
            for j in range_constexpr(active_mr * 4):
                llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((wave * active_mr * 4 + j) * 64 + lane) * 16), alignment=16)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if kk == 0:
                vals = [Vec(v) for v in flat]
                for k in range_constexpr(1, 4):
                    for j in range_constexpr(active_mr * 4):
                        other = Vec(llvm.load(
                            T.vec(4, T.f32),
                            _lds_ptr(base, ((k * active_mr * 4 + j) * 64 + lane) * 16),
                            alignment=16,
                        ))
                        vals[j] = vals[j] + other
                for mi in range_constexpr(active_mr):
                    y = [[_swiglu(fx.Float32(vals[mi * 4 + ni * 2][v]), fx.Float32(vals[mi * 4 + ni * 2 + 1][v]))
                          for v in range_constexpr(4)] for ni in range_constexpr(2)]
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
                    row = mb * bm + mi * 16 + l16
                    for ni in range_constexpr(2):
                        pk = _fp4(fx.Int32(0), y[ni][0], y[ni][1], scale, 0)
                        pk = _fp4(pk, y[ni][2], y[ni][3], scale, 1)
                        off = row * (I // 2) + col // 2 + ni * 8 + q16 * 2
                        buffer_ops.buffer_store(pk.to(fx.Int16), qr, off, offset_is_bytes=True, mask=tok[mi] < m)
                    buffer_ops.buffer_store(
                        e.to(fx.Int8), ss, row * (I // 32) + col // 32,
                        offset_is_bytes=True, mask=(tok[mi] < m) & (q16 == 0),
                    )
        return run_routed

    run_r1 = _make_routed(1)
    run_r2 = _make_routed(2) if bm == 32 else None

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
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
            sh_tile(base, bid, A8, AS8, W8, WS8, Q8, S8, m)
        if bid >= nsh:
            rb = bid - nsh
            mb, nb = rb // 24, rb % 24
            if mb * bm < fx.Int32(NV[0]):
                if const_expr(dyn_skip and bm == 32):
                    tok16 = fx.Int32(IDS[mb * 32 + 16]) & 0xFFFFFF
                    if tok16 < m:
                        run_r2(base, mb, nb, A, AS, W, WS, Q, S, IDS, EIDS, m, rows)
                    else:
                        run_r1(base, mb, nb, A, AS, W, WS, Q, S, IDS, EIDS, m, rows)
                elif const_expr(bm == 32):
                    run_r2(base, mb, nb, A, AS, W, WS, Q, S, IDS, EIDS, m, rows)
                else:
                    run_r1(base, mb, nb, A, AS, W, WS, Q, S, IDS, EIDS, m, rows)

    @flyc.jit
    def launch_gemm1_a4w4_small_shared_first(
        A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
        Q: fx.Tensor, S: fx.Tensor, IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W8: fx.Tensor, WS8: fx.Tensor, Q8: fx.Tensor, S8: fx.Tensor,
        m: fx.Int32, rows: fx.Int32, nsh: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            A, AS, W, WS, Q, S, IDS, EIDS, NV,
            A8, AS8, W8, WS8, Q8, S8, m, rows, nsh,
        ).launch(grid=(rows // bm * 24 + nsh, 1, 1), block=(256, 1, 1), stream=stream)

    launch_gemm1_a4w4_small_shared_first.kernel_name = name
    launch_gemm1_a4w4_small_shared_first.bm = bm
    launch_gemm1_a4w4_small_shared_first.sh_bm = sh_bm
    return launch_gemm1_a4w4_small_shared_first


def _compile_shared_g2_tile(*, sh_pf=1, out_cm=2):
    ni, nsb, stride = 4, 2, 260

    @flyc.jit
    def sh_tile(base, bid, A, AS, W, WS, OUT, m):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb, nb = bid // 24, bid % 24
        if mb * 16 < m:
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * I)
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (I // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=H * I)
            sw = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=H * (I // 32))
            out = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * H * 2)
            row0 = mb * 16
            ad0 = ((row0 + l16) * I + q16 * 16) // 4
            sd0 = (row0 + l16) * (I // 32) // 4
            wd = [((nb * 16 + wave * 4 + j) * 6 * 2048 + q16 * 256 + l16 * 16) // 4 for j in range_constexpr(ni)]
            swd = [((nb * 8 + wave * 2 + sj) * 3) * 64 + q16 * 16 + l16 for sj in range_constexpr(nsb)]

            def load_k(k):
                aa = _load8(ar, ad0, k * 128)
                sa = (fx.Int32(buffer_ops.buffer_load(sr, sd0, vec_width=1, dtype=fx.Int32, soffset_bytes=k * 4)) >> (q16 * 8)) & 255
                bb = [_load8(wr, wd[j], k * 2048, 256) for j in range_constexpr(ni)]
                sb = [buffer_ops.buffer_load(sw, swd[sj], vec_width=1, dtype=fx.Int32, soffset_bytes=(k // 2) * 256)
                      for sj in range_constexpr(nsb)] if const_expr(k % 2 == 0) else None
                return aa, sa, bb, sb

            acc = [None] * ni
            ring = [load_k(k) for k in range_constexpr(sh_pf)]
            cur_sb = None
            for k in range_constexpr(6):
                if const_expr(k + sh_pf < 6):
                    ring.append(load_k(k + sh_pf))
                aa, sa, bb, sb = ring.pop(0)
                if const_expr(k % 2 == 0):
                    cur_sb = sb
                for j in range_constexpr(ni):
                    acc[j] = _mfma_fp8_asm(aa, bb[j], acc[j], sa, cur_sb[j // 2], (k % 2) * 2 + (j % 2))
            flat = _hold(acc)
            for j in range_constexpr(ni):
                v = Vec(flat[j])
                col = wave * 64 + j * 16 + l16
                for ii in range_constexpr(4):
                    llvm.StoreOp(_raw(v[ii]), _lds_ptr(base, ((q16 * 4 + ii) * stride + col) * 4))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            for rr in range_constexpr(2):
                row = rr * 8 + tx // 32
                token = row0 + row
                if token < m:
                    col = (tx % 32) * 8
                    v0 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (row * stride + col) * 4), alignment=16))
                    v1 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (row * stride + col + 4) * 4), alignment=16))
                    p0 = v0.to(fx.BFloat16).bitcast(fx.Int32)
                    p1 = v1.to(fx.BFloat16).bitcast(fx.Int32)
                    pk4 = Vec.from_elements([p0[0], p0[1], p1[0], p1[1]], fx.Int32)
                    buffer_ops.buffer_store(pk4, out, (token * H + nb * 256 + col) // 2, cache_modifier=out_cm)

    sh_tile.lds_bytes = 16 * stride * 4
    return sh_tile


@functools.cache
@launcher
def compile_gemm2_shared_first(
    *,
    tn: int = 256,
    bm: int = 32,
    pf: int = 3,
    sh_tn: int = 256,
    sh_bm: int = 16,
    sh_pf: int = 1,
    out_cm: int = 2,
    dyn_skip: bool | None = None,
):
    """Drop-in bit-exact replacement for `gemm2_a4w4_small.compile_gemm2_shared_first`."""
    assert tn == 256 and sh_tn == 256 and bm in (16, 32) and sh_bm == 16 and pf in (2, 3)
    if dyn_skip is None:
        dyn_skip = bm == 32
    ni, nsb, stride = 4, 2, 260
    ds_tag = "_ds" if (dyn_skip and bm == 32) else ""
    name = f"moe_gemm2_a4w4_partials_h6144_i768_bm{bm}_tn256_pf{pf}{ds_tag}_oc{out_cm}_shared_a8w8_tn256_p{sh_pf}_first"
    sh_tile = _compile_shared_g2_tile(sh_pf=sh_pf, out_cm=out_cm)
    lds = 16 * stride * 4

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    def _make_routed(active_mr):
        @flyc.jit
        def run_routed(base, mb, nb, A, AS, W, WS, OUT, IDS, WT, EIDS, m, rows):
            tx = fx.thread_idx.x
            lane, wave = tx % 64, tx // 64
            l16, q16 = lane % 16, lane // 16
            expert = fx.Int32(EIDS[mb])
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=rows * (I // 2))
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=rows * (I // 32))
            wr = buffer_ops.create_buffer_resource(
                W, max_size=False, num_records_bytes=H * I // 2,
                base_byte_offset=fx.Int64(expert) * (H * I // 2),
            )
            sw = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=E * H * (I // 32))
            out = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * 4 * H * 2)

            # Hoist IDS/WT for sub-tile 0 before K-loop
            row_0, row_1 = tx // 32, 8 + tx // 32
            pk0 = fx.Int32(IDS[mb * bm + row_0])
            pk1 = fx.Int32(IDS[mb * bm + row_1])
            tok0, slot0 = pk0 & 0xFFFFFF, pk0.shrui(fx.Int32(24))
            tok1, slot1 = pk1 & 0xFFFFFF, pk1.shrui(fx.Int32(24))
            wt0 = fx.Float32(WT[mb * bm + row_0])
            wt1 = fx.Float32(WT[mb * bm + row_1])

            ad = [((mb * bm + mi * 16 + l16) * (I // 2) + q16 * 16) // 4 for mi in range_constexpr(active_mr)]
            sd = [(mb * bm + mi * 16 + l16) * (I // 32) // 4 for mi in range_constexpr(active_mr)]
            wd = [((nb * 16 + wave * 4 + j) * 6 * 1024 + q16 * 256 + l16 * 16) // 4 for j in range_constexpr(ni)]
            swd = [((expert * (H // 32) + nb * 8 + wave * 2 + sj) * 3) * 64 + q16 * 16 + l16 for sj in range_constexpr(nsb)]

            def load_k(k):
                aa = [buffer_ops.buffer_load(ar, ad[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64) for mi in range_constexpr(active_mr)]
                sa = [(fx.Int32(buffer_ops.buffer_load(sr, sd[mi], vec_width=1, dtype=fx.Int32, soffset_bytes=k * 4)) >> (q16 * 8)) & 255
                      for mi in range_constexpr(active_mr)]
                bb = [buffer_ops.buffer_load(wr, wd[j], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 1024, cache_modifier=2) for j in range_constexpr(ni)]
                sb = [buffer_ops.buffer_load(sw, swd[sj], vec_width=1, dtype=fx.Int32, soffset_bytes=(k // 2) * 256)
                      for sj in range_constexpr(nsb)] if const_expr(k % 2 == 0) else None
                return aa, sa, bb, sb

            acc = [[None] * ni for _ in range(active_mr)]
            ring = [load_k(k) for k in range_constexpr(pf)]
            cur_sb = None
            for k in range_constexpr(6):
                if const_expr(k + pf < 6):
                    ring.append(load_k(k + pf))
                aa, sa, bb, sb = ring.pop(0)
                if const_expr(k % 2 == 0):
                    cur_sb = sb
                for mi in range_constexpr(active_mr):
                    for j in range_constexpr(ni):
                        acc[mi][j] = _mfma_fp4_asm(aa[mi], bb[j], acc[mi][j], sa[mi], cur_sb[j // 2], (k % 2) * 2 + (j % 2))

            flat_all = _hold([acc[mi][j] for mi in range(active_mr) for j in range(ni)])
            for mi in range_constexpr(active_mr):
                if const_expr(mi > 0):
                    fx.gpu.barrier()
                for j in range_constexpr(ni):
                    v = Vec(flat_all[mi * ni + j])
                    col = wave * 64 + j * 16 + l16
                    for ii in range_constexpr(4):
                        llvm.StoreOp(_raw(v[ii]), _lds_ptr(base, ((q16 * 4 + ii) * stride + col) * 4))
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                if const_expr(mi == 0):
                    for r_row, tok_r, slot_r, wt_r in ((row_0, tok0, slot0, wt0), (row_1, tok1, slot1, wt1)):
                        if tok_r < m:
                            col = (tx % 32) * 8
                            v0 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (r_row * stride + col) * 4), alignment=16))
                            v1 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (r_row * stride + col + 4) * 4), alignment=16))
                            p0 = (v0 * wt_r).to(fx.BFloat16).bitcast(fx.Int32)
                            p1 = (v1 * wt_r).to(fx.BFloat16).bitcast(fx.Int32)
                            pk4 = Vec.from_elements([p0[0], p0[1], p1[0], p1[1]], fx.Int32)
                            buffer_ops.buffer_store(pk4, out, ((tok_r * 4 + slot_r) * H + nb * 256 + col) // 2, cache_modifier=out_cm)
                else:
                    for r_row in (row_0, row_1):
                        idx_r = mb * bm + 16 + r_row
                        pk_r = fx.Int32(IDS[idx_r])
                        tok_r, slot_r = pk_r & 0xFFFFFF, pk_r.shrui(fx.Int32(24))
                        if tok_r < m:
                            wt_r = fx.Float32(WT[idx_r])
                            col = (tx % 32) * 8
                            v0 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (r_row * stride + col) * 4), alignment=16))
                            v1 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (r_row * stride + col + 4) * 4), alignment=16))
                            p0 = (v0 * wt_r).to(fx.BFloat16).bitcast(fx.Int32)
                            p1 = (v1 * wt_r).to(fx.BFloat16).bitcast(fx.Int32)
                            pk4 = Vec.from_elements([p0[0], p0[1], p1[0], p1[1]], fx.Int32)
                            buffer_ops.buffer_store(pk4, out, ((tok_r * 4 + slot_r) * H + nb * 256 + col) // 2, cache_modifier=out_cm)
        return run_routed

    run_r1 = _make_routed(1)
    run_r2 = _make_routed(2) if bm == 32 else None

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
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
            rb = bid - nsh
            mb, nb = rb // 24, rb % 24
            if mb * bm < fx.Int32(NV[0]):
                if const_expr(dyn_skip and bm == 32):
                    tok16 = fx.Int32(IDS[mb * 32 + 16]) & 0xFFFFFF
                    if tok16 < m:
                        run_r2(base, mb, nb, A, AS, W, WS, OUT, IDS, WT, EIDS, m, rows)
                    else:
                        run_r1(base, mb, nb, A, AS, W, WS, OUT, IDS, WT, EIDS, m, rows)
                elif const_expr(bm == 32):
                    run_r2(base, mb, nb, A, AS, W, WS, OUT, IDS, WT, EIDS, m, rows)
                else:
                    run_r1(base, mb, nb, A, AS, W, WS, OUT, IDS, WT, EIDS, m, rows)

    @flyc.jit
    def launch_gemm2_a4w4_small_shared_first(
        A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
        OUT: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W8: fx.Tensor, WS8: fx.Tensor, OUT8: fx.Tensor,
        m: fx.Int32, rows: fx.Int32, nsh: fx.Int32, stream: fx.Stream,
    ):
        kernel(A, AS, W, WS, OUT, IDS, WT, EIDS, NV, A8, AS8, W8, WS8, OUT8, m, rows, nsh).launch(
            grid=(rows // bm * 24 + nsh, 1, 1), block=(256, 1, 1), stream=stream
        )

    launch_gemm2_a4w4_small_shared_first.kernel_name = name
    launch_gemm2_a4w4_small_shared_first.bm = bm
    launch_gemm2_a4w4_small_shared_first.sh_bm = 16
    launch_gemm2_a4w4_small_shared_first.sh_tn = 256
    return launch_gemm2_a4w4_small_shared_first


def small_config_for(n: int):
    """Recommended drop-in dispatch for `experts_a4w4_small.small_config_for`."""
    return 4, (16 if n <= 128 else 32)


def shared_fold_tile_for(n: int):
    """Recommended drop-in dispatch for `experts_a4w4_small.shared_fold_tile_for`."""
    if n <= 96:
        return 16, 4, 2
    if n <= 128:
        return 16, 2, 2
    return 32, 4, 1
