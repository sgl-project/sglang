# SPDX-License-Identifier: Apache-2.0
"""FlyDSL MXFP8 lm_head shard GEMM for gfx950: out [M, 50016] bf16 = X_q [M, 6144] @ W_q [50016, 6144]^T.

Uses v_mfma_scale_f32_16x16x128_f8f6f4 with 2x less weight HBM traffic (317 MB vs 615 MB) and 4x fewer MFMAs
than BF16 n50016_k6144. Supports both contiguous output and RowAllToAll publish epilogue.
- MH=1 (4 waves/WG, 256 VGPRs/wave): double-buffers W LDS reads + overlaps next DMA with MFMAs (1.86x-1.98x).
- MH=2 (8 waves/WG, 128 VGPRs/wave): single-buffered W + chunked X (zero VGPR spills) + overlapped DMA (1.74x-1.89x).
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ods
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.gemm.common.mxfp8_gemm_4wave import _acc_read, _cvt_pk_bf16
from sgl_amd_mono.ops.gemm.common.mxfp8_gemm_decode import _pack8, _pin_accumulators
from sgl_amd_mono.ops.gemm.minimax_m31.bf16.n50016_k6144.publish import SYS_CM, flag_add
from .reference import K, N

G16 = N // 16         # 3126 16-row vocab groups
NB = K // 128         # 48 128-K blocks
K4_BLOCKS = K // 512  # 12 4x128-K scale blocks
NWV = 4
W_CM = 2              # non-temporal weight loads
MT_MAX = 8


def _raw(v):
    if not isinstance(v, ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


def _sb():
    fx.rocdl.sched_barrier(0)


def _lds_ptr(byte_addr):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(byte_addr)))


def _mfma_mxfp8(w_op, x_op, acc, sw, sx, sel_lo, sel_hi):
    """v_mfma_scale_f32_16x16x128_f8f6f4 pinned in AGPR; byte = sel_lo + 2 * sel_hi."""
    src2 = "$0" if acc is not None else "0"
    asm = (
        f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {src2}, $3, $4 "
        f"op_sel:[{sel_lo},{sel_lo},0] op_sel_hi:[{sel_hi},{sel_hi},0] cbsz:0 blgp:0"
    )
    ops = [
        fx.as_ir_value(w_op),
        fx.as_ir_value(x_op),
        fx.as_ir_value(sw),
        fx.as_ir_value(sx),
    ]
    cons = "=a,v,v,v,v"
    if acc is not None:
        ops.append(fx.as_ir_value(acc))
        cons += ",0"
    return llvm.inline_asm(Vec.make_type(4, fx.Float32), ops, asm, cons, has_side_effects=True)


def _ring_depth(mt: int, mh: int, tiles: int) -> int:
    if mh == 2:
        return 2
    if tiles == 256:
        return 4 if mt <= 6 else 3
    return 3 if mt <= 6 else 2


@functools.cache
def compile_mxfp8_gemm_n50016_k6144(mt: int, mh: int = 1, tiles: int = 256, publish: bool = False):
    TILES = tiles
    NRB = G16 // TILES
    NBIG = G16 - NRB * TILES
    NR = NRB + 1
    NRW = (NR + NWV - 1) // NWV
    MT, MH = mt, mh
    NWT = NWV * MH
    MTT = MT * MH
    R = _ring_depth(MT, MH, TILES)
    TM = 16 * MTT
    XD = MTT * 2
    XPW = (XD + NWT - 1) // NWT
    PER = NRW * 2 // MH + XPW
    WF = NR + 1
    SLOT = (WF + MTT) * 2048
    USE_LDS_EPI = (TILES == 200 and MH == 2)
    LDS = max(R * SLOT, TM * 256 * 2) if USE_LDS_EPI else R * SLOT
    assert 1 <= MT <= MT_MAX and LDS <= 160 * 1024 and (R - 1) * PER <= 63, (LDS, R, PER)

    @fx.struct
    class Shared:
        buf: fx.Array[fx.Uint8, LDS, 16]

    name = f"mxfp8_gemm_n50016_k6144_t{TILES}_tm{TM}_r{R}_w{NWT}" + ("_pub" if publish else "")

    def body(arg_x, arg_xs, arg_w, arg_ws, arg_y, i32_m, i32_m16, i32_mtiles, y_cm):
        tx, bid = fx.thread_idx.x, fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave_all = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        wave = wave_all % NWV
        mhalf = wave_all // NWV

        xcd = bid % 8
        j = bid // 8
        t = (j // i32_mtiles) * 8 + xcd
        m0 = (j % i32_mtiles) * TM
        big = t < NBIG
        n0 = big.select(t * (16 * NR), t * (16 * NRB) + NBIG * 16)
        nfrag = big.select(fx.Int32(NR), fx.Int32(NRB))
        g = lane // 16
        l16 = lane % 16
        r8 = lane // 8

        xr = buffer_ops.create_buffer_resource_from_addr(arg_x, num_records_bytes=fx.Int64(i32_m) * fx.Int64(K))
        xsr = buffer_ops.create_buffer_resource_from_addr(arg_xs, num_records_bytes=fx.Int64(i32_m16) * fx.Int64(K4_BLOCKS * 256))
        wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=fx.Int64(N) * fx.Int64(K))
        wsr = buffer_ops.create_buffer_resource_from_addr(arg_ws, num_records_bytes=fx.Int64(G16) * fx.Int64(K4_BLOCKS * 256))
        yr = buffer_ops.create_buffer_resource_from_addr(arg_y, num_records_bytes=fx.Int64(i32_m) * fx.Int64(N * 2))
        lds_base = fx.Int32(fx.ptrtoint(smem.buf.ptr))

        w_src, w_dst = [], []
        for i in range_constexpr(NRW):
            rn = wave + i * NWV
            ok = rn < nfrag
            for jq in range_constexpr(2 // MH):
                jj = mhalf + jq if MH == 2 else jq
                pc = (lane % 8) ^ ((r8 // 2) + jj * 4)
                off = (n0 // 16 + rn) * (K * 16) + (jj * 8 + r8) * 128 + pc * 16
                w_src.append(ok.select(off, fx.Int32(0x70000000)))
                w_dst.append((ok.select(rn, fx.Int32(NR)) * 2 + jj) * 1024)

        x_src, x_dst = [], []
        for i in range_constexpr(XPW):
            d = wave_all + i * NWT
            d = (d < XD).select(d, fx.Int32(XD - 1))
            jx = d % 2
            row = m0 + (d // 2) * 16 + jx * 8 + r8
            row = (row < i32_m).select(row, i32_m - 1)
            px = (lane % 8) ^ ((r8 // 2) + jx * 4)
            x_src.append(row * K + px * 16)
            x_dst.append((WF * 2 + d) * 1024)

        aux_w = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), W_CM)
        aux_x = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)

        def issue(rs, dst, src, b, soff, aux):
            d = fx.Int32(fx.rocdl.readfirstlane(T.i32, lds_base + (b % R) * SLOT + dst))
            lp = fx.to_llvm_ptr(fx.inttoptr(fx.PointerType.get(T.i8, fx.AddressSpace.Shared), fx.Int64(d)))
            _rocdl_ods.raw_ptr_buffer_load_async_lds(
                rs, lp, fx.Int32(16).ir_value(), fx.Int32(src).ir_value(),
                fx.Int32(soff).ir_value(), fx.Int32(0).ir_value(), aux=aux,
            )

        def dma(b):
            for q in range_constexpr(NRW * 2 // MH):
                issue(wr, w_dst[q], w_src[q], b, b * 2048, aux_w)
            for q in range_constexpr(XPW):
                issue(xr, x_dst[q], x_src[q], b, b * 128, aux_x)

        ws_base = []
        for i in range_constexpr(NRW):
            rn = wave + i * NWV
            ok = rn < nfrag
            grp = ok.select(n0 // 16 + rn, fx.Int32(0))
            ws_base.append(grp * (K4_BLOCKS * 64) + lane)

        xs_base = []
        for m in range_constexpr(MT):
            mg = m0 // 16 + mhalf * MT + m
            safe_mg = (mg < i32_m16).select(mg, fx.Int32(0))
            xs_base.append(safe_mg * (K4_BLOCKS * 64) + lane)

        def load_scales(k4):
            w_sc = [
                fx.Int32(buffer_ops.buffer_load(wsr, ws_base[i] + k4 * 64, vec_width=1, dtype=fx.Int32, cache_modifier=W_CM))
                for i in range_constexpr(NRW)
            ]
            x_sc = [
                fx.Int32(buffer_ops.buffer_load(xsr, xs_base[m] + k4 * 64, vec_width=1, dtype=fx.Int32))
                for m in range_constexpr(MT)
            ]
            return w_sc, x_sc

        wpos = [(wave + i * NWV < NR).select(wave + i * NWV, fx.Int32(NR)) for i in range_constexpr(NRW)]
        r8r = l16 % 8
        hh = l16 // 8
        rd_off = [hh * 1024 + (r8r * 8 + ((kk * 4 + g) ^ ((r8r // 2) + hh * 4))) * 16 for kk in range_constexpr(2)]

        def rd_op(b, pos):
            base = lds_base + (b % R) * SLOT + pos * 2048
            h0 = llvm.load(T.vec(4, T.i32), _lds_ptr(base + rd_off[0]), alignment=16)
            h1 = llvm.load(T.vec(4, T.i32), _lds_ptr(base + rd_off[1]), alignment=16)
            return _pack8(h0, h1)

        def barrier():
            llvm.inline_asm(None, [], "s_barrier", "~{memory}", has_side_effects=True)

        for b in range_constexpr(R):
            dma(b)
        _sb()
        fx.rocdl.s_waitcnt(vmcnt=(R - 1) * PER)
        barrier()
        _sb()

        acc = [[None for _ in range_constexpr(MT)] for _ in range_constexpr(NRW)]

        if const_expr(MH == 1):
            # 4 waves/WG (256 VGPRs/wave): double-buffer W LDS reads + overlap next DMA with MFMAs
            P = (MT + 1) // 2 if MT >= 5 else MT
            ws_cur, xs_cur = load_scales(0)
            wv_cur = [rd_op(0, wpos[i]) for i in range_constexpr(NRW)]
            for b in range_constexpr(NB):
                sel_lo = b & 1
                sel_hi = (b >> 1) & 1
                if const_expr(b > 0 and b % 4 == 0):
                    ws_cur, xs_cur = load_scales(b // 4)
                xv0 = [rd_op(b, WF + m) for m in range_constexpr(0, P)]
                _sb()
                if const_expr(P == MT and b + 1 < NB):
                    fx.rocdl.s_waitcnt(lgkmcnt=0, vmcnt=(min(b + R - 1, NB - 1) - (b + 1)) * PER)
                    barrier()
                    _sb()
                    if const_expr(b + R < NB):
                        dma(b + R)
                    _sb()
                    wv_next = [rd_op(b + 1, wpos[i]) for i in range_constexpr(NRW)]
                    _sb()
                for i in range_constexpr(NRW):
                    for m in range_constexpr(0, P):
                        acc[i][m] = _mfma_mxfp8(wv_cur[i], xv0[m], acc[i][m], ws_cur[i], xs_cur[m], sel_lo, sel_hi)
                if const_expr(P < MT):
                    _sb()
                    xv1 = [rd_op(b, WF + m) for m in range_constexpr(P, MT)]
                    _sb()
                    if const_expr(b + 1 < NB):
                        fx.rocdl.s_waitcnt(lgkmcnt=0, vmcnt=(min(b + R - 1, NB - 1) - (b + 1)) * PER)
                        barrier()
                        _sb()
                        if const_expr(b + R < NB):
                            dma(b + R)
                        _sb()
                        wv_next = [rd_op(b + 1, wpos[i]) for i in range_constexpr(NRW)]
                        _sb()
                    for i in range_constexpr(NRW):
                        for m in range_constexpr(P, MT):
                            acc[i][m] = _mfma_mxfp8(wv_cur[i], xv1[m - P], acc[i][m], ws_cur[i], xs_cur[m], sel_lo, sel_hi)
                _sb()
                if const_expr(b + 1 < NB):
                    wv_cur = wv_next
        else:
            # 8 waves/WG (128 VGPRs/wave): single-buffered W (zero VGPR spills!) + overlapped next DMA
            P = (MT + 1) // 2 if MT >= 5 else MT
            for b in range_constexpr(NB):
                sel_lo = b & 1
                sel_hi = (b >> 1) & 1
                if const_expr(b % 4 == 0):
                    ws_cur, xs_cur = load_scales(b // 4)
                _sb()
                wv = [rd_op(b, wpos[i]) for i in range_constexpr(NRW)]
                xv0 = [rd_op(b, WF + mhalf * MT + m) for m in range_constexpr(0, P)]
                _sb()
                if const_expr(P == MT and b + 1 < NB):
                    fx.rocdl.s_waitcnt(lgkmcnt=0, vmcnt=(min(b + R - 1, NB - 1) - (b + 1)) * PER)
                    barrier()
                    _sb()
                    if const_expr(b + R < NB):
                        dma(b + R)
                    _sb()
                for i in range_constexpr(NRW):
                    for m in range_constexpr(0, P):
                        acc[i][m] = _mfma_mxfp8(wv[i], xv0[m], acc[i][m], ws_cur[i], xs_cur[m], sel_lo, sel_hi)
                if const_expr(P < MT):
                    _sb()
                    xv1 = [rd_op(b, WF + mhalf * MT + m) for m in range_constexpr(P, MT)]
                    _sb()
                    if const_expr(b + 1 < NB):
                        fx.rocdl.s_waitcnt(lgkmcnt=0, vmcnt=(min(b + R - 1, NB - 1) - (b + 1)) * PER)
                        barrier()
                        _sb()
                        if const_expr(b + R < NB):
                            dma(b + R)
                        _sb()
                    for i in range_constexpr(NRW):
                        for m in range_constexpr(P, MT):
                            acc[i][m] = _mfma_mxfp8(wv[i], xv1[m - P], acc[i][m], ws_cur[i], xs_cur[m], sel_lo, sel_hi)
                _sb()

        flat = [acc[i][m] for i in range_constexpr(NRW) for m in range_constexpr(MT)]
        pinned = _pin_accumulators(flat)
        idx = 0
        for i in range_constexpr(NRW):
            for m in range_constexpr(MT):
                acc[i][m] = pinned[idx]
                idx += 1

        if const_expr(USE_LDS_EPI):
            fx.rocdl.s_waitcnt(lgkmcnt=0, vmcnt=0)
            barrier()
            out_view = fx.make_view(fx.recast_iter(fx.Int32, smem.buf.ptr), fx.make_layout(TM * 128, 1))
            out8 = fx.logical_divide(out_view, fx.make_layout(2, 1))
            out16 = fx.logical_divide(out_view, fx.make_layout(4, 1))
            atom8 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)
            atom16 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            for i in range_constexpr(NRW):
                rn = wave + i * NWV
                for m in range_constexpr(MT):
                    r = (mhalf * MT + m) * 16 + l16
                    c = rn * 16 + g * 4
                    a = acc[i][m]
                    pk0 = _cvt_pk_bf16(_acc_read(a, 0), _acc_read(a, 1))
                    pk1 = _cvt_pk_bf16(_acc_read(a, 2), _acc_read(a, 3))
                    pk = Vec.from_elements([pk0, pk1], fx.Int32)
                    phys = (r * 128 + c // 2) ^ ((r % 8) * 4)
                    rmem = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
                    rmem.store(pk)
                    fx.copy(atom8, rmem, fx.slice(out8, (None, phys // 2)))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            barrier()
            for it in range_constexpr((TM * 256 // 8 + 64 * NWT - 1) // (64 * NWT)):
                v = tx + it * (64 * NWT)
                r = v // 32
                c = (v % 32) * 8
                phys = (r * 128 + c // 2) ^ ((r % 8) * 4)
                rmem = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                fx.copy(atom16, fx.slice(out16, (None, phys // 4)), rmem)
                val = Vec(rmem.load())
                buffer_ops.buffer_store(
                    val, yr, (m0 + r) * (N // 2) + (n0 + c) // 2,
                    mask=(r < TM) & (m0 + r < i32_m) & (c < nfrag * 16), cache_modifier=y_cm,
                )
        else:
            for i in range_constexpr(NRW):
                rn = wave + i * NWV
                n = n0 + rn * 16 + g * 4
                for m in range_constexpr(MT):
                    r = m0 + (mhalf * MT + m) * 16 + l16
                    a = acc[i][m]
                    pk0 = _cvt_pk_bf16(_acc_read(a, 0), _acc_read(a, 1))
                    pk1 = _cvt_pk_bf16(_acc_read(a, 2), _acc_read(a, 3))
                    pk = Vec.from_elements([pk0, pk1], fx.Int32)
                    buffer_ops.buffer_store(
                        pk, yr, r * (N // 2) + n // 2,
                        mask=(rn < nfrag) & (r < i32_m), cache_modifier=y_cm,
                    )

    if publish:
        @flyc.kernel(name=name, known_block_size=[64 * NWT, 1, 1])
        def kernel_pub(
            arg_x: fx.Int64, arg_xs: fx.Int64, arg_w: fx.Int64, arg_ws: fx.Int64,
            arg_pool: fx.Int64, i32_m: fx.Int32, i32_m16: fx.Int32, i32_mtiles: fx.Int32,
            counter: fx.Tensor, i64_slot_bytes: fx.Int64, arg_flag: fx.Int64,
        ):
            slot = fx.Int32(counter[0]) & 1
            body(arg_x, arg_xs, arg_w, arg_ws, arg_pool + fx.Int64(slot) * i64_slot_bytes,
                 i32_m, i32_m16, i32_mtiles, SYS_CM)
            nwg = TILES * i32_mtiles
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            if fx.thread_idx.x == 0:
                ticket = flag_add(arg_flag + 4, 1)
                if ticket == nwg - 1:
                    flag_add(arg_flag + 4, -nwg)
                    seq = fx.Int32(counter[0]) + 1
                    counter[0] = seq
                    fr = buffer_ops.create_buffer_resource_from_addr(arg_flag, num_records_bytes=64)
                    buffer_ops.buffer_store(seq, fr, 0, cache_modifier=SYS_CM)

        @flyc.jit
        def launch_pub(
            arg_x: fx.Int64, arg_xs: fx.Int64, arg_w: fx.Int64, arg_ws: fx.Int64,
            arg_pool: fx.Int64, i32_m: fx.Int32, i32_m16: fx.Int32, i32_mtiles: fx.Int32,
            counter: fx.Tensor, i64_slot_bytes: fx.Int64, arg_flag: fx.Int64, stream: fx.Stream,
        ):
            kernel_pub(
                arg_x, arg_xs, arg_w, arg_ws, arg_pool, i32_m, i32_m16, i32_mtiles,
                counter, i64_slot_bytes, arg_flag,
            ).launch(grid=(TILES * i32_mtiles, 1, 1), block=(64 * NWT, 1, 1), stream=stream)

        return launch_pub

    @flyc.kernel(name=name, known_block_size=[64 * NWT, 1, 1])
    def kernel_plain(
        arg_x: fx.Int64, arg_xs: fx.Int64, arg_w: fx.Int64, arg_ws: fx.Int64,
        arg_y: fx.Int64, i32_m: fx.Int32, i32_m16: fx.Int32, i32_mtiles: fx.Int32,
    ):
        body(arg_x, arg_xs, arg_w, arg_ws, arg_y, i32_m, i32_m16, i32_mtiles, 0)

    @flyc.jit
    def launch_plain(
        arg_x: fx.Int64, arg_xs: fx.Int64, arg_w: fx.Int64, arg_ws: fx.Int64,
        arg_y: fx.Int64, i32_m: fx.Int32, i32_m16: fx.Int32, i32_mtiles: fx.Int32, stream: fx.Stream,
    ):
        kernel_plain(arg_x, arg_xs, arg_w, arg_ws, arg_y, i32_m, i32_m16, i32_mtiles).launch(
            grid=(TILES * i32_mtiles, 1, 1), block=(64 * NWT, 1, 1), stream=stream
        )

    return launch_plain
