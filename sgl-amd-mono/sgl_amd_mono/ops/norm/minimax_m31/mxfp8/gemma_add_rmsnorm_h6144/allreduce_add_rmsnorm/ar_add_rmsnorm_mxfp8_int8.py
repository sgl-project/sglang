# SPDX-License-Identifier: Apache-2.0
"""TP4 Dense FFN INT8-b32 AR + owned_residual + Phase-2 EXACT MXFP8 All-Gather (rows 128..1024).
Replaces uncompressed BF16 AR on Layers 0, 1, 2 AND preserves the owned_residual invariant!"""
import os
import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, Vector as Vec

from ..add_rmsnorm.add_rmsnorm_mxfp8 import (
    NT as CODE_NT, _block_sum, _code_off, _codes, _e8m0, _scale_off, _set_fp16_ovfl,
)
from ..add_rmsnorm.common import (
    PRELOAD_HINTS, H, bf16x8, pk_bf16, rsqrt_rn, seq_sum_sq, swap_xor1, wave_sum_lane63, xcd_grid, xcd_row,
)
from .ar_add_rmsnorm_register import (
    MAX_ROWS as REG_MAX_ROWS, RED_OFF as REG_RED_OFF, STG_OFF as REG_STG_OFF,
    register_arrive, register_publish, register_wait_pullers, register_wait_reduced,
)
from .ar_add_rmsnorm_stream import (
    MAX_ROWS as STM_MAX_ROWS, RED_OFF as STM_RED_OFF, STG_OFF as STM_STG_OFF,
    publish_stream, sub_rows, wait_reduced_stream,
)
from .common import SYS, WORLD, arrive, sel4, wait_pullers
from .int8_b32 import int8_b32_fetch_wave, int8_b32_store, sum4_int8_to_f32

NW = 8
NT = 64 * NW
ROWB = H * 2


def compile_ar_mxfp8_reg_int8(rpw: int = 1, use_e8m0: bool = False, owned_res: bool = True):
    R = rpw
    codec = "e8m0" if use_e8m0 else "bf16s"
    mode = "own" if owned_res else "fullres"
    name = f"ar_mxfp8_reg_int8_{codec}_{mode}_r{R}_v161_h6144_ranks4_v189_v189"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 32]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        i32_rows: fx.Int32, i32_q: fx.Int32, i32_me: fx.Int32, i32_sr: fx.Int32, i32_sx: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64, arg_b1: fx.Int64, arg_b2: fx.Int64, arg_b3: fx.Int64,
        arg_r: fx.Int64, arg_w: fx.Int64, arg_res: fx.Int64, arg_q: fx.Int64, arg_s: fx.Int64,
        i64_q_bytes: fx.Int64, i64_s_bytes: fx.Int64, arg_cnt: fx.Int64, i32_eps: fx.Int32,
    ):
        tx, b = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me, q = i32_me, i32_q
        g = (q + R - 1) // R
        reducer = b < g
        puller = b >= g
        k = b - g
        one, zero = fx.Int32(1), fx.Int32(0)
        ci = (k >= g).select(one, zero) + (k >= 2 * g).select(one, zero)
        c = reducer.select(me, (me + 1 + ci) % WORLD)
        j0 = reducer.select(b, k - ci * g) * R
        rw0 = c * q + j0
        if (j0 < q) & (rw0 < i32_rows):
            _set_fp16_ovfl()
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            bs = (arg_b0, arg_b1, arg_b2, arg_b3)
            mine = sel4(me, *bs)
            cr = buffer_ops.create_buffer_resource_from_addr(arg_cnt, num_records_bytes=REG_MAX_ROWS * 4)
            e = fx.Int32(buffer_ops.buffer_load(cr, rw0, vec_width=1, dtype=fx.Int32, cache_modifier=0x10)) + 1
            has1 = tx < 256
            always = fx.Boolean(True)
            rws = [rw0 + r for r in range_constexpr(R)]
            oks = [(j0 + r < q) & (rws[r] < i32_rows) for r in range_constexpr(R)]
            rowoffs = [fx.Int64(rws[r]) * ROWB for r in range_constexpr(R)]
            odd = (lane & 1) == 1
            p = tx // 2 + odd.select(fx.Int32(256), fx.Int32(0))
            m_q = ((lane & 1) == 0) | has1
            q4 = lane % 4
            g_col = tx // 4 + (q4 == 1).select(fx.Int32(128), fx.Int32(0))
            m_s = (q4 == 0) | ((q4 == 1) & has1)

            def row(base, cm, m):
                rs = buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                return [
                    Vec(buffer_ops.buffer_load(rs, (tx + 512 * h) * 4, vec_width=4, dtype=fx.Int32,
                                               mask=m if h == 0 else m & has1, cache_modifier=cm))
                    for h in range_constexpr(2)
                ]

            def store_row(vals, base, m, cm):
                rs = buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                for h in range_constexpr(2):
                    buffer_ops.buffer_store(vals[h], rs, (tx + 512 * h) * 4,
                                            mask=m if h == 0 else m & has1, cache_modifier=cm)

            def _norm_quant_all(part_arr, s_list, wvf):
                acc = [wave_sum_lane63(seq_sum_sq(s_list[r][0] + s_list[r][1])) for r in range_constexpr(R)]
                for r in range_constexpr(R):
                    if lane == 63:
                        part_arr[r * NW + wave] = acc[r]
                fx.gpu.barrier()
                pieces, scs = [], []
                for r in range_constexpr(R):
                    rstd = rsqrt_rn(_block_sum([part_arr[r * NW + n] for n in range_constexpr(NW)]), i32_eps.bitcast(fx.Float32))
                    codes, sbs = [], []
                    for h in range_constexpr(2):
                        y = [(s_list[r][h][n] * rstd) * (wvf[h][n] + fx.Float32(1.0)) for n in range_constexpr(8)]
                        sb, rescale = _e8m0(y)
                        codes.append(_codes(y, rescale))
                        sbs.append(fx.Int32(sb.to(fx.Int32)))
                    recv = swap_xor1([odd.select(codes[0][n], codes[1][n]) for n in range_constexpr(2)])
                    piece = Vec.from_elements([
                        odd.select(recv[0], codes[0][0]), odd.select(recv[1], codes[0][1]),
                        odd.select(codes[1][0], recv[0]), odd.select(codes[1][1], recv[1]),
                    ], fx.Int32)
                    swapped = swap_xor1([sbs[1] if odd else sbs[0]])[0]
                    s0 = odd.select(swapped, sbs[0])
                    s1 = odd.select(sbs[1], swapped)
                    sc = (s0 if q4 == 0 else s1).to(fx.Uint8)
                    pieces.append(piece)
                    scs.append(sc)
                return pieces, scs

            local = [row(arg_x + fx.Int64(rws[r]) * fx.Int64(i32_sx * 2), 0, oks[r]) for r in range_constexpr(R)]
            qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
            sr = buffer_ops.create_buffer_resource_from_addr(arg_s, num_records_bytes=i64_s_bytes)

            if puller:
                for r in range_constexpr(R):
                    for h in range_constexpr(2):
                        m_st = oks[r] if h == 0 else (oks[r] & has1)
                        int8_b32_store(local[r][h], mine + REG_STG_OFF + rowoffs[r], tx + 512 * h, m_st, use_e8m0)
                fx.rocdl.s_waitcnt(vmcnt=0)
                register_arrive(*bs, c, me, rw0, wave, e, always)
                if const_expr(owned_res):
                    register_wait_reduced(mine, rw0, wave, e)
                    for r in range_constexpr(R):
                        src_rs = buffer_ops.create_buffer_resource_from_addr(sel4(c, *bs) + REG_RED_OFF + fx.Int64(j0 + r) * ROWB, num_records_bytes=ROWB)
                        piece = Vec(buffer_ops.buffer_load(src_rs, p * 4, vec_width=4, dtype=fx.Int32, mask=m_q & oks[r], cache_modifier=SYS))
                        sc = buffer_ops.buffer_load(src_rs, fx.Int32(6144) + g_col, vec_width=1, dtype=fx.Uint8, mask=m_s & oks[r], cache_modifier=SYS)
                        buffer_ops.buffer_store(piece, qr, _code_off(rws[r], p) // 4, mask=m_q & oks[r], cache_modifier=CODE_NT)
                        buffer_ops.buffer_store(sc, sr, _scale_off(rws[r], g_col), mask=m_s & oks[r], cache_modifier=CODE_NT)
                else:
                    wv = row(arg_w, 0, always)
                    wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
                    register_wait_reduced(mine, rw0, wave, e)
                    s_list = []
                    for r in range_constexpr(R):
                        res_pk = row(sel4(c, *bs) + REG_RED_OFF + fx.Int64(j0 + r) * ROWB, SYS, oks[r])
                        store_row(res_pk, arg_res + rowoffs[r], oks[r], 0)
                        s_list.append([bf16x8(res_pk[h]) for h in range_constexpr(2)])
                    pieces, scs = _norm_quant_all(part, s_list, wvf)
                    for r in range_constexpr(R):
                        buffer_ops.buffer_store(pieces[r], qr, _code_off(rws[r], p) // 4, mask=m_q & oks[r], cache_modifier=CODE_NT)
                        buffer_ops.buffer_store(scs[r], sr, _scale_off(rws[r], g_col), mask=m_s & oks[r], cache_modifier=CODE_NT)
                buffer_ops.buffer_store(e, cr, rw0, mask=tx == 0, cache_modifier=0x10)

            if reducer:
                rv = [row(arg_r + fx.Int64(rws[r]) * fx.Int64(i32_sr * 2), 0, oks[r]) for r in range_constexpr(R)]
                wv = row(arg_w, 0, always)
                wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
                register_wait_pullers(mine, me, rw0, wave, e, always)
                rot = wave % (WORLD - 1)
                peers = [
                    [
                        [
                            int8_b32_fetch_wave(
                                sel4((me + 1 + (t + rot) % (WORLD - 1)) % WORLD, *bs) + REG_STG_OFF + rowoffs[r],
                                tx + 512 * h,
                                oks[r] if h == 0 else (oks[r] & has1),
                            )
                            for t in range_constexpr(WORLD - 1)
                        ]
                        for h in range_constexpr(2)
                    ]
                    for r in range_constexpr(R)
                ]
                s_list, res_pks = [], []
                for r in range_constexpr(R):
                    sr_r, rp_r = [], []
                    for h in range_constexpr(2):
                        sf = sum4_int8_to_f32(local[r][h], peers[r][h], tx + 512 * h, rot, use_e8m0)
                        rvf = bf16x8(rv[r][h])
                        sv = [sf[n] + rvf[n] for n in range_constexpr(8)]
                        sr_r.append(sv)
                        rp_r.append(Vec.from_elements([pk_bf16(sv[2 * n], sv[2 * n + 1]) for n in range_constexpr(4)], fx.Int32))
                    s_list.append(sr_r)
                    res_pks.append(rp_r)
                if const_expr(owned_res):
                    pieces, scs = _norm_quant_all(part, s_list, wvf)
                    for r in range_constexpr(R):
                        dst_rs = buffer_ops.create_buffer_resource_from_addr(mine + REG_RED_OFF + fx.Int64(j0 + r) * ROWB, num_records_bytes=ROWB)
                        buffer_ops.buffer_store(pieces[r], dst_rs, p * 4, mask=m_q & oks[r], cache_modifier=SYS)
                        buffer_ops.buffer_store(scs[r], dst_rs, fx.Int32(6144) + g_col, mask=m_s & oks[r], cache_modifier=SYS)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    register_publish(*bs, me, rw0, wave, e, always)
                    for r in range_constexpr(R):
                        store_row(res_pks[r], arg_res + rowoffs[r], oks[r], 0)
                        buffer_ops.buffer_store(pieces[r], qr, _code_off(rws[r], p) // 4, mask=m_q & oks[r], cache_modifier=CODE_NT)
                        buffer_ops.buffer_store(scs[r], sr, _scale_off(rws[r], g_col), mask=m_s & oks[r], cache_modifier=CODE_NT)
                else:
                    for r in range_constexpr(R):
                        store_row(res_pks[r], mine + REG_RED_OFF + fx.Int64(j0 + r) * ROWB, oks[r], SYS)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    register_publish(*bs, me, rw0, wave, e, always)
                    s_bf16 = [[bf16x8(res_pks[r][h]) for h in range_constexpr(2)] for r in range_constexpr(R)]
                    pieces, scs = _norm_quant_all(part, s_bf16, wvf)
                    for r in range_constexpr(R):
                        store_row(res_pks[r], arg_res + rowoffs[r], oks[r], 0)
                        buffer_ops.buffer_store(pieces[r], qr, _code_off(rws[r], p) // 4, mask=m_q & oks[r], cache_modifier=CODE_NT)
                        buffer_ops.buffer_store(scs[r], sr, _scale_off(rws[r], g_col), mask=m_s & oks[r], cache_modifier=CODE_NT)
                buffer_ops.buffer_store(e, cr, rw0, mask=tx == 0, cache_modifier=0x10)

    @flyc.jit
    def launch_ar_mxfp8_reg_int8(
        i32_rows: fx.Int32, i32_q: fx.Int32, i32_me: fx.Int32, i32_sr: fx.Int32, i32_sx: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64, arg_b1: fx.Int64, arg_b2: fx.Int64, arg_b3: fx.Int64,
        arg_r: fx.Int64, arg_w: fx.Int64, arg_res: fx.Int64, arg_q: fx.Int64, arg_s: fx.Int64,
        i64_q_bytes: fx.Int64, i64_s_bytes: fx.Int64, arg_cnt: fx.Int64, i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        g = (i32_q + R - 1) // R
        kernel(
            i32_rows, i32_q, i32_me, i32_sr, i32_sx, arg_x,
            arg_b0, arg_b1, arg_b2, arg_b3, arg_r, arg_w, arg_res, arg_q, arg_s,
            i64_q_bytes, i64_s_bytes, arg_cnt, i32_eps,
        ).launch(grid=(WORLD * g, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_ar_mxfp8_reg_int8.kernel_name = name
    launch_ar_mxfp8_reg_int8.compile_hints = PRELOAD_HINTS
    return launch_ar_mxfp8_reg_int8


def compile_ar_mxfp8_stream_int8(rpw: int = 2, use_e8m0: bool = False, owned_res: bool = True):
    R = rpw
    S = int(os.getenv("M31_V16_STREAM_S3", "3")) if R == 3 else sub_rows(R)
    assert R % S == 0, (R, S)
    codec = "e8m0" if use_e8m0 else "bf16s"
    mode = "own" if owned_res else "fullres"
    name = f"ar_mxfp8_stream_int8_{codec}_{mode}_r{R}_v161_h6144_ranks4_v189_v189"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, NW]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        i32_rows: fx.Int32, i32_q: fx.Int32, i32_me: fx.Int32, i32_sr: fx.Int32, i32_sx: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64, arg_b1: fx.Int64, arg_b2: fx.Int64, arg_b3: fx.Int64,
        arg_r: fx.Int64, arg_w: fx.Int64, arg_res: fx.Int64, arg_q: fx.Int64, arg_s: fx.Int64,
        i64_q_bytes: fx.Int64, i64_s_bytes: fx.Int64, arg_cnt: fx.Int64, i32_eps: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx, b = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me, q = i32_me, i32_q
        qg = (q + (R - 1)) // R
        qp = (qg + 7) // 8 * 8
        one, zero = fx.Int32(1), fx.Int32(0)
        grp = (
            (b >= qp).select(one, zero)
            + (b >= 2 * qp).select(one, zero)
            + (b >= 3 * qp).select(one, zero)
        )
        jg, inq = xcd_row(b - grp * qp, qg)
        c = (me + grp) % WORLD
        j0 = jg * R
        rw0 = c * q + j0
        live = inq & (rw0 < i32_rows)
        reducer = (grp == 0) & live
        puller = (grp != 0) & live
        if live:
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            bs = (arg_b0, arg_b1, arg_b2, arg_b3)
            mine = sel4(me, *bs)
            cr = buffer_ops.create_buffer_resource_from_addr(arg_cnt, num_records_bytes=STM_MAX_ROWS * 4)
            has1 = tx < 256
            offs = [tx * 4, tx * 4 + 2048]
            tids = [tx, tx + 512]
            always = fx.Boolean(True)
            odd = (lane & 1) == 1
            p = tx // 2 + odd.select(fx.Int32(256), fx.Int32(0))
            m_q = ((lane & 1) == 0) | has1
            q4 = lane % 4
            g_col = tx // 4 + (q4 == 1).select(fx.Int32(128), fx.Int32(0))
            m_s = (q4 == 0) | ((q4 == 1) & has1)

            def row(base, cm, m):
                rs = buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                return [
                    Vec(buffer_ops.buffer_load(rs, offs[h], vec_width=4, dtype=fx.Int32,
                                               mask=m if h == 0 else m & has1, cache_modifier=cm))
                    for h in range_constexpr(2)
                ]

            def store_row(vs, base, m, cm):
                rs = buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                for h in range_constexpr(2):
                    buffer_ops.buffer_store(vs[h], rs, offs[h], mask=m if h == 0 else m & has1, cache_modifier=cm)

            def count(j):
                return fx.Int32(buffer_ops.buffer_load(cr, rw0 + j * S, vec_width=1, dtype=fx.Int32, cache_modifier=0x10)) + 1

            def sub_ok(j):
                return (j0 + j * S < q) & (rw0 + j * S < i32_rows)

            def _norm_quant_one(part_arr, vals, wvf):
                acc = wave_sum_lane63(seq_sum_sq(vals[0] + vals[1]))
                if lane == 63:
                    part_arr[wave] = acc
                fx.gpu.barrier()
                rstd = rsqrt_rn(_block_sum([part_arr[n] for n in range_constexpr(NW)]), i32_eps.bitcast(fx.Float32))
                codes, sbs = [], []
                for h in range_constexpr(2):
                    y = [(vals[h][n] * rstd) * (wvf[h][n] + fx.Float32(1.0)) for n in range_constexpr(8)]
                    sb, rescale = _e8m0(y)
                    codes.append(_codes(y, rescale))
                    sbs.append(fx.Int32(sb.to(fx.Int32)))
                recv = swap_xor1([odd.select(codes[0][n], codes[1][n]) for n in range_constexpr(2)])
                piece = Vec.from_elements([
                    odd.select(recv[0], codes[0][0]), odd.select(recv[1], codes[0][1]),
                    odd.select(codes[1][0], recv[0]), odd.select(codes[1][1], recv[1]),
                ], fx.Int32)
                swapped = swap_xor1([sbs[1] if odd else sbs[0]])[0]
                s0 = odd.select(swapped, sbs[0])
                s1 = odd.select(sbs[1], swapped)
                sc = (s0 if q4 == 0 else s1).to(fx.Uint8)
                fx.gpu.barrier()
                return piece, sc

            rot = wave % (WORLD - 1)
            n_sub = fx.Int32(R // S)
            qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
            sr = buffer_ops.create_buffer_resource_from_addr(arg_s, num_records_bytes=i64_s_bytes)

            if puller:
                for j in range(fx.Int32(0), n_sub, fx.Int32(1)):
                    for r in range(fx.Int32(0), fx.Int32(S), fx.Int32(1)):
                        ri = j * S + r
                        rw = rw0 + ri
                        ok = (j0 + ri < q) & (rw < i32_rows)
                        lv = row(arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2), 0, ok)
                        for h in range_constexpr(2):
                            int8_b32_store(lv[h], mine + STM_STG_OFF + fx.Int64(rw) * ROWB, tids[h], ok if h == 0 else ok & has1, use_e8m0)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.gpu.barrier()
                    arrive(*bs, c, me, rw0 + j * S, count(j), sub_ok(j))
                if const_expr(owned_res):
                    for j in range(fx.Int32(0), n_sub, fx.Int32(1)):
                        ej = count(j)
                        if sub_ok(j):
                            wait_reduced_stream(mine, rw0 + j * S, ej)
                        for r in range(fx.Int32(0), fx.Int32(S), fx.Int32(1)):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            src_rs = buffer_ops.create_buffer_resource_from_addr(sel4(c, *bs) + STM_RED_OFF + fx.Int64(j0 + ri) * ROWB, num_records_bytes=ROWB)
                            piece = Vec(buffer_ops.buffer_load(src_rs, p * 4, vec_width=4, dtype=fx.Int32, mask=m_q & ok, cache_modifier=SYS))
                            sc = buffer_ops.buffer_load(src_rs, fx.Int32(6144) + g_col, vec_width=1, dtype=fx.Uint8, mask=m_s & ok, cache_modifier=SYS)
                            buffer_ops.buffer_store(piece, qr, _code_off(rw, p) // 4, mask=m_q & ok, cache_modifier=CODE_NT)
                            buffer_ops.buffer_store(sc, sr, _scale_off(rw, g_col), mask=m_s & ok, cache_modifier=CODE_NT)
                        buffer_ops.buffer_store(ej, cr, rw0 + j * S, mask=(tx == 0) & sub_ok(j), cache_modifier=0x10)
                else:
                    wv = row(arg_w, 0, always)
                    wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
                    for j in range(fx.Int32(0), n_sub, fx.Int32(1)):
                        ej = count(j)
                        if sub_ok(j):
                            wait_reduced_stream(mine, rw0 + j * S, ej)
                        for r in range(fx.Int32(0), fx.Int32(S), fx.Int32(1)):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            res_pk = row(sel4(c, *bs) + STM_RED_OFF + fx.Int64(j0 + ri) * ROWB, SYS, ok)
                            store_row(res_pk, arg_res + fx.Int64(rw) * ROWB, ok, 0)
                            piece, sc = _norm_quant_one(part, [bf16x8(res_pk[h]) for h in range_constexpr(2)], wvf)
                            buffer_ops.buffer_store(piece, qr, _code_off(rw, p) // 4, mask=m_q & ok, cache_modifier=CODE_NT)
                            buffer_ops.buffer_store(sc, sr, _scale_off(rw, g_col), mask=m_s & ok, cache_modifier=CODE_NT)
                        buffer_ops.buffer_store(ej, cr, rw0 + j * S, mask=(tx == 0) & sub_ok(j), cache_modifier=0x10)

            if reducer:
                wv = row(arg_w, 0, always)
                wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
                for j in range(fx.Int32(0), n_sub, fx.Int32(1)):
                    ej = count(j)
                    wait_pullers(mine, me, rw0 + j * S, ej, sub_ok(j))
                    if const_expr(owned_res):
                        res_pks, pieces, scs = [], [], []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            loc = row(arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2), 0, ok)
                            rv = row(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), 0, ok)
                            peer = [
                                [
                                    int8_b32_fetch_wave(
                                        sel4((me + 1 + (t + rot) % (WORLD - 1)) % WORLD, *bs) + STM_STG_OFF + fx.Int64(rw) * ROWB,
                                        tids[h], ok if h == 0 else ok & has1,
                                    )
                                    for h in range_constexpr(2)
                                ]
                                for t in range_constexpr(WORLD - 1)
                            ]
                            vals, rpk = [], []
                            for h in range_constexpr(2):
                                sf = sum4_int8_to_f32(loc[h], [peer[t][h] for t in range_constexpr(WORLD - 1)], tids[h], rot, use_e8m0)
                                rvf = bf16x8(rv[h])
                                sv = [sf[n] + rvf[n] for n in range_constexpr(8)]
                                vals.append(sv)
                                rpk.append(Vec.from_elements([pk_bf16(sv[2 * n], sv[2 * n + 1]) for n in range_constexpr(4)], fx.Int32))
                            piece, sc = _norm_quant_one(part, vals, wvf)
                            dst_rs = buffer_ops.create_buffer_resource_from_addr(mine + STM_RED_OFF + fx.Int64(j0 + ri) * ROWB, num_records_bytes=ROWB)
                            buffer_ops.buffer_store(piece, dst_rs, p * 4, mask=m_q & ok, cache_modifier=SYS)
                            buffer_ops.buffer_store(sc, dst_rs, fx.Int32(6144) + g_col, mask=m_s & ok, cache_modifier=SYS)
                            res_pks.append(rpk)
                            pieces.append(piece)
                            scs.append(sc)
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        fx.gpu.barrier()
                        publish_stream(*bs, me, rw0 + j * S, ej, sub_ok(j))
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            store_row(res_pks[r], arg_res + fx.Int64(rw) * ROWB, ok, 0)
                            buffer_ops.buffer_store(pieces[r], qr, _code_off(rw, p) // 4, mask=m_q & ok, cache_modifier=CODE_NT)
                            buffer_ops.buffer_store(scs[r], sr, _scale_off(rw, g_col), mask=m_s & ok, cache_modifier=CODE_NT)
                    else:
                        res_pks = []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            loc = row(arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2), 0, ok)
                            rv = row(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), 0, ok)
                            peer = [
                                [
                                    int8_b32_fetch_wave(
                                        sel4((me + 1 + (t + rot) % (WORLD - 1)) % WORLD, *bs) + STM_STG_OFF + fx.Int64(rw) * ROWB,
                                        tids[h], ok if h == 0 else ok & has1,
                                    )
                                    for h in range_constexpr(2)
                                ]
                                for t in range_constexpr(WORLD - 1)
                            ]
                            rpk = []
                            for h in range_constexpr(2):
                                sf = sum4_int8_to_f32(loc[h], [peer[t][h] for t in range_constexpr(WORLD - 1)], tids[h], rot, use_e8m0)
                                rvf = bf16x8(rv[h])
                                sv = [sf[n] + rvf[n] for n in range_constexpr(8)]
                                rpk.append(Vec.from_elements([pk_bf16(sv[2 * n], sv[2 * n + 1]) for n in range_constexpr(4)], fx.Int32))
                            store_row(rpk, mine + STM_RED_OFF + fx.Int64(j0 + ri) * ROWB, ok, SYS)
                            res_pks.append(rpk)
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        fx.gpu.barrier()
                        publish_stream(*bs, me, rw0 + j * S, ej, sub_ok(j))
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            store_row(res_pks[r], arg_res + fx.Int64(rw) * ROWB, ok, 0)
                            piece, sc = _norm_quant_one(part, [bf16x8(res_pks[r][h]) for h in range_constexpr(2)], wvf)
                            buffer_ops.buffer_store(piece, qr, _code_off(rw, p) // 4, mask=m_q & ok, cache_modifier=CODE_NT)
                            buffer_ops.buffer_store(sc, sr, _scale_off(rw, g_col), mask=m_s & ok, cache_modifier=CODE_NT)
                    buffer_ops.buffer_store(ej, cr, rw0 + j * S, mask=(tx == 0) & sub_ok(j), cache_modifier=0x10)

    @flyc.jit
    def launch_ar_mxfp8_stream_int8(
        i32_rows: fx.Int32, i32_q: fx.Int32, i32_me: fx.Int32, i32_sr: fx.Int32, i32_sx: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64, arg_b1: fx.Int64, arg_b2: fx.Int64, arg_b3: fx.Int64,
        arg_r: fx.Int64, arg_w: fx.Int64, arg_res: fx.Int64, arg_q: fx.Int64, arg_s: fx.Int64,
        i64_q_bytes: fx.Int64, i64_s_bytes: fx.Int64, arg_cnt: fx.Int64, i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            i32_rows, i32_q, i32_me, i32_sr, i32_sx, arg_x,
            arg_b0, arg_b1, arg_b2, arg_b3, arg_r, arg_w, arg_res, arg_q, arg_s,
            i64_q_bytes, i64_s_bytes, arg_cnt, i32_eps,
        ).launch(
            grid=(fx.Int64(xcd_grid((i32_q + (R - 1)) // R) * WORLD), 1, 1),
            block=(NT, 1, 1),
            stream=stream,
        )

    launch_ar_mxfp8_stream_int8.kernel_name = name
    launch_ar_mxfp8_stream_int8.compile_hints = PRELOAD_HINTS
    return launch_ar_mxfp8_stream_int8
