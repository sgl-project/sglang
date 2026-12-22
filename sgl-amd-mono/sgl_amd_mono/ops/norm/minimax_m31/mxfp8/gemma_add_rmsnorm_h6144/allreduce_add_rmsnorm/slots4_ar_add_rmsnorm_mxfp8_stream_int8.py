# SPDX-License-Identifier: Apache-2.0
"""Streamed TP4 MoE combine + INT8-b32 AR + owned_residual + Phase-2 EXACT MXFP8 (rows 385..1024).
V16.7: Per-wave handoffs (`NW*WORLD = 32 == LINE`, using `RED = 4096*32`) + 1-barrier batched
`_norm_quant_all` (`Shared.part[32]`) -> 0 puller barriers, 1 reducer barrier at BS=64/96 (`R==S`)."""
import os
import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, Vector as Vec

from ..add_rmsnorm.add_rmsnorm_mxfp8 import (
    NT as CODE_NT, _code_off, _codes, _e8m0, _scale_off, _set_fp16_ovfl,
)


def _block_sum6(w):
    return ((w[0] + w[3]) + (w[1] + w[4])) + (w[2] + w[5])
from ..add_rmsnorm.common import (
    PRELOAD_HINTS, H, bf16x8, pk_bf16, rsqrt_rn, seq_sum_sq, swap_xor1, wave_sum_lane63, xcd_grid, xcd_row,
)
from .common import LINE, SYS, WORLD, _flag_store, _spin, arrive, sel4, wait_pullers
from .int8_b32 import int8_b32_fetch_wave, int8_b32_store, sum4_int8_to_f32
from .slots4_ar_add_rmsnorm_mxfp8 import arrive_wave, local_sum, wait_pullers_wave
from .slots4_ar_add_rmsnorm_mxfp8_stream import (
    MAX_ROWS, NT, NW, RED, RED_OFF, RED2_OFF, ROWB, SLOTS, STG_OFF, publish_stream, sub_rows, wait_reduced_stream,
)


@flyc.jit
def publish_wave_stream(b0, b1, b2, b3, me, b, v, e, reducer):
    lane = fx.thread_idx.x % 64
    if reducer & (lane < WORLD - 1):
        p = (me + 1 + lane) % WORLD
        _flag_store(sel4(p, b0, b1, b2, b3) + fx.Int64((RED + b * LINE + v) * 4), e)


@flyc.jit
def wait_reduced_wave_stream(mine, b, v, e):
    if (fx.thread_idx.x % 64) == 0:
        _spin(mine + fx.Int64((RED + b * LINE + v) * 4), e)


def compile_slots4_ar_add_rmsnorm_mxfp8_stream_int8(
    rpw: int = 2,
    use_e8m0: bool = False,
    owned_res: bool = True,
    sub_s: int | None = None,
    p2_push: bool | None = None,
):
    R = rpw
    if sub_s is not None:
        S = int(sub_s)
    elif R == 3:
        S = int(os.getenv("M31_V16_STREAM_S3", "3"))
    elif R == 2:
        S = int(os.getenv("M31_V18_STREAM_S2", "2"))
    else:
        S = sub_rows(R)
    assert R % S == 0, (R, S)
    N_SUB = R // S
    wave_mode = (os.getenv("M31_V17_STREAM_WAVE", "1") != "0") and (S <= 4)
    direct_push = os.getenv("M31_V18_AR_DIRECT_PUSH", "1") != "0"
    p2_push = (os.getenv("M31_V24_AR_P2_PUSH", "0") != "0") if p2_push is None else bool(p2_push)
    hoist_local = os.getenv("M31_V18_AR_HOIST_LOCAL", "1") != "0"
    pack_e8m0 = os.getenv("M31_V18_AR_PACK_E8M0", "1") != "0"
    red_off, red2_off, stg_off = RED_OFF, RED2_OFF, STG_OFF
    MAX_Q_SLOT = MAX_ROWS // WORLD
    codec = "e8m0" if use_e8m0 else "bf16s"
    mode = "own" if owned_res else "fullres"
    wtag = "wv17" if wave_mode else "v161"
    v18tag = ("_dp" if direct_push else "") + ("_p2p" if p2_push else "") + ("_hl" if hoist_local else "") + ("_pe" if pack_e8m0 else "")
    NT6 = 384
    NW6 = 6
    name = f"slots4_stream_int8_{codec}_{mode}_r{R}_s{S}_{wtag}{v18tag}_w6_h6144_ranks4_v37"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 48]

    @flyc.kernel(name=name, known_block_size=[NT6, 1, 1])
    def kernel(
        i32_rows: fx.Int32, i32_q: fx.Int32, i32_me: fx.Int32, i32_sr: fx.Int32,
        arg_slots: fx.Int64, arg_sh: fx.Int64,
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
            cr = buffer_ops.create_buffer_resource_from_addr(arg_cnt, num_records_bytes=MAX_ROWS * 4)
            offs = [tx * 4, tx * 4 + 1536]
            tids = [tx, tx + 384]
            always = fx.Boolean(True)
            odd = (lane & 1) == 1
            p = tx // 2 + odd.select(fx.Int32(192), fx.Int32(0))
            m_q = always
            q4 = lane % 4
            g_col = tx // 4 + (q4 == 1).select(fx.Int32(96), fx.Int32(0))
            m_s = (q4 == 0) | (q4 == 1)

            def row(base, cm, m):
                rs = buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                return [
                    Vec(buffer_ops.buffer_load(rs, offs[h], vec_width=4, dtype=fx.Int32,
                                               mask=m, cache_modifier=cm))
                    for h in range_constexpr(2)
                ]

            def store_row(vs, base, m, cm):
                rs = buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                for h in range_constexpr(2):
                    buffer_ops.buffer_store(vs[h], rs, offs[h], mask=m, cache_modifier=cm)

            def count(j):
                return fx.Int32(buffer_ops.buffer_load(cr, rw0 + j * S, vec_width=1, dtype=fx.Int32, cache_modifier=0x10)) + 1

            def sub_ok(j):
                return (j0 + j * S < q) & (rw0 + j * S < i32_rows)

            def _norm_quant_all(part_arr, vals_list, wvf):
                accs = [wave_sum_lane63(seq_sum_sq(vals_list[r][0] + vals_list[r][1])) for r in range_constexpr(S)]
                for r in range_constexpr(S):
                    if lane == 63:
                        part_arr[r * NW6 + wave] = accs[r]
                fx.gpu.barrier()
                pieces, scs = [], []
                for r in range_constexpr(S):
                    rstd = rsqrt_rn(_block_sum6([part_arr[r * NW6 + n] for n in range_constexpr(NW6)]), i32_eps.bitcast(fx.Float32))
                    codes, sbs = [], []
                    for h in range_constexpr(2):
                        y = [(vals_list[r][h][n] * rstd) * (wvf[h][n] + fx.Float32(1.0)) for n in range_constexpr(8)]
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
                if const_expr(N_SUB > 1):
                    fx.gpu.barrier()
                return pieces, scs

            rot = wave % (WORLD - 1)
            qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
            sr = buffer_ops.create_buffer_resource_from_addr(arg_s, num_records_bytes=i64_s_bytes)
            e_list = [count(j) for j in range_constexpr(N_SUB)]

            if puller:
                for j in range_constexpr(N_SUB):
                    ej = e_list[j]
                    sok = sub_ok(j)
                    for r in range_constexpr(S):
                        ri = j * S + r
                        rw = rw0 + ri
                        ok = (j0 + ri < q) & (rw < i32_rows)
                        sl = [row(arg_slots + fx.Int64(rw) * (SLOTS * ROWB) + k * ROWB, 2, ok) for k in range_constexpr(SLOTS)]
                        sh = row(arg_sh + fx.Int64(rw) * ROWB, 2, ok)
                        lv = [local_sum([sl[k][h] for k in range_constexpr(SLOTS)], sh[h]) for h in range_constexpr(2)]
                        stg_dst = (
                            sel4(c, *bs) + stg_off + fx.Int64(me * MAX_Q_SLOT + j0 + ri) * ROWB
                            if const_expr(direct_push)
                            else mine + stg_off + fx.Int64(rw) * ROWB
                        )
                        for h in range_constexpr(2):
                            int8_b32_store(lv[h], stg_dst, tids[h], ok, use_e8m0)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    if const_expr(wave_mode):
                        arrive_wave(*bs, c, me, rw0 + j * S, wave, ej, sok)
                    else:
                        fx.gpu.barrier()
                        arrive(*bs, c, me, rw0 + j * S, ej, sok)
                if const_expr(owned_res):
                    for j in range_constexpr(N_SUB):
                        ej = e_list[j]
                        sok = sub_ok(j)
                        if sok:
                            if const_expr(wave_mode):
                                wait_reduced_wave_stream(mine, rw0 + j * S, wave, ej)
                            else:
                                wait_reduced_stream(mine, rw0 + j * S, ej)
                        if const_expr(hoist_local or pack_e8m0):
                            p_pieces, p_scs = [], []
                            for r in range_constexpr(S):
                                ri = j * S + r
                                rw = rw0 + ri
                                ok = (j0 + ri < q) & (rw < i32_rows)
                                src_base = (
                                    mine + red2_off + fx.Int64(c * MAX_Q_SLOT + j0 + ri) * ROWB
                                    if const_expr(p2_push)
                                    else sel4(c, *bs) + red_off + fx.Int64(j0 + ri) * ROWB
                                )
                                src_rs = buffer_ops.create_buffer_resource_from_addr(src_base, num_records_bytes=ROWB)
                                p_pieces.append(Vec(buffer_ops.buffer_load(src_rs, p * 4, vec_width=4, dtype=fx.Int32, mask=m_q & ok, cache_modifier=SYS)))
                                if const_expr(pack_e8m0):
                                    m_pack = ok & (lane < 8)
                                    sdw = fx.Int32(buffer_ops.buffer_load(src_rs, fx.Int32(1536) + wave * 8 + lane, vec_width=1, dtype=fx.Int32, mask=m_pack, cache_modifier=SYS))
                                    p_scs.append(sdw)
                                else:
                                    p_scs.append(buffer_ops.buffer_load(src_rs, fx.Int32(6144) + g_col, vec_width=1, dtype=fx.Uint8, mask=m_s & ok, cache_modifier=SYS))
                            for r in range_constexpr(S):
                                ri = j * S + r
                                rw = rw0 + ri
                                ok = (j0 + ri < q) & (rw < i32_rows)
                                buffer_ops.buffer_store(p_pieces[r], qr, _code_off(rw, p) // 4, mask=m_q & ok, cache_modifier=CODE_NT)
                                if const_expr(pack_e8m0):
                                    w_sc = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (q4 * 4 + (lane // 16)) * 4, p_scs[r]))
                                    sc_u8 = ((w_sc >> (((lane // 4) % 4) * 8)) & 0xFF).to(fx.Uint8)
                                    buffer_ops.buffer_store(sc_u8, sr, _scale_off(rw, g_col), mask=m_s & ok, cache_modifier=CODE_NT)
                                else:
                                    buffer_ops.buffer_store(p_scs[r], sr, _scale_off(rw, g_col), mask=m_s & ok, cache_modifier=CODE_NT)
                        else:
                            for r in range_constexpr(S):
                                ri = j * S + r
                                rw = rw0 + ri
                                ok = (j0 + ri < q) & (rw < i32_rows)
                                src_base = (
                                    mine + red2_off + fx.Int64(c * MAX_Q_SLOT + j0 + ri) * ROWB
                                    if const_expr(p2_push)
                                    else sel4(c, *bs) + red_off + fx.Int64(j0 + ri) * ROWB
                                )
                                src_rs = buffer_ops.create_buffer_resource_from_addr(src_base, num_records_bytes=ROWB)
                                piece = Vec(buffer_ops.buffer_load(src_rs, p * 4, vec_width=4, dtype=fx.Int32, mask=m_q & ok, cache_modifier=SYS))
                                sc = buffer_ops.buffer_load(src_rs, fx.Int32(6144) + g_col, vec_width=1, dtype=fx.Uint8, mask=m_s & ok, cache_modifier=SYS)
                                buffer_ops.buffer_store(piece, qr, _code_off(rw, p) // 4, mask=m_q & ok, cache_modifier=CODE_NT)
                                buffer_ops.buffer_store(sc, sr, _scale_off(rw, g_col), mask=m_s & ok, cache_modifier=CODE_NT)
                        buffer_ops.buffer_store(ej, cr, rw0 + j * S, mask=(tx == 0) & sok, cache_modifier=0x10)
                else:
                    wv = row(arg_w, 0, always)
                    wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
                    for j in range_constexpr(N_SUB):
                        ej = e_list[j]
                        sok = sub_ok(j)
                        if sok:
                            if const_expr(wave_mode):
                                wait_reduced_wave_stream(mine, rw0 + j * S, wave, ej)
                            else:
                                wait_reduced_stream(mine, rw0 + j * S, ej)
                        s_list = []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            res_pk = row(sel4(c, *bs) + red_off + fx.Int64(j0 + ri) * ROWB, SYS, ok)
                            store_row(res_pk, arg_res + fx.Int64(rw) * ROWB, ok, 0)
                            s_list.append([bf16x8(res_pk[h]) for h in range_constexpr(2)])
                        pieces, scs = _norm_quant_all(part, s_list, wvf)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            buffer_ops.buffer_store(pieces[r], qr, _code_off(rw, p) // 4, mask=m_q & ok, cache_modifier=CODE_NT)
                            buffer_ops.buffer_store(scs[r], sr, _scale_off(rw, g_col), mask=m_s & ok, cache_modifier=CODE_NT)
                        buffer_ops.buffer_store(ej, cr, rw0 + j * S, mask=(tx == 0) & sok, cache_modifier=0x10)

            if reducer:
                wv = row(arg_w, 0, always)
                wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
                for j in range_constexpr(N_SUB):
                    ej = e_list[j]
                    sok = sub_ok(j)
                    if const_expr(hoist_local):
                        locs_h, rvs_h = [], []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            sl = [row(arg_slots + fx.Int64(rw) * (SLOTS * ROWB) + k * ROWB, 2, ok) for k in range_constexpr(SLOTS)]
                            sh = row(arg_sh + fx.Int64(rw) * ROWB, 2, ok)
                            rv = row(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), 0, ok)
                            locs_h.append([local_sum([sl[k][h] for k in range_constexpr(SLOTS)], sh[h]) for h in range_constexpr(2)])
                            rvs_h.append(rv)
                    if const_expr(wave_mode):
                        wait_pullers_wave(mine, me, rw0 + j * S, wave, ej, sok)
                    else:
                        wait_pullers(mine, me, rw0 + j * S, ej, sok)
                    if const_expr(owned_res):
                        vals_list, res_pks = [], []
                        peers_all = []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            if const_expr(not hoist_local):
                                sl = [row(arg_slots + fx.Int64(rw) * (SLOTS * ROWB) + k * ROWB, 2, ok) for k in range_constexpr(SLOTS)]
                                sh = row(arg_sh + fx.Int64(rw) * ROWB, 2, ok)
                                rv = row(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), 0, ok)
                                loc = [local_sum([sl[k][h] for k in range_constexpr(SLOTS)], sh[h]) for h in range_constexpr(2)]
                            peer = [
                                [
                                    int8_b32_fetch_wave(
                                        (
                                            mine + stg_off + fx.Int64(((me + 1 + (t + rot) % (WORLD - 1)) % WORLD) * MAX_Q_SLOT + j0 + ri) * ROWB
                                            if const_expr(direct_push)
                                            else sel4((me + 1 + (t + rot) % (WORLD - 1)) % WORLD, *bs) + stg_off + fx.Int64(rw) * ROWB
                                        ),
                                        tids[h], ok,
                                    )
                                    for h in range_constexpr(2)
                                ]
                                for t in range_constexpr(WORLD - 1)
                            ]
                            if const_expr(hoist_local):
                                peers_all.append(peer)
                            else:
                                vals, rpk = [], []
                                for h in range_constexpr(2):
                                    sf = sum4_int8_to_f32(loc[h], [peer[t][h] for t in range_constexpr(WORLD - 1)], tids[h], rot, use_e8m0)
                                    rvf = bf16x8(rv[h])
                                    sv = [sf[n] + rvf[n] for n in range_constexpr(8)]
                                    vals.append(sv)
                                    rpk.append(Vec.from_elements([pk_bf16(sv[2 * n], sv[2 * n + 1]) for n in range_constexpr(4)], fx.Int32))
                                vals_list.append(vals)
                                res_pks.append(rpk)
                        if const_expr(hoist_local):
                            for r in range_constexpr(S):
                                peer = peers_all[r]
                                loc = locs_h[r]
                                rv = rvs_h[r]
                                vals, rpk = [], []
                                for h in range_constexpr(2):
                                    sf = sum4_int8_to_f32(loc[h], [peer[t][h] for t in range_constexpr(WORLD - 1)], tids[h], rot, use_e8m0)
                                    rvf = bf16x8(rv[h])
                                    sv = [sf[n] + rvf[n] for n in range_constexpr(8)]
                                    vals.append(sv)
                                    rpk.append(Vec.from_elements([pk_bf16(sv[2 * n], sv[2 * n + 1]) for n in range_constexpr(4)], fx.Int32))
                                vals_list.append(vals)
                                res_pks.append(rpk)
                        pieces, scs = _norm_quant_all(part, vals_list, wvf)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            if const_expr(pack_e8m0):
                                sc32 = scs[r].to(fx.Int32) & 0xFF
                                l4 = lane & 3
                                q_sel = (lane >= 4).select(fx.Int32(1), fx.Int32(0))
                                b0 = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l4 * 16 + q_sel) * 4, sc32))
                                b1 = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l4 * 16 + 4 + q_sel) * 4, sc32))
                                b2 = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l4 * 16 + 8 + q_sel) * 4, sc32))
                                b3 = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l4 * 16 + 12 + q_sel) * 4, sc32))
                                sdw = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                                m_pack = ok & (lane < 8)
                            if const_expr(p2_push):
                                slot_off = fx.Int64(red2_off) + fx.Int64(me * MAX_Q_SLOT + j0 + ri) * ROWB
                                for t in range_constexpr(WORLD - 1):
                                    pr = (me + 1 + (t + rot) % (WORLD - 1)) % WORLD
                                    dst_rs = buffer_ops.create_buffer_resource_from_addr(sel4(pr, *bs) + slot_off, num_records_bytes=ROWB)
                                    buffer_ops.buffer_store(pieces[r], dst_rs, p * 4, mask=m_q & ok, cache_modifier=SYS)
                                    if const_expr(pack_e8m0):
                                        buffer_ops.buffer_store(sdw, dst_rs, fx.Int32(1536) + wave * 8 + lane, mask=m_pack, cache_modifier=SYS)
                                    else:
                                        buffer_ops.buffer_store(scs[r], dst_rs, fx.Int32(6144) + g_col, mask=m_s & ok, cache_modifier=SYS)
                            else:
                                dst_rs = buffer_ops.create_buffer_resource_from_addr(mine + red_off + fx.Int64(j0 + ri) * ROWB, num_records_bytes=ROWB)
                                buffer_ops.buffer_store(pieces[r], dst_rs, p * 4, mask=m_q & ok, cache_modifier=SYS)
                                if const_expr(pack_e8m0):
                                    buffer_ops.buffer_store(sdw, dst_rs, fx.Int32(1536) + wave * 8 + lane, mask=m_pack, cache_modifier=SYS)
                                else:
                                    buffer_ops.buffer_store(scs[r], dst_rs, fx.Int32(6144) + g_col, mask=m_s & ok, cache_modifier=SYS)
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        if const_expr(wave_mode):
                            publish_wave_stream(*bs, me, rw0 + j * S, wave, ej, sok)
                        else:
                            fx.gpu.barrier()
                            publish_stream(*bs, me, rw0 + j * S, ej, sok)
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
                            if const_expr(hoist_local):
                                loc = locs_h[r]
                                rv = rvs_h[r]
                            else:
                                sl = [row(arg_slots + fx.Int64(rw) * (SLOTS * ROWB) + k * ROWB, 2, ok) for k in range_constexpr(SLOTS)]
                                sh = row(arg_sh + fx.Int64(rw) * ROWB, 2, ok)
                                rv = row(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), 0, ok)
                                loc = [local_sum([sl[k][h] for k in range_constexpr(SLOTS)], sh[h]) for h in range_constexpr(2)]
                            peer = [
                                [
                                    int8_b32_fetch_wave(
                                        (
                                            mine + stg_off + fx.Int64(((me + 1 + (t + rot) % (WORLD - 1)) % WORLD) * MAX_Q_SLOT + j0 + ri) * ROWB
                                            if const_expr(direct_push)
                                            else sel4((me + 1 + (t + rot) % (WORLD - 1)) % WORLD, *bs) + stg_off + fx.Int64(rw) * ROWB
                                        ),
                                        tids[h], ok,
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
                            store_row(rpk, mine + red_off + fx.Int64(j0 + ri) * ROWB, ok, SYS)
                            res_pks.append(rpk)
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        if const_expr(wave_mode):
                            publish_wave_stream(*bs, me, rw0 + j * S, wave, ej, sok)
                        else:
                            fx.gpu.barrier()
                            publish_stream(*bs, me, rw0 + j * S, ej, sok)
                        s_bf16 = [[bf16x8(res_pks[r][h]) for h in range_constexpr(2)] for r in range_constexpr(S)]
                        pieces, scs = _norm_quant_all(part, s_bf16, wvf)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            store_row(res_pks[r], arg_res + fx.Int64(rw) * ROWB, ok, 0)
                            buffer_ops.buffer_store(pieces[r], qr, _code_off(rw, p) // 4, mask=m_q & ok, cache_modifier=CODE_NT)
                            buffer_ops.buffer_store(scs[r], sr, _scale_off(rw, g_col), mask=m_s & ok, cache_modifier=CODE_NT)
                    buffer_ops.buffer_store(ej, cr, rw0 + j * S, mask=(tx == 0) & sok, cache_modifier=0x10)

    @flyc.jit
    def launch_slots4_ar_stream_int8(
        i32_rows: fx.Int32, i32_q: fx.Int32, i32_me: fx.Int32, i32_sr: fx.Int32,
        arg_slots: fx.Int64, arg_sh: fx.Int64,
        arg_b0: fx.Int64, arg_b1: fx.Int64, arg_b2: fx.Int64, arg_b3: fx.Int64,
        arg_r: fx.Int64, arg_w: fx.Int64, arg_res: fx.Int64, arg_q: fx.Int64, arg_s: fx.Int64,
        i64_q_bytes: fx.Int64, i64_s_bytes: fx.Int64, arg_cnt: fx.Int64, i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            i32_rows, i32_q, i32_me, i32_sr, arg_slots, arg_sh,
            arg_b0, arg_b1, arg_b2, arg_b3,
            arg_r, arg_w, arg_res, arg_q, arg_s,
            i64_q_bytes, i64_s_bytes, arg_cnt, i32_eps,
        ).launch(
            grid=(fx.Int64(xcd_grid((i32_q + (R - 1)) // R) * WORLD), 1, 1),
            block=(NT6, 1, 1),
            stream=stream,
        )

    launch_slots4_ar_stream_int8.kernel_name = name
    launch_slots4_ar_stream_int8.compile_hints = PRELOAD_HINTS
    return launch_slots4_ar_stream_int8
