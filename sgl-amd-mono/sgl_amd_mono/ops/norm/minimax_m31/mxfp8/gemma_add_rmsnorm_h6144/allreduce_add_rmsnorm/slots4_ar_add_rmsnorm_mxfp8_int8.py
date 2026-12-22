# SPDX-License-Identifier: Apache-2.0
"""MoE combine + TP4 INT8-b32 AR + owned_residual + Phase-2 EXACT MXFP8 All-Gather (rows 128..384).
V16.1:
  - owned_res=True (51 non-aux MoE layers): Reducer norms & MXFP8-quants M/4 rows ONLY,
    stages 6,336 B exact (piece, sc) into RED_OFF, publishes, then hides local (arg_res, qr, sr)
    stores behind pullers' xGMI reads. Pullers ONLY execute 2 loads + 2 stores (ZERO residual R+W,
    ZERO weight load, ZERO INT8 decode, ZERO norm, ZERO quant, ZERO barrier!). BIT-EXACT Phase 2!
  - owned_res=False (5 aux-capture MoE layers): Reducer adds residual[owned], stages EXACT
    12,288 B BF16 res_pk into RED_OFF -> pullers materialize full residual for aux_hidden_states."""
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
    PRELOAD_HINTS, H, bf16x8, pk_bf16, rsqrt_rn, seq_sum_sq, swap_xor1, wave_sum_lane63,
)
from .common import MAX_ROWS, RED_OFF, SYS, WORLD, arrive, publish, sel4, wait_pullers, wait_reduced
from .slots4_ar_add_rmsnorm_mxfp8 import (
    NW, NT, ROWB, SLOTS, STG_OFF, arrive_wave, wait_pullers_wave, publish_wave, wait_reduced_wave, local_sum,
)
from .int8_b32 import int8_b32_store, int8_b32_fetch_wave, sum4_int8_to_f32


def compile_slots4_ar_add_rmsnorm_mxfp8_int8(rpw=1, wave_handoffs=True, use_e8m0=False, owned_res=True):
    R = rpw
    direct_push = os.getenv("M31_V18_AR_REG_DP", "1") != "0"
    hoist_local = os.getenv("M31_V18_AR_HOIST_LOCAL", "1") != "0"
    pack_e8m0 = os.getenv("M31_V18_AR_PACK_E8M0", "1") != "0"
    MAX_Q_SLOT = MAX_ROWS // WORLD
    codec = "e8m0" if use_e8m0 else "bf16s"
    mode = "own" if owned_res else "fullres"
    v18tag = ("_dp" if direct_push else "") + ("_hl" if hoist_local else "") + ("_pe" if pack_e8m0 else "")
    name = f"slots4_int8_{codec}_{mode}_r{R}_" + ("wave" if wave_handoffs else "block") + f"_v161{v18tag}_h6144_ranks4_v189"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 32]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        i32_rows: fx.Int32, i32_q: fx.Int32, i32_me: fx.Int32, i32_sr: fx.Int32,
        arg_slots: fx.Int64, arg_sh: fx.Int64,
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
            cr = buffer_ops.create_buffer_resource_from_addr(arg_cnt, num_records_bytes=MAX_ROWS * 4)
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

            def local_row(r):
                sbase = arg_slots + fx.Int64(rws[r]) * (SLOTS * ROWB)
                sl = [row(sbase + k * ROWB, 0, oks[r]) for k in range_constexpr(SLOTS)]
                sh = row(arg_sh + rowoffs[r], 0, oks[r])
                return [local_sum([sl[k][h] for k in range_constexpr(SLOTS)], sh[h]) for h in range_constexpr(2)]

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

            local = [local_row(r) for r in range_constexpr(R)]

            if puller:
                for r in range_constexpr(R):
                    stg_dst = (
                        sel4(c, *bs) + STG_OFF + fx.Int64(me * MAX_Q_SLOT + j0 + r) * ROWB
                        if const_expr(direct_push)
                        else mine + STG_OFF + rowoffs[r]
                    )
                    for h in range_constexpr(2):
                        m_st = oks[r] if h == 0 else (oks[r] & has1)
                        int8_b32_store(local[r][h], stg_dst, tx + 512 * h, m_st, use_e8m0)
                fx.rocdl.s_waitcnt(vmcnt=0)
                if const_expr(wave_handoffs):
                    arrive_wave(*bs, c, me, rw0, wave, e, always)
                else:
                    fx.gpu.barrier()
                    arrive(*bs, c, me, rw0, e, always)
                qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
                sr = buffer_ops.create_buffer_resource_from_addr(arg_s, num_records_bytes=i64_s_bytes)
                if const_expr(owned_res):
                    if const_expr(wave_handoffs):
                        wait_reduced_wave(mine, rw0, wave, e)
                    else:
                        wait_reduced(mine, rw0, e)
                    if const_expr(hoist_local or pack_e8m0):
                        p_pieces, p_scs = [], []
                        for r in range_constexpr(R):
                            src_rs = buffer_ops.create_buffer_resource_from_addr(sel4(c, *bs) + RED_OFF + fx.Int64(j0 + r) * ROWB, num_records_bytes=ROWB)
                            p_pieces.append(Vec(buffer_ops.buffer_load(src_rs, p * 4, vec_width=4, dtype=fx.Int32, mask=m_q & oks[r], cache_modifier=SYS)))
                            if const_expr(pack_e8m0):
                                m_pack = oks[r] & ((lane < 4) | ((lane < 8) & has1))
                                sdw = fx.Int32(buffer_ops.buffer_load(src_rs, fx.Int32(1536) + wave * 32 + lane, vec_width=1, dtype=fx.Int32, mask=m_pack, cache_modifier=SYS))
                                p_scs.append(sdw)
                            else:
                                p_scs.append(buffer_ops.buffer_load(src_rs, fx.Int32(6144) + g_col, vec_width=1, dtype=fx.Uint8, mask=m_s & oks[r], cache_modifier=SYS))
                        for r in range_constexpr(R):
                            buffer_ops.buffer_store(p_pieces[r], qr, _code_off(rws[r], p) // 4, mask=m_q & oks[r], cache_modifier=CODE_NT)
                            if const_expr(pack_e8m0):
                                w_sc = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (q4 * 4 + (lane // 16)) * 4, p_scs[r]))
                                sc_u8 = ((w_sc >> (((lane // 4) % 4) * 8)) & 0xFF).to(fx.Uint8)
                                buffer_ops.buffer_store(sc_u8, sr, _scale_off(rws[r], g_col), mask=m_s & oks[r], cache_modifier=CODE_NT)
                            else:
                                buffer_ops.buffer_store(p_scs[r], sr, _scale_off(rws[r], g_col), mask=m_s & oks[r], cache_modifier=CODE_NT)
                    else:
                        for r in range_constexpr(R):
                            src_rs = buffer_ops.create_buffer_resource_from_addr(sel4(c, *bs) + RED_OFF + fx.Int64(j0 + r) * ROWB, num_records_bytes=ROWB)
                            piece = Vec(buffer_ops.buffer_load(src_rs, p * 4, vec_width=4, dtype=fx.Int32, mask=m_q & oks[r], cache_modifier=SYS))
                            sc = buffer_ops.buffer_load(src_rs, fx.Int32(6144) + g_col, vec_width=1, dtype=fx.Uint8, mask=m_s & oks[r], cache_modifier=SYS)
                            buffer_ops.buffer_store(piece, qr, _code_off(rws[r], p) // 4, mask=m_q & oks[r], cache_modifier=CODE_NT)
                            buffer_ops.buffer_store(sc, sr, _scale_off(rws[r], g_col), mask=m_s & oks[r], cache_modifier=CODE_NT)
                else:
                    wv = row(arg_w, 0, always)
                    wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
                    if const_expr(wave_handoffs):
                        wait_reduced_wave(mine, rw0, wave, e)
                    else:
                        wait_reduced(mine, rw0, e)
                    s_list = []
                    for r in range_constexpr(R):
                        res_pk = row(sel4(c, *bs) + RED_OFF + fx.Int64(j0 + r) * ROWB, SYS, oks[r])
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
                if const_expr(wave_handoffs):
                    wait_pullers_wave(mine, me, rw0, wave, e, always)
                else:
                    wait_pullers(mine, me, rw0, e, always)
                rot = wave % (WORLD - 1)
                peers = [
                    [
                        [
                            int8_b32_fetch_wave(
                                (
                                    mine + STG_OFF + fx.Int64(((me + 1 + (t + rot) % (WORLD - 1)) % WORLD) * MAX_Q_SLOT + j0 + r) * ROWB
                                    if const_expr(direct_push)
                                    else sel4((me + 1 + (t + rot) % (WORLD - 1)) % WORLD, *bs) + STG_OFF + rowoffs[r]
                                ),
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
                qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
                sr = buffer_ops.create_buffer_resource_from_addr(arg_s, num_records_bytes=i64_s_bytes)
                if const_expr(owned_res):
                    pieces, scs = _norm_quant_all(part, s_list, wvf)
                    for r in range_constexpr(R):
                        dst_rs = buffer_ops.create_buffer_resource_from_addr(mine + RED_OFF + fx.Int64(j0 + r) * ROWB, num_records_bytes=ROWB)
                        buffer_ops.buffer_store(pieces[r], dst_rs, p * 4, mask=m_q & oks[r], cache_modifier=SYS)
                        if const_expr(pack_e8m0):
                            sc32 = scs[r].to(fx.Int32) & 0xFF
                            l4 = lane & 3
                            q_sel = (lane >= 4).select(fx.Int32(1), fx.Int32(0))
                            b0 = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l4 * 16 + q_sel) * 4, sc32))
                            b1 = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l4 * 16 + 4 + q_sel) * 4, sc32))
                            b2 = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l4 * 16 + 8 + q_sel) * 4, sc32))
                            b3 = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l4 * 16 + 12 + q_sel) * 4, sc32))
                            sdw = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                            m_pack = oks[r] & ((lane < 4) | ((lane < 8) & has1))
                            buffer_ops.buffer_store(sdw, dst_rs, fx.Int32(1536) + wave * 32 + lane, mask=m_pack, cache_modifier=SYS)
                        else:
                            buffer_ops.buffer_store(scs[r], dst_rs, fx.Int32(6144) + g_col, mask=m_s & oks[r], cache_modifier=SYS)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    if const_expr(wave_handoffs):
                        publish_wave(*bs, me, rw0, wave, e, always)
                    else:
                        fx.gpu.barrier()
                        publish(*bs, me, rw0, e, always)
                    # Hide local residual[owned] + (arg_q, arg_s) stores behind pullers' xGMI reads!
                    for r in range_constexpr(R):
                        store_row(res_pks[r], arg_res + rowoffs[r], oks[r], 0)
                        buffer_ops.buffer_store(pieces[r], qr, _code_off(rws[r], p) // 4, mask=m_q & oks[r], cache_modifier=CODE_NT)
                        buffer_ops.buffer_store(scs[r], sr, _scale_off(rws[r], g_col), mask=m_s & oks[r], cache_modifier=CODE_NT)
                else:
                    for r in range_constexpr(R):
                        store_row(res_pks[r], mine + RED_OFF + fx.Int64(j0 + r) * ROWB, oks[r], SYS)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    if const_expr(wave_handoffs):
                        publish_wave(*bs, me, rw0, wave, e, always)
                    else:
                        fx.gpu.barrier()
                        publish(*bs, me, rw0, e, always)
                    s_bf16 = [[bf16x8(res_pks[r][h]) for h in range_constexpr(2)] for r in range_constexpr(R)]
                    pieces, scs = _norm_quant_all(part, s_bf16, wvf)
                    for r in range_constexpr(R):
                        store_row(res_pks[r], arg_res + rowoffs[r], oks[r], 0)
                        buffer_ops.buffer_store(pieces[r], qr, _code_off(rws[r], p) // 4, mask=m_q & oks[r], cache_modifier=CODE_NT)
                        buffer_ops.buffer_store(scs[r], sr, _scale_off(rws[r], g_col), mask=m_s & oks[r], cache_modifier=CODE_NT)
                buffer_ops.buffer_store(e, cr, rw0, mask=tx == 0, cache_modifier=0x10)

    @flyc.jit
    def launch_slots4_int8(
        i32_rows: fx.Int32, i32_q: fx.Int32, i32_me: fx.Int32, i32_sr: fx.Int32,
        arg_slots: fx.Int64, arg_sh: fx.Int64,
        arg_b0: fx.Int64, arg_b1: fx.Int64, arg_b2: fx.Int64, arg_b3: fx.Int64,
        arg_r: fx.Int64, arg_w: fx.Int64, arg_res: fx.Int64, arg_q: fx.Int64, arg_s: fx.Int64,
        i64_q_bytes: fx.Int64, i64_s_bytes: fx.Int64, arg_cnt: fx.Int64, i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        g = (i32_q + R - 1) // R
        kernel(
            i32_rows, i32_q, i32_me, i32_sr, arg_slots, arg_sh,
            arg_b0, arg_b1, arg_b2, arg_b3, arg_r, arg_w, arg_res, arg_q, arg_s,
            i64_q_bytes, i64_s_bytes, arg_cnt, i32_eps,
        ).launch(grid=(WORLD * g, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_slots4_int8.kernel_name = name
    launch_slots4_int8.compile_hints = PRELOAD_HINTS
    return launch_slots4_int8
