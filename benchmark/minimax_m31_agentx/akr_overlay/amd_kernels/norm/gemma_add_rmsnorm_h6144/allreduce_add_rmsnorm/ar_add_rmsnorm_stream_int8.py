# SPDX-License-Identifier: Apache-2.0
"""Streamed TP4 post-attention / final AR + Add + Gemma RMSNorm (BF16 out, rows 385..1024).
V16.7: Routes onto `register_bufs` (`MAX_ROWS=1024`, `LINE=64 >= 12*4=48`) with per-wave handoffs
(`register_arrive/wait_pullers/publish/wait_reduced`) + 1-barrier batched `_norm_all` (`Shared.part[48]`)."""
import os
import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, Vector as Vec

from ..add_rmsnorm.add_rmsnorm import NW, _block_sum
from ..add_rmsnorm.common import (
    PRELOAD_HINTS, H, bf16x8, pk_bf16, rsqrt_rn, seq_sum_sq, wave_sum_lane63, xcd_grid, xcd_row,
)
from .ar_add_rmsnorm_register import (
    MAX_ROWS as REG_MAX_ROWS, RED_OFF as REG_RED_OFF, STG_OFF as REG_STG_OFF,
    register_arrive, register_publish, register_wait_pullers, register_wait_reduced,
)
from .ar_add_rmsnorm_stream import (
    MAX_ROWS as STM_MAX_ROWS, NT, RED_OFF as STM_RED_OFF, ROWB, STG_OFF as STM_STG_OFF,
    publish_stream, sub_rows, wait_reduced_stream,
)
from .common import SYS, WORLD, arrive, sel4, wait_pullers
from .int8_b32 import (
    int8_b32_decode_f32,
    int8_b32_fetch_wave,
    int8_b32_finish_wave,
    int8_b32_store,
    sum4_int8_to_f32,
)


def compile_ar_add_rmsnorm_stream_int8(rpw: int = 2, use_e8m0: bool = False, owned_res: bool = True):
    R = rpw
    if R == 3:
        S = int(os.getenv("M31_V16_STREAM_S3", "3"))
    elif R == 2:
        S = int(os.getenv("M31_V18_STREAM_S2", "2"))
    else:
        S = sub_rows(R)
    assert R % S == 0, (R, S)
    N_SUB = R // S
    wave_mode = (os.getenv("M31_V17_STREAM_WAVE", "1") != "0") and (S <= 4)
    direct_push = os.getenv("M31_V18_AR_DIRECT_PUSH", "0") != "0"
    hoist_local = os.getenv("M31_V18_AR_HOIST_LOCAL", "0") != "0"
    BUF_MAX_ROWS = REG_MAX_ROWS if wave_mode else STM_MAX_ROWS
    BUF_RED_OFF = REG_RED_OFF if wave_mode else STM_RED_OFF
    BUF_STG_OFF = REG_STG_OFF if wave_mode else STM_STG_OFF
    MAX_Q_SLOT = BUF_MAX_ROWS // WORLD
    codec = "e8m0" if use_e8m0 else "bf16s"
    mode = "own" if owned_res else "fullres"
    wtag = "wv17" if wave_mode else "v161"
    v18tag = ("_dp" if direct_push else "") + ("_hl" if hoist_local else "")
    name = f"ar_stream_int8_{codec}_{mode}_r{R}_s{S}_{wtag}{v18tag}_h6144_ranks4_v189"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 48]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        i32_rows: fx.Int32, i32_q: fx.Int32, i32_me: fx.Int32, i32_sx: fx.Int32, i32_sr: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64, arg_b1: fx.Int64, arg_b2: fx.Int64, arg_b3: fx.Int64,
        arg_r: fx.Int64, arg_w: fx.Int64, arg_out: fx.Int64, arg_res: fx.Int64,
        arg_cnt: fx.Int64, i32_eps: fx.Int32,
    ):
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
            cr = buffer_ops.create_buffer_resource_from_addr(arg_cnt, num_records_bytes=BUF_MAX_ROWS * 4)
            off = tx * 4

            def count(j):
                return fx.Int32(buffer_ops.buffer_load(cr, rw0 + j * S, vec_width=1, dtype=fx.Int32, cache_modifier=0x10)) + 1

            def sub_ok(j):
                return (j0 + j * S < q) & (rw0 + j * S < i32_rows)

            def _norm_all(part_arr, s_list, wv):
                accs = [wave_sum_lane63(seq_sum_sq(s_list[r])) for r in range_constexpr(S)]
                for r in range_constexpr(S):
                    if lane == 63:
                        part_arr[r * NW + wave] = accs[r]
                fx.gpu.barrier()
                ypks = []
                for r in range_constexpr(S):
                    rstd = rsqrt_rn(_block_sum([part_arr[r * NW + n] for n in range_constexpr(NW)]), i32_eps.bitcast(fx.Float32))
                    ys = [(s_list[r][n] * rstd) * (wv[n] + fx.Float32(1.0)) for n in range_constexpr(8)]
                    ypks.append(Vec.from_elements([pk_bf16(ys[2 * n], ys[2 * n + 1]) for n in range_constexpr(4)], fx.Int32))
                if const_expr(N_SUB > 1):
                    fx.gpu.barrier()
                return ypks

            rot = wave % (WORLD - 1)
            e_list = [count(j) for j in range_constexpr(N_SUB)]

            if puller:
                for j in range_constexpr(N_SUB):
                    ej = e_list[j]
                    sok = sub_ok(j)
                    for r in range_constexpr(S):
                        ri = j * S + r
                        rw = rw0 + ri
                        ok = (j0 + ri < q) & (rw < i32_rows)
                        xr = buffer_ops.create_buffer_resource_from_addr(arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2), num_records_bytes=ROWB)
                        lv = Vec(buffer_ops.buffer_load(xr, off, vec_width=4, dtype=fx.Int32, mask=ok))
                        stg_dst = (
                            sel4(c, *bs) + BUF_STG_OFF + fx.Int64(me * MAX_Q_SLOT + j0 + ri) * ROWB
                            if const_expr(direct_push)
                            else mine + BUF_STG_OFF + fx.Int64(rw) * ROWB
                        )
                        int8_b32_store(lv, stg_dst, tx, ok, use_e8m0)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    if const_expr(wave_mode):
                        register_arrive(*bs, c, me, rw0 + j * S, wave, ej, sok)
                    else:
                        fx.gpu.barrier()
                        arrive(*bs, c, me, rw0 + j * S, ej, sok)
                if const_expr(owned_res):
                    for j in range_constexpr(N_SUB):
                        ej = e_list[j]
                        sok = sub_ok(j)
                        if sok:
                            if const_expr(wave_mode):
                                register_wait_reduced(mine, rw0 + j * S, wave, ej)
                            else:
                                wait_reduced_stream(mine, rw0 + j * S, ej)
                        if const_expr(hoist_local):
                            fetches = []
                            for r in range_constexpr(S):
                                ri = j * S + r
                                rw = rw0 + ri
                                ok = (j0 + ri < q) & (rw < i32_rows)
                                fetches.append(int8_b32_fetch_wave(sel4(c, *bs) + BUF_RED_OFF + fx.Int64(j0 + ri) * ROWB, tx, ok))
                            for r in range_constexpr(S):
                                ri = j * S + r
                                rw = rw0 + ri
                                ok = (j0 + ri < q) & (rw < i32_rows)
                                y_pul = int8_b32_finish_wave(fetches[r], tx, use_e8m0)
                                ypk = Vec.from_elements([pk_bf16(y_pul[2 * n], y_pul[2 * n + 1]) for n in range_constexpr(4)], fx.Int32)
                                outr = buffer_ops.create_buffer_resource_from_addr(arg_out + fx.Int64(rw) * ROWB, num_records_bytes=ROWB)
                                buffer_ops.buffer_store(ypk, outr, off, mask=ok)
                        else:
                            for r in range_constexpr(S):
                                ri = j * S + r
                                rw = rw0 + ri
                                ok = (j0 + ri < q) & (rw < i32_rows)
                                y_pul = int8_b32_finish_wave(
                                    int8_b32_fetch_wave(sel4(c, *bs) + BUF_RED_OFF + fx.Int64(j0 + ri) * ROWB, tx, ok),
                                    tx, use_e8m0,
                                )
                                ypk = Vec.from_elements([pk_bf16(y_pul[2 * n], y_pul[2 * n + 1]) for n in range_constexpr(4)], fx.Int32)
                                outr = buffer_ops.create_buffer_resource_from_addr(arg_out + fx.Int64(rw) * ROWB, num_records_bytes=ROWB)
                                buffer_ops.buffer_store(ypk, outr, off, mask=ok)
                        buffer_ops.buffer_store(ej, cr, rw0 + j * S, mask=(tx == 0) & sok, cache_modifier=0x10)
                else:
                    wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=ROWB)
                    wv = bf16x8(Vec(buffer_ops.buffer_load(wr, off, vec_width=4, dtype=fx.Int32)))
                    for j in range_constexpr(N_SUB):
                        ej = e_list[j]
                        sok = sub_ok(j)
                        if sok:
                            if const_expr(wave_mode):
                                register_wait_reduced(mine, rw0 + j * S, wave, ej)
                            else:
                                wait_reduced_stream(mine, rw0 + j * S, ej)
                        s_list = []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            src_rs = buffer_ops.create_buffer_resource_from_addr(sel4(c, *bs) + BUF_RED_OFF + fx.Int64(j0 + ri) * ROWB, num_records_bytes=ROWB)
                            res_pk = Vec(buffer_ops.buffer_load(src_rs, off, vec_width=4, dtype=fx.Int32, mask=ok, cache_modifier=SYS))
                            resr = buffer_ops.create_buffer_resource_from_addr(arg_res + fx.Int64(rw) * ROWB, num_records_bytes=ROWB)
                            buffer_ops.buffer_store(res_pk, resr, off, mask=ok)
                            s_list.append(bf16x8(res_pk))
                        ypks = _norm_all(part, s_list, wv)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            outr = buffer_ops.create_buffer_resource_from_addr(arg_out + fx.Int64(rw) * ROWB, num_records_bytes=ROWB)
                            buffer_ops.buffer_store(ypks[r], outr, off, mask=ok)
                        buffer_ops.buffer_store(ej, cr, rw0 + j * S, mask=(tx == 0) & sok, cache_modifier=0x10)

            if reducer:
                wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=ROWB)
                wv = bf16x8(Vec(buffer_ops.buffer_load(wr, off, vec_width=4, dtype=fx.Int32)))
                for j in range_constexpr(N_SUB):
                    ej = e_list[j]
                    sok = sub_ok(j)
                    if const_expr(hoist_local):
                        locs_h, rvs_h = [], []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            xr = buffer_ops.create_buffer_resource_from_addr(arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2), num_records_bytes=ROWB)
                            locs_h.append(Vec(buffer_ops.buffer_load(xr, off, vec_width=4, dtype=fx.Int32, mask=ok)))
                            rr = buffer_ops.create_buffer_resource_from_addr(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), num_records_bytes=ROWB)
                            rvs_h.append(bf16x8(Vec(buffer_ops.buffer_load(rr, off, vec_width=4, dtype=fx.Int32, mask=ok))))
                    if const_expr(wave_mode):
                        register_wait_pullers(mine, me, rw0 + j * S, wave, ej, sok)
                    else:
                        wait_pullers(mine, me, rw0 + j * S, ej, sok)
                    if const_expr(owned_res):
                        s_list, res_pks = [], []
                        peers_all = []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            if const_expr(not hoist_local):
                                xr = buffer_ops.create_buffer_resource_from_addr(arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2), num_records_bytes=ROWB)
                                loc = Vec(buffer_ops.buffer_load(xr, off, vec_width=4, dtype=fx.Int32, mask=ok))
                                rr = buffer_ops.create_buffer_resource_from_addr(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), num_records_bytes=ROWB)
                                rv = bf16x8(Vec(buffer_ops.buffer_load(rr, off, vec_width=4, dtype=fx.Int32, mask=ok)))
                            peers = [
                                int8_b32_fetch_wave(
                                    (
                                        mine + BUF_STG_OFF + fx.Int64(((me + 1 + (t + rot) % (WORLD - 1)) % WORLD) * MAX_Q_SLOT + j0 + ri) * ROWB
                                        if const_expr(direct_push)
                                        else sel4((me + 1 + (t + rot) % (WORLD - 1)) % WORLD, *bs) + BUF_STG_OFF + fx.Int64(rw) * ROWB
                                    ),
                                    tx, ok,
                                )
                                for t in range_constexpr(WORLD - 1)
                            ]
                            if const_expr(hoist_local):
                                peers_all.append(peers)
                            else:
                                sum_f32 = sum4_int8_to_f32(loc, peers, tx, rot, use_e8m0)
                                s = [sum_f32[n] + rv[n] for n in range_constexpr(8)]
                                s_list.append(s)
                                res_pks.append(Vec.from_elements([pk_bf16(s[2 * n], s[2 * n + 1]) for n in range_constexpr(4)], fx.Int32))
                        if const_expr(hoist_local):
                            for r in range_constexpr(S):
                                sum_f32 = sum4_int8_to_f32(locs_h[r], peers_all[r], tx, rot, use_e8m0)
                                rv = rvs_h[r]
                                s = [sum_f32[n] + rv[n] for n in range_constexpr(8)]
                                s_list.append(s)
                                res_pks.append(Vec.from_elements([pk_bf16(s[2 * n], s[2 * n + 1]) for n in range_constexpr(4)], fx.Int32))
                        ypks = _norm_all(part, s_list, wv)
                        red_qs = []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            red_qs.append(int8_b32_store(ypks[r], mine + BUF_RED_OFF + fx.Int64(j0 + ri) * ROWB, tx, ok, use_e8m0))
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        if const_expr(wave_mode):
                            register_publish(*bs, me, rw0 + j * S, wave, ej, sok)
                        else:
                            fx.gpu.barrier()
                            publish_stream(*bs, me, rw0 + j * S, ej, sok)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            resr = buffer_ops.create_buffer_resource_from_addr(arg_res + fx.Int64(rw) * ROWB, num_records_bytes=ROWB)
                            buffer_ops.buffer_store(res_pks[r], resr, off, mask=ok)
                            y_red = int8_b32_decode_f32(*red_qs[r])
                            ypk_q = Vec.from_elements([pk_bf16(y_red[2 * n], y_red[2 * n + 1]) for n in range_constexpr(4)], fx.Int32)
                            outr = buffer_ops.create_buffer_resource_from_addr(arg_out + fx.Int64(rw) * ROWB, num_records_bytes=ROWB)
                            buffer_ops.buffer_store(ypk_q, outr, off, mask=ok)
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
                                xr = buffer_ops.create_buffer_resource_from_addr(arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2), num_records_bytes=ROWB)
                                loc = Vec(buffer_ops.buffer_load(xr, off, vec_width=4, dtype=fx.Int32, mask=ok))
                                rr = buffer_ops.create_buffer_resource_from_addr(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), num_records_bytes=ROWB)
                                rv = bf16x8(Vec(buffer_ops.buffer_load(rr, off, vec_width=4, dtype=fx.Int32, mask=ok)))
                            peers = [
                                int8_b32_fetch_wave(
                                    (
                                        mine + BUF_STG_OFF + fx.Int64(((me + 1 + (t + rot) % (WORLD - 1)) % WORLD) * MAX_Q_SLOT + j0 + ri) * ROWB
                                        if const_expr(direct_push)
                                        else sel4((me + 1 + (t + rot) % (WORLD - 1)) % WORLD, *bs) + BUF_STG_OFF + fx.Int64(rw) * ROWB
                                    ),
                                    tx, ok,
                                )
                                for t in range_constexpr(WORLD - 1)
                            ]
                            sum_f32 = sum4_int8_to_f32(loc, peers, tx, rot, use_e8m0)
                            s = [sum_f32[n] + rv[n] for n in range_constexpr(8)]
                            rpk = Vec.from_elements([pk_bf16(s[2 * n], s[2 * n + 1]) for n in range_constexpr(4)], fx.Int32)
                            dst_rs = buffer_ops.create_buffer_resource_from_addr(mine + BUF_RED_OFF + fx.Int64(j0 + ri) * ROWB, num_records_bytes=ROWB)
                            buffer_ops.buffer_store(rpk, dst_rs, off, mask=ok, cache_modifier=SYS)
                            res_pks.append(rpk)
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        if const_expr(wave_mode):
                            register_publish(*bs, me, rw0 + j * S, wave, ej, sok)
                        else:
                            fx.gpu.barrier()
                            publish_stream(*bs, me, rw0 + j * S, ej, sok)
                        ypks = _norm_all(part, [bf16x8(res_pks[r]) for r in range_constexpr(S)], wv)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            resr = buffer_ops.create_buffer_resource_from_addr(arg_res + fx.Int64(rw) * ROWB, num_records_bytes=ROWB)
                            buffer_ops.buffer_store(res_pks[r], resr, off, mask=ok)
                            outr = buffer_ops.create_buffer_resource_from_addr(arg_out + fx.Int64(rw) * ROWB, num_records_bytes=ROWB)
                            buffer_ops.buffer_store(ypks[r], outr, off, mask=ok)
                    buffer_ops.buffer_store(ej, cr, rw0 + j * S, mask=(tx == 0) & sok, cache_modifier=0x10)

    @flyc.jit
    def launch_ar_stream_int8(
        i32_rows: fx.Int32, i32_q: fx.Int32, i32_me: fx.Int32, i32_sx: fx.Int32, i32_sr: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64, arg_b1: fx.Int64, arg_b2: fx.Int64, arg_b3: fx.Int64,
        arg_r: fx.Int64, arg_w: fx.Int64, arg_out: fx.Int64, arg_res: fx.Int64,
        arg_cnt: fx.Int64, i32_eps: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            i32_rows, i32_q, i32_me, i32_sx, i32_sr, arg_x,
            arg_b0, arg_b1, arg_b2, arg_b3,
            arg_r, arg_w, arg_out, arg_res, arg_cnt, i32_eps,
        ).launch(
            grid=(fx.Int64(xcd_grid((i32_q + (R - 1)) // R) * WORLD), 1, 1),
            block=(NT, 1, 1),
            stream=stream,
        )

    launch_ar_stream_int8.kernel_name = name
    launch_ar_stream_int8.compile_hints = PRELOAD_HINTS
    return launch_ar_stream_int8
