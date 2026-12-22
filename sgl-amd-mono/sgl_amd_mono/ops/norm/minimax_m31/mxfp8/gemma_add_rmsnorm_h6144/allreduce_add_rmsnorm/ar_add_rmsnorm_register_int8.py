# SPDX-License-Identifier: Apache-2.0
"""TP4 post-attention / final AR + Add + Gemma RMSNorm (BF16 out, rows 128..384).
V16.1: `owned_res=True` (60 post-attn layers): Reducer norms M/4 rows, publishes INT8(y),
hides local residual/out stores; Pullers ONLY decode INT8(y) -> out (ZERO residual R+W,
ZERO weight load, ZERO norm, ZERO barrier!). `owned_res=False` (Layer 59 final): Reducer
adds residual[owned] and broadcasts exact BF16 res_pk for aux_hidden_states capture."""
import os
import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, Vector as Vec

from ..add_rmsnorm.add_rmsnorm import _block_sum
from ..add_rmsnorm.common import PRELOAD_HINTS, H, bf16x8, pk_bf16, rsqrt_rn, seq_sum_sq, wave_sum_lane63
from .common import SYS, WORLD, sel4
from .ar_add_rmsnorm_register import (
    MAX_ROWS, NW, NT, RED_OFF, RED2_OFF, STG_OFF, ROWB,
    register_arrive, register_publish, register_wait_pullers, register_wait_reduced,
)
from .int8_b32 import (
    int8_b32_decode_f32,
    int8_b32_fetch_wave,
    int8_b32_finish_wave,
    int8_b32_store,
    int8_b32_store_3peers,
    sum4_int8_to_f32,
)


def compile_ar_add_rmsnorm_register_int8(wave_handoffs=True, use_e8m0=False, owned_res=True):
    direct_push = os.getenv("M31_V18_AR_REG_DP", "1") != "0"
    p2_push = os.getenv("M31_V24_AR_P2_PUSH", "0") != "0"
    MAX_Q_SLOT = MAX_ROWS // WORLD
    codec = "e8m0" if use_e8m0 else "bf16s"
    mode = "own" if owned_res else "fullres"
    v18tag = ("_dp" if direct_push else "") + ("_p2p" if p2_push else "")
    name = f"ar_reg_int8_{codec}_{mode}_" + ("wave" if wave_handoffs else "block") + f"_v161{v18tag}_h6144_ranks4_v24"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 16]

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
        reducer = b < q
        puller = b >= q
        k = b - q
        one, zero = fx.Int32(1), fx.Int32(0)
        ci = (k >= q).select(one, zero) + (k >= 2 * q).select(one, zero)
        c = reducer.select(me, (me + 1 + ci) % WORLD)
        j = reducer.select(b, k - ci * q)
        rw = c * q + j
        if rw < i32_rows:
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            bs = (arg_b0, arg_b1, arg_b2, arg_b3)
            mine = sel4(me, *bs)
            cr = buffer_ops.create_buffer_resource_from_addr(arg_cnt, num_records_bytes=MAX_ROWS * 4)
            e = fx.Int32(buffer_ops.buffer_load(cr, rw, vec_width=1, dtype=fx.Int32, cache_modifier=0x10)) + 1
            off = tx * 4
            rowoff = fx.Int64(rw) * ROWB
            always = fx.Boolean(True)

            xr = buffer_ops.create_buffer_resource_from_addr(arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2), num_records_bytes=ROWB)
            local = Vec(buffer_ops.buffer_load(xr, off, vec_width=4, dtype=fx.Int32))

            def _norm_only(part_arr, s, wv):
                acc = wave_sum_lane63(seq_sum_sq(s))
                if lane == 63:
                    part_arr[wave] = acc
                fx.gpu.barrier()
                rstd = rsqrt_rn(_block_sum([part_arr[i] for i in range_constexpr(NW)]), i32_eps.bitcast(fx.Float32))
                y = [(s[i] * rstd) * (wv[i] + fx.Float32(1.0)) for i in range_constexpr(8)]
                return Vec.from_elements([pk_bf16(y[2 * i], y[2 * i + 1]) for i in range_constexpr(4)], fx.Int32)

            if puller:
                stg_dst = (
                    sel4(c, *bs) + STG_OFF + fx.Int64(me * MAX_Q_SLOT + j) * ROWB
                    if const_expr(direct_push)
                    else mine + STG_OFF + rowoff
                )
                int8_b32_store(local, stg_dst, tx, always, use_e8m0)
                fx.rocdl.s_waitcnt(vmcnt=0)
                if const_expr(wave_handoffs):
                    register_arrive(*bs, c, me, rw, wave, e, always)
                else:
                    fx.gpu.barrier()
                    register_arrive(*bs, c, me, rw, fx.Int32(0), e, wave == 0)
                if const_expr(owned_res):
                    if const_expr(wave_handoffs):
                        register_wait_reduced(mine, rw, wave, e)
                    else:
                        register_wait_reduced(mine, rw, fx.Int32(0), e)
                        fx.gpu.barrier()
                    pulled = int8_b32_fetch_wave(
                        mine + RED2_OFF + fx.Int64(c * MAX_Q_SLOT + j) * ROWB
                        if const_expr(p2_push)
                        else sel4(c, *bs) + RED_OFF + fx.Int64(j) * ROWB,
                        tx, always,
                    )
                    y_pul = int8_b32_finish_wave(pulled, tx, use_e8m0)
                    ypk = Vec.from_elements([pk_bf16(y_pul[2 * i], y_pul[2 * i + 1]) for i in range_constexpr(4)], fx.Int32)
                    outr = buffer_ops.create_buffer_resource_from_addr(arg_out + rowoff, num_records_bytes=ROWB)
                    buffer_ops.buffer_store(ypk, outr, off)
                else:
                    wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=ROWB)
                    wv = bf16x8(Vec(buffer_ops.buffer_load(wr, off, vec_width=4, dtype=fx.Int32)))
                    if const_expr(wave_handoffs):
                        register_wait_reduced(mine, rw, wave, e)
                    else:
                        register_wait_reduced(mine, rw, fx.Int32(0), e)
                        fx.gpu.barrier()
                    src_rs = buffer_ops.create_buffer_resource_from_addr(sel4(c, *bs) + RED_OFF + fx.Int64(j) * ROWB, num_records_bytes=ROWB)
                    res_pk = Vec(buffer_ops.buffer_load(src_rs, off, vec_width=4, dtype=fx.Int32, cache_modifier=SYS))
                    resr = buffer_ops.create_buffer_resource_from_addr(arg_res + rowoff, num_records_bytes=ROWB)
                    buffer_ops.buffer_store(res_pk, resr, off)
                    ypk = _norm_only(part, bf16x8(res_pk), wv)
                    outr = buffer_ops.create_buffer_resource_from_addr(arg_out + rowoff, num_records_bytes=ROWB)
                    buffer_ops.buffer_store(ypk, outr, off)
                buffer_ops.buffer_store(e, cr, rw, mask=tx == 0, cache_modifier=0x10)

            if reducer:
                rr = buffer_ops.create_buffer_resource_from_addr(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), num_records_bytes=ROWB)
                rv = bf16x8(Vec(buffer_ops.buffer_load(rr, off, vec_width=4, dtype=fx.Int32)))
                wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=ROWB)
                wv = bf16x8(Vec(buffer_ops.buffer_load(wr, off, vec_width=4, dtype=fx.Int32)))
                if const_expr(wave_handoffs):
                    register_wait_pullers(mine, me, rw, wave, e, always)
                else:
                    register_wait_pullers(mine, me, rw, fx.Int32(0), e, wave == 0)
                    fx.gpu.barrier()
                rot = wave % (WORLD - 1)
                peers = [
                    int8_b32_fetch_wave(
                        (
                            mine + STG_OFF + fx.Int64(((me + 1 + (t + rot) % (WORLD - 1)) % WORLD) * MAX_Q_SLOT + j) * ROWB
                            if const_expr(direct_push)
                            else sel4((me + 1 + (t + rot) % (WORLD - 1)) % WORLD, *bs) + STG_OFF + rowoff
                        ),
                        tx, always,
                    )
                    for t in range_constexpr(WORLD - 1)
                ]
                sum_f32 = sum4_int8_to_f32(local, peers, tx, rot, use_e8m0)
                s = [sum_f32[i] + rv[i] for i in range_constexpr(8)]
                res_pk = Vec.from_elements([pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(4)], fx.Int32)
                if const_expr(owned_res):
                    ypk = _norm_only(part, s, wv)
                    if const_expr(p2_push):
                        q0, q1, sc = int8_b32_store_3peers(
                            ypk, *bs, me,
                            fx.Int64(RED2_OFF) + fx.Int64(me * MAX_Q_SLOT + j) * ROWB,
                            tx, rot, always, use_e8m0,
                        )
                    else:
                        q0, q1, sc = int8_b32_store(ypk, mine + RED_OFF + fx.Int64(j) * ROWB, tx, always, use_e8m0)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    if const_expr(wave_handoffs):
                        register_publish(*bs, me, rw, wave, e, always)
                    else:
                        fx.gpu.barrier()
                        register_publish(*bs, me, rw, fx.Int32(0), e, wave == 0)
                    # Hide local residual + exact decoded out stores behind pullers' xGMI reads!
                    resr = buffer_ops.create_buffer_resource_from_addr(arg_res + rowoff, num_records_bytes=ROWB)
                    buffer_ops.buffer_store(res_pk, resr, off)
                    y_red = int8_b32_decode_f32(q0, q1, sc)
                    ypk_q = Vec.from_elements([pk_bf16(y_red[2 * i], y_red[2 * i + 1]) for i in range_constexpr(4)], fx.Int32)
                    outr = buffer_ops.create_buffer_resource_from_addr(arg_out + rowoff, num_records_bytes=ROWB)
                    buffer_ops.buffer_store(ypk_q, outr, off)
                else:
                    dst_rs = buffer_ops.create_buffer_resource_from_addr(mine + RED_OFF + fx.Int64(j) * ROWB, num_records_bytes=ROWB)
                    buffer_ops.buffer_store(res_pk, dst_rs, off, cache_modifier=SYS)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    if const_expr(wave_handoffs):
                        register_publish(*bs, me, rw, wave, e, always)
                    else:
                        fx.gpu.barrier()
                        register_publish(*bs, me, rw, fx.Int32(0), e, wave == 0)
                    resr = buffer_ops.create_buffer_resource_from_addr(arg_res + rowoff, num_records_bytes=ROWB)
                    buffer_ops.buffer_store(res_pk, resr, off)
                    ypk = _norm_only(part, bf16x8(res_pk), wv)
                    outr = buffer_ops.create_buffer_resource_from_addr(arg_out + rowoff, num_records_bytes=ROWB)
                    buffer_ops.buffer_store(ypk, outr, off)
                buffer_ops.buffer_store(e, cr, rw, mask=tx == 0, cache_modifier=0x10)

    @flyc.jit
    def launch_ar_reg_int8(
        i32_rows: fx.Int32, i32_q: fx.Int32, i32_me: fx.Int32, i32_sx: fx.Int32, i32_sr: fx.Int32,
        arg_x: fx.Int64, arg_b0: fx.Int64, arg_b1: fx.Int64, arg_b2: fx.Int64, arg_b3: fx.Int64,
        arg_r: fx.Int64, arg_w: fx.Int64, arg_out: fx.Int64, arg_res: fx.Int64,
        arg_cnt: fx.Int64, i32_eps: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            i32_rows, i32_q, i32_me, i32_sx, i32_sr, arg_x,
            arg_b0, arg_b1, arg_b2, arg_b3, arg_r, arg_w, arg_out, arg_res, arg_cnt, i32_eps,
        ).launch(grid=(WORLD * i32_q, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_ar_reg_int8.kernel_name = name
    launch_ar_reg_int8.compile_hints = PRELOAD_HINTS
    return launch_ar_reg_int8
