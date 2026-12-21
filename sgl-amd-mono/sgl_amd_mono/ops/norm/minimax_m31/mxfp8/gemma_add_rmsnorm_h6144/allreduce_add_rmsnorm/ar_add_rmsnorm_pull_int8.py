# SPDX-License-Identifier: Apache-2.0
"""TP4 post-attention AR + Add + Gemma RMSNorm (BF16 out), Phase-2 INT8-b32 (rows 12..127)."""
import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, Vector as Vec

from ..add_rmsnorm.add_rmsnorm import _block_sum
from ..add_rmsnorm.common import PRELOAD_HINTS, H, bf16x8, pk_bf16, rsqrt_rn, seq_sum_sq, wave_sum_lane63
from .common import SYS, WORLD, load_ptrs, sel4, sum4, unrotate
from .ar_add_rmsnorm_register import (
    MAX_ROWS, NW, NT, RED_OFF, ROWB,
    register_arrive, register_publish, register_wait_pullers, register_wait_reduced,
)
from .int8_b32 import int8_b32_store, int8_b32_fetch_wave, int8_b32_finish_wave, int8_b32_decode_f32


def compile_ar_add_rmsnorm_pull_int8(wave_handoffs=True, use_e8m0=False):
    codec = "e8m0" if use_e8m0 else "bf16s"
    name = f"ar_pull_int8_{codec}_" + ("wave" if wave_handoffs else "block") + "_h6144_ranks4_v189_v189"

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

            def row(base, cm, m):
                rs = buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                return Vec(buffer_ops.buffer_load(rs, off, vec_width=4, dtype=fx.Int32, mask=m, cache_modifier=cm))

            xs = load_ptrs(arg_x)
            local = row(sel4(me, *xs) + rowoff, 0, reducer)
            if const_expr(wave_handoffs):
                register_arrive(*bs, c, me, rw, wave, e, puller)
                register_wait_pullers(mine, me, rw, wave, e, reducer)
            else:
                register_arrive(*bs, c, me, rw, fx.Int32(0), e, puller & (wave == 0))
                register_wait_pullers(mine, me, rw, fx.Int32(0), e, reducer & (wave == 0))
                fx.gpu.barrier()
            rot = wave % (WORLD - 1)
            peer = [row(sel4((me + 1 + (t + rot) % (WORLD - 1)) % WORLD, *xs) + rowoff, SYS, reducer)
                    for t in range_constexpr(WORLD - 1)]
            rr = buffer_ops.create_buffer_resource_from_addr(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), num_records_bytes=ROWB)
            rv = bf16x8(Vec(buffer_ops.buffer_load(rr, off, vec_width=4, dtype=fx.Int32)))
            wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=ROWB)
            wv = bf16x8(Vec(buffer_ops.buffer_load(wr, off, vec_width=4, dtype=fx.Int32)))
            reduced = sum4([local] + unrotate(rot, peer))
            q0, q1, sc = int8_b32_store(reduced, mine + RED_OFF + fx.Int64(j) * ROWB, tx, reducer, use_e8m0)
            fx.rocdl.s_waitcnt(vmcnt=0)
            if const_expr(wave_handoffs):
                register_publish(*bs, me, rw, wave, e, reducer)
            else:
                fx.gpu.barrier()
                register_publish(*bs, me, rw, fx.Int32(0), e, reducer & (wave == 0))
            if puller:
                if const_expr(wave_handoffs):
                    register_wait_reduced(mine, rw, wave, e)
                else:
                    register_wait_reduced(mine, rw, fx.Int32(0), e)
                    fx.gpu.barrier()
            pulled = int8_b32_fetch_wave(sel4(c, *bs) + RED_OFF + fx.Int64(j) * ROWB, tx, puller)
            x_red = int8_b32_decode_f32(q0, q1, sc)
            x_pul = int8_b32_finish_wave(pulled, tx, use_e8m0)
            s = [puller.select(x_pul[i], x_red[i]) + rv[i] for i in range_constexpr(8)]
            res = [pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(4)]
            acc = wave_sum_lane63(seq_sum_sq(s))
            if lane == 63:
                part[wave] = acc
            resr = buffer_ops.create_buffer_resource_from_addr(arg_res + rowoff, num_records_bytes=ROWB)
            buffer_ops.buffer_store(Vec.from_elements(res, fx.Int32), resr, off)
            fx.gpu.barrier()
            rstd = rsqrt_rn(_block_sum([part[i] for i in range_constexpr(NW)]), i32_eps.bitcast(fx.Float32))
            y = [(s[i] * rstd) * (wv[i] + fx.Float32(1.0)) for i in range_constexpr(8)]
            out = [pk_bf16(y[2 * i], y[2 * i + 1]) for i in range_constexpr(4)]
            outr = buffer_ops.create_buffer_resource_from_addr(arg_out + rowoff, num_records_bytes=ROWB)
            buffer_ops.buffer_store(Vec.from_elements(out, fx.Int32), outr, off)
            buffer_ops.buffer_store(e, cr, rw, mask=tx == 0, cache_modifier=0x10)

    @flyc.jit
    def launch_ar_pull_int8(
        i32_rows: fx.Int32, i32_q: fx.Int32, i32_me: fx.Int32, i32_sx: fx.Int32, i32_sr: fx.Int32,
        arg_x: fx.Int64, arg_b0: fx.Int64, arg_b1: fx.Int64, arg_b2: fx.Int64, arg_b3: fx.Int64,
        arg_r: fx.Int64, arg_w: fx.Int64, arg_out: fx.Int64, arg_res: fx.Int64,
        arg_cnt: fx.Int64, i32_eps: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            i32_rows, i32_q, i32_me, i32_sx, i32_sr, arg_x,
            arg_b0, arg_b1, arg_b2, arg_b3, arg_r, arg_w, arg_out, arg_res, arg_cnt, i32_eps,
        ).launch(grid=(WORLD * i32_q, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_ar_pull_int8.kernel_name = name
    launch_ar_pull_int8.compile_hints = PRELOAD_HINTS
    return launch_ar_pull_int8
