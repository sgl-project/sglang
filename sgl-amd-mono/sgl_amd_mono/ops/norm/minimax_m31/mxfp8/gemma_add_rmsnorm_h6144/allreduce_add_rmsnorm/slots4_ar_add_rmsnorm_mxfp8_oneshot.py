# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MoE combine + TP4 one-shot all-reduce + residual add + Gemma RMSNorm + MXFP8 quant (tiled codes), the fewest rows,
eager or in graphs.

One workgroup per row: every rank stages its slot sum (``local_sum``) in one of two copies (call-count parity), signals
the peers per wave and reads their 3 copies, then sums the 4 partials in the two-stage kernels' chunk order. Only the
rank sum runs with hardware FP32 FTZ (``common._enter_fp32_ftz``: every operand crosses the mode-change asm, every sum
the restore), so the slot sums and the norm keep denormals.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..add_rmsnorm.add_rmsnorm import NW as NW12, _block_sum as _block_sum12
from ..add_rmsnorm.add_rmsnorm_mxfp8 import (
    NT as CODE_NT,
)
from ..add_rmsnorm.add_rmsnorm_mxfp8 import (
    _code_off,
    _codes,
    _e8m0,
    _scale_off,
    _set_fp16_ovfl,
)
from ..add_rmsnorm.common import (
    PRELOAD_HINTS,
    bf16x8,
    pk_bf16,
    rsqrt_rn,
    seq_sum_sq,
    swap_xor1,
    wave_sum_lane63,
)
from .common import (
    MAX_ROWS,
    SYS,
    WORLD,
    _enter_fp32_ftz,
    _flag_store,
    _restore_fp32_denorm_mode,
    _spin,
    _sum4_hardware_ftz,
    sel4,
)
from .slots4_ar_add_rmsnorm_mxfp8 import (
    NW,
    ROWB,
    SLOTS,
    SLOTS_BUF_BYTES,
    local_sum,
)

ONESHOT_ROWS = 22
ONE_OFF = SLOTS_BUF_BYTES  # [2, ONESHOT_ROWS, H] bf16 partials (two copies by call-count parity), after the 2-stage's
# 128-byte cache-line isolated wave flags: (b * NW12 + v) * 128 + s * 4 at WFLAG_OFF
WFLAG_OFF = ONE_OFF + 2 * ONESHOT_ROWS * ROWB
WFLAG_BYTES = (ONESHOT_ROWS * NW12 * 128 + 4095) // 4096 * 4096
assert ONESHOT_ROWS * NW * WORLD * 4 <= WFLAG_BYTES
ONESHOT_BUF_BYTES = WFLAG_OFF + WFLAG_BYTES


def compile_slots4_ar_add_rmsnorm_mxfp8_oneshot_nw12_pull():
    capacity, wave_flag_off = ONESHOT_ROWS, WFLAG_OFF
    nt12 = 64 * NW12
    name = "sum_slots4_shared_allreduce_oneshot_nw12_pull_scoped_ftz_ranks4_gemma_add_rmsnorm_mxfp8_tiled_h6144"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 16]

    @flyc.kernel(name=name, known_block_size=[nt12, 1, 1])
    def kernel(
        i32_rows: fx.Int32, i32_q: fx.Int32, i32_me: fx.Int32, i32_sr: fx.Int32,
        arg_slots: fx.Int64, arg_sh: fx.Int64,
        arg_b0: fx.Int64, arg_b1: fx.Int64, arg_b2: fx.Int64, arg_b3: fx.Int64,
        arg_r: fx.Int64, arg_w: fx.Int64, arg_res: fx.Int64, arg_q: fx.Int64, arg_s: fx.Int64,
        i64_q_bytes: fx.Int64, i64_s_bytes: fx.Int64, arg_cnt: fx.Int64, i32_eps: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx, rw = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me = i32_me
        smem = fx.SharedAllocator().allocate(Shared).peek()
        part = smem.part.ptr
        bs = (arg_b0, arg_b1, arg_b2, arg_b3)
        mine = sel4(me, *bs)
        cr = buffer_ops.create_buffer_resource_from_addr(arg_cnt, num_records_bytes=MAX_ROWS * 4)
        e = fx.Int32(buffer_ops.buffer_load(cr, rw, vec_width=1, dtype=fx.Int32, is_scalar=True)) + 1
        off = tx * 4
        rowoff = fx.Int64(rw) * ROWB
        mycopy = fx.Int64(ONE_OFF) + (fx.Int64(e & 1) * capacity + fx.Int64(rw)) * ROWB

        def load(base, cm=0):
            rs = buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
            return Vec(buffer_ops.buffer_load(rs, off, vec_width=4, dtype=fx.Int32, cache_modifier=cm))

        sbase = arg_slots + fx.Int64(rw) * (SLOTS * ROWB)
        sl = [load(sbase + k * ROWB, 0) for k in range_constexpr(SLOTS)]
        sh = load(arg_sh + rowoff, 0)
        local = local_sum(sl, sh)
        stg = buffer_ops.create_buffer_resource_from_addr(mine + mycopy, num_records_bytes=ROWB)
        buffer_ops.buffer_store(local, stg, off, cache_modifier=SYS)
        # Overlap local residual + weight loads while our 1-copy local stage retires
        rv = load(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), 0)
        wv = load(arg_w, 0)
        fx.rocdl.s_waitcnt(vmcnt=0)
        pl = (me + 1 + lane) % WORLD
        wflag = fx.Int64(wave_flag_off) + fx.Int64((rw * NW12 + wave) * 128)
        if lane < WORLD - 1:
            _flag_store(sel4(pl, *bs) + wflag + fx.Int64(me * 4), e)
            _spin(mine + wflag + fx.Int64(pl * 4), e)
        peer = [load(sel4((me + 1 + t) % WORLD, *bs) + mycopy, SYS) for t in range_constexpr(WORLD - 1)]
        d = (rw // i32_q - me + WORLD) % WORLD
        allv, mode = _enter_fp32_ftz([local, peer[0], peer[1], peer[2]])
        ordered = [
            Vec.from_elements(
                [
                    sel4(
                        d,
                        fx.Int32(allv[i % WORLD][n]),
                        fx.Int32(allv[(1 + i) % WORLD][n]),
                        fx.Int32(allv[(2 + i) % WORLD][n]),
                        fx.Int32(allv[(3 + i) % WORLD][n]),
                    )
                    for n in range_constexpr(4)
                ],
                fx.Int32,
            )
            for i in range_constexpr(WORLD)
        ]
        reduced, rv = _restore_fp32_denorm_mode([_sum4_hardware_ftz(ordered), rv], mode)
        xv = bf16x8(reduced)
        rvf = bf16x8(rv)
        wvf = bf16x8(wv)
        s = [xv[n] + rvf[n] for n in range_constexpr(8)]
        resr = buffer_ops.create_buffer_resource_from_addr(arg_res + rowoff, num_records_bytes=ROWB)
        res = [pk_bf16(s[2 * n], s[2 * n + 1]) for n in range_constexpr(4)]
        buffer_ops.buffer_store(Vec.from_elements(res, fx.Int32), resr, off)
        acc = wave_sum_lane63(seq_sum_sq(s))
        if lane == 63:
            part[wave] = acc
        fx.gpu.barrier()
        rstd = rsqrt_rn(_block_sum12([part[n] for n in range_constexpr(NW12)]), i32_eps.bitcast(fx.Float32))
        y = [(s[n] * rstd) * (wvf[n] + fx.Float32(1.0)) for n in range_constexpr(8)]
        sb, rescale = _e8m0(y)
        codes = _codes(y, rescale)
        recv = swap_xor1(codes)
        piece = Vec.from_elements([codes[0], codes[1], recv[0], recv[1]], fx.Int32)
        qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
        buffer_ops.buffer_store(piece, qr, _code_off(rw, tx // 2) // 4, mask=(lane & 1) == 0, cache_modifier=CODE_NT)
        sr = buffer_ops.create_buffer_resource_from_addr(arg_s, num_records_bytes=i64_s_bytes)
        buffer_ops.buffer_store(
            fx.Int32(sb.to(fx.Int32)).to(fx.Int8), sr, _scale_off(rw, tx // 4),
            mask=(lane % 4) == 0, offset_is_bytes=True,
        )
        buffer_ops.buffer_store(e, cr, rw, mask=tx == 0)

    @flyc.jit
    def launch_slots4_oneshot_nw12_pull(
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
        ).launch(grid=(fx.Int64(i32_rows), 1, 1), block=(nt12, 1, 1), stream=stream)

    launch_slots4_oneshot_nw12_pull.kernel_name = name
    launch_slots4_oneshot_nw12_pull.compile_hints = PRELOAD_HINTS
    return launch_slots4_oneshot_nw12_pull


def compile_slots4_ar_add_rmsnorm_mxfp8_oneshot():
    return compile_slots4_ar_add_rmsnorm_mxfp8_oneshot_nw12_pull()
