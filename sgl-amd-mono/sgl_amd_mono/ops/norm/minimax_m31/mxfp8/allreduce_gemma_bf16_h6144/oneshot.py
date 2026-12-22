# SPDX-License-Identifier: Apache-2.0
"""FlyDSL Kernel #8: Registered 1-stage one-shot pull-ack BF16 all-reduce + Gemma RMSNorm (+ MXFP8 quant).

Targets small decode rows (``1 <= m <= 16``, e.g. BS=1 m=7 and BS=2 m=14 in the 5-layer draft model,
10 calls/step). Eliminates the second xGMI hop of the 2-stage reduce-scatter + all-gather kernel while
staying 100% bit-for-bit identical (cyclic owner reduction order + exact AITER FTZ sum4).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from sgl_amd_mono.ops.common import buffer_ops

from .common import (
    ONESHOT_ROWS,
    ONESHOT_WFLAG_OFF,
    SYS,
    WORLD,
    _flag_store,
    _spin,
    load_ptrs,
    sel4,
    sum4,
    unrotate,
)
from .norm_math import (
    PRELOAD_HINTS,
    H,
    _block_sum,
    bf16x8,
    pk_bf16,
    rsqrt_rn,
    seq_sum_sq,
    swap_xor1,
    wave_sum_lane63,
)
from .quant_math import _code_off, _codes, _e8m0, _scale_off, _set_fp16_ovfl

NW = H // 8 // 64  # 12 waves x 64 lanes x 8 bf16 = 6144


def compile_allreduce_gemma_bf16_oneshot_pull_ack(shuffled: bool, quantized: bool):
    name = (
        f"allreduce_gemma_bf16_{'mxfp8' if quantized else 'out'}"
        f"_{'tiled' if shuffled else 'rowmajor'}_h6144_oneshot_nw12_pull_ack"
    )

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 16]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        i32_me: fx.Int32,
        arg_xs: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_cnt: fx.Int64,
        i32_sr: fx.Int32,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_res: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_eps: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx, row = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me = i32_me
        smem = fx.SharedAllocator().allocate(Shared).peek()
        part = smem.part.ptr
        bs = (arg_b0, arg_b1, arg_b2, arg_b3)
        mine = sel4(me, *bs)
        cr = buffer_ops.create_buffer_resource_from_addr(arg_cnt, num_records_bytes=ONESHOT_ROWS * 4)
        e = fx.Int32(buffer_ops.buffer_load(cr, row, vec_width=1, dtype=fx.Int32, is_scalar=True)) + 1
        xs = load_ptrs(arg_xs)
        nb = H * 2
        off = tx * 4

        # Phase 1: 1 WG-level ready handshake per row (3 remote flags instead of 36!),
        # with each (row, src_rank) on its own 128-byte cache line to avoid 3-way atomic contention.
        pl = (me + 1 + tx) % WORLD
        rflag = fx.Int64(ONESHOT_WFLAG_OFF) + fx.Int64(row * WORLD * 128)
        if tx < WORLD - 1:
            _flag_store(sel4(pl, *bs) + rflag + fx.Int64(me * 128), e * 2)
            _spin(mine + rflag + fx.Int64(pl * 128), e * 2)
        fx.gpu.barrier()

        # Phase 2: single-hop pull of 3 peers' x[row] + overlapped local x, residual, weight loads
        def read_row(base, cm):
            rs = buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=nb)
            return Vec(buffer_ops.buffer_load(rs, off, vec_width=4, dtype=fx.Int32, cache_modifier=cm))

        rot = wave % 3
        peer_rot = [
            read_row(sel4((me + 1 + (t + rot) % 3) % WORLD, *xs) + fx.Int64(row) * nb, SYS)
            for t in range_constexpr(WORLD - 1)
        ]
        own = read_row(sel4(me, *xs) + fx.Int64(row) * nb, 0)
        rr = buffer_ops.create_buffer_resource_from_addr(
            arg_r + fx.Int64(row) * fx.Int64(i32_sr * 2), num_records_bytes=nb
        )
        wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=nb)
        rvp = Vec(buffer_ops.buffer_load(rr, off, vec_width=4, dtype=fx.Int32))
        wvp = Vec(buffer_ops.buffer_load(wr, off, vec_width=4, dtype=fx.Int32))
        peer = unrotate(rot, peer_rot)

        # Cyclic order matching 2-stage reducer rank c = row // q (bit-exact sum4!)
        q = (i32_m + 3) // 4
        d = (row // q - me + WORLD) % WORLD
        allv = [own, peer[0], peer[1], peer[2]]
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
        reduced = sum4(ordered)

        if const_expr(not quantized):
            # bf16_out has no quant work after RMSNorm, so fire early ack before residual/norm
            # to hide the ack round-trip behind s + res store + RMSNorm + output store (-0.80 us).
            fx.gpu.barrier()
            fx.rocdl.sched_barrier(0)
            if tx < WORLD - 1:
                _flag_store(sel4(pl, *bs) + rflag + fx.Int64(me * 128), e * 2 + 1)

        xv = bf16x8(reduced)
        rv, wv = bf16x8(rvp), bf16x8(wvp)
        s = [xv[i] + rv[i] for i in range_constexpr(8)]
        resr = buffer_ops.create_buffer_resource_from_addr(arg_res + fx.Int64(row) * nb, num_records_bytes=nb)
        res = [pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(4)]
        buffer_ops.buffer_store(Vec.from_elements(res, fx.Int32), resr, off)

        acc = wave_sum_lane63(seq_sum_sq(s))
        if lane == 63:
            part[wave] = acc
        fx.gpu.barrier()

        if const_expr(quantized):
            # mxfp8 reuses the existing RMSNorm barrier (zero extra barrier!) and overlaps ack
            # with rsqrt + MXFP8 quant + tiled code/scale stores (-0.96 us).
            fx.rocdl.sched_barrier(0)
            if tx < WORLD - 1:
                _flag_store(sel4(pl, *bs) + rflag + fx.Int64(me * 128), e * 2 + 1)

        rstd = rsqrt_rn(
            _block_sum([part[i] for i in range_constexpr(NW)]),
            i32_eps.bitcast(fx.Float32),
        )
        y = [(s[i] * rstd) * (wv[i] + fx.Float32(1.0)) for i in range_constexpr(8)]
        ypack = Vec.from_elements([pk_bf16(y[2 * i], y[2 * i + 1]) for i in range_constexpr(4)], fx.Int32)

        if const_expr(quantized):
            # Standalone quantizer reads bf16-rounded normed value (exact match to kernel.py:163)
            sb, rescale = _e8m0(bf16x8(ypack))
            codes = _codes(bf16x8(ypack), rescale)
            sbyte = fx.Int32(sb.to(fx.Int32))
            qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
            if const_expr(shuffled):
                recv = swap_xor1(codes)
                piece = Vec.from_elements([codes[0], codes[1], recv[0], recv[1]], fx.Int32)
                buffer_ops.buffer_store(piece, qr, _code_off(row, tx // 2) // 4, mask=(tx % 2) == 0)
            else:
                buffer_ops.buffer_store(Vec.from_elements(codes, fx.Int32), qr, row * (H // 4) + tx * 2)
            if (tx % 4) == 0:
                sr = buffer_ops.create_buffer_resource_from_addr(arg_s, num_records_bytes=i64_s_bytes)
                buffer_ops.buffer_store(sbyte.to(fx.Int8), sr, _scale_off(row, tx // 4), offset_is_bytes=True)
        else:
            qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
            buffer_ops.buffer_store(ypack, qr, row * (H // 2) + off)

        # Phase 4: confirm all peers finished reading our x[row] before returning (overlapped w/ RMSNorm+quant!)
        if tx < WORLD - 1:
            _spin(mine + rflag + fx.Int64(pl * 128), e * 2 + 1)
        buffer_ops.buffer_store(e, cr, row, mask=tx == 0)

    @flyc.jit
    def launch_oneshot_pull_ack(
        i32_m: fx.Int32,
        i32_me: fx.Int32,
        arg_xs: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_cnt: fx.Int64,
        i32_sr: fx.Int32,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_res: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            i32_m, i32_me, arg_xs, arg_b0, arg_b1, arg_b2, arg_b3, arg_cnt,
            i32_sr, arg_r, arg_w, arg_q, arg_s, arg_res, i64_q_bytes, i64_s_bytes, i32_eps,
        ).launch(grid=(fx.Int64(i32_m), 1, 1), block=(64 * NW, 1, 1), stream=stream)

    launch_oneshot_pull_ack.kernel_name = name
    launch_oneshot_pull_ack.compile_hints = PRELOAD_HINTS
    return launch_oneshot_pull_ack
