# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""RS rank sum + residual + Gemma RMSNorm + MXFP8 (row-major codes, AITER-shuffled scales) in the final local launch.

The first load sums four BF16 rank slabs, with the reduce-scatter's sum order and BF16 rounding. The norm and quant are
Triton's SHUFFLE_Q=False kernel's lane map, thread tx holds the 16 contiguous columns
16 tx .. 16 tx + 15 (tx < 384), and the sum of squares is its packed tree with FMA leaves, ssq = E + O,
E = (fma(q0, q0, q2^2) + fma(q4, q4, q6^2)) + (fma(q8, q8, q10^2) + fma(q12, q12, q14^2)) (O: odd columns), then
the same wave tree and a cross-warp fold equal to ``_block_sum`` with commuted operands (bitwise equal). One
16-byte code piece per thread; a 32-column group is 2 lanes (quad_perm [1, 0, 3, 2] pair max).
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.add_rmsnorm.add_rmsnorm_mxfp8 import (
    NW,
    TINY,
    _block_sum,
    _cvt_pk_fp8,
    _f32,
    _scale_off,
    _set_fp16_ovfl,
)
from sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.add_rmsnorm.common import (
    PRELOAD_HINTS,
    H,
    bf16x8,
    max_dpp,
    maxnum,
    minnum,
    pk_bf16,
    rsqrt_rn,
    wave_sum_lane63,
    xcd_grid,
    xcd_row,
)


def _e8m0_rowq(y):
    """(scale byte as fp32, 2^(127 - byte)) of a 32-column group whose 2 lanes hold 16 values each: the tiled
    variant's amax / log2 / ceil / clamp sequence."""
    a = fx.math.absf(y[0])
    for v in y[1:]:
        a = maxnum(a, fx.math.absf(v))
    a = maxnum(max_dpp(a, 0xB1), _f32(TINY))  # quad_perm [1, 0, 3, 2]
    d = a / fx.Float32(448.0)
    small = d < _f32(TINY)
    lg = fx.Float32(
        _rocdl_ops.log(T.f32, fx.as_ir_value(small.select(d * fx.Float32(2.0**32), d)))
    ) - small.select(fx.Float32(32.0), fx.Float32(0.0))
    sb = minnum(
        maxnum(fx.math.ceil(lg) + fx.Float32(127.0), fx.Float32(0.0)),
        fx.Float32(254.0),
    )
    rescale = fx.Float32(_rocdl_ops.exp2(T.f32, fx.as_ir_value(fx.Float32(127.0) - sb)))
    return sb, rescale


def _codes16(y, rescale):
    """16 e4m3 codes of y * rescale as 4 dwords (column order, low byte first)."""
    q = [v * rescale for v in y]
    return [
        _cvt_pk_fp8(
            _cvt_pk_fp8(fx.Int32(0), q[4 * d], q[4 * d + 1], False),
            q[4 * d + 2],
            q[4 * d + 3],
            True,
        )
        for d in range_constexpr(4)
    ]


def _tail_rowq(tx, row, lane, s, wv, rstd, has, qr, sr):
    """Row-major codes (one 16-byte piece per thread) + AITER scale bytes."""
    y = [(s[i] * rstd) * (wv[i] + fx.Float32(1.0)) for i in range_constexpr(16)]
    sb, rescale = _e8m0_rowq(y)
    codes = _codes16(y, rescale)
    buffer_ops.buffer_store(
        Vec.from_elements(codes, fx.Int32),
        qr,
        row * (H // 4) + tx * 4,
        mask=has,
    )
    # the even lane of each pair stores group tx // 2's scale byte (both compute it)
    sbi = fx.Int32(sb.to(fx.Int32))
    buffer_ops.buffer_store(
        sbi.to(fx.Int8),
        sr,
        _scale_off(row, tx // 2),
        mask=has & ((tx & 1) == 0),
        offset_is_bytes=True,
    )


def _slab_acc(split_k, tx, row, arg_tmp, i32_m, n_dwords, base_dword, mask):
    """Four staged BF16 rank blocks, FP32 accumulation from +0 in rank order."""
    acc = [fx.Float32(0.0)] * n_dwords
    for rank in range_constexpr(4):
        xr = buffer_ops.create_buffer_resource_from_addr(
            arg_tmp + (fx.Int64(rank) * fx.Int64(i32_m) + fx.Int64(row)) * (H * 2),
            num_records_bytes=H * 2,
        )
        for v in range_constexpr(n_dwords // 8):
            vals = bf16x8(Vec(buffer_ops.buffer_load(
                xr, base_dword // 2 + v * 4, vec_width=4, dtype=fx.Int32, mask=mask)))
            for j in range_constexpr(8):
                acc[v * 8 + j] = acc[v * 8 + j] + vals[j]
    return acc


def _pre_rowq(split_k, tx, row, arg_tmp, i32_m, rr, wr, resr):
    """The Triton row-major kernel's lane map: thread tx holds the 16
    contiguous columns 16 tx .. 16 tx + 15 (tx < 384). Returns (thread ssq, s,
    wv) and stores the residual-out."""
    has = tx < 384

    def ld(rs, v):
        return bf16x8(
            Vec(
                buffer_ops.buffer_load(
                    rs, tx * 8 + v * 4, vec_width=4, dtype=fx.Int32, mask=has
                )
            )
        )

    rv = ld(rr, 0) + ld(rr, 1)
    wv = ld(wr, 0) + ld(wr, 1)
    acc = _slab_acc(split_k, tx, row, arg_tmp, i32_m, 16, tx * 16, has)
    # the bf16 dwords the plain kernel loads from the reduced GEMM output
    packed = [pk_bf16(acc[2 * i], acc[2 * i + 1]) for i in range_constexpr(8)]
    xv = bf16x8(packed[:4]) + bf16x8(packed[4:])
    s = [xv[i] + rv[i] for i in range_constexpr(16)]
    res = [pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(8)]
    for v in range_constexpr(2):
        buffer_ops.buffer_store(
            Vec.from_elements(res[v * 4 : v * 4 + 4], fx.Int32),
            resr,
            tx * 8 + v * 4,
            mask=has,
        )
    # Triton's packed per-thread tree (FMA leaves; see the module docstring)
    fma = lambda a, b2: fx.Float32(fx.math.fma(a, a, b2 * b2))  # noqa: E731
    e = [fma(s[4 * i], s[4 * i + 2]) for i in range_constexpr(4)]
    o = [fma(s[4 * i + 1], s[4 * i + 3]) for i in range_constexpr(4)]
    ssq = ((e[0] + e[1]) + (e[2] + e[3])) + ((o[0] + o[1]) + (o[2] + o[3]))
    return wave_sum_lane63(ssq), s, wv, has


def compile_sum4_add_rmsnorm_mxfp8():
    split_k = 4
    name = "sum4_add_rmsnorm_mxfp8_rowmajor_h6144_ranks4"
    _pre = _pre_rowq
    _tail = _tail_rowq

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, NW]

    # the first loads' arguments lead (the first 56 bytes arrive preloaded)
    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        i32_sr: fx.Int32,
        i32_so: fx.Int32,
        arg_tmp: fx.Int64,  # (4, m, H) BF16 staged rank shards
        arg_r: fx.Int64,  # residual [m, H] bf16, row stride i32_sr
        arg_w: fx.Int64,  # norm weight [H] bf16
        arg_res: fx.Int64,  # residual out [m, H] bf16, row stride i32_so
        arg_q: fx.Int64,  # codes e4m3 [m, H] row-major
        arg_s: fx.Int64,  # scales u8, AITER layout
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_eps: fx.Int32,  # fp32 bits
    ):
        _set_fp16_ovfl()
        tx = fx.thread_idx.x
        row, live = xcd_row(fx.block_idx.x, i32_m)
        if live:
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            nb = H * 2
            rr = buffer_ops.create_buffer_resource_from_addr(
                arg_r + fx.Int64(row) * fx.Int64(i32_sr * 2), num_records_bytes=nb
            )
            wr = buffer_ops.create_buffer_resource_from_addr(
                arg_w, num_records_bytes=nb
            )
            resr = buffer_ops.create_buffer_resource_from_addr(
                arg_res + fx.Int64(row) * fx.Int64(i32_so * 2), num_records_bytes=nb
            )
            qr = buffer_ops.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=i64_q_bytes
            )
            sr = buffer_ops.create_buffer_resource_from_addr(
                arg_s, num_records_bytes=i64_s_bytes
            )
            acc2, s, wv, has = _pre(split_k, tx, row, arg_tmp, i32_m, rr, wr, resr)
            if lane == 63:
                part[wave] = acc2
            fx.gpu.barrier()
            rstd = rsqrt_rn(
                _block_sum([part[i] for i in range_constexpr(NW)]),
                i32_eps.bitcast(fx.Float32),
            )
            _tail(tx, row, lane, s, wv, rstd, has, qr, sr)

    @flyc.jit
    def launch_sum4_add_rmsnorm_mxfp8(
        arg_tmp: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_res: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sr: fx.Int32,
        i32_so: fx.Int32,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            i32_m,
            i32_sr,
            i32_so,
            arg_tmp,
            arg_r,
            arg_w,
            arg_res,
            arg_q,
            arg_s,
            i64_q_bytes,
            i64_s_bytes,
            i32_eps,
        ).launch(
            grid=(fx.Int64(xcd_grid(i32_m)), 1, 1), block=(64 * NW, 1, 1), stream=stream
        )

    launch_sum4_add_rmsnorm_mxfp8.kernel_name = name
    launch_sum4_add_rmsnorm_mxfp8.compile_hints = PRELOAD_HINTS
    return launch_sum4_add_rmsnorm_mxfp8


def _slab_acc_ptrs(tx, row, arg_srcs, n_dwords, base_dword, mask):
    """Four BF16 rank slabs at independent pointers, FP32 accumulation from +0 in rank order."""
    acc = [fx.Float32(0.0)] * n_dwords
    row_off = fx.Int64(row) * (H * 2)
    for rank in range_constexpr(4):
        xr = buffer_ops.create_buffer_resource_from_addr(
            arg_srcs[rank] + row_off,
            num_records_bytes=H * 2,
        )
        for v in range_constexpr(n_dwords // 8):
            vals = bf16x8(Vec(buffer_ops.buffer_load(
                xr, base_dword // 2 + v * 4, vec_width=4, dtype=fx.Int32, mask=mask)))
            for j in range_constexpr(8):
                acc[v * 8 + j] = acc[v * 8 + j] + vals[j]
    return acc


def _pre_rowq_ptrs(tx, row, arg_srcs, rr, wr, resr):
    has = tx < 384

    def ld(rs, v):
        return bf16x8(
            Vec(
                buffer_ops.buffer_load(
                    rs, tx * 8 + v * 4, vec_width=4, dtype=fx.Int32, mask=has
                )
            )
        )

    rv = ld(rr, 0) + ld(rr, 1)
    wv = ld(wr, 0) + ld(wr, 1)
    acc = _slab_acc_ptrs(tx, row, arg_srcs, 16, tx * 16, has)
    packed = [pk_bf16(acc[2 * i], acc[2 * i + 1]) for i in range_constexpr(8)]
    xv = bf16x8(packed[:4]) + bf16x8(packed[4:])
    s = [xv[i] + rv[i] for i in range_constexpr(16)]
    res = [pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(8)]
    for v in range_constexpr(2):
        buffer_ops.buffer_store(
            Vec.from_elements(res[v * 4 : v * 4 + 4], fx.Int32),
            resr,
            tx * 8 + v * 4,
            mask=has,
        )
    fma = lambda a, b2: fx.Float32(fx.math.fma(a, a, b2 * b2))  # noqa: E731
    e = [fma(s[4 * i], s[4 * i + 2]) for i in range_constexpr(4)]
    o = [fma(s[4 * i + 1], s[4 * i + 3]) for i in range_constexpr(4)]
    ssq = ((e[0] + e[1]) + (e[2] + e[3])) + ((o[0] + o[1]) + (o[2] + o[3]))
    return wave_sum_lane63(ssq), s, wv, has


def compile_sum4_ptrs_add_rmsnorm_mxfp8():
    name = "sum4_ptrs_add_rmsnorm_mxfp8_rowmajor_h6144_ranks4"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, NW]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        i32_sr: fx.Int32,
        i32_so: fx.Int32,
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_eps: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx = fx.thread_idx.x
        row, live = xcd_row(fx.block_idx.x, i32_m)
        if live:
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            nb = H * 2
            rr = buffer_ops.create_buffer_resource_from_addr(
                arg_r + fx.Int64(row) * fx.Int64(i32_sr * 2), num_records_bytes=nb
            )
            wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=nb)
            resr = buffer_ops.create_buffer_resource_from_addr(
                arg_res + fx.Int64(row) * fx.Int64(i32_so * 2), num_records_bytes=nb
            )
            qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
            sr = buffer_ops.create_buffer_resource_from_addr(arg_s, num_records_bytes=i64_s_bytes)
            acc2, s, wv, has = _pre_rowq_ptrs(tx, row, (arg_s0, arg_s1, arg_s2, arg_s3), rr, wr, resr)
            if lane == 63:
                part[wave] = acc2
            fx.gpu.barrier()
            rstd = rsqrt_rn(
                _block_sum([part[i] for i in range_constexpr(NW)]),
                i32_eps.bitcast(fx.Float32),
            )
            _tail_rowq(tx, row, lane, s, wv, rstd, has, qr, sr)

    @flyc.jit
    def launch_sum4_ptrs_add_rmsnorm_mxfp8(
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_res: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sr: fx.Int32,
        i32_so: fx.Int32,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            i32_m, i32_sr, i32_so,
            arg_s0, arg_s1, arg_s2, arg_s3,
            arg_r, arg_w, arg_res, arg_q, arg_s,
            i64_q_bytes, i64_s_bytes, i32_eps,
        ).launch(
            grid=(fx.Int64(xcd_grid(i32_m)), 1, 1), block=(64 * NW, 1, 1), stream=stream
        )

    launch_sum4_ptrs_add_rmsnorm_mxfp8.kernel_name = name
    launch_sum4_ptrs_add_rmsnorm_mxfp8.compile_hints = PRELOAD_HINTS
    return launch_sum4_ptrs_add_rmsnorm_mxfp8


_INT8_ROWB = H + (H // 32) * 2  # 6528 B
_INT8_Q_DW = H // 4             # 1536 dwords
_INT8_SIGN_XOR = -2139062144    # 0x80808080
_INT8_BIAS = 8388736.0          # 2^23 + 128.0


def _slab_acc_ptrs_int8(tx, lane, wave, row, arg_srcs, mask, slab_cm: int = 0):
    """Four INT8-b32 rank slabs (6528 B/row) at independent pointers -> FP32 sum in rank order."""
    qvs, sdws = [], []
    row_off = fx.Int64(row) * _INT8_ROWB
    m_sc = mask & (lane < 16)
    sc_off = fx.Int32(_INT8_Q_DW) + wave * 16 + lane
    for rank in range_constexpr(4):
        xr = buffer_ops.create_buffer_resource_from_addr(
            arg_srcs[rank] + row_off, num_records_bytes=_INT8_ROWB
        )
        qvs.append(Vec(buffer_ops.buffer_load(xr, tx * 4, vec_width=4, dtype=fx.Int32, mask=mask, cache_modifier=slab_cm)))
        sdws.append(
            fx.Int32(buffer_ops.buffer_load(xr, sc_off, vec_width=1, dtype=fx.Int32, mask=m_sc, cache_modifier=slab_cm))
        )
    acc = [fx.Float32(0.0)] * 16
    bperm_addr = (lane // 4) * 4
    even_grp = ((lane // 2) & 1) == 0
    for rank in range_constexpr(4):
        w_sc = fx.Int32(fx.rocdl.ds_bpermute(T.i32, bperm_addr, sdws[rank]))
        s16 = even_grp.select(w_sc & 0xFFFF, (w_sc >> 16) & 0xFFFF)
        scale = (s16 << 16).bitcast(fx.Float32)
        qv = qvs[rank]
        for d in range_constexpr(4):
            u = fx.Int32(qv[d]) ^ fx.Int32(_INT8_SIGN_XOR)
            for i in range_constexpr(4):
                b = (u >> (8 * i)) & 0xFF
                kf = (fx.Int32(0x4B000000) | b).bitcast(fx.Float32) - fx.Float32(_INT8_BIAS)
                acc[d * 4 + i] = fx.Float32(fx.math.fma(kf, scale, acc[d * 4 + i]))
    return acc


def _pre_rowq_ptrs_int8(tx, lane, wave, row, arg_srcs, rr, wr, resr, slab_cm: int = 0):
    has = tx < 384

    def ld(rs, v):
        return bf16x8(
            Vec(
                buffer_ops.buffer_load(
                    rs, tx * 8 + v * 4, vec_width=4, dtype=fx.Int32, mask=has
                )
            )
        )

    rv = ld(rr, 0) + ld(rr, 1)
    wv = ld(wr, 0) + ld(wr, 1)
    acc = _slab_acc_ptrs_int8(tx, lane, wave, row, arg_srcs, has, slab_cm)
    packed = [pk_bf16(acc[2 * i], acc[2 * i + 1]) for i in range_constexpr(8)]
    xv = bf16x8(packed[:4]) + bf16x8(packed[4:])
    s = [xv[i] + rv[i] for i in range_constexpr(16)]
    res = [pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(8)]
    for v in range_constexpr(2):
        buffer_ops.buffer_store(
            Vec.from_elements(res[v * 4 : v * 4 + 4], fx.Int32),
            resr,
            tx * 8 + v * 4,
            mask=has,
        )
    fma = lambda a, b2: fx.Float32(fx.math.fma(a, a, b2 * b2))  # noqa: E731
    e = [fma(s[4 * i], s[4 * i + 2]) for i in range_constexpr(4)]
    o = [fma(s[4 * i + 1], s[4 * i + 3]) for i in range_constexpr(4)]
    ssq = ((e[0] + e[1]) + (e[2] + e[3])) + ((o[0] + o[1]) + (o[2] + o[3]))
    return wave_sum_lane63(ssq), s, wv, has


def compile_sum4_ptrs_int8_add_rmsnorm_mxfp8(slab_cm: int | None = None):
    import os as _os
    if slab_cm is None:
        slab_cm = int(_os.getenv("M31_V18_RS_SUM_CM", "2"))
    SCM = slab_cm
    name = f"sum4_ptrs_int8_cm{SCM}_add_rmsnorm_mxfp8_rowmajor_h6144_ranks4"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, NW]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        i32_sr: fx.Int32,
        i32_so: fx.Int32,
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_eps: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx = fx.thread_idx.x
        row, live = xcd_row(fx.block_idx.x, i32_m)
        if live:
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            nb = H * 2
            rr = buffer_ops.create_buffer_resource_from_addr(
                arg_r + fx.Int64(row) * fx.Int64(i32_sr * 2), num_records_bytes=nb
            )
            wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=nb)
            resr = buffer_ops.create_buffer_resource_from_addr(
                arg_res + fx.Int64(row) * fx.Int64(i32_so * 2), num_records_bytes=nb
            )
            qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
            sr = buffer_ops.create_buffer_resource_from_addr(arg_s, num_records_bytes=i64_s_bytes)
            acc2, s, wv, has = _pre_rowq_ptrs_int8(
                tx, lane, wave, row, (arg_s0, arg_s1, arg_s2, arg_s3), rr, wr, resr, SCM
            )
            if lane == 63:
                part[wave] = acc2
            fx.gpu.barrier()
            rstd = rsqrt_rn(
                _block_sum([part[i] for i in range_constexpr(NW)]),
                i32_eps.bitcast(fx.Float32),
            )
            _tail_rowq(tx, row, lane, s, wv, rstd, has, qr, sr)

    @flyc.jit
    def launch_sum4_ptrs_int8_add_rmsnorm_mxfp8(
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_res: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sr: fx.Int32,
        i32_so: fx.Int32,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            i32_m, i32_sr, i32_so,
            arg_s0, arg_s1, arg_s2, arg_s3,
            arg_r, arg_w, arg_res, arg_q, arg_s,
            i64_q_bytes, i64_s_bytes, i32_eps,
        ).launch(
            grid=(fx.Int64(xcd_grid(i32_m)), 1, 1), block=(64 * NW, 1, 1), stream=stream
        )

    launch_sum4_ptrs_int8_add_rmsnorm_mxfp8.kernel_name = name
    launch_sum4_ptrs_int8_add_rmsnorm_mxfp8.compile_hints = PRELOAD_HINTS
    return launch_sum4_ptrs_int8_add_rmsnorm_mxfp8


_NW6 = 6


def _block_sum6(w):
    """Bit-exact with _block_sum when w[6] = w[7] = 0.0."""
    return ((w[0] + w[4]) + w[2]) + ((w[1] + w[5]) + w[3])


def _gptr64(addr):
    return fx.inttoptr(
        fx.PointerType.get(T.i64, address_space=fx.AddressSpace.Global, alignment=8),
        fx.Int64(addr),
    )


def _load_u64_sys(addr):
    return fx.Int64(
        _llvm.LoadOp(
            T.i64,
            _gptr64(addr).llvm_ptr,
            alignment=8,
            ordering=_llvm.AtomicOrdering.monotonic,
            syncscope="",
        ).result
    )


def _slab_acc_ptrs_int8_w6(tx, lane, wave, row, arg_srcs, slab_cm: int = 0):
    """Four INT8-b32 rank slabs (6528 B/row) at independent pointers -> FP32 sum in rank order (6 waves, 384T)."""
    qvs, sdws = [], []
    row_off = fx.Int64(row) * _INT8_ROWB
    m_sc = lane < 16
    sc_off = fx.Int32(_INT8_Q_DW) + wave * 16 + lane
    for rank in range_constexpr(4):
        xr = buffer_ops.create_buffer_resource_from_addr(
            arg_srcs[rank] + row_off, num_records_bytes=_INT8_ROWB
        )
        qvs.append(Vec(buffer_ops.buffer_load(xr, tx * 4, vec_width=4, dtype=fx.Int32, cache_modifier=slab_cm)))
        sdws.append(
            fx.Int32(buffer_ops.buffer_load(xr, sc_off, vec_width=1, dtype=fx.Int32, mask=m_sc, cache_modifier=slab_cm))
        )
    acc = [fx.Float32(0.0)] * 16
    bperm_addr = (lane // 4) * 4
    even_grp = ((lane // 2) & 1) == 0
    for rank in range_constexpr(4):
        w_sc = fx.Int32(fx.rocdl.ds_bpermute(T.i32, bperm_addr, sdws[rank]))
        s16 = even_grp.select(w_sc & 0xFFFF, (w_sc >> 16) & 0xFFFF)
        scale = (s16 << 16).bitcast(fx.Float32)
        qv = qvs[rank]
        for d in range_constexpr(4):
            u = fx.Int32(qv[d]) ^ fx.Int32(_INT8_SIGN_XOR)
            for i in range_constexpr(4):
                b = (u >> (8 * i)) & 0xFF
                kf = (fx.Int32(0x4B000000) | b).bitcast(fx.Float32) - fx.Float32(_INT8_BIAS)
                acc[d * 4 + i] = fx.Float32(fx.math.fma(kf, scale, acc[d * 4 + i]))
    return acc


def _tail_rowq_w6(tx, row, s, wv1, rstd, qr, sr):
    """Row-major codes (one 16-byte piece per thread, all 384 threads active) + AITER scale bytes."""
    y = [(s[i] * rstd) * wv1[i] for i in range_constexpr(16)]
    sb, rescale = _e8m0_rowq(y)
    codes = _codes16(y, rescale)
    buffer_ops.buffer_store(
        Vec.from_elements(codes, fx.Int32),
        qr,
        row * (H // 4) + tx * 4,
    )
    sbi = fx.Int32(sb.to(fx.Int32))
    buffer_ops.buffer_store(
        sbi.to(fx.Int8),
        sr,
        _scale_off(row, tx // 2),
        mask=(tx & 1) == 0,
        offset_is_bytes=True,
    )


def _ld_bf16_w6(rs, tx, v):
    return bf16x8(Vec(buffer_ops.buffer_load(rs, tx * 8 + v * 4, vec_width=4, dtype=fx.Int32)))


def _pre_row_int8_shared_w6(tx, lane, wave, row, rv, shv, arg_srcs, arg_res, i32_so, scm: int):
    nb = H * 2
    resr = buffer_ops.create_buffer_resource_from_addr(
        arg_res + fx.Int64(row) * fx.Int64(i32_so * 2), num_records_bytes=nb
    )
    acc = _slab_acc_ptrs_int8_w6(tx, lane, wave, row, arg_srcs, scm)
    packed = [
        pk_bf16(acc[2 * i] + shv[2 * i], acc[2 * i + 1] + shv[2 * i + 1])
        for i in range_constexpr(8)
    ]
    xv = bf16x8(packed[:4]) + bf16x8(packed[4:])
    s = [xv[i] + rv[i] for i in range_constexpr(16)]
    res = [pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(8)]
    for v in range_constexpr(2):
        buffer_ops.buffer_store(
            Vec.from_elements(res[v * 4 : v * 4 + 4], fx.Int32),
            resr,
            tx * 8 + v * 4,
        )
    fma = lambda a, b2: fx.Float32(fx.math.fma(a, a, b2 * b2))  # noqa: E731
    e = [fma(s[4 * i], s[4 * i + 2]) for i in range_constexpr(4)]
    o = [fma(s[4 * i + 1], s[4 * i + 3]) for i in range_constexpr(4)]
    ssq = ((e[0] + e[1]) + (e[2] + e[3])) + ((o[0] + o[1]) + (o[2] + o[3]))
    return wave_sum_lane63(ssq), s


def compile_sum4_ptrs_int8_add_shared_rmsnorm_mxfp8(slab_cm: int | None = None, max_wpx: int = 64):
    """V38: persistent 6-wave (384T) sum4 INT8 routed slabs + local BF16 shared_expert + residual -> Gemma RMSNorm + MXFP8,
    with fused 3-peer SDMA RS u64 flag wait (SYS=0x11 slab loads + workgroup acquire fence, zero L2 flush) and norm weight VGPR reuse."""
    if slab_cm is None:
        slab_cm = 0x11  # SYS (sc0 | sc1): system-coherent HBM loads for SDMA-written slabs without L2 buffer_inv
    SCM = slab_cm
    MAX_WPX = max_wpx
    name = f"sum4_ptrs_int8_cm{SCM}_w6p{MAX_WPX}_syswg_add_shared_rmsnorm_mxfp8_rowmajor_h6144_ranks4"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, _NW6]

    @flyc.kernel(name=name, known_block_size=[64 * _NW6, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        i32_sr: fx.Int32,
        i32_so: fx.Int32,
        i32_wpx: fx.Int32,
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_sh: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_eps: fx.Int32,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        i64_seq: fx.Int64,
    ):
        _set_fp16_ovfl()
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        xcd = bid % 8
        local_id = bid // 8
        base = i32_m // 8
        rem = i32_m % 8
        x_min = (xcd < rem).select(xcd, rem)
        x_start = xcd * base + x_min
        x_cnt = base + (xcd < rem).select(fx.Int32(1), fx.Int32(0))
        x_end = x_start + x_cnt
        row0 = x_start + local_id
        smem = fx.SharedAllocator().allocate(Shared).peek()
        part = smem.part.ptr
        if row0 < x_end:
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            nb = H * 2
            wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=nb)
            qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
            sr = buffer_ops.create_buffer_resource_from_addr(arg_s, num_records_bytes=i64_s_bytes)
            arg_srcs = (arg_s0, arg_s1, arg_s2, arg_s3)

            # Issue norm weight (reused across all rows in this WG) + row0 local residual & shared loads BEFORE RS wait
            wv = _ld_bf16_w6(wr, tx, 0) + _ld_bf16_w6(wr, tx, 1)
            wv1 = [wv[i] + fx.Float32(1.0) for i in range_constexpr(16)]
            rr0 = buffer_ops.create_buffer_resource_from_addr(
                arg_r + fx.Int64(row0) * fx.Int64(i32_sr * 2), num_records_bytes=nb
            )
            shr0 = buffer_ops.create_buffer_resource_from_addr(
                arg_sh + fx.Int64(row0) * fx.Int64(nb), num_records_bytes=nb
            )
            rv0 = _ld_bf16_w6(rr0, tx, 0) + _ld_bf16_w6(rr0, tx, 1)
            shv0 = _ld_bf16_w6(shr0, tx, 0) + _ld_bf16_w6(shr0, tx, 1)

            # Fused 3-peer SDMA RS u64 flag wait (SYS=0x11 loads bypass L1+L2 to HBM -> workgroup fence only, zero L2 flush)
            if i64_seq > fx.Int64(0):
                if tx < 3:
                    fa = (tx == 0).select(arg_f0, (tx == 1).select(arg_f1, arg_f2))
                    fv = _load_u64_sys(fa)
                    while fv < i64_seq:
                        fx.rocdl.s_sleep(4)
                        fv = _load_u64_sys(fa)
                fx.gpu.barrier()
                _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")

            acc0, s0 = _pre_row_int8_shared_w6(tx, lane, wave, row0, rv0, shv0, arg_srcs, arg_res, i32_so, SCM)
            if lane == 63:
                part[wave] = acc0
            fx.gpu.barrier()
            rstd0 = rsqrt_rn(
                _block_sum6([part[i] for i in range_constexpr(_NW6)]),
                i32_eps.bitcast(fx.Float32),
            )
            _tail_rowq_w6(tx, row0, s0, wv1, rstd0, qr, sr)

            row = row0 + i32_wpx
            while row < x_end:
                rr = buffer_ops.create_buffer_resource_from_addr(
                    arg_r + fx.Int64(row) * fx.Int64(i32_sr * 2), num_records_bytes=nb
                )
                shr = buffer_ops.create_buffer_resource_from_addr(
                    arg_sh + fx.Int64(row) * fx.Int64(nb), num_records_bytes=nb
                )
                rv = _ld_bf16_w6(rr, tx, 0) + _ld_bf16_w6(rr, tx, 1)
                shv = _ld_bf16_w6(shr, tx, 0) + _ld_bf16_w6(shr, tx, 1)
                acc2, s = _pre_row_int8_shared_w6(tx, lane, wave, row, rv, shv, arg_srcs, arg_res, i32_so, SCM)
                fx.gpu.barrier()
                if lane == 63:
                    part[wave] = acc2
                fx.gpu.barrier()
                rstd = rsqrt_rn(
                    _block_sum6([part[i] for i in range_constexpr(_NW6)]),
                    i32_eps.bitcast(fx.Float32),
                )
                _tail_rowq_w6(tx, row, s, wv1, rstd, qr, sr)
                row = row + i32_wpx

    @flyc.jit
    def launch_sum4_ptrs_int8_add_shared_rmsnorm_mxfp8(
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_sh: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_res: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sr: fx.Int32,
        i32_so: fx.Int32,
        i32_eps: fx.Int32,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        i64_seq: fx.Int64,
        stream: fx.Stream,
    ):
        wpx_raw = (i32_m + fx.Int32(7)) // fx.Int32(8)
        i32_wpx = (wpx_raw < fx.Int32(MAX_WPX)).select(wpx_raw, fx.Int32(MAX_WPX))
        kernel(
            i32_m, i32_sr, i32_so, i32_wpx,
            arg_s0, arg_s1, arg_s2, arg_s3,
            arg_sh, arg_r, arg_w, arg_res, arg_q, arg_s,
            i64_q_bytes, i64_s_bytes, i32_eps,
            arg_f0, arg_f1, arg_f2, i64_seq,
        ).launch(
            grid=(fx.Int64(i32_wpx * fx.Int32(8)), 1, 1), block=(64 * _NW6, 1, 1), stream=stream
        )

    launch_sum4_ptrs_int8_add_shared_rmsnorm_mxfp8.kernel_name = name
    launch_sum4_ptrs_int8_add_shared_rmsnorm_mxfp8.compile_hints = PRELOAD_HINTS
    return launch_sum4_ptrs_int8_add_shared_rmsnorm_mxfp8
