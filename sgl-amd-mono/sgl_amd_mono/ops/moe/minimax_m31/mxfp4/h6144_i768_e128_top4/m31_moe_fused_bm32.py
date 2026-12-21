# SPDX-License-Identifier: Apache-2.0
"""Shared low-level FlyDSL helpers for fused small-M MoE kernels (``m31_moe_fused_bm32_kw1``, ``m31_moe_inline_fused``)."""
import torch

import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.add_rmsnorm.common import pk_bf16, swap_xor1
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .a16w4_utils import READY_STRIDE, SC1
from .gemm1_a4w4_small import I, _fp4, _lds_ptr, _raw, _swiglu
from .shared_quant import _e8m0_fp8, _fp8

_FUSED_READY: dict = {}


def _fused_ready_counters(device) -> torch.Tensor:
    dev = torch.device(device)
    key = torch.cuda.current_device() if dev.index is None else dev.index
    buf = _FUSED_READY.get(key)
    if buf is None:
        # 2048 blocks x 256 B = 512 KiB (slots 0..1023 routed, 1024..2047 shared)
        buf = _FUSED_READY[key] = torch.zeros((2048, READY_STRIDE // 4), dtype=torch.int32, device=dev)
    return buf


def _ubfe8(word, shift_bits):
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.ubfe.i32",
            [_raw(fx.Int32(word)), _raw(fx.Int32(shift_bits)), _raw(fx.Int32(8))],
            [],
            [],
        )
    )


def _load8_cm(rsrc, off, soff, plane=16, cm=0):
    lo = Vec(buffer_ops.buffer_load(rsrc, off, vec_width=4, dtype=fx.Int32, soffset_bytes=soff, cache_modifier=cm))
    hi = Vec(buffer_ops.buffer_load(rsrc, off + plane, vec_width=4, dtype=fx.Int32, soffset_bytes=soff, cache_modifier=cm))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


def _mfma_fp4_nat(a, b, acc, sa, sb, b_byte, transpose: bool):
    va, vb = Vec(a), Vec(b)
    z = fx.Int32(0)
    a8 = Vec.from_elements([va[0], va[1], va[2], va[3], z, z, z, z], fx.Int32)
    b8 = Vec.from_elements([vb[0], vb[1], vb[2], vb[3], z, z, z, z], fx.Int32)
    c = Vec.filled(4, 0.0, fx.Float32) if acc is None else acc
    if transpose:
        args = [fx.as_ir_value(b8), fx.as_ir_value(a8), fx.as_ir_value(c), 4, 4, b_byte, fx.as_ir_value(sb), 0, fx.as_ir_value(sa)]
    else:
        args = [fx.as_ir_value(a8), fx.as_ir_value(b8), fx.as_ir_value(c), 4, 4, 0, fx.as_ir_value(sa), b_byte, fx.as_ir_value(sb)]
    return Vec(fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(T.vec(4, T.f32), args))


def _mfma_fp8_nat(a, b, acc, sa, sb, b_byte, transpose: bool):
    c = Vec.filled(4, 0.0, fx.Float32) if acc is None else acc
    if transpose:
        args = [fx.as_ir_value(b), fx.as_ir_value(a), fx.as_ir_value(c), 0, 0, b_byte, fx.as_ir_value(sb), 0, fx.as_ir_value(sa)]
    else:
        args = [fx.as_ir_value(a), fx.as_ir_value(b), fx.as_ir_value(c), 0, 0, 0, fx.as_ir_value(sa), b_byte, fx.as_ir_value(sb)]
    return Vec(fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(T.vec(4, T.f32), args))


def _swiglu_quant_store_shared_sc1(vals, row0, col, l16, q16, tok0, m, qr, ss):
    y = [
        [_swiglu(fx.Float32(vals[ni * 2][v]), fx.Float32(vals[ni * 2 + 1][v])) for v in range_constexpr(4)]
        for ni in range_constexpr(2)
    ]
    amax = fx.math.absf(y[0][0])
    for ni in range_constexpr(2):
        for v in range_constexpr(4):
            z = fx.math.absf(y[ni][v])
            amax = (amax > z).select(amax, z)
    for sh in range_constexpr(2):
        z = amax.shuffle_xor(16 << sh, 64)
        amax = (amax > z).select(amax, z)
    e = _e8m0_fp8(amax)
    scale = (e << 23).bitcast(fx.Float32)
    row = row0 + l16
    for ni in range_constexpr(2):
        pk = _fp8(fx.Int32(0), y[ni][0], y[ni][1], scale, False)
        pk = _fp8(pk, y[ni][2], y[ni][3], scale, True)
        off = row * I + col + ni * 16 + q16 * 4
        buffer_ops.buffer_store(pk, qr, off // 4, mask=tok0 < m, cache_modifier=SC1)
    buffer_ops.buffer_store(
        e.to(fx.Int8), ss, row * (I // 32) + col // 32,
        offset_is_bytes=True, mask=(tok0 < m) & (q16 == 0), cache_modifier=SC1,
    )


def _swiglu_quant_store_routed_sc1(vals, row0, col, l16, q16, tok0, m, qr, ss):
    y = [
        [_swiglu(fx.Float32(vals[ni * 2][v]), fx.Float32(vals[ni * 2 + 1][v])) for v in range_constexpr(4)]
        for ni in range_constexpr(2)
    ]
    amax = fx.math.absf(y[0][0])
    for ni in range_constexpr(2):
        for v in range_constexpr(4):
            z = fx.math.absf(y[ni][v])
            amax = (amax > z).select(amax, z)
    for sh in range_constexpr(2):
        z = amax.shuffle_xor(16 << sh, 64)
        amax = (amax > z).select(amax, z)
    e = (amax.bitcast(fx.Int32) - fx.Int32(0xE00000)) >> 23
    e = (e > 1).select(e, fx.Int32(1))
    scale = (e << 23).bitcast(fx.Float32)
    row = row0 + l16
    for ni in range_constexpr(2):
        pk = _fp4(fx.Int32(0), y[ni][0], y[ni][1], scale, 0)
        pk = _fp4(pk, y[ni][2], y[ni][3], scale, 1)
        off = row * (I // 2) + col // 2 + ni * 8 + q16 * 2
        buffer_ops.buffer_store(pk.to(fx.Int16), qr, off, offset_is_bytes=True, mask=tok0 < m, cache_modifier=SC1)
    buffer_ops.buffer_store(
        e.to(fx.Int8), ss, row * (I // 32) + col // 32,
        offset_is_bytes=True, mask=(tok0 < m) & (q16 == 0), cache_modifier=SC1,
    )


def _d4_pack_and_store_lds(base, flat_vec, w_rows, row_base_mi, wave, j, l16, q16, has_weight: bool):
    odd = (l16 & 1) == 1
    v = Vec(flat_vec)
    if const_expr(has_weight):
        x = [fx.Float32(v[ii]) * w_rows[ii] for ii in range_constexpr(4)]
    else:
        x = [fx.Float32(v[ii]) for ii in range_constexpr(4)]
    s0 = odd.select(x[0], x[2]).bitcast(fx.Int32)
    s1 = odd.select(x[1], x[3]).bitcast(fx.Int32)
    r0_i, r1_i = swap_xor1([s0, s1])
    r0_f, r1_f = r0_i.bitcast(fx.Float32), r1_i.bitcast(fx.Float32)
    lo0 = odd.select(r0_f, x[0])
    hi0 = odd.select(x[2], r0_f)
    lo1 = odd.select(r1_f, x[1])
    hi1 = odd.select(x[3], r1_f)
    pk0 = pk_bf16(lo0, hi0)
    pk1 = pk_bf16(lo1, hi1)
    r_even = q16 * 4 + (l16 & 1) * 2
    swz = ((r_even >> 1) & 3) * 8
    col_dw = (wave * 32 + j * 8 + (l16 >> 1)) ^ swz
    off0 = ((row_base_mi + r_even) * 128 + col_dw) * 4
    off1 = ((row_base_mi + r_even + 1) * 128 + col_dw) * 4
    llvm.StoreOp(_raw(pk0), _lds_ptr(base, off0), alignment=4)
    llvm.StoreOp(_raw(pk1), _lds_ptr(base, off1), alignment=4)
