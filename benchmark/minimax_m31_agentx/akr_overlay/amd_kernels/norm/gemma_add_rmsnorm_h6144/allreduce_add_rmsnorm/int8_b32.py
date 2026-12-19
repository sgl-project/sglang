# SPDX-License-Identifier: Apache-2.0
"""Fused INT8-block32 wire codec for TP4 AR+Norm inside existing ROWB=12288B IPC slots.
V16.3: Uses fast hardware `_rocdl.rcp` for BF16-scale reciprocal (eliminates IEEE fdiv).
Bit-exact across all 4 TP ranks."""
import os
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, Vector as Vec
from amd_kernels.common import buffer_ops
from ..add_rmsnorm.common import H, bf16x8, max_dpp, maxnum, minnum, pk_bf16
from .common import SYS

ROWB = H * 2            # 12288 B existing IPC slot stride (zero reallocation)
Q_DW = H // 4           # 1536 dwords = 6144 B plane Q
_SCALE_STRIDE = int(os.getenv("M31_V18_AR_SCALE_STRIDE", "8"))  # 32 = 128B cache-line per wave
MAGIC_RNE = 12582912.0  # 1.5 * 2^23: single-op RNE + two's complement int8 low byte
BIAS_I8 = 8388736.0     # 2^23 + 128.0: exact unsigned-shift-safe int8 -> fp32
SIGN_XOR = -2139062144  # 0x80808080
TINY_F32 = 1.17549435e-38


@flyc.jit
def _group_amax(vals):
    a = fx.math.absf(vals[0])
    for i in range_constexpr(1, 8):
        a = maxnum(a, fx.math.absf(vals[i]))
    a = max_dpp(a, 0xB1)  # quad_perm [1,0,3,2]
    a = max_dpp(a, 0x4E)  # quad_perm [2,3,0,1]
    return a


@flyc.jit
def int8_b32_encode(bf16_pack, use_e8m0: bool = False):
    """bf16x8 (Vec<4xi32>) -> (q0, q1, s_raw_u32, scale_f32)."""
    vals = bf16x8(bf16_pack)
    amax = _group_amax(vals)
    if const_expr(use_e8m0):
        raw_s = amax * fx.Float32(1.0 / 127.0)
        sb = ((raw_s.bitcast(fx.Int32) + fx.Int32(0x007FFFFF)) >> 23) & 0xFF
        nz = amax > fx.Float32(TINY_F32)
        e_lo = (sb < fx.Int32(1)).select(fx.Int32(1), sb)
        e_cl = (e_lo > fx.Int32(254)).select(fx.Int32(254), e_lo)
        e = nz.select(e_cl, fx.Int32(0))
        scale = (e << 23).bitcast(fx.Float32)
        inv_scale = (e != fx.Int32(0)).select(((fx.Int32(254) - e) << 23).bitcast(fx.Float32), fx.Float32(0.0))
        s16 = e
    else:
        s_raw = amax * fx.Float32(1.0 / 126.5)
        s16 = pk_bf16(s_raw, fx.Float32(0.0)) & 0xFFFF
        scale = (s16 << 16).bitcast(fx.Float32)
        nz = scale > fx.Float32(TINY_F32)
        rcp_s = fx.Float32(_rocdl.rcp(T.f32, fx.as_ir_value(maxnum(scale, fx.Float32(TINY_F32)))))
        inv_scale = nz.select(rcp_s, fx.Float32(0.0))
    bs = []
    for i in range_constexpr(8):
        clamped = minnum(maxnum(vals[i] * inv_scale, fx.Float32(-127.0)), fx.Float32(127.0))
        bs.append((clamped + fx.Float32(MAGIC_RNE)).bitcast(fx.Int32) & 0xFF)
    q0 = bs[0] | (bs[1] << 8) | (bs[2] << 16) | (bs[3] << 24)
    q1 = bs[4] | (bs[5] << 8) | (bs[6] << 16) | (bs[7] << 24)
    return q0, q1, s16, scale


@flyc.jit
def int8_b32_decode_f32(q0, q1, scale):
    """(q0, q1, scale_f32) -> list[8] FP32."""
    u0 = q0 ^ fx.Int32(SIGN_XOR)
    u1 = q1 ^ fx.Int32(SIGN_XOR)
    out = []
    for u in (u0, u1):
        for i in range_constexpr(4):
            b = (u >> (8 * i)) & 0xFF
            kf = (fx.Int32(0x4B000000) | b).bitcast(fx.Float32) - fx.Float32(BIAS_I8)
            out.append(kf * scale)
    return out


@flyc.jit
def int8_b32_store(bf16_pack, base, tid, mask, use_e8m0: bool = False):
    """Encode & write 1 virtual wave (512 B codes + 32 B coalesced aligned scales).
    Returns (q0, q1, scale) so reducer reconstructs bit-exact peer values in registers."""
    lane, vwave = tid % 64, tid // 64
    q0, q1, s16, scale = int8_b32_encode(bf16_pack, use_e8m0)
    rs = buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
    buffer_ops.buffer_store(Vec.from_elements([q0, q1], fx.Int32), rs, tid * 2, mask=mask, cache_modifier=SYS)
    l8 = lane & 7
    s_lo = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8) * 4, s16))
    s_hi = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8 + 4) * 4, s16))
    s_dw = (s_lo & 0xFFFF) | (s_hi << 16)
    buffer_ops.buffer_store(s_dw, rs, Q_DW + vwave * _SCALE_STRIDE + lane, mask=mask & (lane < 8), cache_modifier=SYS)
    return q0, q1, scale


@flyc.jit
def int8_b32_fetch_wave(base, tid, mask):
    """Zero-LDS fetch (compatible with wave_handoffs=True). Returns (q0, q1, sdw)."""
    lane, vwave = tid % 64, tid // 64
    rs = buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
    qv = Vec(buffer_ops.buffer_load(rs, tid * 2, vec_width=2, dtype=fx.Int32, mask=mask, cache_modifier=SYS))
    sdw = fx.Int32(buffer_ops.buffer_load(rs, Q_DW + vwave * _SCALE_STRIDE + lane, vec_width=1, dtype=fx.Int32,
                                          mask=mask & (lane < 8), cache_modifier=SYS))
    return fx.Int32(qv[0]), fx.Int32(qv[1]), sdw


@flyc.jit
def int8_b32_finish_wave(data, tid, use_e8m0: bool = False):
    """Decode wave fetch -> list[8] FP32."""
    lane = tid % 64
    q0, q1, sdw = data
    w = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (lane // 8) * 4, sdw))
    s16 = (((lane // 4) & 1) == 0).select(w & 0xFFFF, (w >> 16) & 0xFFFF)
    if const_expr(use_e8m0):
        scale = ((s16 & 0xFF) << 23).bitcast(fx.Float32)
    else:
        scale = (s16 << 16).bitcast(fx.Float32)
    return int8_b32_decode_f32(q0, q1, scale)


@flyc.jit
def _unrotate_peers(peers_data, rot):
    """Unrotate compact (q0, q1, sdw) tuples BEFORE decoding (-16 VGPRs, -30 selects)."""
    d0, d1, d2 = peers_data[0], peers_data[1], peers_data[2]
    r0, r1 = rot == 0, rot == 1
    c0 = tuple(r0.select(d0[k], r1.select(d2[k], d1[k])) for k in range_constexpr(3))
    c1 = tuple(r0.select(d1[k], r1.select(d0[k], d2[k])) for k in range_constexpr(3))
    c2 = tuple(r0.select(d2[k], r1.select(d1[k], d0[k])) for k in range_constexpr(3))
    return c0, c1, c2


@flyc.jit
def sum4_int8_to_f32(local_pack, peers_data, tid, rot, use_e8m0: bool = False):
    """Sum local BF16 pack + 3 rotated INT8-b32 peers in canonical FP32 order -> list[8] FP32."""
    c0, c1, c2 = _unrotate_peers(peers_data, rot)
    s = bf16x8(local_pack)
    p = int8_b32_finish_wave(c0, tid, use_e8m0)
    s = [s[i] + p[i] for i in range_constexpr(8)]
    p = int8_b32_finish_wave(c1, tid, use_e8m0)
    s = [s[i] + p[i] for i in range_constexpr(8)]
    p = int8_b32_finish_wave(c2, tid, use_e8m0)
    return [s[i] + p[i] for i in range_constexpr(8)]


@flyc.jit
def sum4_int8_to_bf16(local_pack, peers_data, tid, rot, use_e8m0: bool = False):
    """Sum local BF16 pack + 3 rotated INT8-b32 peers in FP32 -> packed BF16 Vec<4xi32>."""
    s = sum4_int8_to_f32(local_pack, peers_data, tid, rot, use_e8m0)
    return Vec.from_elements([pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(4)], fx.Int32)
