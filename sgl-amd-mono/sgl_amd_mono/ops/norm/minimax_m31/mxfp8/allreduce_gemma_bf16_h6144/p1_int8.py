# SPDX-License-Identifier: Apache-2.0
"""Phase-1 INT8-block32 BF16-scale wire codec for 12-wave Bf16ArNormComm (H=6144).

12 physical waves (tx = 0..767, lane = tx % 64, vwave = tx // 64) encode/decode an entire
6144-wide row in a single pass with zero LDS, using hardware `_rocdl.rcp` and 6,528 B/row
(47% less Phase-1 xGMI traffic than 12,288 B BF16).
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T, Vector as Vec
from sgl_amd_mono.ops.common import buffer_ops
from .norm_math import H, bf16x8, max_dpp, maxnum, minnum, pk_bf16
from .common import P1_ROWB, SYS

Q_DW = H // 4           # 1536 dwords = 6144 B int8 codes
MAGIC_RNE = 12582912.0  # 1.5 * 2^23
BIAS_I8 = 8388736.0     # 2^23 + 128.0
SIGN_XOR = -2139062144  # 0x80808080
TINY_F32 = 1.17549435e-38


@flyc.jit
def _group_amax(vals):
    a = fx.math.absf(vals[0])
    for i in range_constexpr(1, 8):
        a = maxnum(a, fx.math.absf(vals[i]))
    a = max_dpp(a, 0xB1)
    a = max_dpp(a, 0x4E)
    return a


@flyc.jit
def p1_int8_store(bf16_pack, base, tid, mask):
    """Encode 8 local bf16 values per thread -> 6144B int8 codes + 384B bf16 scales at base."""
    lane, vwave = tid % 64, tid // 64
    vals = bf16x8(bf16_pack)
    amax = _group_amax(vals)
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
    rs = buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=P1_ROWB)
    buffer_ops.buffer_store(Vec.from_elements([q0, q1], fx.Int32), rs, tid * 2, mask=mask, cache_modifier=SYS)
    l8 = lane & 7
    s_lo = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8) * 4, s16))
    s_hi = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8 + 4) * 4, s16))
    s_dw = (s_lo & 0xFFFF) | (s_hi << 16)
    buffer_ops.buffer_store(s_dw, rs, Q_DW + vwave * 8 + lane, mask=mask & (lane < 8), cache_modifier=SYS)


@flyc.jit
def p1_int8_fetch(base, tid, mask):
    """Fetch 1 peer's Phase-1 INT8-b32 slot -> (q0, q1, sdw)."""
    lane, vwave = tid % 64, tid // 64
    rs = buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=P1_ROWB)
    qv = Vec(buffer_ops.buffer_load(rs, tid * 2, vec_width=2, dtype=fx.Int32, mask=mask, cache_modifier=SYS))
    sdw = fx.Int32(buffer_ops.buffer_load(rs, Q_DW + vwave * 8 + lane, vec_width=1, dtype=fx.Int32,
                                          mask=mask & (lane < 8), cache_modifier=SYS))
    return fx.Int32(qv[0]), fx.Int32(qv[1]), sdw


@flyc.jit
def _finish(data, tid):
    lane = tid % 64
    q0, q1, sdw = data
    w = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (lane // 8) * 4, sdw))
    s16 = (((lane // 4) & 1) == 0).select(w & 0xFFFF, (w >> 16) & 0xFFFF)
    scale = (s16 << 16).bitcast(fx.Float32)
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
def sum4_int8_to_f32(local_pack, peers_data, tid, rot):
    """Sum local BF16 pack + 3 rotated INT8-b32 peers in canonical FP32 order -> list[8] FP32."""
    loc = bf16x8(local_pack)
    p0 = _finish(peers_data[0], tid)
    p1 = _finish(peers_data[1], tid)
    p2 = _finish(peers_data[2], tid)
    c0 = [(rot == 0).select(p0[i], (rot == 1).select(p2[i], p1[i])) for i in range_constexpr(8)]
    c1 = [(rot == 0).select(p1[i], (rot == 1).select(p0[i], p2[i])) for i in range_constexpr(8)]
    c2 = [(rot == 0).select(p2[i], (rot == 1).select(p1[i], p0[i])) for i in range_constexpr(8)]
    return [((loc[i] + c0[i]) + c1[i]) + c2[i] for i in range_constexpr(8)]
