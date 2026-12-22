# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the sgl-amd-mono project
"""Single-launch fused temperature scaling + top-p nucleus filtering + softmax normalization
for MiniMax-M3.1-Flash (V = 200,064) on AMD gfx950.

Replaces the 5-kernel chain (repeat_interleave + logits/temp + 1..2x top_p_mask +
2-pass temperature_softmax) with 1 XCD-pinned FlyDSL launch for up to MAX_ROWS = 128 rows
(BS=64 * 8 / TP4 = 128 owned rows in one launch).

Supports both FP32 and BF16 input logits and writes normalized FP32 probabilities [n, V].
Uses the exact mathematical lower bound t_floor = (1 - p) / V so >99.5% of vocabulary tail
tokens never touch LDS histogram atomics, followed by at most 2 dynamic bit-shift radix-128
histogram passes (1..3 XCD-local L2 barriers total vs 6 barriers in the 5-round pivot ladder).
"""

import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.common.warm_up import launcher
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .reference import V

F, I, I64 = fx.Float32, fx.Int32, fx.Int64
NT = 512
INF = float("inf")
BINS = 128
MAX_ROWS = 128

# Workspace layout per row (int32 words):
#   [0 .. 127]              : stats [S][4] (m, es, 0, 0)
#   [128 .. 128 + 8191]     : hist1 [S][128][2] (mass_f32_bits, cnt_i32)
#   [8320 .. 8320 + 8191]   : hist2 [S][128][2] (mass_f32_bits, cnt_i32)
STATS_AT = 0
HIST1_AT = 128
HIST2_AT = HIST1_AT + 32 * BINS * 2
ROW_WORDS = HIST2_AT + 32 * BINS * 2  # 16512 words = 66 KB/row
CNT_WORDS = 32  # barrier counter + done counter (one 128B line per row)
SC1 = 0  # all S workgroups of a row share one XCD's L2


def _fbits(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


LOG2E = _fbits(0x3FB8AA3B)
INV_V = 1.0 / float(V)
TINY = _fbits(0x0DA24260)  # 1e-30


def _bi(x):
    return x.bitcast(I)


def _bf(x):
    return x.bitcast(F)


def _dpp(src, ctrl, old=None, bank_mask=0xF, row_mask=0xF, bound=True):
    o = _llvm.mlir_undef(T.i32) if old is None else fx.as_ir_value(old)
    return I(_rocdl_ops.update_dpp(T.i32, o, fx.as_ir_value(src), ctrl, row_mask, bank_mask, bound))


def _swap(op, v):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = op(pair_ty, fx.as_ir_value(v), fx.as_ir_value(v), False, False)
    return I(_llvm.extractvalue(T.i32, res, [0])), I(_llvm.extractvalue(T.i32, res, [1]))


def _xor_lane(v, m, lane):
    if m == 1:
        return _dpp(v, 0xB1)
    if m == 2:
        return _dpp(v, 0x4E)
    if m == 4:
        return _dpp(v, 0x104, old=_dpp(v, 0x114, bank_mask=0xA), bank_mask=0x5)
    if m == 8:
        return _dpp(v, 0x128)
    a, b = _swap(_rocdl_ops.permlane16_swap if m == 16 else _rocdl_ops.permlane32_swap, v)
    return ((lane & m) != 0).select(a, b)


def _xred(v, op, lane, width=64):
    o = 1
    while o < width:
        v = op(v, _bf(_xor_lane(_bi(v), o, lane)) if v.dtype == F else _xor_lane(v, o, lane))
        o *= 2
    return v


def _fmax(a, b):
    return F(_arith.maxnumf(fx.as_ir_value(F(a)), fx.as_ir_value(F(b))))


def _uni(v):
    if v.dtype == F:
        return _bf(I(fx.rocdl.readfirstlane(T.i32, fx.as_ir_value(_bi(v)))))
    return I(fx.rocdl.readfirstlane(T.i32, fx.as_ir_value(v)))


def _lane_val(v, k):
    if v.dtype == F:
        return _bf(I(fx.rocdl.readlane(T.i32, fx.as_ir_value(_bi(v)), fx.as_ir_value(I(k)))))
    return I(fx.rocdl.readlane(T.i32, fx.as_ir_value(v), fx.as_ir_value(I(k))))


def _exp(d):
    t = d * F(LOG2E)
    small = t < F(-126.0)
    r = F(_rocdl_ops.exp2(T.f32, fx.as_ir_value(fx.math.fma(d, F(LOG2E), small.select(F(64.0), F(0.0))))))
    return small.select(r * F(_fbits(0x1F800000)), r)


def _scan63(v, op):
    for ctrl in (0x118, 0x114, 0x112, 0x111):
        v = op(v, _bf(_dpp(_bi(v), ctrl)))
    v = op(v, _bf(_dpp(_bi(v), 0x142, old=_bi(v), row_mask=0xA)))
    v = op(v, _bf(_dpp(_bi(v), 0x143)))
    return _lane_val(v, 63)


def _wsum(v):
    return _scan63(v, lambda a, b: a + b)


def _wmax(v):
    return _scan63(v, _fmax)


def _gptr_i32(addr):
    return fx.inttoptr(fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4), addr)


def _atomic_g(addr, op, value):
    return I(
        _llvm.AtomicRMWOp(
            op,
            _gptr_i32(addr).llvm_ptr,
            I(value).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        ).result
    )


def _lds_ptr(addr):
    return _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<3>"), fx.as_ir_value(I64(addr)))


def _lds_fadd(addr, v):
    _llvm.AtomicRMWOp(
        _llvm.AtomicBinOp.fadd,
        _lds_ptr(addr),
        F(v).ir_value(),
        _llvm.AtomicOrdering.monotonic,
        syncscope="workgroup",
        alignment=4,
    )


def _lds_iadd(addr, v):
    _llvm.AtomicRMWOp(
        _llvm.AtomicBinOp.add,
        _lds_ptr(addr),
        I(v).ir_value(),
        _llvm.AtomicOrdering.monotonic,
        syncscope="workgroup",
        alignment=4,
    )


def _ctlz_i32(v):
    i1 = _ir.IntegerType.get_signless(1)
    return I(
        _llvm.call_intrinsic(
            T.i32,
            "llvm.ctlz.i32",
            [I(v).ir_value(), _arith.ConstantOp(i1, 0).result],
            [],
            [],
        )
    )


def _lshr_i32(a, b):
    return I(_arith.shrui(I(a).ir_value(), I(b).ir_value()))


def _shl_i32(a, b):
    return I(_arith.shli(I(a).ir_value(), I(b).ir_value()))


def _imax(a, b):
    return (a > b).select(a, b)


def _imin(a, b):
    return (a < b).select(a, b)


def _bf16_pair_to_f32(w):
    lo = _shl_i32(w & I(0xFFFF), I(16)).bitcast(F)
    hi = (w & I(-65536)).bitcast(F)  # 0xFFFF0000
    return lo, hi


@launcher
def compile_fused_temp_top_p_softmax(S: int, in_bf16: bool = False):
    assert S in (16, 32)
    L = V // S  # 12504 for S=16, 6252 for S=32 (both divisible by 4!)
    assert L * S == V and L % 4 == 0
    NQ = -(-L // 2048)  # 7 for S=16 (28 elems/thread), 4 for S=32 (16 elems/thread)
    dt_tag = "bf16" if in_bf16 else "f32"
    name = f"fused_temp_top_p_softmax_{dt_tag}_v200064_s{S}"

    @fx.struct
    class Shared:
        red: fx.Array[fx.Int32, 16]
        hmass: fx.Array[fx.Int32, BINS]
        hcnt: fx.Array[fx.Int32, BINS]
        st: fx.Array[fx.Int32, 8]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_x: fx.Int64,       # [n, >= V] f32 or bf16 logits
        i32_sx: fx.Int32,      # input row stride in elements
        arg_out: fx.Int64,     # [n, V] f32 normalized probs (contiguous)
        arg_temp: fx.Int64,    # [bs] f32 temperatures
        arg_p: fx.Int64,       # [bs] f32 top_p values
        arg_ws: fx.Int64,      # workspace (MAX_ROWS * (ROW_WORDS + CNT_WORDS) int32)
        i32_n: fx.Int32,       # number of rows (1..MAX_ROWS)
        i32_stride: fx.Int32,  # rows per request (e.g. 8)
    ):
        tx = fx.thread_idx.x
        lane = tx % 64
        wave = I(fx.rocdl.readfirstlane(T.i32, tx // 64))
        smem = fx.SharedAllocator().allocate(Shared).peek()
        hmass_base = I(fx.ptrtoint(smem.hmass.ptr))
        hcnt_base = I(fx.ptrtoint(smem.hcnt.ptr))

        wg = fx.block_idx.x
        row = wg % 8 + (wg // 8 // S) * 8
        sl = wg // 8 % S
        row_ok = row < i32_n
        row_c = row_ok.select(row, I(0))
        req_c = row_c // i32_stride

        tres = buffer_ops.create_buffer_resource_from_addr(arg_temp + I64(req_c) * 4, num_records_bytes=4)
        pres = buffer_ops.create_buffer_resource_from_addr(arg_p + I64(req_c) * 4, num_records_bytes=4)
        t_raw = _uni(row_ok.select(I(buffer_ops.buffer_load(tres, 0, vec_width=1, dtype=I)).bitcast(F), F(1.0)))
        inv_t = _uni((t_raw > F(0.0)).select(F(1.0) / t_raw, F(1.0)))
        p = _uni(row_ok.select(I(buffer_ops.buffer_load(pres, 0, vec_width=1, dtype=I)).bitcast(F), F(1.0)))

        wsr = arg_ws + I64(row_c) * (ROW_WORDS * 4)
        cnt_addr = arg_ws + MAX_ROWS * ROW_WORDS * 4 + I64(row_c) * (CNT_WORDS * 4)
        ws = buffer_ops.create_buffer_resource_from_addr(wsr, num_records_bytes=ROW_WORDS * 4)
        is_t0 = tx == 0

        if row_ok:
            if const_expr(in_bf16):
                xr = buffer_ops.create_buffer_resource_from_addr(
                    arg_x + (I64(row_c) * I64(i32_sx) + I64(sl * L)) * 2, num_records_bytes=L * 2
                )
            else:
                xr = buffer_ops.create_buffer_resource_from_addr(
                    arg_x + (I64(row_c) * I64(i32_sx) + I64(sl * L)) * 4, num_records_bytes=L * 4
                )
            outr = buffer_ops.create_buffer_resource_from_addr(
                arg_out + (I64(row_c) * I64(V) + I64(sl * L)) * 4, num_records_bytes=L * 4
            )

            # ---- Phase 1: Load + scale by inv_t + slice max & sum_exp ----
            x = []
            m = F(-INF)
            for q in range_constexpr(NQ):
                base_col = q * 2048 + tx * 4
                if const_expr(in_bf16):
                    # 4 bf16 = 2 int32 words; word offset = base_col // 2
                    v2 = Vec(buffer_ops.buffer_load(xr, base_col // 2, vec_width=2, dtype=I))
                    f0, f1 = _bf16_pair_to_f32(I(v2[0]))
                    f2, f3 = _bf16_pair_to_f32(I(v2[1]))
                    vals = (f0, f1, f2, f3)
                else:
                    v4 = Vec(buffer_ops.buffer_load(xr, base_col, vec_width=4, dtype=I))
                    vals = (
                        I(v4[0]).bitcast(F),
                        I(v4[1]).bitcast(F),
                        I(v4[2]).bitcast(F),
                        I(v4[3]).bitcast(F),
                    )
                for j in range_constexpr(4):
                    valid = (base_col + j) < L
                    xv = valid.select(vals[j] * inv_t, F(-INF))
                    x.append(xv)
                    m = _fmax(m, xv)

            m = _wmax(m)
            if lane == 0:
                smem.red.ptr[wave] = _bi(m)
            fx.gpu.barrier()
            for w in range_constexpr(8):
                m = _fmax(m, _bf(I(smem.red.ptr[w])))
            m = _uni(m)

            e = []
            es = F(0.0)
            for k in range_constexpr(NQ * 4):
                ev = (x[k] > F(-INF)).select(_exp(x[k] - m), F(0.0))
                e.append(ev)
                es = es + ev
            es = _wsum(es)
            if lane == 0:
                smem.red.ptr[8 + wave] = _bi(es)
            fx.gpu.barrier()
            es_tot = F(0.0)
            for w in range_constexpr(8):
                es_tot = es_tot + _bf(I(smem.red.ptr[8 + w]))
            es_tot = _uni(es_tot)

            if is_t0:
                buffer_ops.buffer_store(
                    Vec.from_elements([_bi(m), _bi(es_tot), I(0), I(0)], I),
                    ws,
                    STATS_AT + sl * 4,
                    cache_modifier=SC1,
                )
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            # Barrier #1
            if is_t0:
                _atomic_g(cnt_addr, _llvm.AtomicBinOp.add, 1)
                seen = _atomic_g(cnt_addr, _llvm.AtomicBinOp.add, 0)
                while seen < S:
                    seen = _atomic_g(cnt_addr, _llvm.AtomicBinOp.add, 0)
            fx.gpu.barrier()

            # ---- Phase 2: Global (M, Z, inv_Z) + exact register probabilities ----
            sv = Vec(buffer_ops.buffer_load(ws, STATS_AT + (lane % S) * 4, vec_width=4, dtype=I, cache_modifier=SC1))
            m_s = I(sv[0]).bitcast(F)
            es_s = I(sv[1]).bitcast(F)
            M = _uni(_xred(m_s, _fmax, lane))
            w_s = (m_s == F(-INF)).select(F(0.0), _exp(m_s - M))
            Z = _uni(_xred((lane < S).select(es_s * w_s, F(0.0)), lambda a, b: a + b, lane))
            inv_Z = _uni((Z > F(0.0)).select(F(1.0) / Z, F(0.0)))
            scale_s = _uni((m == F(-INF)).select(F(0.0), _exp(m - M) * inv_Z))

            pr = [e[k] * scale_s for k in range_constexpr(NQ * 4)]

            # Fast Exit #1: p >= 1.0 or degenerate Z <= 0 -> pure softmax!
            if (p >= F(1.0)) | (Z <= F(0.0)):
                for q in range_constexpr(NQ):
                    base_col = q * 2048 + tx * 4
                    if base_col < L:
                        outv = [_bi(pr[q * 4 + j]) for j in range_constexpr(4)]
                        buffer_ops.buffer_store(Vec.from_elements(outv, I), outr, base_col)
            else:
                # Fast Exit #2: single argmax already >= p and > 0.5 (mathematically unique!)
                if (inv_Z >= p) & (inv_Z > F(0.5)):
                    for q in range_constexpr(NQ):
                        base_col = q * 2048 + tx * 4
                        if base_col < L:
                            outv = [
                                _bi((x[q * 4 + j] == M).select(F(1.0), F(0.0)))
                                for j in range_constexpr(4)
                            ]
                            buffer_ops.buffer_store(Vec.from_elements(outv, I), outr, base_col)
                else:
                    # ---- Phase 3: Pass 1 dynamic bit-shift 128-bin histogram on [u_lo, u_hi] ----
                    t_floor = _uni(_fmax((F(1.0) - p) * F(INV_V), F(TINY)))
                    u_lo = _uni(_bi(t_floor))
                    u_hi = _uni(_bi(inv_Z))
                    u_lo = _uni((u_lo > u_hi).select(u_hi, u_lo))
                    span1 = _uni(u_hi - u_lo)
                    bits1 = _uni((span1 > I(0)).select(I(32) - _ctlz_i32(span1), I(0)))
                    sh1 = _uni(_imax(bits1 - I(7), I(0)))

                    if tx < BINS:
                        smem.hmass.ptr[tx] = I(0)
                        smem.hcnt.ptr[tx] = I(0)
                    fx.gpu.barrier()

                    for k in range_constexpr(NQ * 4):
                        uk = _bi(pr[k])
                        if uk >= u_lo:
                            b1 = _imin(_lshr_i32(uk - u_lo, sh1), I(BINS - 1))
                            _lds_fadd(hmass_base + b1 * I(4), pr[k])
                            _lds_iadd(hcnt_base + b1 * I(4), I(1))
                    fx.gpu.barrier()

                    if tx < BINS:
                        buffer_ops.buffer_store(
                            Vec.from_elements([I(smem.hmass.ptr[tx]), I(smem.hcnt.ptr[tx])], I),
                            ws,
                            HIST1_AT + (sl * BINS + tx) * 2,
                            cache_modifier=SC1,
                        )
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.gpu.barrier()
                    # Barrier #2
                    if is_t0:
                        _atomic_g(cnt_addr, _llvm.AtomicBinOp.add, 1)
                        seen = _atomic_g(cnt_addr, _llvm.AtomicBinOp.add, 0)
                        while seen < 2 * S:
                            seen = _atomic_g(cnt_addr, _llvm.AtomicBinOp.add, 0)
                    fx.gpu.barrier()

                    # Sum across S slices in parallel (128 threads, 1 per bin)
                    if tx < BINS:
                        msum = F(0.0)
                        csum = I(0)
                        for s2 in range_constexpr(S):
                            pv2 = Vec(
                                buffer_ops.buffer_load(
                                    ws, HIST1_AT + (s2 * BINS + tx) * 2, vec_width=2, dtype=I, cache_modifier=SC1
                                )
                            )
                            msum = msum + I(pv2[0]).bitcast(F)
                            csum = csum + I(pv2[1])
                        smem.hmass.ptr[tx] = _bi(msum)
                        smem.hcnt.ptr[tx] = csum
                    fx.gpu.barrier()

                    # Thread 0 scans bins 127 -> 0 to find exact crossing bin win_b1
                    if is_t0:
                        cum = F(0.0)
                        win_b1 = I(0)
                        mass_above1 = F(0.0)
                        win_mass1 = F(0.0)
                        win_cnt1 = I(0)
                        found = I(0)
                        for bi in range_constexpr(BINS):
                            b = BINS - 1 - bi
                            bm = _bf(I(smem.hmass.ptr[b]))
                            bc = I(smem.hcnt.ptr[b])
                            nxt = cum + bm
                            hit = (found == I(0)) & (nxt >= p)
                            win_b1 = hit.select(I(b), win_b1)
                            mass_above1 = hit.select(cum, mass_above1)
                            win_mass1 = hit.select(bm, win_mass1)
                            win_cnt1 = hit.select(bc, win_cnt1)
                            found = hit.select(I(1), found)
                            cum = nxt
                        # Fallback if fp rounding left cum slightly < p: keep bin 0..127
                        fallback = found == I(0)
                        win_b1 = fallback.select(I(0), win_b1)
                        mass_above1 = fallback.select(cum - _bf(I(smem.hmass.ptr[0])), mass_above1)
                        win_mass1 = fallback.select(_bf(I(smem.hmass.ptr[0])), win_mass1)
                        win_cnt1 = fallback.select(I(smem.hcnt.ptr[0]), win_cnt1)
                        smem.st.ptr[0] = win_b1
                        smem.st.ptr[1] = _bi(mass_above1)
                        smem.st.ptr[2] = _bi(win_mass1)
                        smem.st.ptr[3] = win_cnt1
                    fx.gpu.barrier()

                    win_b1 = _uni(I(smem.st.ptr[0]))
                    mass_above1 = _uni(_bf(I(smem.st.ptr[1])))
                    win_mass1 = _uni(_bf(I(smem.st.ptr[2])))
                    win_cnt1 = _uni(I(smem.st.ptr[3]))

                    # Fast Exit #3: unique token in winning bin or already exact (sh1 == 0)
                    if (win_cnt1 <= I(1)) | (sh1 == I(0)):
                        u_cut = _uni(u_lo + _shl_i32(win_b1, sh1))
                        kept_mass = _uni(mass_above1 + win_mass1)
                        inv_kept = _uni((kept_mass > F(0.0)).select(F(1.0) / kept_mass, F(1.0)))
                        for q in range_constexpr(NQ):
                            base_col = q * 2048 + tx * 4
                            if base_col < L:
                                outv = []
                                for j in range_constexpr(4):
                                    pk = pr[q * 4 + j]
                                    keep = _bi(pk) >= u_cut
                                    outv.append(_bi(keep.select(pk * inv_kept, F(0.0))))
                                buffer_ops.buffer_store(Vec.from_elements(outv, I), outr, base_col)
                    else:
                        # ---- Phase 4: Pass 2 fine 128-bin histogram inside winning bin win_b1 ----
                        lo1 = _uni(u_lo + _shl_i32(win_b1, sh1))
                        width1 = _uni(_shl_i32(I(1), sh1))
                        hi1 = _uni((win_b1 == I(BINS - 1)).select(u_hi + I(1), lo1 + width1))
                        sh2 = _uni(_imax(sh1 - I(7), I(0)))

                        if tx < BINS:
                            smem.hmass.ptr[tx] = I(0)
                            smem.hcnt.ptr[tx] = I(0)
                        fx.gpu.barrier()

                        for k in range_constexpr(NQ * 4):
                            uk = _bi(pr[k])
                            if (uk >= lo1) & (uk < hi1):
                                b2 = _imin(_lshr_i32(uk - lo1, sh2), I(BINS - 1))
                                _lds_fadd(hmass_base + b2 * I(4), pr[k])
                                _lds_iadd(hcnt_base + b2 * I(4), I(1))
                        fx.gpu.barrier()

                        if tx < BINS:
                            buffer_ops.buffer_store(
                                Vec.from_elements([I(smem.hmass.ptr[tx]), I(smem.hcnt.ptr[tx])], I),
                                ws,
                                HIST2_AT + (sl * BINS + tx) * 2,
                                cache_modifier=SC1,
                            )
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        fx.gpu.barrier()
                        # Barrier #3
                        if is_t0:
                            _atomic_g(cnt_addr, _llvm.AtomicBinOp.add, 1)
                            seen = _atomic_g(cnt_addr, _llvm.AtomicBinOp.add, 0)
                            while seen < 3 * S:
                                seen = _atomic_g(cnt_addr, _llvm.AtomicBinOp.add, 0)
                        fx.gpu.barrier()

                        if tx < BINS:
                            msum = F(0.0)
                            csum = I(0)
                            for s2 in range_constexpr(S):
                                pv2 = Vec(
                                    buffer_ops.buffer_load(
                                        ws, HIST2_AT + (s2 * BINS + tx) * 2, vec_width=2, dtype=I, cache_modifier=SC1
                                    )
                                )
                                msum = msum + I(pv2[0]).bitcast(F)
                                csum = csum + I(pv2[1])
                            smem.hmass.ptr[tx] = _bi(msum)
                            smem.hcnt.ptr[tx] = csum
                        fx.gpu.barrier()

                        if is_t0:
                            cum = mass_above1
                            win_b2 = I(0)
                            kept_m = mass_above1 + win_mass1
                            found = I(0)
                            for bi in range_constexpr(BINS):
                                b = BINS - 1 - bi
                                bm = _bf(I(smem.hmass.ptr[b]))
                                nxt = cum + bm
                                hit = (found == I(0)) & (nxt >= p)
                                win_b2 = hit.select(I(b), win_b2)
                                kept_m = hit.select(nxt, kept_m)
                                found = hit.select(I(1), found)
                                cum = nxt
                            u_cut = lo1 + _shl_i32(win_b2, sh2)
                            smem.st.ptr[4] = u_cut
                            smem.st.ptr[5] = _bi((kept_m > F(0.0)).select(F(1.0) / kept_m, F(1.0)))
                        fx.gpu.barrier()

                        u_cut = _uni(I(smem.st.ptr[4]))
                        inv_kept = _uni(_bf(I(smem.st.ptr[5])))
                        for q in range_constexpr(NQ):
                            base_col = q * 2048 + tx * 4
                            if base_col < L:
                                outv = []
                                for j in range_constexpr(4):
                                    pk = pr[q * 4 + j]
                                    keep = _bi(pk) >= u_cut
                                    outv.append(_bi(keep.select(pk * inv_kept, F(0.0))))
                                buffer_ops.buffer_store(Vec.from_elements(outv, I), outr, base_col)

            # Reset row counters once all S workgroups finish
            if is_t0:
                t = _atomic_g(cnt_addr + 4, _llvm.AtomicBinOp.add, 1)
                if t == S - 1:
                    _atomic_g(cnt_addr, _llvm.AtomicBinOp.xchg, 0)
                    _atomic_g(cnt_addr + 4, _llvm.AtomicBinOp.xchg, 0)

    @flyc.jit
    def launch_fused_temp_top_p_softmax(
        arg_x: fx.Int64,
        i32_sx: fx.Int32,
        arg_out: fx.Int64,
        arg_temp: fx.Int64,
        arg_p: fx.Int64,
        arg_ws: fx.Int64,
        i32_n: fx.Int32,
        i32_stride: fx.Int32,
        i32_grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_x,
            i32_sx,
            arg_out,
            arg_temp,
            arg_p,
            arg_ws,
            i32_n,
            i32_stride,
            value_attrs={"rocdl.waves_per_eu": 4, "rocdl.flat_work_group_size": f"{NT},{NT}"},
        ).launch(grid=(fx.Int64(i32_grid), 1, 1), block=(NT, 1, 1), stream=stream)

    return launch_fused_temp_top_p_softmax
