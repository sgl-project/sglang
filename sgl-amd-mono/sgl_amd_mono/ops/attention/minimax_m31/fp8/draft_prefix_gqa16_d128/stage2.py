# SPDX-License-Identifier: Apache-2.0
"""FlyDSL Kernel #9: Zero-spill Stage 2 Combine + Draft-Draft Attention for MiniMax-M3.1 DSpark.

Replaces Triton ``_verify_window_combine_stage2`` (which spills 128 KiB of VGPRs at BS>=32 and
hardcodes BLOCK_SPLITS=32) with a clean zero-spill FlyDSL wave64 kernel supporting arbitrary
``num_splits`` (1..128) and adaptive ``rows_per_wg`` (1, 2, 4, 8).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .gfx950 import (
    LOG2E,
    PRELOAD_HINTS,
    _as_f32,
    _bf16x2_e4m3,
    _bits,
    _exp2,
    _global_f32_ptr,
    _global_i32_ptr,
    _global_i64_ptr,
    _global_load_v4_i32,
    _maxf_nn,
    _permlane_swap,
    _pk_bf16,
    _tree_reduce,
)

HWREG_MODE_FP16_OVFL = 1 | (23 << 6)


def _set_fp16_ovfl():
    _llvm.call_intrinsic(
        None,
        "llvm.amdgcn.s.setreg",
        [fx.Int32(HWREG_MODE_FP16_OVFL).ir_value(), fx.Int32(1).ir_value()],
        [],
        [],
    )


def _minf_nn(a, b):
    nnan = _ir.Attribute.parse("#arith.fastmath<nnan>")
    return fx.Float32(
        _arith.MinNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=nnan).result
    )


def _cvt_pk_fp8(old, a, b, hi: bool):
    v2i16 = _ir.VectorType.get([2], _ir.IntegerType.get_signless(16))
    res = _llvm.call_intrinsic(
        v2i16,
        "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [
            _llvm.bitcast(v2i16, fx.as_ir_value(old)),
            fx.as_ir_value(a),
            fx.as_ir_value(b),
            fx.as_ir_value(fx.Float32(1.0)),
            fx.Boolean(hi).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(_llvm.bitcast(T.i32, res))


def _bf16_dw_to_f32x2(dw):
    w = fx.Int32(dw)
    return (w << 16).bitcast(fx.Float32), (w & -65536).bitcast(fx.Float32)


def _bf16_v2_to_f32x4(v2):
    a0, a1 = _bf16_dw_to_f32x2(v2[0])
    a2, a3 = _bf16_dw_to_f32x2(v2[1])
    return [a0, a1, a2, a3]


def _live_fp8_roundtrip4(vals):
    """Exact match to Triton: clamp(x, -448, 448).to(float8_e4m3fn).to(float32)."""
    lo_b = fx.Float32(-448.0)
    hi_b = fx.Float32(448.0)
    c = [_minf_nn(_maxf_nn(vals[i], lo_b), hi_b) for i in range_constexpr(4)]
    w = _cvt_pk_fp8(_cvt_pk_fp8(fx.Int32(0), c[0], c[1], False), c[2], c[3], True)
    b0 = _bf16x2_e4m3(w, False)
    b1 = _bf16x2_e4m3(w, True)
    f0, f1 = _bf16_dw_to_f32x2(b0)
    f2, f3 = _bf16_dw_to_f32x2(b1)
    return [f0, f1, f2, f3]


def _bf16_roundtrip_f32(x):
    dw = _pk_bf16(x, x)
    return (dw << 16).bitcast(fx.Float32)


def _dpp_f(v, ctrl):
    r = _rocdl_ops.update_dpp(
        T.i32, _llvm.mlir_undef(T.i32), fx.as_ir_value(_bits(v)), ctrl, 0xF, 0xF, True
    )
    return fx.Int32(r).bitcast(fx.Float32)


def _half32_sum_bcast(val, lane):
    """Sum ``val`` across lanes 0..31 and independently across lanes 32..63."""
    acc = fx.Float32(val)
    for sh in (8, 4, 2, 1):
        acc = acc + _dpp_f(acc, 0x110 + sh)
    a, b = _permlane_swap(_rocdl.permlane16_swap, _bits(acc), _bits(acc))
    s16 = _bits(_as_f32(a) + _as_f32(b))
    s0 = fx.Int32(fx.rocdl.readlane(T.i32, s16, 15))
    s1 = fx.Int32(fx.rocdl.readlane(T.i32, s16, 47))
    return _as_f32((lane < 32).select(s0, s1))


def _global_load_v2_i32(addr_i64):
    ty = Vec.make_type(2, fx.Int32)
    ptr_ty = fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=8)
    p = fx.inttoptr(ptr_ty, fx.Int64(addr_i64))
    return Vec(_llvm.LoadOp(ty, p.llvm_ptr, alignment=8).result)


def _global_store_v2_i32(addr_i64, vec2_i32):
    ptr_ty = fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=8)
    p = fx.inttoptr(ptr_ty, fx.Int64(addr_i64))
    _llvm.StoreOp(fx.as_ir_value(vec2_i32), p.llvm_ptr, alignment=8)


def _merge_two_halves(m, l_acc, acc):
    neg_inf = fx.Float32(float("-inf"))
    f_log2e = fx.Float32(LOG2E)
    m_a, m_b = _permlane_swap(_rocdl.permlane32_swap, _bits(m), _bits(m))
    l_a, l_b = _permlane_swap(_rocdl.permlane32_swap, _bits(l_acc), _bits(l_acc))
    m0, m1 = _as_f32(m_a), _as_f32(m_b)
    l0, l1 = _as_f32(l_a), _as_f32(l_b)
    nm = _maxf_nn(m0, m1)
    nm_s = (nm == neg_inf).select(fx.Float32(0.0), nm)
    wa = _exp2((m0 - nm_s) * f_log2e)
    wb = _exp2((m1 - nm_s) * f_log2e)
    acc_m = []
    for i in range_constexpr(4):
        oa, ob = _permlane_swap(_rocdl.permlane32_swap, _bits(acc[i]), _bits(acc[i]))
        acc_m.append(_as_f32(oa) * wa + _as_f32(ob) * wb)
    return nm, l0 * wa + l1 * wb, acc_m


def _combine_draft_and_store(
    row_idx,
    cur_head,
    cur_q_start,
    l_ext,
    lane32,
    lane,
    m_pref,
    l_pref,
    acc_pref,
    arg_q,
    arg_ke,
    arg_ve,
    arg_o_out,
    i32_stride_qbs_b,
    i32_stride_qh_b,
    i32_stride_kebs_b,
    i32_stride_vebs_b,
    i32_stride_oobs_b,
    i32_stride_ooh_b,
    f32_sm_scale,
    live_fp8: bool,
):
    """Low-VGPR streaming draft-draft attention + prefix/draft merge + BF16 store."""
    neg_inf = fx.Float32(float("-inf"))
    f_log2e = fx.Float32(LOG2E)
    d_off_b = fx.Int64(lane32 * 8)

    has_pref = l_pref > fx.Float32(0.0)
    o_pref = [has_pref.select(acc_pref[i] / l_pref, fx.Float32(0.0)) for i in range_constexpr(4)]
    lse_pref = has_pref.select(m_pref + fx.Float32(fx.math.log(l_pref)), neg_inf)

    q_addr = (
        arg_q
        + fx.Int64(cur_q_start + row_idx) * fx.Int64(i32_stride_qbs_b)
        + fx.Int64(cur_head) * fx.Int64(i32_stride_qh_b)
        + d_off_b
    )
    qf = _bf16_v2_to_f32x4(_global_load_v2_i32(q_addr))

    # Pass 1: stream ke[j] to compute qk[0..7] (saves 32 VGPRs vs caching ve_list!)
    qk = []
    for j in range_constexpr(8):
        j_ok = fx.Int32(j) < l_ext
        safe_j = j_ok.select(fx.Int32(j), fx.Int32(0))
        ke_addr = arg_ke + fx.Int64(cur_q_start + safe_j) * fx.Int64(i32_stride_kebs_b) + d_off_b
        kf = _bf16_v2_to_f32x4(_global_load_v2_i32(ke_addr))
        if const_expr(live_fp8):
            kf = _live_fp8_roundtrip4(kf)
        part_dot = (qf[0] * kf[0] + qf[1] * kf[1]) + (qf[2] * kf[2] + qf[3] * kf[3])
        dot = _half32_sum_bcast(part_dot, lane) * f32_sm_scale
        qk.append(j_ok.select(dot, neg_inf))

    m_d = _tree_reduce(qk, _maxf_nn)
    pd_f32 = [_exp2((qk[j] - m_d) * f_log2e) for j in range_constexpr(8)]
    denom_d = (
        ((pd_f32[0] + pd_f32[1]) + (pd_f32[2] + pd_f32[3]))
        + ((pd_f32[4] + pd_f32[5]) + (pd_f32[6] + pd_f32[7]))
    )
    if const_expr(live_fp8):
        pd = [_bf16_roundtrip_f32(pd_f32[j]) for j in range_constexpr(8)]
    else:
        pd = pd_f32

    # Pass 2: stream ve[j] into 4 FP32 accumulators (only 4 VGPRs live!)
    sd = [fx.Float32(0.0) for _ in range_constexpr(4)]
    for j in range_constexpr(8):
        j_ok = fx.Int32(j) < l_ext
        safe_j = j_ok.select(fx.Int32(j), fx.Int32(0))
        ve_addr = arg_ve + fx.Int64(cur_q_start + safe_j) * fx.Int64(i32_stride_vebs_b) + d_off_b
        vf = _bf16_v2_to_f32x4(_global_load_v2_i32(ve_addr))
        if const_expr(live_fp8):
            vf = _live_fp8_roundtrip4(vf)
        sd = [fx.Float32(fx.math.fma(pd[j], vf[i], sd[i])) for i in range_constexpr(4)]

    inv_dd = fx.Float32(1.0) / denom_d
    o_draft = [sd[i] * inv_dd for i in range_constexpr(4)]
    lse_draft = m_d + fx.Float32(fx.math.log(denom_d))

    mm = _maxf_nn(lse_pref, lse_draft)
    wp = _exp2((lse_pref - mm) * f_log2e)
    wd = _exp2((lse_draft - mm) * f_log2e)
    inv_w = fx.Float32(1.0) / (wp + wd)
    out_f = [(o_pref[i] * wp + o_draft[i] * wd) * inv_w for i in range_constexpr(4)]

    out_pk = Vec.from_elements(
        [_pk_bf16(out_f[0], out_f[1]), _pk_bf16(out_f[2], out_f[3])], fx.Int32
    )
    o_addr = (
        arg_o_out
        + fx.Int64(cur_q_start + row_idx) * fx.Int64(i32_stride_oobs_b)
        + fx.Int64(cur_head) * fx.Int64(i32_stride_ooh_b)
        + d_off_b
    )
    _global_store_v2_i32(o_addr, out_pk)


@functools.cache
def compile_stage2_combine(
    rows_per_wg: int, waves_per_eu: int, live_fp8: bool, balanced_active: bool = False
):
    """Zero-spill FlyDSL Stage 2 Combine for arbitrary ``num_splits`` and ``rows_per_wg`` in (1, 2, 4, 8)."""
    assert rows_per_wg in (1, 2, 4, 8), f"unsupported rows_per_wg={rows_per_wg}"
    NW = 4
    WAVES_PER_ROW = NW // rows_per_wg if rows_per_wg < NW else 1
    ROWS_PER_WAVE = rows_per_wg // NW if rows_per_wg >= NW else 1
    name = (
        f"neon_dspark_s2_r{rows_per_wg}_fp8{int(live_fp8)}"
        f"_bal{int(balanced_active)}_wpe{waves_per_eu}"
    )

    @fx.struct
    class Shared:
        wbuf: fx.Array[fx.Int32, 4 * 130, 16]  # 2 KiB wave-merge scratch (only used if WAVES_PER_ROW > 1)

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        arg_att_out: fx.Int64,
        arg_att_lse: fx.Int64,
        arg_q: fx.Int64,
        arg_ke: fx.Int64,
        arg_ve: fx.Int64,
        arg_o_out: fx.Int64,
        arg_qo_indptr: fx.Int64,
        arg_kv_indptr: fx.Int64,
        i32_num_splits: fx.Int32,
        i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32,
        i32_stride_os: fx.Int32,
        i32_stride_ol: fx.Int32,
        i32_stride_lb: fx.Int32,
        i32_stride_lh: fx.Int32,
        i32_stride_ls: fx.Int32,
        i32_stride_qbs_b: fx.Int32,
        i32_stride_qh_b: fx.Int32,
        i32_stride_kebs_b: fx.Int32,
        i32_stride_vebs_b: fx.Int32,
        i32_stride_oobs_b: fx.Int32,
        i32_stride_ooh_b: fx.Int32,
        f32_sm_scale: fx.Float32,
    ):
        _set_fp16_ovfl()
        tx = fx.thread_idx.x
        cur_batch = fx.block_idx.x
        cur_head = fx.block_idx.y
        row_grp = fx.block_idx.z
        r_start = row_grp * fx.Int32(rows_per_wg)
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        half = lane // 32
        lane32 = lane % 32

        qo_p = _global_i64_ptr(arg_qo_indptr)
        kv_p = _global_i32_ptr(arg_kv_indptr)
        cur_q_start = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(qo_p[cur_batch])))
        cur_q_end = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(qo_p[cur_batch + 1])))
        l_ext = cur_q_end - cur_q_start

        if r_start < l_ext:
            seq_len = fx.Int32(
                fx.rocdl.readfirstlane(
                    T.i32, fx.Int32(kv_p[cur_batch + 1]) - fx.Int32(kv_p[cur_batch])
                )
            )
            if const_expr(balanced_active):
                s_div = (seq_len + 31) // 32
                act = (s_div < i32_num_splits).select(s_div, i32_num_splits)
                active = (seq_len > 0).select((act > 1).select(act, fx.Int32(1)), fx.Int32(0))
            else:
                s_div = seq_len // 32
                act = (s_div < i32_num_splits).select(s_div, i32_num_splits)
                active = (act > 1).select(act, fx.Int32(1))

            neg_inf = fx.Float32(float("-inf"))
            f_log2e = fx.Float32(LOG2E)
            lse_bh = arg_att_lse + fx.Int64(cur_batch * i32_stride_lb + cur_head * i32_stride_lh) * fx.Int64(4)
            out_bh = arg_att_out + fx.Int64(cur_batch * i32_stride_ob + cur_head * i32_stride_oh) * fx.Int64(4)

            def reduce_splits(row_i, s_init, s_step):
                st_init = [
                    fx.as_ir_value(neg_inf),
                    fx.as_ir_value(fx.Float32(0.0)),
                    fx.as_ir_value(fx.Float32(0.0)),
                    fx.as_ir_value(fx.Float32(0.0)),
                    fx.as_ir_value(fx.Float32(0.0)),
                    fx.as_ir_value(fx.Float32(0.0)),
                ]
                res = st_init
                for s_idx, st_ in range(  # type: ignore[call-overload]
                    fx.Index(s_init), fx.Index(active), fx.Index(s_step), init=st_init
                ):
                    s = fx.Int32(s_idx)
                    m_c = fx.Float32(st_[0])
                    l_c = fx.Float32(st_[1])
                    a0, a1, a2, a3 = fx.Float32(st_[2]), fx.Float32(st_[3]), fx.Float32(st_[4]), fx.Float32(st_[5])
                    lse_addr = lse_bh + fx.Int64(s * i32_stride_ls + row_i) * fx.Int64(4)
                    lse_s = fx.Float32(_global_f32_ptr(lse_addr)[0])
                    out_addr = out_bh + fx.Int64(s * i32_stride_os + row_i * i32_stride_ol + lane32 * 4) * fx.Int64(4)
                    ov = _global_load_v4_i32(out_addr)
                    nm = _maxf_nn(m_c, lse_s)
                    nm_s = (nm == neg_inf).select(fx.Float32(0.0), nm)
                    wa = _exp2((m_c - nm_s) * f_log2e)
                    wb = _exp2((lse_s - nm_s) * f_log2e)
                    a0 = a0 * wa + _as_f32(ov[0]) * wb
                    a1 = a1 * wa + _as_f32(ov[1]) * wb
                    a2 = a2 * wa + _as_f32(ov[2]) * wb
                    a3 = a3 * wa + _as_f32(ov[3]) * wb
                    l_c = l_c * wa + wb
                    res = yield [
                        fx.as_ir_value(nm),
                        fx.as_ir_value(l_c),
                        fx.as_ir_value(a0),
                        fx.as_ir_value(a1),
                        fx.as_ir_value(a2),
                        fx.as_ir_value(a3),
                    ]
                return _merge_two_halves(
                    fx.Float32(res[0]),
                    fx.Float32(res[1]),
                    [fx.Float32(res[2]), fx.Float32(res[3]), fx.Float32(res[4]), fx.Float32(res[5])],
                )

            if const_expr(WAVES_PER_ROW > 1):
                smem = fx.SharedAllocator().allocate(Shared).peek()
                row_local = w // fx.Int32(WAVES_PER_ROW)
                w_sub = w % fx.Int32(WAVES_PER_ROW)
                row_i = r_start + row_local
                if row_i < l_ext:
                    m_w, l_w, acc_w = reduce_splits(row_i, w_sub * 2 + half, fx.Int32(WAVES_PER_ROW * 2))
                    if half == 0:
                        w_off = w * 130
                        if lane32 == 0:
                            smem.wbuf.ptr[w_off] = _bits(m_w)
                            smem.wbuf.ptr[w_off + 1] = _bits(l_w)
                        for i in range_constexpr(4):
                            smem.wbuf.ptr[w_off + 2 + lane32 * 4 + i] = _bits(acc_w[i])
                fx.gpu.barrier()
                if (w_sub == 0) & (half == 0) & (row_i < l_ext):
                    base_w = row_local * fx.Int32(WAVES_PER_ROW)
                    m_f = _as_f32(smem.wbuf.ptr[base_w * 130])
                    l_f = _as_f32(smem.wbuf.ptr[base_w * 130 + 1])
                    acc_f = [_as_f32(smem.wbuf.ptr[base_w * 130 + 2 + lane32 * 4 + i]) for i in range_constexpr(4)]
                    for k in range_constexpr(1, WAVES_PER_ROW):
                        kw = (base_w + k) * 130
                        mk = _as_f32(smem.wbuf.ptr[kw])
                        lk = _as_f32(smem.wbuf.ptr[kw + 1])
                        nm = _maxf_nn(m_f, mk)
                        nm_s = (nm == neg_inf).select(fx.Float32(0.0), nm)
                        wa = _exp2((m_f - nm_s) * f_log2e)
                        wb = _exp2((mk - nm_s) * f_log2e)
                        acc_f = [
                            acc_f[i] * wa + _as_f32(smem.wbuf.ptr[kw + 2 + lane32 * 4 + i]) * wb
                            for i in range_constexpr(4)
                        ]
                        l_f = l_f * wa + lk * wb
                        m_f = nm
                    _combine_draft_and_store(
                        row_i, cur_head, cur_q_start, l_ext, lane32, lane,
                        m_f, l_f, acc_f,
                        arg_q, arg_ke, arg_ve, arg_o_out,
                        i32_stride_qbs_b, i32_stride_qh_b, i32_stride_kebs_b, i32_stride_vebs_b,
                        i32_stride_oobs_b, i32_stride_ooh_b, f32_sm_scale, live_fp8,
                    )
            else:
                for rr in range_constexpr(ROWS_PER_WAVE):
                    row_i = r_start + w * fx.Int32(ROWS_PER_WAVE) + fx.Int32(rr)
                    if row_i < l_ext:
                        m_f, l_f, acc_f = reduce_splits(row_i, half, fx.Int32(2))
                        if half == 0:
                            _combine_draft_and_store(
                                row_i, cur_head, cur_q_start, l_ext, lane32, lane,
                                m_f, l_f, acc_f,
                                arg_q, arg_ke, arg_ve, arg_o_out,
                                i32_stride_qbs_b, i32_stride_qh_b, i32_stride_kebs_b, i32_stride_vebs_b,
                                i32_stride_oobs_b, i32_stride_ooh_b, f32_sm_scale, live_fp8,
                            )

    @flyc.jit
    def launch(
        arg_att_out: fx.Int64,
        arg_att_lse: fx.Int64,
        arg_q: fx.Int64,
        arg_ke: fx.Int64,
        arg_ve: fx.Int64,
        arg_o_out: fx.Int64,
        arg_qo_indptr: fx.Int64,
        arg_kv_indptr: fx.Int64,
        i32_num_splits: fx.Int32,
        i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32,
        i32_stride_os: fx.Int32,
        i32_stride_ol: fx.Int32,
        i32_stride_lb: fx.Int32,
        i32_stride_lh: fx.Int32,
        i32_stride_ls: fx.Int32,
        i32_stride_qbs_b: fx.Int32,
        i32_stride_qh_b: fx.Int32,
        i32_stride_kebs_b: fx.Int32,
        i32_stride_vebs_b: fx.Int32,
        i32_stride_oobs_b: fx.Int32,
        i32_stride_ooh_b: fx.Int32,
        f32_sm_scale: fx.Float32,
        i32_bs: fx.Int32,
        i32_n_row_grps: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_att_out, arg_att_lse, arg_q, arg_ke, arg_ve, arg_o_out,
            arg_qo_indptr, arg_kv_indptr, i32_num_splits,
            i32_stride_ob, i32_stride_oh, i32_stride_os, i32_stride_ol,
            i32_stride_lb, i32_stride_lh, i32_stride_ls,
            i32_stride_qbs_b, i32_stride_qh_b, i32_stride_kebs_b, i32_stride_vebs_b,
            i32_stride_oobs_b, i32_stride_ooh_b, f32_sm_scale,
        ).launch(
            grid=(i32_bs, 16, i32_n_row_grps),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch.kernel_name = name
    launch.compile_hints = {**PRELOAD_HINTS, "waves_per_eu": waves_per_eu}
    return launch
