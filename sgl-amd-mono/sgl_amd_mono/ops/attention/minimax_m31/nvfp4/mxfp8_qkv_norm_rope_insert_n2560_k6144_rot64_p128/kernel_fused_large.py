# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""1-launch, K-wave parallel fused QKV MXFP8 GEMM + Gemma RMSNorm + NeoX RoPE + NVFP4 row-major
(SGLang layout) KV/index-K insert for M = 289..1536 (N=2560 = 20 heads x 128, K=6144).

Each workgroup owns one exact head (tile_n = 128 = 8 x 16-col tiles) across RT * 16 rows with
KW K-waves (KW in {3, 4}, SW = 48 // KW = 16 or 12 K-steps/wave).
After the K-loop, K-waves park fp32 partial sums in LDS (owner-form: each wave w keeps its own
row-tile mi=w in registers and parks only non-owned row-tiles when owner_lds=True, cutting LDS
footprint and traffic by 25-33%), one workgroup barrier, then each wave w < RT reduces its 16 rows
across all 8 x 16-col tiles = all 128 dims of that head:
  - All 128 dims of each row live in 4 lanes q16=0..3 (same l16): RMSNorm and NVFP4 block-16 max
    each need only 2 shuffles (permlane16_swap + permlane32_swap).
  - NeoX RoPE partners (dim d and d+32, rot64) live in the SAME lane (ni 0<->2, 1<->3): 0 shuffles.
  - Under SGLang row-major KV layout, K, V, and index-K write directly with 0 halos, 0 octets,
    0 global slabs, and 0 atomics.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.common.warm_up import launcher
from sgl_amd_mono.ops.gemm.common.mxfp8_gemm_decode import (
    PRELOAD_HINTS,
    _mfma,
    _pack8,
    _pin_accumulators,
    _raw,
    _swap16,
    _swap32,
)
from sgl_amd_mono.ops.attention.minimax_m31.nvfp4.norm_rope_insert_d128_rot64_p128.kernel import (
    BLK,
    D,
    F448,
    F448N,
    RCP6,
    _bf16x4,
    _bits,
    _e2m1x2,
    _e4m3_byte,
    _e4m3_value,
    _f32,
    _gptr,
    _iq_fp8,
    _maxnum,
    _minnum,
    _pk_bf16,
    _rsq,
)

N, K = 2560, 6144
NQ, NKV, NIQ, ROT = 16, 1, 1, 64
HEADS = N // D  # 20
NI = 8  # 8 x 16 = 128 columns = 1 exact head
KSTEPS = K // 128  # 48
SCB = K // 256  # 24
SIDE = NKV * BLK * 72  # 9216 bytes per side (K or V) of one page


def _lds_ptr(addr):
    return _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(addr)))


def _reduce_sum_q16(x):
    """Sum fp32 scalar ``x`` across the 4 lanes q16=0..3 sharing l16 (2 instructions)."""
    a16, b16 = _swap16(_bits(x))
    s = a16.bitcast(fx.Float32) + b16.bitcast(fx.Float32)
    a32, b32 = _swap32(_bits(s))
    return a32.bitcast(fx.Float32) + b32.bitcast(fx.Float32)


def _reduce_max_q16(x):
    """Maxnum fp32 scalar ``x`` across the 4 lanes q16=0..3 sharing l16 (2 instructions)."""
    a16, b16 = _swap16(_bits(x))
    m = _maxnum(a16.bitcast(fx.Float32), b16.bitcast(fx.Float32))
    a32, b32 = _swap32(_bits(m))
    return _maxnum(a32.bitcast(fx.Float32), b32.bitcast(fx.Float32))


def _quant4_q16(xs, gs, inv_gs):
    """NVFP4 block-16 quantization of this lane's 4 fp32 values across q16=0..3 -> (packed i32 16-bit, scale byte)."""
    a = [fx.math.absf(x) for x in xs]
    m = _maxnum(_maxnum(a[0], a[1]), _maxnum(a[2], a[3]))
    m = _reduce_max_q16(m)
    sf = _minnum((m * _f32(RCP6)) * inv_gs, _f32(F448))
    byte = _e4m3_byte(sf)
    sv = _e4m3_value(byte)
    quant = (sv != 0.0).select(fx.Float32(1.0) / (gs * sv), fx.Float32(0.0))
    y = [x * quant for x in xs]
    return _e2m1x2(y[2], y[3], _e2m1x2(y[0], y[1], fx.Int32(0), 0), 1), byte


@launcher
def compile_qkv_fused_kw(
    rt: int = 4,
    kw: int = 4,
    wcm: int = 0,
    head_major: bool = False,
    q_nt: bool = False,
    owner_lds: bool = True,
    sched_bar: bool = False,
):
    """Compile 1-launch KW-wave fused QKV+Norm+RoPE+NVFP4-Insert (SGLang layout).

    Args:
        rt: 16-row tiles per workgroup (2..6 -> tile_m = 32..96).
        kw: K-waves per workgroup (3 or 4 -> SW = 16 or 12 K-steps/wave).
        wcm: weight buffer_load cache_modifier (0 = cached L2, 2 = non-temporal).
        head_major: True maps consecutive WGs to same head; False maps consecutive WGs to same M-block.
        q_nt: True uses non-temporal cache_modifier=2 on Q/index-Q stores to preserve L2 for W/A.
        owner_lds: True keeps each wave's own row-tile in registers (saves 25-33% LDS!).
        sched_bar: True adds sched_barrier(0) between W halves inside K-loop.
    """
    assert rt in (2, 3, 4, 5, 6) and kw in (3, 4) and wcm in (0, 1, 2)
    TILE_M = rt * 16
    SW = KSTEPS // kw
    assert SW % 2 == 0 and KSTEPS == SW * kw
    RP = (rt + 1) // 2
    hm_tag = "hm" if head_major else "mm"
    qcm = 2 if q_nt else 0
    # When owner_lds=True, for each row-tile mi (0..rt-1), only the (kw - 1) non-owner waves
    # park their partials for mi into LDS -> slot index = ((w if w < owner else w - 1) * rt + mi) * NI + ni
    lds_waves = (kw - 1) if owner_lds else kw
    assert lds_waves * rt * NI * 1024 <= 163840, f"LDS exceeds 160 KB: {lds_waves * rt * NI * 1024}"
    name = (
        f"mxfp8_qkv_fused_kw_sgl_tm{TILE_M}_rt{rt}_kw{kw}_wc{wcm}_{hm_tag}"
        f"_qnt{int(q_nt)}_own{int(owner_lds)}_sb{int(sched_bar)}"
    )

    @fx.struct
    class Shared:
        gacc: fx.Array[fx.Int32, lds_waves * rt * NI * 64 * 4, 16]

    @flyc.kernel(name=name, known_block_size=[64 * kw, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        a_scale_bytes: fx.Int32,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_as: fx.Int64,
        arg_a: fx.Int64,
        i32_cs_rows: fx.Int32,
        arg_pos: fx.Int64,
        arg_slot: fx.Int64,
        arg_islot: fx.Int64,
        arg_cs: fx.Int64,
        arg_qw: fx.Int64,
        arg_kw: fx.Int64,
        arg_iqw: fx.Int64,
        arg_ikw: fx.Int64,
        arg_q: fx.Int64,
        arg_iq: fx.Int64,
        arg_kv: fx.Int64,
        arg_idx: fx.Int64,
        arg_ks: fx.Int64,
        arg_vs: fx.Int64,
        i64_kv_st: fx.Int64,
        i64_idx_st: fx.Int64,
        i32_iq_st: fx.Int32,
        i32_eps: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        l16, q16 = lane % 16, lane // 16
        nmb = (i32_m + (TILE_M - 1)) // TILE_M
        if const_expr(head_major):
            head = fx.Int32(fx.rocdl.readfirstlane(T.i32, bx // nmb))
            mb = fx.Int32(fx.rocdl.readfirstlane(T.i32, bx % nmb))
        else:
            mb = fx.Int32(fx.rocdl.readfirstlane(T.i32, bx // HEADS))
            head = fx.Int32(fx.rocdl.readfirstlane(T.i32, bx % HEADS))

        tile_t16 = mb * rt
        tile_row0 = tile_t16 * 16
        lane_off = q16 * 256 + l16 * 16
        sc_lane = q16 * 16 + l16
        k_base = wave * (SW * 2048)
        sc_k = wave * (SW // 2 * 64)

        a_rows_pad = ((i32_m + 15) // 16) * 16
        a_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_a, num_records_bytes=fx.Int64(a_rows_pad) * K
        )
        w_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_w, num_records_bytes=N * K
        )
        as_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_as, num_records_bytes=a_scale_bytes
        )
        ws_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_ws, num_records_bytes=(N // 32) * SCB * 256
        )

        w_dw = [
            ((head * NI + ni) * (16 * K) + k_base + lane_off) // 4
            for ni in range_constexpr(NI)
        ]
        a_dw = [
            ((tile_t16 + mi) * (16 * K) + k_base + lane_off) // 4
            for mi in range_constexpr(rt)
        ]
        a_masks = [tile_row0 + mi * 16 + l16 < i32_m for mi in range_constexpr(rt)]
        ws_dw = [
            ((head * 4 + cp) * SCB) * 64 + sc_k + sc_lane
            for cp in range_constexpr(4)
        ]
        as_dw = [
            ((tile_t16 // 2 + rp) * SCB) * 64 + sc_k + sc_lane
            for rp in range_constexpr(RP)
        ]
        if const_expr(rt % 2 == 1):
            odd_mb = (mb & 1) != 0

        def load_a_tile(mi, s):
            return _pack8(
                buffer_ops.buffer_load(
                    a_rsrc, a_dw[mi], vec_width=4, dtype=fx.Int32,
                    soffset_bytes=s * 2048, mask=a_masks[mi],
                ),
                buffer_ops.buffer_load(
                    a_rsrc, a_dw[mi], vec_width=4, dtype=fx.Int32,
                    soffset_bytes=s * 2048 + 1024, mask=a_masks[mi],
                ),
            )

        def load_w_half(half_idx, s):
            base = half_idx * 4
            out = []
            for j in range_constexpr(4):
                dw = w_dw[base + j]
                out.append(
                    _pack8(
                        buffer_ops.buffer_load(
                            w_rsrc, dw, vec_width=4, dtype=fx.Int32,
                            soffset_bytes=s * 2048, cache_modifier=wcm,
                        ),
                        buffer_ops.buffer_load(
                            w_rsrc, dw, vec_width=4, dtype=fx.Int32,
                            soffset_bytes=s * 2048 + 1024, cache_modifier=wcm,
                        ),
                    )
                )
            return out

        def load_scales(s):
            sw = [
                fx.Int32(
                    buffer_ops.buffer_load(
                        ws_rsrc, ws_dw[cp], vec_width=1, dtype=fx.Int32,
                        soffset_bytes=(s // 2) * 256,
                    )
                )
                for cp in range_constexpr(4)
            ]
            raw = [
                fx.Int32(
                    buffer_ops.buffer_load(
                        as_rsrc, as_dw[rp], vec_width=1, dtype=fx.Int32,
                        soffset_bytes=(s // 2) * 256,
                    )
                )
                for rp in range_constexpr(RP)
            ]
            if const_expr(rt % 2 == 1):
                sa = []
                for rp in range_constexpr(RP):
                    nxt = raw[min(rp + 1, RP - 1)]
                    fixed = ((raw[rp] >> 8) & 0x00FF00FF) | ((nxt & 0x00FF00FF) << 8)
                    sa.append(odd_mb.select(fixed, raw[rp]))
            else:
                sa = raw
            return sw, sa

        acc = [None] * (rt * NI)
        a_cur = [load_a_tile(mi, 0) for mi in range_constexpr(rt)]
        w_cur0 = load_w_half(0, 0)
        w_cur1 = load_w_half(1, 0)
        sw_cur, sa_cur = load_scales(0)
        fx.rocdl.sched_barrier(0)

        for s in range_constexpr(SW):
            k2 = s % 2
            if const_expr(s + 1 < SW):
                a_nxt = [load_a_tile(mi, s + 1) for mi in range_constexpr(rt)]
                w_nxt0 = load_w_half(0, s + 1)
                if const_expr((s + 1) % 2 == 0):
                    sw_nxt, sa_nxt = load_scales(s + 1)
            for j in range_constexpr(4):
                ni = j
                for mi in range_constexpr(rt):
                    acc[mi * NI + ni] = _mfma(
                        w_cur0[j], a_cur[mi], acc[mi * NI + ni],
                        sw_cur[ni // 2], sa_cur[mi // 2], ni % 2, mi % 2, k2,
                    )
            if const_expr(sched_bar):
                fx.rocdl.sched_barrier(0)
            if const_expr(s + 1 < SW):
                w_nxt1 = load_w_half(1, s + 1)
            for j in range_constexpr(4):
                ni = 4 + j
                for mi in range_constexpr(rt):
                    acc[mi * NI + ni] = _mfma(
                        w_cur1[j], a_cur[mi], acc[mi * NI + ni],
                        sw_cur[ni // 2], sa_cur[mi // 2], ni % 2, mi % 2, k2,
                    )
            if const_expr(sched_bar):
                fx.rocdl.sched_barrier(0)
            if const_expr(s + 1 < SW):
                a_cur = a_nxt
                w_cur0 = w_nxt0
                w_cur1 = w_nxt1
                if const_expr((s + 1) % 2 == 0):
                    sw_cur, sa_cur = sw_nxt, sa_nxt

        # Pin AGPRs and park partials into LDS
        acc = _pin_accumulators(acc)
        park_base = fx.Int32(fx.ptrtoint(smem.gacc.ptr)) + lane * 16
        if const_expr(owner_lds):
            # Owner of row-tile mi is wave (mi % kw). Non-owner wave w stores into slot_w = w if w < owner else w - 1.
            for mi in range_constexpr(rt):
                owner = mi % kw
                if wave != owner:
                    slot_w = (wave < owner).select(wave, wave - 1)
                    for ni in range_constexpr(NI):
                        _llvm.StoreOp(
                            _raw(Vec(acc[mi * NI + ni]).bitcast(fx.Int32)),
                            _lds_ptr(park_base + ((slot_w * rt + mi) * NI + ni) * 1024),
                            alignment=16,
                        )
        else:
            for i in range_constexpr(rt * NI):
                _llvm.StoreOp(
                    _raw(Vec(acc[i]).bitcast(fx.Int32)),
                    _lds_ptr(park_base + (wave * (rt * NI) + i) * 1024),
                    alignment=16,
                )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()

        sl_r = buffer_ops.create_buffer_resource_from_addr(
            arg_slot, num_records_bytes=fx.Int64(i32_m) * 8
        )

        def load_reduced_head_const(mi_c):
            """Reduce kw K-wave partials for compile-time row-tile mi_c -> 8 x 4 bf16-rounded fp32."""
            owner = mi_c % kw
            es = []
            for ni in range_constexpr(NI):
                if const_expr(owner_lds):
                    p0 = Vec(acc[mi_c * NI + ni])
                    for sw_idx in range_constexpr(kw - 1):
                        pw = Vec(
                            _llvm.load(
                                T.vec(4, T.i32),
                                _lds_ptr(park_base + ((sw_idx * rt + mi_c) * NI + ni) * 1024),
                                alignment=16,
                            )
                        ).bitcast(fx.Float32)
                        p0 = p0 + pw
                else:
                    tile_idx = mi_c * NI + ni
                    p0 = Vec(
                        _llvm.load(T.vec(4, T.i32), _lds_ptr(park_base + tile_idx * 1024), alignment=16)
                    ).bitcast(fx.Float32)
                    for w in range_constexpr(1, kw):
                        pw = Vec(
                            _llvm.load(
                                T.vec(4, T.i32),
                                _lds_ptr(park_base + (w * (rt * NI) + tile_idx) * 1024),
                                alignment=16,
                            )
                        ).bitcast(fx.Float32)
                        p0 = p0 + pw
                b_lo = _pk_bf16(p0[0], p0[1])
                b_hi = _pk_bf16(p0[2], p0[3])
                es.append(_bf16x4(Vec.from_elements([b_lo, b_hi], fx.Int32)))
            return es

        if head == (NQ + 1):
            vs = fx.Float32(_gptr(arg_vs, T.f32, 4)[0])
            inv_vs = fx.Float32(1.0) / vs
            for mi_c in range_constexpr(rt):
                if wave == (mi_c % kw):
                    row = tile_row0 + mi_c * 16 + l16
                    live = row < i32_m
                    slot = fx.Int32(
                        buffer_ops.buffer_load(sl_r, row * 2, vec_width=1, dtype=fx.Int32, mask=live)
                    )
                    go = live & (slot > 0)
                    wslot = go.select(slot, fx.Int32(0))
                    tp_ = wslot & (BLK - 1)
                    v_side = arg_kv + fx.Int64(wslot >> 7) * i64_kv_st + fx.Int64(SIDE)
                    es = load_reduced_head_const(mi_c)
                    for ni in range_constexpr(NI):
                        nib, sf = _quant4_q16(es[ni], vs, inv_vs)
                        d_ptr = _gptr(v_side + fx.Int64(tp_ * 64 + ni * 8 + q16 * 2), T.i16, 2)
                        s_ptr = _gptr(v_side + fx.Int64(BLK * 64 + tp_ * 8 + ni), T.i8, 1)
                        if go:
                            d_ptr[0] = nib.to(fx.Int16)
                            if q16 == 0:
                                s_ptr[0] = sf.to(fx.Int8)
        else:
            is_q = head < NQ
            is_k = head == NQ
            is_iq = head == (NQ + 2)
            is_ik = head == (NQ + 3)
            w_addr = is_q.select(
                arg_qw, is_k.select(arg_kw, is_iq.select(arg_iqw, arg_ikw))
            )
            wr = buffer_ops.create_buffer_resource_from_addr(w_addr, num_records_bytes=D * 2)
            nw_vec = [
                _bf16x4(Vec(buffer_ops.buffer_load(wr, ni * 8 + q16 * 2, vec_width=2, dtype=fx.Int32)))
                for ni in range_constexpr(NI)
            ]
            pos_r = buffer_ops.create_buffer_resource_from_addr(
                arg_pos, num_records_bytes=fx.Int64(i32_m) * 8
            )
            cs_r = buffer_ops.create_buffer_resource_from_addr(
                arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (ROT * 2)
            )
            isl_r = buffer_ops.create_buffer_resource_from_addr(
                arg_islot, num_records_bytes=fx.Int64(i32_m) * 8
            )
            eps = i32_eps.bitcast(fx.Float32)
            q_r = buffer_ops.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=fx.Int64(i32_m) * (NQ * D * 2)
            )
            iq_r = buffer_ops.create_buffer_resource_from_addr(
                arg_iq, num_records_bytes=fx.Int64(i32_m) * fx.Int64(i32_iq_st)
            )
            ks = fx.Float32(_gptr(arg_ks, T.f32, 4)[0])
            gs = is_k.select(ks, fx.Float32(1.0))
            inv_gs = fx.Float32(1.0) / gs

            for mi_c in range_constexpr(rt):
                if wave == (mi_c % kw):
                    row = tile_row0 + mi_c * 16 + l16
                    live = row < i32_m
                    pos = fx.Int32(
                        buffer_ops.buffer_load(pos_r, row * 2, vec_width=1, dtype=fx.Int32, mask=live)
                    )
                    cs_off0 = pos * (ROT // 2) + q16 * 2
                    cos0 = _bf16x4(Vec(buffer_ops.buffer_load(cs_r, cs_off0, vec_width=2, dtype=fx.Int32, mask=live)))
                    sin0 = _bf16x4(Vec(buffer_ops.buffer_load(cs_r, cs_off0 + 16, vec_width=2, dtype=fx.Int32, mask=live)))
                    cos1 = _bf16x4(Vec(buffer_ops.buffer_load(cs_r, cs_off0 + 8, vec_width=2, dtype=fx.Int32, mask=live)))
                    sin1 = _bf16x4(Vec(buffer_ops.buffer_load(cs_r, cs_off0 + 24, vec_width=2, dtype=fx.Int32, mask=live)))

                    es = load_reduced_head_const(mi_c)
                    ss = fx.Float32(0.0)
                    for ni in range_constexpr(NI):
                        e = es[ni]
                        ss = ss + ((e[0] * e[0] + e[1] * e[1]) + (e[2] * e[2] + e[3] * e[3]))
                    ss = _reduce_sum_q16(ss)
                    r_inv = _rsq(fx.math.fma(ss, fx.Float32(0.0078125), eps))

                    nrm = [
                        [(es[ni][c] * r_inv) * (fx.Float32(1.0) + nw_vec[ni][c]) for c in range_constexpr(4)]
                        for ni in range_constexpr(NI)
                    ]
                    out0 = [fx.math.fma(nrm[0][c], cos0[c], -(nrm[2][c] * sin0[c])) for c in range_constexpr(4)]
                    out1 = [fx.math.fma(nrm[1][c], cos1[c], -(nrm[3][c] * sin1[c])) for c in range_constexpr(4)]
                    out2 = [fx.math.fma(nrm[2][c], cos0[c], nrm[0][c] * sin0[c]) for c in range_constexpr(4)]
                    out3 = [fx.math.fma(nrm[3][c], cos1[c], nrm[1][c] * sin1[c]) for c in range_constexpr(4)]
                    outs = [out0, out1, out2, out3, nrm[4], nrm[5], nrm[6], nrm[7]]
                    qvs = [
                        Vec.from_elements([_pk_bf16(outs[ni][0], outs[ni][1]), _pk_bf16(outs[ni][2], outs[ni][3])], fx.Int32)
                        for ni in range_constexpr(NI)
                    ]

                    if is_q:
                        q_row_base = row * (NQ * D // 2) + head * (D // 2) + q16 * 2
                        for ni in range_constexpr(NI):
                            buffer_ops.buffer_store(qvs[ni], q_r, q_row_base + ni * 8, mask=live, cache_modifier=qcm)
                    if is_iq:
                        iq_row_base = row * i32_iq_st + q16 * 4
                        for ni in range_constexpr(NI):
                            f = [_minnum(_maxnum(x, _f32(F448N)), _f32(F448)) for x in _bf16x4(qvs[ni])]
                            word = _iq_fp8(f[2], f[3], _iq_fp8(f[0], f[1], fx.Int32(0), False), True)
                            buffer_ops.buffer_store(word, iq_r, iq_row_base + ni * 16, mask=live, offset_is_bytes=True, cache_modifier=qcm)
                    if is_k | is_ik:
                        kslot = fx.Int32(
                            buffer_ops.buffer_load(sl_r, row * 2, vec_width=1, dtype=fx.Int32, mask=live & is_k)
                        )
                        islot = fx.Int32(
                            buffer_ops.buffer_load(isl_r, row * 2, vec_width=1, dtype=fx.Int32, mask=live & is_ik)
                        )
                        slot = is_k.select(kslot, islot)
                        min_slot = is_k.select(fx.Int32(1), fx.Int32(0))
                        go = live & (slot >= min_slot)
                        wslot = go.select(slot, fx.Int32(0))
                        tp_ = wslot & (BLK - 1)
                        page = is_k.select(
                            arg_kv + fx.Int64(wslot >> 7) * i64_kv_st,
                            arg_idx + fx.Int64(wslot >> 7) * i64_idx_st,
                        )
                        for ni in range_constexpr(NI):
                            nib, sf = _quant4_q16(_bf16x4(qvs[ni]), gs, inv_gs)
                            d_ptr = _gptr(page + fx.Int64(tp_ * 64 + ni * 8 + q16 * 2), T.i16, 2)
                            s_ptr = _gptr(page + fx.Int64(BLK * 64 + tp_ * 8 + ni), T.i8, 1)
                            if go:
                                d_ptr[0] = nib.to(fx.Int16)
                                if q16 == 0:
                                    s_ptr[0] = sf.to(fx.Int8)

    @flyc.jit
    def launch_qkv_fused_kw(
        arg_a: fx.Int64,
        arg_w: fx.Int64,
        arg_as: fx.Int64,
        arg_ws: fx.Int64,
        arg_q: fx.Int64,
        arg_iq: fx.Int64,
        arg_qw: fx.Int64,
        arg_kw: fx.Int64,
        arg_iqw: fx.Int64,
        arg_ikw: fx.Int64,
        arg_cs: fx.Int64,
        arg_pos: fx.Int64,
        arg_slot: fx.Int64,
        arg_islot: fx.Int64,
        arg_kv: fx.Int64,
        arg_idx: fx.Int64,
        arg_ks: fx.Int64,
        arg_vs: fx.Int64,
        i32_m: fx.Int32,
        a_scale_bytes: fx.Int32,
        i32_iq_st: fx.Int32,
        i64_kv_st: fx.Int64,
        i64_idx_st: fx.Int64,
        i32_cs_rows: fx.Int32,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        nmb = (i32_m + (TILE_M - 1)) // TILE_M
        kernel(
            i32_m, a_scale_bytes, arg_w, arg_ws, arg_as, arg_a,
            i32_cs_rows, arg_pos, arg_slot, arg_islot, arg_cs,
            arg_qw, arg_kw, arg_iqw, arg_ikw, arg_q, arg_iq,
            arg_kv, arg_idx, arg_ks, arg_vs,
            i64_kv_st, i64_idx_st, i32_iq_st, i32_eps,
        ).launch(
            grid=(fx.Int64(nmb * HEADS), 1, 1),
            block=(64 * kw, 1, 1),
            stream=stream,
        )

    launch_qkv_fused_kw.kernel_name = name
    launch_qkv_fused_kw.compile_hints = PRELOAD_HINTS
    return launch_qkv_fused_kw
