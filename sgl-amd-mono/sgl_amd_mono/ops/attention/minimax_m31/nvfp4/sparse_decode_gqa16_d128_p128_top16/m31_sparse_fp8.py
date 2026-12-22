# SPDX-License-Identifier: Apache-2.0
"""V26 Pure FlyDSL FP8-MFMA NVFP4 Sparse Attention Decode for SGLang 18,432 B Single-Slab Layout (gfx950).

Two complementary kernels sharing SGLang's contiguous 18,432 B row-major NVFP4 KV slab
(K_pay +0, K_sc +8192, V_pay +9216, V_sc +17408; zero octet-V pre-transpose perms, zero K-scale swizzle):

1. `compile_sglang_fp8_sparse_decode(splits, xcds, quant, tail, prefetch)`:
   - Per-row FP8 MFMA (`v_mfma_scale_f32_16x16x128_f8f6f4` for QK^T, `v_mfma_f32_16x16x32_fp8_fp8` for PV).
   - Supports split-K (`splits in (1, 2, 4, 8)`), tail-split grids (`tail=True`, XCD=8) to eliminate
     partial CU-wave cliffs at BS=48/80, and low-BS split saturation (BS=1..16).
   - Directly serves both BF16 output and fused MXFP8 O-proj quantization (tiled & untiled).

2. `compile_sglang_fp8_sparse_quad(quant)`:
   - 4-rows-per-WG (`TOK_PER_WG=4`) page-union FP8 MFMA kernel for high batch sizes (`M >= 512`),
     dequantizing each shared speculative page ONCE across 4 consecutive draft tokens.
"""
import functools
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.common.warm_up import launcher
from sgl_amd_mono.ops.gemm.common import gemm as mx_gemm
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.common.launch import _run_compiled

from .device import initialize_xcd_topology, nvfp4_e4m3_lut
from .fp8.kernel import P_SCALE, REF_SPAN, _k_fp8x8, _mfma128, _mfma_fp8, _pack_fp8x8, _q_fp8x8
from .kernel import (
    AGENT_SCOPE, BLK, D, HG, KPW, NDT, NKS, NW, PART_F, PRELOAD_HINTS,
    _as_f32, _bits, _exp2, _global_atomic_add, _global_i32_ptr, _maxf_nn,
    _mxfp8_group, _perm, _pk_bf16, _pk_fp8, _xlane4,
)
from .m31_sparse_frozen import (
    _K_SC_OFF, _LOG2E, _SLAB_BYTES, _V_PAY_OFF, _V_SC_OFF,
    _buf_load_off, _global_i64_i32_load, _quad_lane,
    can_use_neon_sparse_decode, is_contiguous_slab,
)

MAX_SPLITS = 8
MAX_SPLIT_ROWS = 1024
MAX_TAIL_SPLITS = 4
TOK_PER_WG = 4
TOPK_QUAD = 16
RAW = 20  # K data (8), K scales (2), V data (8), V scales (2)


def _join4(vs):
    words = []
    for i in range_constexpr(4):
        v = Vec.from_elements([vs[i]], fx.Int64).bitcast(fx.Int32)
        words += [v[j] for j in range_constexpr(2)]
    return Vec.from_elements(words, fx.Int32)


def _pack_fp8_i64(x):
    words = []
    for i in range_constexpr(2):
        lo = _pk_fp8(x[4 * i], x[4 * i + 1], fx.Int32(_llvm.mlir_undef(T.i32)), False)
        words.append(_pk_fp8(x[4 * i + 2], x[4 * i + 3], lo, True))
    return Vec.from_elements(words, fx.Int32).bitcast(fx.Int64)[0]


def _store_out_sglang(arg_out, i32_rows, i32_stride_ob, i32_stride_oh, row, kvh, lane, acc, inv):
    n, g = lane % 16, lane // 16
    outr = buffer_ops.create_buffer_resource_from_addr(
        arg_out, num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_stride_ob) * 2
    )
    o_row = (row * i32_stride_ob + (kvh * HG + n) * i32_stride_oh) // 2 + g * 16
    for e in range_constexpr(4):
        val = Vec.from_elements(
            [_pk_bf16(acc[2 * j][e] * inv, acc[2 * j + 1][e] * inv) for j in range_constexpr(4)],
            fx.Int32,
        )
        buffer_ops.buffer_store(val, outr, o_row + e * 4, mask=row < i32_rows, cache_modifier=1)


def _store_q_sglang(arg_qc, arg_qs, i32_rows, i32_tile, row, kvh, lane, acc, inv):
    n, g = lane % 16, lane // 16
    words = [
        _pk_bf16(acc[2 * j][e] * inv, acc[2 * j + 1][e] * inv)
        for e in range_constexpr(4)
        for j in range_constexpr(4)
    ]
    dws, sb_f = _mxfp8_group(words)
    sb_i8 = sb_f.to(fx.Int32).to(fx.Int8)
    k_row = fx.Int32(HG * D)
    head = kvh * HG + n
    k0 = head * D + g * 32
    rows16 = (i32_rows + 15) // 16 * 16
    qcr = buffer_ops.create_buffer_resource_from_addr(
        arg_qc, num_records_bytes=fx.Int64(rows16) * fx.Int64(k_row)
    )
    shuffled = i32_tile > 0
    off_t = (
        (row // 16) * (16 * k_row)
        + (k0 // 64) * 1024
        + ((k0 % 64) // 16) * 256
        + (row % 16) * 16
    ) // 4
    off_l = (row * k_row + k0) // 4
    off = shuffled.select(off_t, off_l)
    step = shuffled.select(fx.Int32(64), fx.Int32(4))
    for h in range_constexpr(2):
        val = Vec.from_elements(dws[4 * h : 4 * h + 4], fx.Int32)
        buffer_ops.buffer_store(val, qcr, off + h * step, mask=row < i32_rows, cache_modifier=1)
    gi = head * 4 + g
    s_off = (
        ((((row // 32) * (k_row // 256) + gi // 8) * 4 + gi % 4) * 16 + row % 16)
        * 2
        + (gi % 8) // 4
    ) * 2 + (row % 32) // 16
    rows32 = (i32_rows + 31) // 32 * 32
    qsr = buffer_ops.create_buffer_resource_from_addr(
        arg_qs, num_records_bytes=fx.Int64(rows32) * fx.Int64(k_row // 32)
    )
    buffer_ops.buffer_store(sb_i8, qsr, s_off, mask=row < i32_rows, cache_modifier=1)


@functools.cache
@launcher
def compile_sglang_fp8_sparse_decode(
    splits: int = 1,
    xcds: int = 8,
    quant: bool = True,
    tail: bool = False,
    prefetch: bool = False,
    xcd_group: int = 8,
):
    """Per-row FP8-MFMA NVFP4 sparse decode directly on SGLang's 18,432 B single-slab KV layout."""
    assert splits >= 1 and (not tail or xcds > 0) and xcd_group in (1, 8)
    SPLITS, XCDS, TAIL, PREFETCH = splits, xcds, tail, prefetch
    XCD_GROUP = xcd_group
    PART_SCOPE = 0 if XCDS else AGENT_SCOPE
    name = (
        f"sglang_v41_fp8_sparse_decode_s{SPLITS}"
        + (f"_xcd{XCDS}" if XCDS else "")
        + (f"_xg{XCD_GROUP}" if (XCDS and XCD_GROUP != 8) else "")
        + ("_mxfp8" if quant else "_bf16")
        + ("_tail" if tail else "")
        + ("_pre" if prefetch else "")
    )

    @fx.struct
    class Shared:
        lut: fx.Array[fx.Int64, 256, 32]
        o: fx.Array[fx.Int32, NW * NDT * 64 * 4, 16]
        ml: fx.Array[fx.Float32, NW * 2 * 64, 16]
        ticket: fx.Array[fx.Int32, 4]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_max_topk: fx.Int32,
        i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32,
        i32_page_size: fx.Int32,
        i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32,
        i32_stride_ti_b: fx.Int32,
        i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32,
        i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32,
        i32_tile: fx.Int32,
        f32_c: fx.Float32,
        f32_v_scale: fx.Float32,
        arg_q: fx.Int64,
        arg_k_pay: fx.Int64,
        arg_r2t: fx.Int64,
        arg_topk: fx.Int64,
        arg_seq: fx.Int64,
        arg_slot_ids: fx.Int64,
        arg_lut: fx.Int64,
        arg_out: fx.Int64,
        arg_part: fx.Int64,
        arg_cnt: fx.Int64,
        arg_qc: fx.Int64,
        arg_qs: fx.Int64,
        i64_part_bytes: fx.Int64,
        i32_heavy: fx.Int32,
        i32_tpx: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        bx = fx.block_idx.x
        kvh = fx.Int32(0)
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n, g = lane % 16, lane // 16

        split = fx.block_idx.z
        heavy_i = fx.Int32(0)
        tid_t = fx.Int32(0)
        if const_expr(TAIL):
            xcd = bx % XCDS
            heavy = bx < i32_heavy
            t_slot = (bx - i32_heavy) // XCDS
            tid_t = xcd * i32_tpx + t_slot // SPLITS
            pair_id = heavy.select(xcd * (i32_heavy // XCDS) + bx // XCDS, i32_heavy + tid_t)
            split = heavy.select(fx.Int32(0), t_slot % SPLITS)
            split = fx.Int32(fx.rocdl.readfirstlane(T.i32, split))
            tid_t = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid_t))
            heavy_i = fx.Int32(fx.rocdl.readfirstlane(T.i32, heavy.select(fx.Int32(1), fx.Int32(0))))
            row = fx.Int32(fx.rocdl.readfirstlane(T.i32, pair_id))
        else:
            if const_expr(XCDS > 0 and XCD_GROUP == 8):
                xcd = bx % XCDS
                slot_x = bx // XCDS
                row = ((slot_x // 8) * XCDS + xcd) * 8 + (slot_x % 8)
            else:
                row = bx

        if row < i32_rows:
            # Load 256-entry NVFP4 -> E4M3 LUT into LDS offset 0 (256 threads x 8 B)
            lp = _global_i32_ptr(arg_lut)
            lut_w = Vec.from_elements([fx.Int32(lp[tx * 2]), fx.Int32(lp[tx * 2 + 1])], fx.Int32)
            smem.lut.ptr[tx] = lut_w.bitcast(fx.Int64)[0]

            def tab(sc):
                val = fx.Int64(smem.lut.ptr[sc])
                lut_pair = Vec.from_elements([val], fx.Int64).bitcast(fx.Int32)
                return [lut_pair[0], lut_pair[1]]

            seq_p = _global_i32_ptr(arg_seq)
            sid_p = _global_i32_ptr(arg_slot_ids)
            topk_p = _global_i32_ptr(arg_topk)

            raw_seq = fx.Int32(seq_p[row])
            seq_len = (raw_seq < i32_max_kv_len).select(raw_seq, i32_max_kv_len)
            seq_len = fx.Int32(fx.rocdl.readfirstlane(T.i32, seq_len))

            raw_sid = fx.Int64(fx.Int32(sid_p[row]))
            ms64 = fx.Int64(i32_max_slots)
            sid = fx.Int32(fx.rocdl.readfirstlane(T.i32, ((raw_sid + ms64) % ms64).to(fx.Int32)))

            slot_ok = lane < i32_max_topk
            blk = fx.Int32(
                topk_p[kvh * i32_stride_ti_h + row * i32_stride_ti_b + slot_ok.select(lane, fx.Int32(0))]
            )
            nonneg_mask = fx.Int64(fx.rocdl.ballot(T.i64, slot_ok & (blk >= 0)))
            real_topk = fx.Int32(fx.math.ctpop(nonneg_mask).to(fx.Int32))
            c_tok = blk * BLK
            ok = (lane < real_topk) & (blk >= 0) & (c_tok < seq_len)

            r2t_idx = fx.Int64(sid) * fx.Int64(i32_stride_r2t_b) + fx.Int64(ok.select(c_tok, fx.Int32(0)))
            raw_base = _global_i64_i32_load(arg_r2t, r2t_idx)
            base_slot = ((fx.Int64(raw_base) + ms64) % ms64).to(fx.Int32)
            page_reg = ok.select(base_slot // i32_page_size, fx.Int32(0))
            nvalid_reg = ok.select(seq_len - c_tok, fx.Int32(0))

            vmask = fx.Int64(fx.rocdl.ballot(T.i64, ok))
            n_v = fx.Int32(fx.math.ctpop(vmask).to(fx.Int32))
            if const_expr(SPLITS > 1):
                below = (fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1)
                rank = fx.Int32(fx.math.ctpop(vmask & below).to(fx.Int32))
                chunk = (n_v + (SPLITS - 1)) // SPLITS
                if const_expr(TAIL):
                    chunk = (heavy_i == fx.Int32(1)).select(n_v, chunk)
                lo = split * chunk
                vmask = fx.Int64(fx.rocdl.ballot(T.i64, ok & (rank >= lo) & (rank < lo + chunk)))
                n_v = fx.Int32(fx.math.ctpop(vmask).to(fx.Int32))

            # Load Q (BF16 -> E4M3 pair order)
            qr = buffer_ops.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_stride_qb) * 2
            )
            q_row = (row * i32_stride_qb + (kvh * HG + n) * i32_stride_qh) // 2 + g * 16
            qf = [
                fx.Vector(buffer_ops.buffer_load(qr, q_row + ks * 4, vec_width=4, dtype=fx.Int32))
                for ks in range_constexpr(NKS)
            ]
            q8_words = []
            for ks in range_constexpr(NKS):
                q8_words += _q_fp8x8([qf[ks][i] for i in range_constexpr(4)], True)
            q8 = Vec.from_elements(q8_words, fx.Int32)

            # SGLang 18,432 B single-slab offsets
            k_row0 = w * KPW + 8 * (n // 4) + (n % 4)
            k_base_v = k_row0 * 16 + g * 4
            ksc_base_v = (_K_SC_OFF // 4) + k_row0 * 2 + (g // 2)
            k_sel = (g % 2) * 0x02020202 + 0x05040100

            v_base_v = (_V_PAY_OFF // 4) + (w * KPW + 8 * g) * 16 + n
            q_id = n % 4
            vs_tok0 = w * KPW + 8 * g + 2 * q_id
            vsc_base_v = (_V_SC_OFF // 4) + vs_tok0 * 2 + (n // 8)
            v_sel = ((n // 4) % 2) * 0x02020202 + 0x05010400

            def load_block(pg, live_flag):
                pg_r = buffer_ops.create_buffer_resource_from_addr(
                    arg_k_pay + fx.Int64(pg) * fx.Int64(_SLAB_BYTES),
                    num_records_bytes=live_flag.select(fx.Int64(_SLAB_BYTES), fx.Int64(0)),
                )
                kd0 = fx.Vector(_buf_load_off(pg_r, k_base_v, vec_width=4, soffset_bytes=0))
                kd1 = fx.Vector(_buf_load_off(pg_r, k_base_v, vec_width=4, soffset_bytes=4 * 64))
                raw = [kd0[i] for i in range_constexpr(4)] + [kd1[i] for i in range_constexpr(4)]
                raw.append(fx.Int32(_buf_load_off(pg_r, ksc_base_v, vec_width=1, soffset_bytes=0)))
                raw.append(fx.Int32(_buf_load_off(pg_r, ksc_base_v, vec_width=1, soffset_bytes=4 * 8)))
                for k in range_constexpr(8):
                    raw.append(fx.Int32(_buf_load_off(pg_r, v_base_v, vec_width=1, soffset_bytes=k * 64)))
                raw.append(fx.Int32(_buf_load_off(pg_r, vsc_base_v, vec_width=1, soffset_bytes=0)))
                raw.append(fx.Int32(_buf_load_off(pg_r, vsc_base_v, vec_width=1, soffset_bytes=8)))
                return raw

            def dequant_k(raw):
                ks_packed = _perm(raw[9], raw[8], k_sel)
                kf = []
                for st in range_constexpr(2):
                    tabs = []
                    for grp in range_constexpr(2):
                        sb = ks_packed.shrui(fx.Int32(8 * (2 * st + grp))) & fx.Int32(0xFF)
                        tabs.append(tuple(tab(sb)))
                    words = []
                    for ks in range_constexpr(NKS):
                        words += _k_fp8x8(raw[st * 4 + ks], *tabs[ks // 2], True)
                    kf.append(Vec.from_elements(words, fx.Int32))
                return kf

            def dequant_v(raw):
                both = _perm(raw[19], raw[18], v_sel)
                shift = fx.Int32(16 * ((n % 4) // 2))
                vt = []
                for j in range_constexpr(4):
                    sp = _quad_lane(both, j).shrui(shift)
                    vt.append(tab(sp & fx.Int32(0xFF)))
                    vt.append(tab(sp.shrui(fx.Int32(8)) & fx.Int32(0xFF)))
                if const_expr(PREFETCH):
                    all_tabs = Vec.from_elements(
                        [vt[k][j] for k in range_constexpr(8) for j in range_constexpr(2)],
                        fx.Int32,
                    )
                    all_tabs = Vec(
                        _llvm.inline_asm(
                            Vec.make_type(16, fx.Int32),
                            [all_tabs.ir_value()],
                            "",
                            "=v,0,~{memory}",
                            has_side_effects=True,
                        )
                    )
                    vt = [[all_tabs[2 * k + j] for j in range_constexpr(2)] for k in range_constexpr(8)]
                z = []
                for k in range_constexpr(8):
                    c = raw[10 + k]
                    tk = vt[k]
                    ev = _perm(tk[1], tk[0], c & fx.Int32(0x07070707)) ^ ((c << 4) & fx.Int32(-2139062144))
                    od = _perm(tk[1], tk[0], c.shrui(fx.Int32(4)) & fx.Int32(0x07070707)) ^ (c & fx.Int32(-2139062144))
                    z.append([ev, od])
                words = [[fx.Int32(0), fx.Int32(0)] for _ in range_constexpr(8)]
                for par in range_constexpr(2):
                    for half in range_constexpr(2):
                        a, b, c, d = [z[4 * half + k][par] for k in range_constexpr(4)]
                        u0 = _perm(b, a, fx.Int32(0x05010400))
                        u1 = _perm(b, a, fx.Int32(0x07030602))
                        v0 = _perm(d, c, fx.Int32(0x05010400))
                        v1 = _perm(d, c, fx.Int32(0x07030602))
                        vals = [
                            _perm(v0, u0, fx.Int32(0x05040100)),
                            _perm(v0, u0, fx.Int32(0x07060302)),
                            _perm(v1, u1, fx.Int32(0x05040100)),
                            _perm(v1, u1, fx.Int32(0x07060302)),
                        ]
                        for i in range_constexpr(4):
                            words[par + 2 * i][half] = vals[i]
                return [Vec.from_elements(wd, fx.Int32).bitcast(fx.Int64)[0] for wd in words]

            if const_expr(not PREFETCH):
                fx.gpu.barrier()

            zero4 = Vec.filled(4, 0.0, fx.Float32)
            neg_inf = fx.Float32(float("-inf"))
            tok_in_page = [w * KPW + 8 * g + i for i in range_constexpr(8)]
            first = (n_v > 0).select(fx.Int32(fx.math.cttz(vmask).to(fx.Int32)), fx.Int32(0))

            def slot_at(mask):
                return (mask != fx.Int64(0)).select(fx.Int32(fx.math.cttz(mask).to(fx.Int32)), first)

            def page_of(slot):
                return fx.Int32(fx.rocdl.readlane(T.i32, page_reg, slot))

            def attend(kf, vf, cur_nv, live, m_t, r_t, l_t, o_t):
                a = []
                for st in range_constexpr(2):
                    acc = _mfma128(kf[st], q8, zero4)
                    a += [acc[e] for e in range_constexpr(4)]
                dead = live == fx.Int32(0)
                partial = cur_nv < fx.Int32(BLK)
                a = [
                    (dead | (partial & (tok_in_page[i] >= cur_nv))).select(neg_inf, a[i])
                    for i in range_constexpr(8)
                ]
                mx = a[0]
                for i in range_constexpr(1, 8):
                    mx = _maxf_nn(mx, a[i])
                mc = _xlane4(mx, _maxf_nn) * f32_c
                r_new = _maxf_nn(r_t, mc)
                m_new = (mc == neg_inf).select(m_t, _maxf_nn(mc, r_new - fx.Float32(REF_SPAN)))
                m_use = (m_new == neg_inf).select(fx.Float32(0.0), m_new)
                alpha = _exp2(m_t - m_use)
                p = [_exp2(fx.math.fma(x, f32_c, -m_use)) for x in a]
                ps = p[0]
                for i in range_constexpr(1, 8):
                    ps = ps + p[i]
                pf = _pack_fp8x8([x * fx.Float32(P_SCALE) for x in p])
                av = Vec.filled(4, alpha, fx.Float32)
                o_t = [_mfma_fp8(vf[dt], pf, o_t[dt] * av) for dt in range_constexpr(NDT)]
                return m_new, r_new, l_t * alpha + ps, o_t

            init = [vmask, neg_inf, fx.Float32(0.0)]
            init += [zero4 for _ in range_constexpr(NDT)]
            init += load_block(page_of(slot_at(vmask)), vmask != fx.Int64(0))
            if const_expr(PREFETCH):
                fx.gpu.barrier()
            init.append(neg_inf)
            n_st = 3 + NDT
            results = init
            for u, st_ in range(  # type: ignore[call-overload]
                fx.Index(0),
                fx.Index((n_v + 1) // 2),
                fx.Index(1),
                init=[fx.as_ir_value(x) for x in init],
            ):
                rem = fx.Int64(st_[0])
                m_t = fx.Float32(st_[1])
                l_t = fx.Float32(st_[2])
                o_t = [Vec(st_[3 + dt]) for dt in range_constexpr(NDT)]
                raw_a = [fx.Int32(st_[n_st + i]) for i in range_constexpr(RAW)]
                r_t = fx.Float32(st_[n_st + RAW])
                nv_a = fx.Int32(fx.rocdl.readlane(T.i32, nvalid_reg, slot_at(rem)))
                rem_b = rem & (rem - fx.Int64(1))
                raw_b = load_block(page_of(slot_at(rem_b)), rem_b != fx.Int64(0))
                fx.rocdl.sched_barrier(0)
                kf_a = dequant_k(raw_a)
                vf_a = dequant_v(raw_a)
                rem_n = rem_b & (rem_b - fx.Int64(1))
                fx.rocdl.sched_barrier(0)
                raw_n = load_block(page_of(slot_at(rem_n)), rem_n != fx.Int64(0))
                fx.rocdl.sched_barrier(0)
                m_t, r_t, l_t, o_t = attend(kf_a, vf_a, nv_a, fx.Int32(1), m_t, r_t, l_t, o_t)
                nv_b = fx.Int32(fx.rocdl.readlane(T.i32, nvalid_reg, slot_at(rem_b)))
                live_b = (rem_b != fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))
                kf_b = dequant_k(raw_b)
                vf_b = dequant_v(raw_b)
                m_t, r_t, l_t, o_t = attend(kf_b, vf_b, nv_b, live_b, m_t, r_t, l_t, o_t)
                state = [rem_n, m_t, l_t] + o_t + raw_n + [r_t]
                results = yield [fx.as_ir_value(x) for x in state]

            o_lds = fx.logical_divide(
                fx.make_view(fx.recast_iter(fx.Int32, smem.o.ptr), fx.make_layout(NW * NDT * 64 * 4, 1)),
                fx.make_layout(4, 1),
            )
            lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            ml = smem.ml.ptr
            ml[(w * 2) * 64 + lane] = fx.Float32(results[1])
            ml[(w * 2 + 1) * 64 + lane] = fx.Float32(results[2])
            for dt in range_constexpr(NDT):
                r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                r.store(Vec(results[3 + dt]).bitcast(fx.Int32))
                fx.copy(lds_atom, r, fx.slice(o_lds, (None, (w * NDT + dt) * 64 + lane)))
            fx.gpu.barrier()

            if w == 0:
                ms = [fx.Float32(ml[(ww * 2) * 64 + lane]) for ww in range_constexpr(NW)]
                big = ms[0]
                for ww in range_constexpr(1, NW):
                    big = _maxf_nn(big, ms[ww])
                big_raw = big
                big = (big == neg_inf).select(fx.Float32(0.0), big)
                wt = [fx.Float32(fx.math.exp2(ms[ww] - big)) for ww in range_constexpr(NW)]
                l_tot = fx.Float32(0.0)
                for ww in range_constexpr(NW):
                    l_tot = l_tot + fx.Float32(ml[(ww * 2 + 1) * 64 + lane]) * wt[ww]
                l_tot = _xlane4(l_tot, lambda x, y: x + y)
                acc = [zero4 for _ in range_constexpr(NDT)]
                for ww in range_constexpr(NW):
                    wv = Vec.filled(4, wt[ww], fx.Float32)
                    for dt in range_constexpr(NDT):
                        r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                        fx.copy(lds_atom, fx.slice(o_lds, (None, (ww * NDT + dt) * 64 + lane)), r)
                        acc[dt] = acc[dt] + Vec(r.load()).bitcast(fx.Float32) * wv

                if const_expr(SPLITS > 1):
                    if const_expr(TAIL):
                        tid = tid_t
                        zsp = split
                        split_on = heavy_i == fx.Int32(0)
                    else:
                        tid = row
                        zsp = fx.block_idx.z
                        split_on = True
                    if split_on:
                        part_r = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=i64_part_bytes)
                        row_f = (tid * SPLITS + zsp) * 64 + lane
                        for dt in range_constexpr(NDT):
                            buffer_ops.buffer_store(
                                acc[dt].bitcast(fx.Int32), part_r, row_f * PART_F + dt * 4, cache_modifier=PART_SCOPE
                            )
                        buffer_ops.buffer_store(
                            Vec.from_elements([_bits(big_raw), _bits(l_tot)], fx.Int32),
                            part_r,
                            row_f * PART_F + NDT * 4,
                            cache_modifier=PART_SCOPE,
                        )
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        if lane == 0:
                            smem.ticket.ptr[0] = _global_atomic_add(arg_cnt + fx.Int64(tid) * 4, 1)
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        if fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(smem.ticket.ptr[0]))) == SPLITS - 1:
                            rows_f = [(tid * SPLITS + sp) * 64 + lane for sp in range_constexpr(SPLITS)]
                            mls = [
                                Vec(
                                    buffer_ops.buffer_load(
                                        part_r, rf * PART_F + NDT * 4, vec_width=2, dtype=fx.Int32, cache_modifier=PART_SCOPE
                                    )
                                )
                                for rf in rows_f
                            ]
                            bigs = [_as_f32(x[0]) for x in mls]
                            top = bigs[0]
                            for sp in range_constexpr(1, SPLITS):
                                top = _maxf_nn(top, bigs[sp])
                            top = (top == neg_inf).select(fx.Float32(0.0), top)
                            ws = [fx.Float32(fx.math.exp2(b - top)) for b in bigs]
                            l_all = fx.Float32(0.0)
                            for sp in range_constexpr(SPLITS):
                                l_all = l_all + _as_f32(mls[sp][1]) * ws[sp]
                            inv_all = (l_all > fx.Float32(0.0)).select(
                                f32_v_scale / (l_all * fx.Float32(P_SCALE)), fx.Float32(0.0)
                            )
                            acc_all = [zero4 for _ in range_constexpr(NDT)]
                            for sp in range_constexpr(SPLITS):
                                wv = Vec.filled(4, ws[sp], fx.Float32)
                                for dt in range_constexpr(NDT):
                                    pvec = Vec(
                                        buffer_ops.buffer_load(
                                            part_r, rows_f[sp] * PART_F + dt * 4, vec_width=4, dtype=fx.Int32, cache_modifier=PART_SCOPE
                                        )
                                    ).bitcast(fx.Float32)
                                    acc_all[dt] = acc_all[dt] + pvec * wv
                            if const_expr(quant):
                                _store_q_sglang(arg_qc, arg_qs, i32_rows, i32_tile, row, kvh, lane, acc_all, inv_all)
                            else:
                                _store_out_sglang(arg_out, i32_rows, i32_stride_ob, i32_stride_oh, row, kvh, lane, acc_all, inv_all)
                            if lane == 0:
                                cnt_p = _global_i32_ptr(arg_cnt + fx.Int64(tid) * 4)
                                cnt_p[0] = fx.Int32(0)
                    if const_expr(TAIL):
                        if heavy_i == fx.Int32(1):
                            inv = (l_tot > fx.Float32(0.0)).select(
                                f32_v_scale / (l_tot * fx.Float32(P_SCALE)), fx.Float32(0.0)
                            )
                            if const_expr(quant):
                                _store_q_sglang(arg_qc, arg_qs, i32_rows, i32_tile, row, kvh, lane, acc, inv)
                            else:
                                _store_out_sglang(arg_out, i32_rows, i32_stride_ob, i32_stride_oh, row, kvh, lane, acc, inv)
                else:
                    inv = (l_tot > fx.Float32(0.0)).select(
                        f32_v_scale / (l_tot * fx.Float32(P_SCALE)), fx.Float32(0.0)
                    )
                    if const_expr(quant):
                        _store_q_sglang(arg_qc, arg_qs, i32_rows, i32_tile, row, kvh, lane, acc, inv)
                    else:
                        _store_out_sglang(arg_out, i32_rows, i32_stride_ob, i32_stride_oh, row, kvh, lane, acc, inv)

    @flyc.jit
    def launch(
        i32_rows: fx.Int32, i32_max_topk: fx.Int32, i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32, i32_page_size: fx.Int32, i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32, i32_stride_ti_b: fx.Int32, i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32, i32_stride_ob: fx.Int32, i32_stride_oh: fx.Int32,
        i32_tile: fx.Int32, f32_c: fx.Float32, f32_v_scale: fx.Float32,
        arg_q: fx.Int64, arg_k_pay: fx.Int64, arg_r2t: fx.Int64, arg_topk: fx.Int64,
        arg_seq: fx.Int64, arg_slot_ids: fx.Int64, arg_lut: fx.Int64,
        arg_out: fx.Int64, arg_part: fx.Int64, arg_cnt: fx.Int64,
        arg_qc: fx.Int64, arg_qs: fx.Int64, i64_part_bytes: fx.Int64,
        i32_gx: fx.Int32, i32_heavy: fx.Int32, i32_tpx: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            i32_rows, i32_max_topk, i32_max_kv_len, i32_max_slots, i32_page_size,
            i32_stride_r2t_b, i32_stride_ti_h, i32_stride_ti_b, i32_stride_qb,
            i32_stride_qh, i32_stride_ob, i32_stride_oh, i32_tile, f32_c, f32_v_scale,
            arg_q, arg_k_pay, arg_r2t, arg_topk, arg_seq, arg_slot_ids, arg_lut,
            arg_out, arg_part, arg_cnt, arg_qc, arg_qs, i64_part_bytes, i32_heavy, i32_tpx,
        ).launch(
            grid=(i32_gx, 1, 1) if TAIL else (i32_gx, 1, SPLITS),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


@functools.cache
@launcher
def compile_sglang_fp8_sparse_quad(quant: bool = True):
    """4-rows-per-WG page-union FP8-MFMA NVFP4 sparse decode on SGLang's 18,432 B single-slab KV layout."""
    tpr = 2
    name = "sglang_v41_fp8_sparse_quad" + ("_mxfp8" if quant else "_bf16")

    @fx.struct
    class Shared:
        lut: fx.Array[fx.Int64, 256, 32]
        o: fx.Array[fx.Int32, NW * tpr * NDT * 64 * 4, 16]
        ml: fx.Array[fx.Float32, NW * TOK_PER_WG * 2 * 64, 16]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_max_topk: fx.Int32,
        i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32,
        i32_page_size: fx.Int32,
        i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32,
        i32_stride_ti_b: fx.Int32,
        i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32,
        i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32,
        i32_tile: fx.Int32,
        f32_c: fx.Float32,
        f32_v_scale: fx.Float32,
        arg_q: fx.Int64,
        arg_k_pay: fx.Int64,
        arg_r2t: fx.Int64,
        arg_topk: fx.Int64,
        arg_seq: fx.Int64,
        arg_slot_ids: fx.Int64,
        arg_lut: fx.Int64,
        arg_out: fx.Int64,
        arg_qc: fx.Int64,
        arg_qs: fx.Int64,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        bidx = fx.block_idx.x
        kvh = fx.Int32(0)
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n, g = lane % 16, lane // 16

        lp = _global_i32_ptr(arg_lut)
        lut_w = Vec.from_elements([fx.Int32(lp[tx * 2]), fx.Int32(lp[tx * 2 + 1])], fx.Int32)
        smem.lut.ptr[tx] = lut_w.bitcast(fx.Int64)[0]

        seq_p = _global_i32_ptr(arg_seq)
        sid_p = _global_i32_ptr(arg_slot_ids)
        topk_p = _global_i32_ptr(arg_topk)
        ms64 = fx.Int64(i32_max_slots)
        neg_inf = fx.Float32(float("-inf"))

        lds = fx.logical_divide(
            fx.make_view(fx.recast_iter(fx.Int32, smem.o.ptr), fx.make_layout(NW * tpr * NDT * 64 * 4, 1)),
            fx.make_layout(4, 1),
        )
        lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        qr = buffer_ops.create_buffer_resource_from_addr(
            arg_q, num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_stride_qb) * 2
        )
        qp = fx.recast_iter(fx.Int64, smem.o.ptr)

        diag, lim = [], []
        for t in range_constexpr(TOK_PER_WG):
            tok = bidx * TOK_PER_WG + t
            ok_t = tok < i32_rows
            tc = ok_t.select(tok, fx.Int32(0))
            raw_seq = fx.Int32(seq_p[tc])
            sl = (raw_seq < i32_max_kv_len).select(raw_seq, i32_max_kv_len)
            sl = ok_t.select(sl, fx.Int32(0))
            has_tok = sl > fx.Int32(0)
            pos = has_tok.select(sl - fx.Int32(1), fx.Int32(0))
            raw_sid = fx.Int64(fx.Int32(sid_p[tc]))
            sid_t = ((raw_sid + ms64) % ms64).to(fx.Int32)
            r2t_diag = fx.Int64(sid_t) * fx.Int64(i32_stride_r2t_b) + fx.Int64((pos // BLK) * BLK)
            raw_db = _global_i64_i32_load(arg_r2t, r2t_diag)
            d_pg = (((fx.Int64(raw_db) + ms64) % ms64).to(fx.Int32)) // i32_page_size
            diag.append(fx.Int32(fx.rocdl.readfirstlane(T.i32, has_tok.select(d_pg, fx.Int32(-2)))))
            lim.append(fx.Int32(fx.rocdl.readfirstlane(T.i32, has_tok.select(pos % BLK - w * KPW, fx.Int32(-1)))))

        tq = w
        tok_q = bidx * TOK_PER_WG + tq
        tc_q = (tok_q < i32_rows).select(tok_q, fx.Int32(0))
        q_row = (tc_q * i32_stride_qb + (kvh * HG + n) * i32_stride_qh) // 2 + g * 16
        for ks in range_constexpr(NKS):
            vals = Vec(buffer_ops.buffer_load(qr, q_row + ks * 4, vec_width=4, dtype=fx.Int32)).bitcast(fx.BFloat16).to(fx.Float32)
            packed = _pack_fp8_i64(
                [vals[j].maximumf(fx.Float32(-448.0)).minimumf(fx.Float32(448.0)) for j in (0, 2, 4, 6, 1, 3, 5, 7)]
            )
            qp[(tq * NKS + ks) * 64 + lane] = packed
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()

        k_row0 = w * KPW + 8 * (n // 4) + (n % 4)
        k_base_v = k_row0 * 16 + g * 4
        ksc_base_v = (_K_SC_OFF // 4) + k_row0 * 2 + (g // 2)
        k_sel = (g % 2) * 0x02020202 + 0x05040100

        v_base_v = (_V_PAY_OFF // 4) + (w * KPW + 8 * g) * 16 + n
        q_id = n % 4
        vs_tok0 = w * KPW + 8 * g + 2 * q_id
        vsc_base_v = (_V_SC_OFF // 4) + vs_tok0 * 2 + (n // 8)
        v_sel = ((n // 4) % 2) * 0x02020202 + 0x05010400

        def load_page(pg, live_flag):
            pr = buffer_ops.create_buffer_resource_from_addr(
                arg_k_pay + fx.Int64(pg) * fx.Int64(_SLAB_BYTES),
                num_records_bytes=live_flag.select(fx.Int64(_SLAB_BYTES), fx.Int64(0)),
            )
            kd0 = fx.Vector(_buf_load_off(pr, k_base_v, vec_width=4, soffset_bytes=0))
            kd1 = fx.Vector(_buf_load_off(pr, k_base_v, vec_width=4, soffset_bytes=4 * 64))
            raw = [kd0[i] for i in range_constexpr(4)] + [kd1[i] for i in range_constexpr(4)]
            raw.append(fx.Int32(_buf_load_off(pr, ksc_base_v, vec_width=1, soffset_bytes=0)))
            raw.append(fx.Int32(_buf_load_off(pr, ksc_base_v, vec_width=1, soffset_bytes=4 * 8)))
            for k in range_constexpr(8):
                raw.append(fx.Int32(_buf_load_off(pr, v_base_v, vec_width=1, soffset_bytes=k * 64)))
            raw.append(fx.Int32(_buf_load_off(pr, vsc_base_v, vec_width=1, soffset_bytes=0)))
            raw.append(fx.Int32(_buf_load_off(pr, vsc_base_v, vec_width=1, soffset_bytes=8)))
            return raw

        lane_tok = bidx * TOK_PER_WG + lane // TOPK_QUAD
        lane_slot = lane % TOPK_QUAD
        lane_tok_ok = lane_tok < i32_rows
        lane_tc = lane_tok_ok.select(lane_tok, fx.Int32(0))
        l_raw_seq = fx.Int32(seq_p[lane_tc])
        l_seq = (l_raw_seq < i32_max_kv_len).select(l_raw_seq, i32_max_kv_len)
        l_raw_sid = fx.Int64(fx.Int32(sid_p[lane_tc]))
        l_sid = ((l_raw_sid + ms64) % ms64).to(fx.Int32)
        blk = fx.Int32(
            topk_p[kvh * i32_stride_ti_h + lane_tc * i32_stride_ti_b + (lane_slot < i32_max_topk).select(lane_slot, fx.Int32(0))]
        )
        c_tok = blk * BLK
        lane_blk_ok = lane_tok_ok & (lane_slot < i32_max_topk) & (blk >= 0) & (c_tok < l_seq)
        r2t_l = fx.Int64(l_sid) * fx.Int64(i32_stride_r2t_b) + fx.Int64(lane_blk_ok.select(c_tok, fx.Int32(0)))
        raw_lb = _global_i64_i32_load(arg_r2t, r2t_l)
        l_pg = (((fx.Int64(raw_lb) + ms64) % ms64).to(fx.Int32)) // i32_page_size
        lane_page = lane_blk_ok.select(l_pg, fx.Int32(-1))

        valid = fx.Int64(fx.rocdl.ballot(T.i64, lane_page >= 0))
        first = (valid != fx.Int64(0)).select(fx.Int32(fx.math.cttz(valid).to(fx.Int32)), fx.Int32(0))

        def page_at(mask):
            idx = (mask != fx.Int64(0)).select(fx.Int32(fx.math.cttz(mask).to(fx.Int32)), first)
            pg = fx.Int32(fx.rocdl.readlane(T.i32, lane_page, idx))
            return (pg >= 0).select(pg, fx.Int32(0))

        page0 = page_at(valid)
        raw0 = load_page(page0, valid != fx.Int64(0))
        fx.rocdl.sched_barrier(0)

        def tab(sc):
            val = fx.Int64(smem.lut.ptr[sc])
            pair = Vec.from_elements([val], fx.Int64).bitcast(fx.Int32)
            return [pair[0], pair[1]]

        def dq8(c, t):
            even = _perm(t[1], t[0], c & fx.Int32(0x07070707)) ^ ((c << 4) & fx.Int32(-2139062144))
            odd = _perm(t[1], t[0], c.shrui(fx.Int32(4)) & fx.Int32(0x07070707)) ^ (c & fx.Int32(-2139062144))
            return Vec.from_elements([even, odd], fx.Int32).bitcast(fx.Int64)[0]

        def dequant(raw):
            ks_packed = _perm(raw[9], raw[8], k_sel)
            kt = [tab(ks_packed.shrui(fx.Int32(8 * i)) & fx.Int32(0xFF)) for i in range_constexpr(4)]
            kf = [[dq8(raw[st * 4 + ks], kt[st * 2 + ks // 2]) for ks in range_constexpr(NKS)] for st in range_constexpr(2)]
            both = _perm(raw[19], raw[18], v_sel)
            shift = fx.Int32(16 * ((n % 4) // 2))
            vt = []
            for j in range_constexpr(4):
                sp = _quad_lane(both, j).shrui(shift)
                vt.append(tab(sp & fx.Int32(0xFF)))
                vt.append(tab(sp.shrui(fx.Int32(8)) & fx.Int32(0xFF)))
            z = []
            for k in range_constexpr(8):
                c = raw[10 + k]
                tk = vt[k]
                ev = _perm(tk[1], tk[0], c & fx.Int32(0x07070707)) ^ ((c << 4) & fx.Int32(-2139062144))
                od = _perm(tk[1], tk[0], c.shrui(fx.Int32(4)) & fx.Int32(0x07070707)) ^ (c & fx.Int32(-2139062144))
                z.append([ev, od])
            words = [[fx.Int32(0), fx.Int32(0)] for _ in range_constexpr(8)]
            for par in range_constexpr(2):
                for half in range_constexpr(2):
                    a, b, c, d = [z[4 * half + k][par] for k in range_constexpr(4)]
                    u0 = _perm(b, a, fx.Int32(0x05010400))
                    u1 = _perm(b, a, fx.Int32(0x07030602))
                    v0 = _perm(d, c, fx.Int32(0x05010400))
                    v1 = _perm(d, c, fx.Int32(0x07030602))
                    vals = [
                        _perm(v0, u0, fx.Int32(0x05040100)),
                        _perm(v0, u0, fx.Int32(0x07060302)),
                        _perm(v1, u1, fx.Int32(0x05040100)),
                        _perm(v1, u1, fx.Int32(0x07060302)),
                    ]
                    for i in range_constexpr(4):
                        words[par + 2 * i][half] = vals[i]
            vf = [Vec.from_elements(wd, fx.Int32).bitcast(fx.Int64)[0] for wd in words]
            return kf, vf

        zero4 = Vec.filled(4, 0.0, fx.Float32)
        key_off = [8 * g + 4 * st + e for st in range_constexpr(2) for e in range_constexpr(4)]
        q_all = [
            [fx.Int64(qp[(t * NKS + ks) * 64 + lane]) for ks in range_constexpr(NKS)]
            for t in range_constexpr(TOK_PER_WG)
        ]

        init = [valid, page0]
        init += [neg_inf for _ in range_constexpr(TOK_PER_WG)]
        init += [fx.Float32(0.0) for _ in range_constexpr(TOK_PER_WG)]
        init += [zero4 for _ in range_constexpr(TOK_PER_WG * NDT)]
        init += raw0
        init += [neg_inf for _ in range_constexpr(TOK_PER_WG)]
        n_st = 2 + 2 * TOK_PER_WG + TOK_PER_WG * NDT
        results = init
        rem_test = valid
        while rem_test != fx.Int64(0):
            st_ = results
            rem = fx.Int64(st_[0])
            page = fx.Int32(st_[1])
            m = [fx.Float32(st_[2 + t]) for t in range_constexpr(TOK_PER_WG)]
            l_run = [fx.Float32(st_[2 + TOK_PER_WG + t]) for t in range_constexpr(TOK_PER_WG)]
            o = [[Vec(st_[2 + 2 * TOK_PER_WG + t * NDT + dt]) for dt in range_constexpr(NDT)] for t in range_constexpr(TOK_PER_WG)]
            raw = [fx.Int32(st_[n_st + i]) for i in range_constexpr(RAW)]
            r_run = [fx.Float32(st_[n_st + RAW + t]) for t in range_constexpr(TOK_PER_WG)]

            duplicates = fx.Int64(fx.rocdl.ballot(T.i64, lane_page == page))
            rem = rem & ~duplicates
            page_next = page_at(rem)
            raw_next = load_page(page_next, rem != fx.Int64(0))
            kf, vf = dequant(raw)
            hits = duplicates
            for t in range_constexpr(TOK_PER_WG):
                m_t, r_t, l_t, o_t = m[t], r_run[t], l_run[t], o[t]
                if (hits.shrui(fx.Int64(TOPK_QUAD * t)) & fx.Int64(0xFFFF)) != fx.Int64(0):
                    qf = q_all[t]
                    a = []
                    for st in range_constexpr(2):
                        acc = _mfma128(_join4(kf[st]), _join4(qf), zero4)
                        a += [acc[e] for e in range_constexpr(4)]
                    if page == diag[t]:
                        a = [(key_off[i] <= lim[t]).select(a[i], neg_inf) for i in range_constexpr(8)]
                    mx = a[0]
                    for i in range_constexpr(1, 8):
                        mx = _maxf_nn(mx, a[i])
                    mc = _xlane4(mx, _maxf_nn) * f32_c
                    r_t = _maxf_nn(r_t, mc)
                    m_new = (mc == neg_inf).select(m_t, _maxf_nn(mc, r_t - fx.Float32(REF_SPAN)))
                    m_use = (m_new == neg_inf).select(fx.Float32(0.0), m_new)
                    alpha = _exp2(m_t - m_use)
                    p = [_exp2(fx.math.fma(x, f32_c, -m_use)) for x in a]
                    ps = p[0]
                    for i in range_constexpr(1, 8):
                        ps = ps + p[i]
                    l_t = l_t * alpha + ps
                    pf = _pack_fp8_i64([x * fx.Float32(P_SCALE) for x in p])
                    av = Vec.filled(4, alpha, fx.Float32)
                    o_t = [_mfma_fp8(vf[dt], pf, o_t[dt] * av) for dt in range_constexpr(NDT)]
                    m_t = m_new
                m[t], r_run[t], l_run[t], o[t] = m_t, r_t, l_t, o_t
            results = [rem, page_next] + m + l_run + [x for tok_o in o for x in tok_o] + raw_next + r_run
            rem_test = rem

        ml = smem.ml.ptr
        for t in range_constexpr(TOK_PER_WG):
            ml[((w * TOK_PER_WG + t) * 2) * 64 + lane] = fx.Float32(results[2 + t])
            ml[((w * TOK_PER_WG + t) * 2 + 1) * 64 + lane] = fx.Float32(results[2 + TOK_PER_WG + t])
        fx.gpu.barrier()

        t = w
        ms = [fx.Float32(ml[((ww * TOK_PER_WG + t) * 2) * 64 + lane]) for ww in range_constexpr(NW)]
        big = ms[0]
        for ww in range_constexpr(1, NW):
            big = _maxf_nn(big, ms[ww])
        big = (big == neg_inf).select(fx.Float32(0.0), big)
        wt = [fx.Float32(fx.math.exp2(ms[ww] - big)) for ww in range_constexpr(NW)]
        l_tot = fx.Float32(0.0)
        for ww in range_constexpr(NW):
            l_tot = l_tot + fx.Float32(ml[((ww * TOK_PER_WG + t) * 2 + 1) * 64 + lane]) * wt[ww]
        l_tot = _xlane4(l_tot, lambda a, b: a + b)
        inv = (l_tot > fx.Float32(0.0)).select(
            f32_v_scale / (l_tot * fx.Float32(P_SCALE)), fx.Float32(0.0)
        )
        acc = [zero4 for _ in range_constexpr(NDT)]
        for rnd in range_constexpr(2):
            for tt in range_constexpr(TOK_PER_WG):
                for dd in range_constexpr(NDT // 2):
                    dt = rnd * (NDT // 2) + dd
                    r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    ri = 2 + 2 * TOK_PER_WG + tt * NDT + dt
                    r.store(Vec(results[ri]).bitcast(fx.Int32))
                    fx.copy(lds_atom, r, fx.slice(lds, (None, ((w * TOK_PER_WG + tt) * (NDT // 2) + dd) * 64 + lane)))
            fx.gpu.barrier()
            for ww in range_constexpr(NW):
                wv = Vec.filled(4, wt[ww], fx.Float32)
                for dd in range_constexpr(NDT // 2):
                    dt = rnd * (NDT // 2) + dd
                    r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    o_tile = ((ww * TOK_PER_WG + t) * (NDT // 2) + dd) * 64 + lane
                    fx.copy(lds_atom, fx.slice(lds, (None, o_tile)), r)
                    acc[dt] = acc[dt] + Vec(r.load()).bitcast(fx.Float32) * wv
            if const_expr(rnd == 0):
                fx.gpu.barrier()

        tok = bidx * TOK_PER_WG + t
        if tok < i32_rows:
            if const_expr(quant):
                _store_q_sglang(arg_qc, arg_qs, i32_rows, i32_tile, tok, kvh, lane, acc, inv)
            else:
                _store_out_sglang(arg_out, i32_rows, i32_stride_ob, i32_stride_oh, tok, kvh, lane, acc, inv)

    @flyc.jit
    def launch(
        i32_rows: fx.Int32, i32_max_topk: fx.Int32, i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32, i32_page_size: fx.Int32, i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32, i32_stride_ti_b: fx.Int32, i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32, i32_stride_ob: fx.Int32, i32_stride_oh: fx.Int32,
        i32_tile: fx.Int32, f32_c: fx.Float32, f32_v_scale: fx.Float32,
        arg_q: fx.Int64, arg_k_pay: fx.Int64, arg_r2t: fx.Int64, arg_topk: fx.Int64,
        arg_seq: fx.Int64, arg_slot_ids: fx.Int64, arg_lut: fx.Int64,
        arg_out: fx.Int64, arg_qc: fx.Int64, arg_qs: fx.Int64,
        i32_gx: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            i32_rows, i32_max_topk, i32_max_kv_len, i32_max_slots, i32_page_size,
            i32_stride_r2t_b, i32_stride_ti_h, i32_stride_ti_b, i32_stride_qb,
            i32_stride_qh, i32_stride_ob, i32_stride_oh, i32_tile, f32_c, f32_v_scale,
            arg_q, arg_k_pay, arg_r2t, arg_topk, arg_seq, arg_slot_ids, arg_lut,
            arg_out, arg_qc, arg_qs,
        ).launch(grid=(i32_gx, 1, 1), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


@functools.cache
@launcher
def compile_sglang_fp8_sparse_group(
    tok_per_wg: int = 2,
    splits: int = 1,
    quant: bool = True,
    xcds: int = 8,
):
    """V27 multi-query (tok_per_wg in {2,4}) + split-K (splits in {1,2}) FP8-MFMA sparse decode on SGLang slab."""
    assert tok_per_wg in (2, 4) and splits in (1, 2) and xcds in (0, 8)
    TPW = tok_per_wg
    SPLITS = splits
    SLOTS_PER_SPLIT = TOPK_QUAD // SPLITS  # 16 for s1, 8 for s2
    ACTIVE_LANES = TPW * SLOTS_PER_SPLIT  # 32 for dual_s1/quad_s2, 16 for dual_s2, 64 for quad_s1
    ROUNDS = 1 if TPW == 2 else 2
    DT_PER_ROUND = NDT // ROUNDS  # 8 for dual (1-round!), 4 for quad (2-round)
    O_SLOTS = NW * TPW * DT_PER_ROUND * 64
    XCD_SWIZ = xcds == 8
    REQ_WGS = 8 // TPW  # 4 for dual, 2 for quad (keep 8-token gamma=7 request on same XCD)
    name = (
        f"sglang_v41_fp8_sparse_t{TPW}_s{SPLITS}"
        + (f"_xcd{xcds}" if XCD_SWIZ else "")
        + ("_mxfp8" if quant else "_bf16")
    )

    @fx.struct
    class Shared:
        lut: fx.Array[fx.Int64, 256, 32]
        o: fx.Array[fx.Int32, O_SLOTS * 4, 16]
        ml: fx.Array[fx.Float32, NW * TPW * 2 * 64, 16]
        ticket: fx.Array[fx.Int32, NW, 16]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_max_topk: fx.Int32,
        i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32,
        i32_page_size: fx.Int32,
        i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32,
        i32_stride_ti_b: fx.Int32,
        i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32,
        i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32,
        i32_tile: fx.Int32,
        f32_c: fx.Float32,
        f32_v_scale: fx.Float32,
        arg_q: fx.Int64,
        arg_k_pay: fx.Int64,
        arg_r2t: fx.Int64,
        arg_topk: fx.Int64,
        arg_seq: fx.Int64,
        arg_slot_ids: fx.Int64,
        arg_lut: fx.Int64,
        arg_out: fx.Int64,
        arg_part: fx.Int64,
        arg_cnt: fx.Int64,
        arg_qc: fx.Int64,
        arg_qs: fx.Int64,
        i64_part_bytes: fx.Int64,
        i32_n_wg: fx.Int32,
        i32_per_xcd: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        raw_bx = fx.block_idx.x
        zsp = fx.block_idx.z if const_expr(SPLITS > 1) else fx.Int32(0)
        if const_expr(XCD_SWIZ):
            bidx = (raw_bx % fx.Int32(8)) * i32_per_xcd + (raw_bx // fx.Int32(8))
        else:
            bidx = raw_bx

        if bidx < i32_n_wg:
            kvh = fx.Int32(0)
            lane = tx % 64
            w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            n, g = lane % 16, lane // 16

            lp = _global_i32_ptr(arg_lut)
            lut_w = Vec.from_elements([fx.Int32(lp[tx * 2]), fx.Int32(lp[tx * 2 + 1])], fx.Int32)
            smem.lut.ptr[tx] = lut_w.bitcast(fx.Int64)[0]

            seq_p = _global_i32_ptr(arg_seq)
            sid_p = _global_i32_ptr(arg_slot_ids)
            topk_p = _global_i32_ptr(arg_topk)
            ms64 = fx.Int64(i32_max_slots)
            neg_inf = fx.Float32(float("-inf"))

            lds = fx.logical_divide(
                fx.make_view(fx.recast_iter(fx.Int32, smem.o.ptr), fx.make_layout(O_SLOTS * 4, 1)),
                fx.make_layout(4, 1),
            )
            lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            qr = buffer_ops.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_stride_qb) * 2
            )
            qp = fx.recast_iter(fx.Int64, smem.o.ptr)

            diag, lim = [], []
            for t in range_constexpr(TPW):
                tok_g = bidx * TPW + t
                ok_t = tok_g < i32_rows
                tc = ok_t.select(tok_g, fx.Int32(0))
                raw_seq = fx.Int32(seq_p[tc])
                sl = (raw_seq < i32_max_kv_len).select(raw_seq, i32_max_kv_len)
                sl = ok_t.select(sl, fx.Int32(0))
                has_tok = sl > fx.Int32(0)
                pos = has_tok.select(sl - fx.Int32(1), fx.Int32(0))
                raw_sid = fx.Int64(fx.Int32(sid_p[tc]))
                sid_t = ((raw_sid + ms64) % ms64).to(fx.Int32)
                r2t_diag = fx.Int64(sid_t) * fx.Int64(i32_stride_r2t_b) + fx.Int64((pos // BLK) * BLK)
                raw_db = _global_i64_i32_load(arg_r2t, r2t_diag)
                d_pg = (((fx.Int64(raw_db) + ms64) % ms64).to(fx.Int32)) // i32_page_size
                diag.append(fx.Int32(fx.rocdl.readfirstlane(T.i32, has_tok.select(d_pg, fx.Int32(-2)))))
                lim.append(fx.Int32(fx.rocdl.readfirstlane(T.i32, has_tok.select(pos % BLK - w * KPW, fx.Int32(-1)))))

            if w < fx.Int32(TPW):
                tok_q = bidx * TPW + w
                tc_q = (tok_q < i32_rows).select(tok_q, fx.Int32(0))
                q_row = (tc_q * i32_stride_qb + (kvh * HG + n) * i32_stride_qh) // 2 + g * 16
                for ks in range_constexpr(NKS):
                    vals = Vec(buffer_ops.buffer_load(qr, q_row + ks * 4, vec_width=4, dtype=fx.Int32)).bitcast(fx.BFloat16).to(fx.Float32)
                    packed = _pack_fp8_i64(
                        [vals[j].maximumf(fx.Float32(-448.0)).minimumf(fx.Float32(448.0)) for j in (0, 2, 4, 6, 1, 3, 5, 7)]
                    )
                    qp[(w * NKS + ks) * 64 + lane] = packed
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()

            k_row0 = w * KPW + 8 * (n // 4) + (n % 4)
            k_base_v = k_row0 * 16 + g * 4
            ksc_base_v = (_K_SC_OFF // 4) + k_row0 * 2 + (g // 2)
            k_sel = (g % 2) * 0x02020202 + 0x05040100

            v_base_v = (_V_PAY_OFF // 4) + (w * KPW + 8 * g) * 16 + n
            q_id = n % 4
            vs_tok0 = w * KPW + 8 * g + 2 * q_id
            vsc_base_v = (_V_SC_OFF // 4) + vs_tok0 * 2 + (n // 8)
            v_sel = ((n // 4) % 2) * 0x02020202 + 0x05010400

            def load_page_g(pg, live_flag):
                pr = buffer_ops.create_buffer_resource_from_addr(
                    arg_k_pay + fx.Int64(pg) * fx.Int64(_SLAB_BYTES),
                    num_records_bytes=live_flag.select(fx.Int64(_SLAB_BYTES), fx.Int64(0)),
                )
                kd0 = fx.Vector(_buf_load_off(pr, k_base_v, vec_width=4, soffset_bytes=0))
                kd1 = fx.Vector(_buf_load_off(pr, k_base_v, vec_width=4, soffset_bytes=4 * 64))
                raw = [kd0[i] for i in range_constexpr(4)] + [kd1[i] for i in range_constexpr(4)]
                raw.append(fx.Int32(_buf_load_off(pr, ksc_base_v, vec_width=1, soffset_bytes=0)))
                raw.append(fx.Int32(_buf_load_off(pr, ksc_base_v, vec_width=1, soffset_bytes=4 * 8)))
                for k in range_constexpr(8):
                    raw.append(fx.Int32(_buf_load_off(pr, v_base_v, vec_width=1, soffset_bytes=k * 64)))
                raw.append(fx.Int32(_buf_load_off(pr, vsc_base_v, vec_width=1, soffset_bytes=0)))
                raw.append(fx.Int32(_buf_load_off(pr, vsc_base_v, vec_width=1, soffset_bytes=8)))
                return raw

            lane_in = lane < fx.Int32(ACTIVE_LANES)
            lane_c = lane_in.select(lane, fx.Int32(0))
            lane_tok = bidx * TPW + lane_c // SLOTS_PER_SPLIT
            lane_slot = zsp * SLOTS_PER_SPLIT + (lane_c % SLOTS_PER_SPLIT)
            lane_tok_ok = lane_in & (lane_tok < i32_rows)
            lane_tc = lane_tok_ok.select(lane_tok, fx.Int32(0))
            l_raw_seq = fx.Int32(seq_p[lane_tc])
            l_seq = (l_raw_seq < i32_max_kv_len).select(l_raw_seq, i32_max_kv_len)
            l_raw_sid = fx.Int64(fx.Int32(sid_p[lane_tc]))
            l_sid = ((l_raw_sid + ms64) % ms64).to(fx.Int32)
            blk = fx.Int32(
                topk_p[kvh * i32_stride_ti_h + lane_tc * i32_stride_ti_b + (lane_slot < i32_max_topk).select(lane_slot, fx.Int32(0))]
            )
            c_tok = blk * BLK
            lane_blk_ok = lane_tok_ok & (lane_slot < i32_max_topk) & (blk >= 0) & (c_tok < l_seq)
            r2t_l = fx.Int64(l_sid) * fx.Int64(i32_stride_r2t_b) + fx.Int64(lane_blk_ok.select(c_tok, fx.Int32(0)))
            raw_lb = _global_i64_i32_load(arg_r2t, r2t_l)
            l_pg = (((fx.Int64(raw_lb) + ms64) % ms64).to(fx.Int32)) // i32_page_size
            lane_page = lane_blk_ok.select(l_pg, fx.Int32(-1))

            valid = fx.Int64(fx.rocdl.ballot(T.i64, lane_page >= 0))
            first = (valid != fx.Int64(0)).select(fx.Int32(fx.math.cttz(valid).to(fx.Int32)), fx.Int32(0))

            def page_at_g(mask):
                idx = (mask != fx.Int64(0)).select(fx.Int32(fx.math.cttz(mask).to(fx.Int32)), first)
                pg = fx.Int32(fx.rocdl.readlane(T.i32, lane_page, idx))
                return (pg >= 0).select(pg, fx.Int32(0))

            page0 = page_at_g(valid)
            raw0 = load_page_g(page0, valid != fx.Int64(0))
            fx.rocdl.sched_barrier(0)

            def tab_g(sc):
                val = fx.Int64(smem.lut.ptr[sc])
                lp_g = Vec.from_elements([val], fx.Int64).bitcast(fx.Int32)
                return [lp_g[0], lp_g[1]]

            def dq8_g(c, t_tab):
                even = _perm(t_tab[1], t_tab[0], c & fx.Int32(0x07070707)) ^ ((c << 4) & fx.Int32(-2139062144))
                odd = _perm(t_tab[1], t_tab[0], c.shrui(fx.Int32(4)) & fx.Int32(0x07070707)) ^ (c & fx.Int32(-2139062144))
                return Vec.from_elements([even, odd], fx.Int32).bitcast(fx.Int64)[0]

            def dequant_g(raw):
                ks_packed = _perm(raw[9], raw[8], k_sel)
                kt = [tab_g(ks_packed.shrui(fx.Int32(8 * i)) & fx.Int32(0xFF)) for i in range_constexpr(4)]
                kf = [[dq8_g(raw[st * 4 + ks], kt[st * 2 + ks // 2]) for ks in range_constexpr(NKS)] for st in range_constexpr(2)]
                both = _perm(raw[19], raw[18], v_sel)
                shift = fx.Int32(16 * ((n % 4) // 2))
                vt = []
                for j in range_constexpr(4):
                    sp = _quad_lane(both, j).shrui(shift)
                    vt.append(tab_g(sp & fx.Int32(0xFF)))
                    vt.append(tab_g(sp.shrui(fx.Int32(8)) & fx.Int32(0xFF)))
                z = []
                for k in range_constexpr(8):
                    c = raw[10 + k]
                    tk = vt[k]
                    ev = _perm(tk[1], tk[0], c & fx.Int32(0x07070707)) ^ ((c << 4) & fx.Int32(-2139062144))
                    od = _perm(tk[1], tk[0], c.shrui(fx.Int32(4)) & fx.Int32(0x07070707)) ^ (c & fx.Int32(-2139062144))
                    z.append([ev, od])
                words = [[fx.Int32(0), fx.Int32(0)] for _ in range_constexpr(8)]
                for par in range_constexpr(2):
                    for half in range_constexpr(2):
                        a, b, c, d = [z[4 * half + k][par] for k in range_constexpr(4)]
                        u0 = _perm(b, a, fx.Int32(0x05010400))
                        u1 = _perm(b, a, fx.Int32(0x07030602))
                        v0 = _perm(d, c, fx.Int32(0x05010400))
                        v1 = _perm(d, c, fx.Int32(0x07030602))
                        vals = [
                            _perm(v0, u0, fx.Int32(0x05040100)),
                            _perm(v0, u0, fx.Int32(0x07060302)),
                            _perm(v1, u1, fx.Int32(0x05040100)),
                            _perm(v1, u1, fx.Int32(0x07060302)),
                        ]
                        for i in range_constexpr(4):
                            words[par + 2 * i][half] = vals[i]
                vf = [Vec.from_elements(wd, fx.Int32).bitcast(fx.Int64)[0] for wd in words]
                return kf, vf

            zero4 = Vec.filled(4, 0.0, fx.Float32)
            key_off = [8 * g + 4 * st + e for st in range_constexpr(2) for e in range_constexpr(4)]
            q_all = [
                [fx.Int64(qp[(t * NKS + ks) * 64 + lane]) for ks in range_constexpr(NKS)]
                for t in range_constexpr(TPW)
            ]

            hit_mask = fx.Int64((1 << SLOTS_PER_SPLIT) - 1)
            init = [valid, page0]
            init += [neg_inf for _ in range_constexpr(TPW)]
            init += [fx.Float32(0.0) for _ in range_constexpr(TPW)]
            init += [zero4 for _ in range_constexpr(TPW * NDT)]
            init += raw0
            init += [neg_inf for _ in range_constexpr(TPW)]
            n_st = 2 + 2 * TPW + TPW * NDT
            results = init
            rem_test = valid
            while rem_test != fx.Int64(0):
                st_ = results
                rem = fx.Int64(st_[0])
                page = fx.Int32(st_[1])
                m = [fx.Float32(st_[2 + t]) for t in range_constexpr(TPW)]
                l_run = [fx.Float32(st_[2 + TPW + t]) for t in range_constexpr(TPW)]
                o = [[Vec(st_[2 + 2 * TPW + t * NDT + dt]) for dt in range_constexpr(NDT)] for t in range_constexpr(TPW)]
                raw = [fx.Int32(st_[n_st + i]) for i in range_constexpr(RAW)]
                r_run = [fx.Float32(st_[n_st + RAW + t]) for t in range_constexpr(TPW)]

                duplicates = fx.Int64(fx.rocdl.ballot(T.i64, lane_page == page))
                rem = rem & ~duplicates
                page_next = page_at_g(rem)
                raw_next = load_page_g(page_next, rem != fx.Int64(0))
                kf, vf = dequant_g(raw)
                hits = duplicates
                for t in range_constexpr(TPW):
                    m_t, r_t, l_t, o_t = m[t], r_run[t], l_run[t], o[t]
                    if (hits.shrui(fx.Int64(SLOTS_PER_SPLIT * t)) & hit_mask) != fx.Int64(0):
                        qf = q_all[t]
                        a = []
                        for st in range_constexpr(2):
                            acc_k = _mfma128(_join4(kf[st]), _join4(qf), zero4)
                            a += [acc_k[e] for e in range_constexpr(4)]
                        if page == diag[t]:
                            a = [(key_off[i] <= lim[t]).select(a[i], neg_inf) for i in range_constexpr(8)]
                        mx = a[0]
                        for i in range_constexpr(1, 8):
                            mx = _maxf_nn(mx, a[i])
                        mc = _xlane4(mx, _maxf_nn) * f32_c
                        r_t = _maxf_nn(r_t, mc)
                        m_new = (mc == neg_inf).select(m_t, _maxf_nn(mc, r_t - fx.Float32(REF_SPAN)))
                        m_use = (m_new == neg_inf).select(fx.Float32(0.0), m_new)
                        alpha = _exp2(m_t - m_use)
                        p = [_exp2(fx.math.fma(x, f32_c, -m_use)) for x in a]
                        ps = p[0]
                        for i in range_constexpr(1, 8):
                            ps = ps + p[i]
                        l_t = l_t * alpha + ps
                        pf = _pack_fp8_i64([x * fx.Float32(P_SCALE) for x in p])
                        av = Vec.filled(4, alpha, fx.Float32)
                        o_t = [_mfma_fp8(vf[dt], pf, o_t[dt] * av) for dt in range_constexpr(NDT)]
                        m_t = m_new
                    m[t], r_run[t], l_run[t], o[t] = m_t, r_t, l_t, o_t
                results = [rem, page_next] + m + l_run + [x for tok_o in o for x in tok_o] + raw_next + r_run
                rem_test = rem

            ml = smem.ml.ptr
            for t in range_constexpr(TPW):
                ml[((w * TPW + t) * 2) * 64 + lane] = fx.Float32(results[2 + t])
                ml[((w * TPW + t) * 2 + 1) * 64 + lane] = fx.Float32(results[2 + TPW + t])
            fx.gpu.barrier()

            acc = [zero4 for _ in range_constexpr(NDT)]
            t_owner = (w < fx.Int32(TPW)).select(w, fx.Int32(0))
            ms = [fx.Float32(ml[((ww * TPW + t_owner) * 2) * 64 + lane]) for ww in range_constexpr(NW)]
            big_raw = ms[0]
            for ww in range_constexpr(1, NW):
                big_raw = _maxf_nn(big_raw, ms[ww])
            big = (big_raw == neg_inf).select(fx.Float32(0.0), big_raw)
            wt = [fx.Float32(fx.math.exp2(ms[ww] - big)) for ww in range_constexpr(NW)]
            l_tot = fx.Float32(0.0)
            for ww in range_constexpr(NW):
                l_tot = l_tot + fx.Float32(ml[((ww * TPW + t_owner) * 2 + 1) * 64 + lane]) * wt[ww]
            l_tot = _xlane4(l_tot, lambda a, b: a + b)

            for rnd in range_constexpr(ROUNDS):
                for tt in range_constexpr(TPW):
                    for dd in range_constexpr(DT_PER_ROUND):
                        dt = rnd * DT_PER_ROUND + dd
                        r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                        ri = 2 + 2 * TPW + tt * NDT + dt
                        r.store(Vec(results[ri]).bitcast(fx.Int32))
                        fx.copy(lds_atom, r, fx.slice(lds, (None, ((w * TPW + tt) * DT_PER_ROUND + dd) * 64 + lane)))
                fx.gpu.barrier()
                if w < fx.Int32(TPW):
                    for ww in range_constexpr(NW):
                        wv = Vec.filled(4, wt[ww], fx.Float32)
                        for dd in range_constexpr(DT_PER_ROUND):
                            dt = rnd * DT_PER_ROUND + dd
                            r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                            o_tile = ((ww * TPW + t_owner) * DT_PER_ROUND + dd) * 64 + lane
                            fx.copy(lds_atom, fx.slice(lds, (None, o_tile)), r)
                            acc[dt] = acc[dt] + Vec(r.load()).bitcast(fx.Float32) * wv
                if const_expr(ROUNDS > 1) and const_expr(rnd == 0):
                    fx.gpu.barrier()

            if w < fx.Int32(TPW):
                tok = bidx * TPW + w
                if tok < i32_rows:
                    if const_expr(SPLITS == 1):
                        inv = (l_tot > fx.Float32(0.0)).select(
                            f32_v_scale / (l_tot * fx.Float32(P_SCALE)), fx.Float32(0.0)
                        )
                        if const_expr(quant):
                            _store_q_sglang(arg_qc, arg_qs, i32_rows, i32_tile, tok, kvh, lane, acc, inv)
                        else:
                            _store_out_sglang(arg_out, i32_rows, i32_stride_ob, i32_stride_oh, tok, kvh, lane, acc, inv)
                    else:
                        part_r = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=i64_part_bytes)
                        row_f = (tok * SPLITS + zsp) * 64 + lane
                        for dt in range_constexpr(NDT):
                            buffer_ops.buffer_store(
                                acc[dt].bitcast(fx.Int32), part_r, row_f * PART_F + dt * 4, cache_modifier=AGENT_SCOPE
                            )
                        buffer_ops.buffer_store(
                            Vec.from_elements([_bits(big_raw), _bits(l_tot)], fx.Int32),
                            part_r,
                            row_f * PART_F + NDT * 4,
                            cache_modifier=AGENT_SCOPE,
                        )
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        if lane == 0:
                            smem.ticket.ptr[w] = _global_atomic_add(arg_cnt + fx.Int64(tok) * 4, 1)
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        if fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(smem.ticket.ptr[w]))) == SPLITS - 1:
                            other_sp = fx.Int32(1) - zsp
                            other_rf = (tok * SPLITS + other_sp) * 64 + lane
                            oml = Vec(
                                buffer_ops.buffer_load(
                                    part_r, other_rf * PART_F + NDT * 4, vec_width=2, dtype=fx.Int32, cache_modifier=AGENT_SCOPE
                                )
                            )
                            obig = _as_f32(oml[0])
                            ol = _as_f32(oml[1])
                            top = _maxf_nn(big_raw, obig)
                            top = (top == neg_inf).select(fx.Float32(0.0), top)
                            w_me = fx.Float32(fx.math.exp2(big_raw - top))
                            w_ot = fx.Float32(fx.math.exp2(obig - top))
                            l_all = l_tot * w_me + ol * w_ot
                            inv_all = (l_all > fx.Float32(0.0)).select(
                                f32_v_scale / (l_all * fx.Float32(P_SCALE)), fx.Float32(0.0)
                            )
                            wv_me = Vec.filled(4, w_me, fx.Float32)
                            wv_ot = Vec.filled(4, w_ot, fx.Float32)
                            acc_all = []
                            for dt in range_constexpr(NDT):
                                ovec = Vec(
                                    buffer_ops.buffer_load(
                                        part_r, other_rf * PART_F + dt * 4, vec_width=4, dtype=fx.Int32, cache_modifier=AGENT_SCOPE
                                    )
                                ).bitcast(fx.Float32)
                                acc_all.append(acc[dt] * wv_me + ovec * wv_ot)
                            if const_expr(quant):
                                _store_q_sglang(arg_qc, arg_qs, i32_rows, i32_tile, tok, kvh, lane, acc_all, inv_all)
                            else:
                                _store_out_sglang(arg_out, i32_rows, i32_stride_ob, i32_stride_oh, tok, kvh, lane, acc_all, inv_all)
                            if lane == 0:
                                cnt_p = _global_i32_ptr(arg_cnt + fx.Int64(tok) * 4)
                                cnt_p[0] = fx.Int32(0)

    @flyc.jit
    def launch(
        i32_rows: fx.Int32, i32_max_topk: fx.Int32, i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32, i32_page_size: fx.Int32, i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32, i32_stride_ti_b: fx.Int32, i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32, i32_stride_ob: fx.Int32, i32_stride_oh: fx.Int32,
        i32_tile: fx.Int32, f32_c: fx.Float32, f32_v_scale: fx.Float32,
        arg_q: fx.Int64, arg_k_pay: fx.Int64, arg_r2t: fx.Int64, arg_topk: fx.Int64,
        arg_seq: fx.Int64, arg_slot_ids: fx.Int64, arg_lut: fx.Int64,
        arg_out: fx.Int64, arg_part: fx.Int64, arg_cnt: fx.Int64,
        arg_qc: fx.Int64, arg_qs: fx.Int64, i64_part_bytes: fx.Int64,
        i32_gx: fx.Int32, i32_n_wg: fx.Int32, i32_per_xcd: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            i32_rows, i32_max_topk, i32_max_kv_len, i32_max_slots, i32_page_size,
            i32_stride_r2t_b, i32_stride_ti_h, i32_stride_ti_b, i32_stride_qb,
            i32_stride_qh, i32_stride_ob, i32_stride_oh, i32_tile, f32_c, f32_v_scale,
            arg_q, arg_k_pay, arg_r2t, arg_topk, arg_seq, arg_slot_ids, arg_lut,
            arg_out, arg_part, arg_cnt, arg_qc, arg_qs, i64_part_bytes,
            i32_n_wg, i32_per_xcd,
        ).launch(grid=(i32_gx, 1, SPLITS), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


@functools.cache
def _split_buffers(device: torch.device):
    part = torch.empty(MAX_SPLIT_ROWS * MAX_SPLITS * 64 * PART_F, dtype=torch.float32, device=device)
    cnt = torch.zeros(MAX_SPLIT_ROWS, dtype=torch.int32, device=device)
    return part, cnt


def _tail_schedule(rows: int, topk: int, cus: int, xcds: int):
    heavy = (rows // cus) * cus
    tail = rows - heavy
    if tail == 0:
        return heavy, 0, 1, heavy
    best_cost, best_s = None, 1
    for s in range(1, MAX_TAIL_SPLITS + 1):
        per = -(-topk // s)
        if s > 1 and per < 2:
            break
        rounds = -(-(tail * s) // cus)
        cost = rounds * (per + (1 if s > 1 else 0))
        if best_cost is None or cost < best_cost:
            best_cost, best_s = cost, s
    tpx = -(-tail // xcds)
    return heavy, tpx, best_s, heavy + xcds * tpx * best_s


@torch.no_grad()
def flash_decode_nvfp4_fp8(
    q: torch.Tensor,
    k_cache,
    v_cache,
    req_to_token: torch.Tensor,
    seq_lens: torch.Tensor,
    slot_ids: torch.Tensor,
    block_size: int,
    topk_idx: torch.Tensor,
    sm_scale: float,
    v_scale: float,
    out_quant: str = "",
    *,
    mode: str = "auto",
    splits_override: int | None = None,
    xcds_override: int | None = None,
    xcd_group: int | None = None,
    out_bufs=None,
):
    """V26 FP8-MFMA drop-in sparse decode on SGLang's 18,432 B single-slab KV layout."""
    batch_size = q.shape[0]
    quant = out_quant == "mxfp8_o"
    if quant:
        if out_bufs is None:
            codes, scales, tile = mx_gemm.prequant_buffers(batch_size, 6144, 2048, q.device)
            if not tile:
                codes = codes[:batch_size]
            codes = codes.view(torch.float8_e4m3fn)
        else:
            codes, scales, tile = out_bufs
        out = q
        tile_flag = 16 if tile else 0
    else:
        out = torch.empty_like(q) if out_bufs is None else out_bufs
        codes, scales, tile_flag = q, q, 0

    lut = nvfp4_e4m3_lut(q.device)
    stream = torch.cuda.current_stream()
    max_topk = topk_idx.shape[2]
    max_kv_len = req_to_token.shape[1]
    max_slots = k_cache.payload.shape[0] * k_cache.page_size

    xcds = initialize_xcd_topology() if xcds_override is None else xcds_override
    cus = torch.cuda.get_device_properties(q.device).multi_processor_count

    use_dual_auto = (
        mode == "auto"
        and os.getenv("M31_V27_SPARSE_DUAL", "1") != "0"
        and xcds == 8
        and splits_override is None
        and max_topk <= TOPK_QUAD
        and batch_size >= 705
    )
    if use_dual_auto or mode in ("dual", "dual_x0", "dual_s2", "dual_s2_x0", "quad_x8", "quad_s2", "quad_s2_x0"):
        eff_mode = "dual" if use_dual_auto else mode
        tpw = 2 if eff_mode.startswith("dual") else 4
        sp = 2 if "_s2" in eff_mode else 1
        xc = 0 if eff_mode.endswith("_x0") else 8
        n_wg = (batch_size + tpw - 1) // tpw
        if xc == 8:
            req_wgs = 8 // tpw
            per_xcd = (((n_wg + 7) // 8 + req_wgs - 1) // req_wgs) * req_wgs
            gx = 8 * per_xcd
        else:
            per_xcd = n_wg
            gx = n_wg
        part, cnt = _split_buffers(q.device)
        exe = compile_sglang_fp8_sparse_group(tok_per_wg=tpw, splits=sp, quant=quant, xcds=xc)
        _run_compiled(
            exe,
            batch_size, max_topk, max_kv_len, max_slots, k_cache.page_size,
            req_to_token.stride(0), topk_idx.stride(0), topk_idx.stride(1),
            q.stride(0), q.stride(1), out.stride(0), out.stride(1), tile_flag,
            float(sm_scale * _LOG2E), float(v_scale),
            q.data_ptr(), k_cache.payload.data_ptr(), req_to_token.data_ptr(),
            topk_idx.data_ptr(), seq_lens.data_ptr(), slot_ids.data_ptr(), lut.data_ptr(),
            out.data_ptr(), part.data_ptr(), cnt.data_ptr(), codes.data_ptr(), scales.data_ptr(),
            part.numel() * 4, gx, n_wg, per_xcd, stream,
        )
        return (codes, scales, batch_size) if quant else out

    use_quad = (mode == "quad") or (mode == "auto" and batch_size >= 705 and max_topk <= TOPK_QUAD)
    if use_quad:
        gx = (batch_size + TOK_PER_WG - 1) // TOK_PER_WG
        exe = compile_sglang_fp8_sparse_quad(quant=quant)
        _run_compiled(
            exe,
            batch_size, max_topk, max_kv_len, max_slots, k_cache.page_size,
            req_to_token.stride(0), topk_idx.stride(0), topk_idx.stride(1),
            q.stride(0), q.stride(1), out.stride(0), out.stride(1), tile_flag,
            float(sm_scale * _LOG2E), float(v_scale),
            q.data_ptr(), k_cache.payload.data_ptr(), req_to_token.data_ptr(),
            topk_idx.data_ptr(), seq_lens.data_ptr(), slot_ids.data_ptr(), lut.data_ptr(),
            out.data_ptr(), codes.data_ptr(), scales.data_ptr(), gx, stream,
        )
        return (codes, scales, batch_size) if quant else out

    part, cnt = _split_buffers(q.device)

    use_tail = False
    heavy, tpx = 0, 0
    if xcd_group is None:
        eff_xg = 1 if (mode == "auto" and xcds == 8 and batch_size <= 32 and os.getenv("M31_V28_SPARSE_LOWBS", "1") != "0") else 8
    else:
        eff_xg = xcd_group
    if splits_override is not None:
        splits = splits_override
        if xcds == 8:
            gx = ((batch_size + 7) // 8) * 8 if eff_xg == 1 else ((batch_size + 63) // 64) * 64
        else:
            gx = batch_size
    elif mode == "tail" or (mode == "auto" and xcds == 8 and batch_size > cus and batch_size <= 408):
        heavy, tpx, splits, gx = _tail_schedule(batch_size, max_topk, cus, xcds)
        use_tail = splits > 1 and tpx > 0 and xcds * tpx <= MAX_SPLIT_ROWS
        if not use_tail:
            splits = 1
            gx = ((batch_size + 63) // 64) * 64
    else:
        if batch_size <= 32 and eff_xg == 1:
            splits = 8
        elif batch_size <= 64:
            splits = 4
        elif batch_size <= 128:
            splits = 2
        elif batch_size <= 192:
            splits = 4
        else:
            splits = 1
        if batch_size > MAX_SPLIT_ROWS:
            splits = 1
        if xcds == 8:
            gx = ((batch_size + 7) // 8) * 8 if eff_xg == 1 else ((batch_size + 63) // 64) * 64
        else:
            gx = batch_size

    prefetch = (not use_tail) and (gx * splits <= cus)
    exe = compile_sglang_fp8_sparse_decode(
        splits=splits, xcds=xcds, quant=quant, tail=use_tail, prefetch=prefetch,
        xcd_group=eff_xg,
    )
    _run_compiled(
        exe,
        batch_size, max_topk, max_kv_len, max_slots, k_cache.page_size,
        req_to_token.stride(0), topk_idx.stride(0), topk_idx.stride(1),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1), tile_flag,
        float(sm_scale * _LOG2E), float(v_scale),
        q.data_ptr(), k_cache.payload.data_ptr(), req_to_token.data_ptr(),
        topk_idx.data_ptr(), seq_lens.data_ptr(), slot_ids.data_ptr(), lut.data_ptr(),
        out.data_ptr(), part.data_ptr(), cnt.data_ptr(), codes.data_ptr(), scales.data_ptr(),
        part.numel() * 4, gx, heavy, tpx, stream,
    )
    return (codes, scales, batch_size) if quant else out
