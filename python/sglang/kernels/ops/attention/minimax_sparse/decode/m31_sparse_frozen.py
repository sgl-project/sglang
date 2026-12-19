"""Frozen Bit-Exact NVFP4 Sparse Attention Decode for MiniMax M3.1 Flash (gfx950, SGLang Layout).

Drop-in replacement for SGLang's single-chunk `_nvfp4_sparse_decode_kernel`
(`flash_decode_nvfp4_gfx950`, `NUM_TOPK_CHUNKS == 1`, targeting 30 and 32 streams / 240 and 256 rows
and any single-chunk batch width on SGLang's exact 18,432 B NVFP4 page layout).

Exactness guarantee (verified 0/0/0 raw-byte diffs vs stock SGLang Gluon on BF16, fused MXFP8 codes,
UE8M0 scales, and downstream O-projection across all irregular routes and poisoned changed-input
CUDA graph replays):
- Matches SGLang's exact `Q K^T` / `P V` MFMA operand order and FP16 exact NVFP4 dequantization.
- Matches Gluon's exact packed `v_pk_add_f32` stride-2 register sum order:
    `((p0+p2)+(p4+p6)) + ((p1+p3)+(p5+p7))`
- Matches Gluon's exact `v_fmac_f32` online-softmax denominator update `fma(l_t, alpha, p_wave)`.
- Matches Gluon's exact `xor-2` then `xor-1` 4-warp merge tree `(w0+w2)+(w1+w3)` and IEEE `v_div`.

Bit-exact performance optimizations (occ=3, single compiled binary for contiguous 18,432 B slab):
- Single-slab 18,432 B page buffer resource (`pr`) + hardware 12-bit `soffset_bytes` (cuts address
  VGPRs 12 -> 4, eliminates 192 `v_add_u32`/WG, lifts occupancy to `occ=3`; safe 4-buffer fallback
  when K/V caches are non-contiguous or `page_size != 128`).
- XCD8 8-row sibling locality (`row = ((slot_x // 8) * 8 + xcd) * 8 + (slot_x % 8)`).
- Register block table (0 LDS, 0 loop barriers) + single-barrier wave merge (vs Gluon's 16 barriers).
- Quad-DPP 2-load V-scale broadcast + explicit `v_bfi_b32` in-register V nibble transpose.
- Uniform SGPR `cur_nv < 128` full-block fast path + `alpha != 1.0` rescale skip.
- Fast `_mxfp8_group` (`v_cvt_scalef32_pk_fp8_bf16`) fused MXFP8 epilogue (tiled & untiled).
"""
import functools
import os
import torch

_V17_PIPE2 = os.getenv("M31_V17_SPARSE_PIPE2", "0") != "0"

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from amd_kernels.attention.nvfp4_sparse_decode_gqa16_d128_p128_top16.kernel import (
    BLK, D, HG, KPW, NDT, NKS, NW, PRELOAD_HINTS,
    _exp2, _f16x2_e4m3, _global_i32_ptr, _maxf_nn, _mfma, _mxfp8_group,
    _perm, _pk_bf16, _xlane4, dequant_f16, pack_f16,
)
from amd_kernels.gemm.mxfp8_common import gemm as mx_gemm
from amd_kernels.moe.mxfp4_h6144_i768_e128_top4.common.launch import _run_compiled

_LOG2E = 1.4426950408889634
_SLAB_BYTES = 18432
_K_SC_OFF = 8192
_V_PAY_OFF = 9216
_V_SC_OFF = 17408


def _quad_lane(src, j):
    return fx.Int32(
        _rocdl_ops.update_dpp(
            T.i32, _llvm.mlir_undef(T.i32), fx.as_ir_value(src),
            0x55 * j, 0xF, 0xF, True,
        )
    )


def _bfi(mask, a, b):
    return fx.Int32(
        _llvm.inline_asm(
            T.i32,
            [fx.as_ir_value(fx.Int32(mask)), fx.as_ir_value(fx.Int32(a)), fx.as_ir_value(fx.Int32(b))],
            "v_bfi_b32 $0, $1, $2, $3",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


def _msa_pair(codes, dt):
    return Vec(
        fx.rocdl.cvt_scalef32_pk_f16_fp4(
            Vec.make_type(2, fx.Float16),
            fx.as_ir_value(fx.Int32(codes)),
            fx.as_ir_value(fx.Float32(1.0)),
            dt,
        )
    )


def _global_i64_i32_load(addr_i64, idx_i64):
    ptr = _global_i32_ptr(addr_i64 + idx_i64 * fx.Int64(4))
    return fx.Int32(ptr[0])


def _buf_load_off(rsrc, v_elem_off, *, vec_width, soffset_bytes=0):
    return buffer_ops.buffer_load(
        rsrc, v_elem_off, vec_width=vec_width, dtype=fx.Int32,
        soffset_bytes=soffset_bytes,
    )


def is_contiguous_slab(k_cache, v_cache) -> bool:
    if k_cache.page_size != 128 or k_cache.num_heads != 1:
        return False
    pay_page, _, pay_row = k_cache.payload_strides()
    sc_page, _, sc_row = k_cache.scale_strides()
    if pay_page != _SLAB_BYTES or sc_page != _SLAB_BYTES or pay_row != 64 or sc_row != 8:
        return False
    base = k_cache.payload.data_ptr()
    return (
        k_cache.scales.data_ptr() - base == _K_SC_OFF
        and v_cache.payload.data_ptr() - base == _V_PAY_OFF
        and v_cache.scales.data_ptr() - base == _V_SC_OFF
    )


def can_use_neon_sparse_decode(q, k_cache, v_cache, topk_idx, block_size: int, out_quant: str = "") -> bool:
    """Safe dispatch guard matching SGLang's served single-chunk TP4 NVFP4 decode path."""
    if not (
        block_size == 128
        and q.dtype == torch.bfloat16
        and q.ndim == 3
        and q.shape[1] == 16
        and q.shape[2] == 128
        and q.stride(2) == 1
        and q.stride(0) % 2 == 0
        and q.stride(1) % 2 == 0
        and q.data_ptr() % 4 == 0
        and k_cache.num_heads == 1
        and v_cache.num_heads == 1
        and k_cache.page_size % 128 == 0
        and k_cache.payload.stride() == v_cache.payload.stride()
        and k_cache.scales.stride() == v_cache.scales.stride()
        and topk_idx.stride(-1) == 1
        and 1 <= topk_idx.shape[2] <= 64
        and out_quant in ("", "mxfp8_o")
    ):
        return False
    for cache in (k_cache, v_cache):
        ps = cache.payload_strides()
        ss = cache.scale_strides()
        if not (
            ps[2] == 64
            and ss[2] == 8
            and ps[0] % 64 == 0
            and ps[1] % 64 == 0
            and ss[0] % 8 == 0
            and ss[1] % 8 == 0
            and cache.payload.stride(-1) == 1
            and cache.scales.stride(-1) == 1
            and cache.payload.data_ptr() % 16 == 0
            and cache.scales.data_ptr() % 4 == 0
        ):
            return False
    return True


@functools.cache
@launcher
def compile_neon_sparse_decode(*, single_slab: bool = True, quant: bool = True):
    XCDS = 8
    RAW = 20  # K data (8), K scales (2), V data (8), V scales (2)
    name = (
        f"neon_p1_sparse_decode_{'slab' if single_slab else '4buf'}"
        + ("_mxfp8" if quant else "_bf16")
    )

    @fx.struct
    class Shared:
        o: fx.Array[fx.Int32, NW * NDT * 64 * 4, 16]
        ml: fx.Array[fx.Float32, NW * 2 * 64, 16]

    def store_out(arg_out, i32_rows, i32_H, i32_stride_ob, i32_stride_oh, row, kvh, lane, acc):
        n, g = lane % 16, lane // 16
        outr = buffer_ops.create_buffer_resource_from_addr(
            arg_out, num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_stride_ob) * 2
        )
        o_row = (row * i32_stride_ob + (kvh * HG + n) * i32_stride_oh) // 2 + g * 16
        for e in range_constexpr(4):
            val = Vec.from_elements(
                [_pk_bf16(acc[2 * j][e], acc[2 * j + 1][e]) for j in range_constexpr(4)],
                fx.Int32,
            )
            buffer_ops.buffer_store(val, outr, o_row + e * 4, mask=row < i32_rows, cache_modifier=1)

    def store_q(arg_qc, arg_qs, i32_rows, i32_H, i32_tile, row, kvh, lane, acc):
        n, g = lane % 16, lane // 16
        words = [
            _pk_bf16(acc[2 * j][e], acc[2 * j + 1][e])
            for e in range_constexpr(4)
            for j in range_constexpr(4)
        ]
        dws, sb_f = _mxfp8_group(words)
        sb_i8 = sb_f.to(fx.Int32).to(fx.Int8)
        k_row = i32_H * D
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

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_rows: fx.Int32, i32_max_topk: fx.Int32, i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32, i32_page_size: fx.Int32, i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32, i32_stride_ti_b: fx.Int32, i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32, i32_pay_page: fx.Int32, i32_pay_head: fx.Int32,
        i32_sc_page: fx.Int32, i32_sc_head: fx.Int32, i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32, i32_tile: fx.Int32, f32_qk_scale: fx.Float32,
        f32_v_scale: fx.Float32, arg_q: fx.Int64, arg_k_pay: fx.Int64, arg_k_sc: fx.Int64,
        arg_v_pay: fx.Int64, arg_v_sc: fx.Int64, arg_r2t: fx.Int64, arg_topk: fx.Int64,
        arg_seq: fx.Int64, arg_slot_ids: fx.Int64, arg_out: fx.Int64, arg_qc: fx.Int64,
        arg_qs: fx.Int64, i64_pay_bytes: fx.Int64, i64_sc_bytes: fx.Int64,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        bx = fx.block_idx.x
        kvh = fx.block_idx.y
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n, g = lane % 16, lane // 16

        xcd = bx % XCDS
        slot_x = bx // XCDS
        row = ((slot_x // 8) * XCDS + xcd) * 8 + (slot_x % 8)

        if row < i32_rows:
            seq_p = _global_i32_ptr(arg_seq)
            sid_p = _global_i32_ptr(arg_slot_ids)
            topk_p = _global_i32_ptr(arg_topk)

            raw_seq = fx.Int32(seq_p[row])
            seq_len = (raw_seq < i32_max_kv_len).select(raw_seq, i32_max_kv_len)
            seq_len = fx.Int32(fx.rocdl.readfirstlane(T.i32, seq_len))

            raw_sid = fx.Int64(fx.Int32(sid_p[row]))
            ms64 = fx.Int64(i32_max_slots)
            sid64 = (raw_sid + ms64) % ms64
            sid = fx.Int32(fx.rocdl.readfirstlane(T.i32, sid64.to(fx.Int32)))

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
            page = base_slot // i32_page_size
            row0 = base_slot % i32_page_size
            nvalid_reg = ok.select(seq_len - c_tok, fx.Int32(0))
            if const_expr(single_slab):
                page_reg = page
            else:
                pay_off_reg = page * i32_pay_page + kvh * i32_pay_head + row0 * 16
                sc_off_reg = (page * i32_sc_page + kvh * i32_sc_head + row0 * 8) // 4

            vmask = fx.Int64(fx.rocdl.ballot(T.i64, ok))
            n_v = fx.Int32(fx.math.ctpop(vmask).to(fx.Int32))

            qr = buffer_ops.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_stride_qb) * 2
            )
            q_row = (row * i32_stride_qb + (kvh * HG + n) * i32_stride_qh) // 2 + g * 16
            qf = [
                fx.Vector(
                    buffer_ops.buffer_load(qr, q_row + ks * 4, vec_width=4, dtype=fx.Int32)
                ).bitcast(fx.BFloat16).to(fx.Float16).bitcast(fx.Int32)
                for ks in range_constexpr(NKS)
            ]

            k_sel = (g % 2) * 0x02020202 + 0x05040100
            v_toks = [w * KPW + 4 * g + (j % 4) + 16 * (j // 4) for j in range_constexpr(8)]
            q_id = n % 4
            vs_tok0 = w * KPW + 4 * g + (q_id % 2) * 2 + (q_id // 2) * 16
            v_sel = ((n // 4) % 2) * 0x02020202 + 0x05010400

            if const_expr(single_slab):
                k_base_v = (w * KPW + n) * 16 + g * 4
                v_base_v = (_V_PAY_OFF // 4) + (w * KPW + 4 * g) * 16 + n
                ksc_v = (_K_SC_OFF // 4) + (w * KPW + n) * 2 + g // 2
                vsc_v = (_V_SC_OFF // 4) + vs_tok0 * 2 + n // 8
            else:
                kpr = buffer_ops.create_buffer_resource_from_addr(arg_k_pay, num_records_bytes=i64_pay_bytes)
                ksr = buffer_ops.create_buffer_resource_from_addr(arg_k_sc, num_records_bytes=i64_sc_bytes)
                vpr = buffer_ops.create_buffer_resource_from_addr(arg_v_pay, num_records_bytes=i64_pay_bytes)
                vsr = buffer_ops.create_buffer_resource_from_addr(arg_v_sc, num_records_bytes=i64_sc_bytes)
                k_rows = [w * KPW + 16 * st + n for st in range_constexpr(2)]
                k_load = [r * 16 + g * 4 for r in k_rows]
                k_scale_load = [r * 2 + g // 2 for r in k_rows]
                v_load = [t * 16 + n for t in v_toks]
                vs_load0 = vs_tok0 * 2 + n // 8
                vs_load1 = (vs_tok0 + 1) * 2 + n // 8

            def load_block(p0, p1):
                raw = []
                if const_expr(single_slab):
                    pr = buffer_ops.create_buffer_resource_from_addr(
                        arg_k_pay + fx.Int64(p0) * fx.Int64(_SLAB_BYTES),
                        num_records_bytes=fx.Int64(_SLAB_BYTES),
                    )
                    kd0 = fx.Vector(_buf_load_off(pr, k_base_v, vec_width=4, soffset_bytes=0))
                    kd1 = fx.Vector(_buf_load_off(pr, k_base_v, vec_width=4, soffset_bytes=16 * 64))
                    raw += [kd0[i] for i in range_constexpr(4)] + [kd1[i] for i in range_constexpr(4)]
                    raw.append(fx.Int32(_buf_load_off(pr, ksc_v, vec_width=1, soffset_bytes=0)))
                    raw.append(fx.Int32(_buf_load_off(pr, ksc_v, vec_width=1, soffset_bytes=16 * 8)))
                    for j in range_constexpr(8):
                        tok_off_b = ((j % 4) + 16 * (j // 4)) * 64
                        raw.append(fx.Int32(_buf_load_off(pr, v_base_v, vec_width=1, soffset_bytes=tok_off_b)))
                    raw.append(fx.Int32(_buf_load_off(pr, vsc_v, vec_width=1, soffset_bytes=0)))
                    raw.append(fx.Int32(_buf_load_off(pr, vsc_v, vec_width=1, soffset_bytes=8)))
                else:
                    po, so = p0, p1
                    for st in range_constexpr(2):
                        kd = fx.Vector(buffer_ops.buffer_load(kpr, po + k_load[st], vec_width=4, dtype=fx.Int32))
                        raw += [kd[i] for i in range_constexpr(4)]
                    for st in range_constexpr(2):
                        raw.append(fx.Int32(buffer_ops.buffer_load(ksr, so + k_scale_load[st], vec_width=1, dtype=fx.Int32)))
                    for j in range_constexpr(8):
                        raw.append(fx.Int32(buffer_ops.buffer_load(vpr, po + v_load[j], vec_width=1, dtype=fx.Int32)))
                    raw.append(fx.Int32(buffer_ops.buffer_load(vsr, so + vs_load0, vec_width=1, dtype=fx.Int32)))
                    raw.append(fx.Int32(buffer_ops.buffer_load(vsr, so + vs_load1, vec_width=1, dtype=fx.Int32)))
                return raw

            def dequant_k(raw):
                ks_packed = _perm(raw[9], raw[8], k_sel)
                kf = []
                for st in range_constexpr(2):
                    ks = _f16x2_e4m3(ks_packed, st == 1)
                    kf.append(
                        [
                            Vec.from_elements(
                                dequant_f16(
                                    raw[st * 4 + j],
                                    [
                                        Vec.from_elements([ks[j // 2], ks[j // 2]], fx.Float16)
                                        for _ in range_constexpr(4)
                                    ],
                                ),
                                fx.Int32,
                            )
                            for j in range_constexpr(NKS)
                        ]
                    )
                return kf

            def dequant_v(raw, cur_nv):
                both = _perm(raw[19], raw[18], v_sel)
                sp = []
                need_mask = cur_nv < fx.Int32(128)
                for j in range_constexpr(4):
                    s = _quad_lane(both, j) >> (16 * ((n % 4) // 2))
                    pair = _f16x2_e4m3(s, False)
                    if need_mask:
                        pair = Vec.from_elements(
                            [
                                (v_toks[2 * j] < cur_nv).select(pair[0], fx.Float16(0.0)),
                                (v_toks[2 * j + 1] < cur_nv).select(pair[1], fx.Float16(0.0)),
                            ],
                            fx.Float16,
                        )
                    sp.append(pair)

                even, odd = [], []
                mask = fx.Int32(0x0F0F0F0F)
                for j in range_constexpr(4):
                    x, y = raw[10 + 2 * j], raw[10 + 2 * j + 1]
                    even.append(_bfi(mask, x, y << 4))
                    odd.append(_bfi(mask, x.shrui(fx.Int32(4)), y))
                vf = []
                for dt in range_constexpr(4):
                    for codes in (even, odd):
                        vf.append(
                            Vec.from_elements(
                                [(_msa_pair(codes[j], dt) * sp[j]).bitcast(fx.Int32)[0] for j in range_constexpr(4)],
                                fx.Int32,
                            )
                        )
                return vf

            zero4 = Vec.filled(4, 0.0, fx.Float32)
            neg_inf = fx.Float32(float("-inf"))
            o_lds = fx.logical_divide(
                fx.make_view(fx.recast_iter(fx.Int32, smem.o.ptr), fx.make_layout(NW * NDT * 64 * 4, 1)),
                fx.make_layout(4, 1),
            )
            lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            first = (n_v > 0).select(fx.Int32(fx.math.cttz(vmask).to(fx.Int32)), fx.Int32(0))

            def slot_at(mask):
                return (mask != fx.Int64(0)).select(fx.Int32(fx.math.cttz(mask).to(fx.Int32)), first)

            def offs_of(slot):
                if const_expr(single_slab):
                    pg = fx.Int32(fx.rocdl.readlane(T.i32, page_reg, slot))
                    nv = fx.Int32(fx.rocdl.readlane(T.i32, nvalid_reg, slot))
                    return pg, fx.Int32(0), nv
                po = fx.Int32(fx.rocdl.readlane(T.i32, pay_off_reg, slot))
                so = fx.Int32(fx.rocdl.readlane(T.i32, sc_off_reg, slot))
                nv = fx.Int32(fx.rocdl.readlane(T.i32, nvalid_reg, slot))
                return po, so, nv

            def attend(kf, vf, cur_nv, live, m_t, l_t, o_t):
                a = []
                for st in range_constexpr(2):
                    acc = zero4
                    for ks in range_constexpr(NKS):
                        acc = _mfma(kf[st][ks], qf[ks], acc, True)
                    a += [acc[e] for e in range_constexpr(4)]
                dead = live == fx.Int32(0)
                if dead | (cur_nv < fx.Int32(128)):
                    a = [(dead | (v_toks[i] >= cur_nv)).select(neg_inf, a[i]) for i in range_constexpr(8)]
                mx = _maxf_nn(
                    _maxf_nn(_maxf_nn(a[0], a[1]), _maxf_nn(a[2], a[3])),
                    _maxf_nn(_maxf_nn(a[4], a[5]), _maxf_nn(a[6], a[7])),
                )
                m_new = _maxf_nn(m_t, _xlane4(mx, _maxf_nn) * f32_qk_scale)
                alpha = _exp2(m_t - m_new)
                p = [_exp2(fx.math.fma(x, f32_qk_scale, -m_new)) for x in a]
                # Exact packed v_pk_add_f32 stride-2 sum order matching SGLang Gluon:
                # ((p0+p2)+(p4+p6)) + ((p1+p3)+(p5+p7))
                v02 = Vec.from_elements([p[0], p[1]], fx.Float32) + Vec.from_elements([p[2], p[3]], fx.Float32)
                v46 = Vec.from_elements([p[4], p[5]], fx.Float32) + Vec.from_elements([p[6], p[7]], fx.Float32)
                vp = v02 + v46
                ps = fx.Float32(vp[0]) + fx.Float32(vp[1])
                p_wave = _xlane4(ps, lambda x, y: x + y)
                pf = Vec.from_elements([pack_f16(p[2 * j], p[2 * j + 1]) for j in range_constexpr(4)], fx.Int32)
                av = Vec.filled(4, alpha, fx.Float32)
                if alpha != fx.Float32(1.0):
                    o_t = [o_t[dt] * av for dt in range_constexpr(NDT)]
                o_t = [_mfma(vf[dt], pf, o_t[dt], True) for dt in range_constexpr(NDT)]
                l_new = fx.math.fma(l_t, alpha, p_wave)
                return m_new, l_new, o_t

            s0 = slot_at(vmask)
            p00, p01, _ = offs_of(s0)
            init = [vmask, fx.Float32(-1e30), fx.Float32(0.0)]
            init += [zero4 for _ in range_constexpr(NDT)]
            init += load_block(p00, p01)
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
                _, _, nv_a = offs_of(slot_at(rem))
                rem_b = rem & (rem - fx.Int64(1))
                pb0, pb1, nv_b = offs_of(slot_at(rem_b))
                if const_expr(_V17_PIPE2):
                    raw_b = [fx.Int32(0) for _ in range_constexpr(RAW)]
                    if rem_b != fx.Int64(0):
                        raw_b = load_block(pb0, pb1)
                    fx.rocdl.sched_barrier(0)
                    kf_a = dequant_k(raw_a)
                    vf_a = dequant_v(raw_a, nv_a)
                    res = attend(kf_a, vf_a, nv_a, fx.Int32(1), m_t, l_t, o_t)
                    m_t, l_t, o_t = res[0], res[1], res[2]
                    rem_n = rem_b & (rem_b - fx.Int64(1))
                    pn0, pn1, _ = offs_of(slot_at(rem_n))
                    raw_n = [fx.Int32(0) for _ in range_constexpr(RAW)]
                    if rem_n != fx.Int64(0):
                        raw_n = load_block(pn0, pn1)
                    fx.rocdl.sched_barrier(0)
                    live_b = (rem_b != fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))
                    kf_b = dequant_k(raw_b)
                    vf_b = dequant_v(raw_b, nv_b)
                    res = attend(kf_b, vf_b, nv_b, live_b, m_t, l_t, o_t)
                    m_t, l_t, o_t = res[0], res[1], res[2]
                    state = [rem_n, m_t, l_t] + o_t + raw_n
                else:
                    raw_b = load_block(pb0, pb1)
                    fx.rocdl.sched_barrier(0)
                    kf_a = dequant_k(raw_a)
                    rem_n = rem_b & (rem_b - fx.Int64(1))
                    pn0, pn1, _ = offs_of(slot_at(rem_n))
                    fx.rocdl.sched_barrier(0)
                    raw_n = load_block(pn0, pn1)
                    fx.rocdl.sched_barrier(0)
                    vf_a = dequant_v(raw_a, nv_a)
                    res = attend(kf_a, vf_a, nv_a, fx.Int32(1), m_t, l_t, o_t)
                    m_t, l_t, o_t = res[0], res[1], res[2]
                    live_b = (rem_b != fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))
                    kf_b = dequant_k(raw_b)
                    vf_b = dequant_v(raw_b, nv_b)
                    res = attend(kf_b, vf_b, nv_b, live_b, m_t, l_t, o_t)
                    m_t, l_t, o_t = res[0], res[1], res[2]
                    state = [rem_n, m_t, l_t] + o_t + raw_n
                results = yield [fx.as_ir_value(x) for x in state]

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
                ls = [fx.Float32(ml[(ww * 2 + 1) * 64 + lane]) for ww in range_constexpr(NW)]
                big = _maxf_nn(_maxf_nn(ms[0], ms[2]), _maxf_nn(ms[1], ms[3]))
                f = [_exp2(ms[ww] - big) for ww in range_constexpr(NW)]
                l_sum = (ls[0] * f[0] + ls[2] * f[2]) + (ls[1] * f[1] + ls[3] * f[3])
                has = l_sum > fx.Float32(0.0)
                inv = f32_v_scale / has.select(l_sum, fx.Float32(1.0))
                fw = [Vec.filled(4, f[ww] * inv, fx.Float32) for ww in range_constexpr(NW)]
                acc = []
                for dt in range_constexpr(NDT):
                    o_w = []
                    for ww in range_constexpr(NW):
                        r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                        fx.copy(lds_atom, fx.slice(o_lds, (None, (ww * NDT + dt) * 64 + lane)), r)
                        o_w.append(Vec(r.load()).bitcast(fx.Float32) * fw[ww])
                    acc.append((o_w[0] + o_w[2]) + (o_w[1] + o_w[3]))
                if const_expr(quant):
                    store_q(arg_qc, arg_qs, i32_rows, fx.Int32(HG), i32_tile, row, kvh, lane, acc)
                else:
                    store_out(arg_out, i32_rows, fx.Int32(HG), i32_stride_ob, i32_stride_oh, row, kvh, lane, acc)

    @flyc.jit
    def launch(
        i32_rows: fx.Int32, i32_max_topk: fx.Int32, i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32, i32_page_size: fx.Int32, i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32, i32_stride_ti_b: fx.Int32, i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32, i32_pay_page: fx.Int32, i32_pay_head: fx.Int32,
        i32_sc_page: fx.Int32, i32_sc_head: fx.Int32, i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32, i32_tile: fx.Int32, f32_qk_scale: fx.Float32,
        f32_v_scale: fx.Float32, arg_q: fx.Int64, arg_k_pay: fx.Int64, arg_k_sc: fx.Int64,
        arg_v_pay: fx.Int64, arg_v_sc: fx.Int64, arg_r2t: fx.Int64, arg_topk: fx.Int64,
        arg_seq: fx.Int64, arg_slot_ids: fx.Int64, arg_out: fx.Int64, arg_qc: fx.Int64,
        arg_qs: fx.Int64, i64_pay_bytes: fx.Int64, i64_sc_bytes: fx.Int64,
        i32_gx: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            i32_rows, i32_max_topk, i32_max_kv_len, i32_max_slots, i32_page_size,
            i32_stride_r2t_b, i32_stride_ti_h, i32_stride_ti_b, i32_stride_qb,
            i32_stride_qh, i32_pay_page, i32_pay_head, i32_sc_page, i32_sc_head,
            i32_stride_ob, i32_stride_oh, i32_tile, f32_qk_scale, f32_v_scale,
            arg_q, arg_k_pay, arg_k_sc, arg_v_pay, arg_v_sc, arg_r2t, arg_topk,
            arg_seq, arg_slot_ids, arg_out, arg_qc, arg_qs, i64_pay_bytes, i64_sc_bytes,
        ).launch(grid=(i32_gx, 1, 1), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


@torch.no_grad()
def flash_decode_nvfp4_neon(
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
    out_bufs=None,
):
    """Drop-in bit-exact replacement for SGLang's single-chunk `flash_decode_nvfp4_gfx950`."""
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

    pay_page, pay_head, _ = k_cache.payload_strides()
    sc_page, sc_head, _ = k_cache.scale_strides()
    gx = ((batch_size + 63) // 64) * 64
    exe = compile_neon_sparse_decode(
        single_slab=is_contiguous_slab(k_cache, v_cache),
        quant=quant,
    )
    stream = torch.cuda.current_stream()
    _run_compiled(
        exe,
        batch_size,
        topk_idx.shape[2],
        req_to_token.shape[1],
        k_cache.payload.shape[0] * k_cache.page_size,
        k_cache.page_size,
        req_to_token.stride(0),
        topk_idx.stride(0),
        topk_idx.stride(1),
        q.stride(0),
        q.stride(1),
        pay_page // 4,
        pay_head // 4,
        sc_page,
        sc_head,
        out.stride(0),
        out.stride(1),
        tile_flag,
        float(sm_scale * _LOG2E),
        float(v_scale),
        q.data_ptr(),
        k_cache.payload.data_ptr(),
        k_cache.scales.data_ptr(),
        v_cache.payload.data_ptr(),
        v_cache.scales.data_ptr(),
        req_to_token.data_ptr(),
        topk_idx.data_ptr(),
        seq_lens.data_ptr(),
        slot_ids.data_ptr(),
        out.data_ptr(),
        codes.data_ptr(),
        scales.data_ptr(),
        k_cache.payload.shape[0] * pay_page,
        k_cache.scales.shape[0] * sc_page,
        gx,
        stream,
    )
    if quant:
        return codes, scales, batch_size
    return out
