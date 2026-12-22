# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""M31 token-major reduce-insert derived from the pinned AKR implementation."""

from sgl_amd_mono.ops.common.warm_up import launcher

import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import BFloat16, Float32, T
from flydsl.expr.typing import Vector as Vec
from flydsl._mlir.dialects import llvm as _llvm

from sgl_amd_mono.ops.attention.minimax_m31.nvfp4.mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128.kernel_cooperative import (
    _lds_ptr,
    _lds_rmw,
    _lds_wait,
)

from sgl_amd_mono.ops.attention.minimax_m31.nvfp4.norm_rope_insert_d128_rot64_p128.kernel import (
    BLK,
    F448,
    F448N,
    PRELOAD_HINTS,
    D,
    _bf16x4,
    _bits,
    _f32,
    _gptr,
    _iq_fp8,
    _k_scale_off,
    _maxnum,
    _minnum,
    _pk_bf16,
    _quant4,
    _e4m3_value,
    _rsq,
    _xor_lane,
    _xsum,
)

NW = 4  # slots (waves) per workgroup


@launcher
def compile_reduce_insert(tp: int, sk: int):
    """``tp``: token pairs per norm / RoPE wave (1 for decode; prefill keeps more
    loads in flight). ``sk``: the GEMM's split-K (1 = the out_slab fp32 store of
    a no-split row). V runs in workgroups of its own, 8 tokens each: every V wave sums and quantizes its token
    pair's rows and the pair 8 rows on (halo) once into LDS, and a run's first token packs the run from LDS
    (instead of each V lane loading and quantizing the 8 rows a run can cover, as the standalone insert does:
    -1.3..-1.8% on the chain at 65-256 rows, bitwise)."""
    nq, nkv, niq, rotary_dim = 16, 1, 1, 64
    assert tp == 1 and sk == 1
    assert 1 <= sk <= 8
    NR = nq + nkv + 1 + niq  # slots that norm + rope
    ROW = (nq + 2 * nkv + niq + 1) * D  # qkv row (elements)
    HALF = rotary_dim // 2
    SIDE = nkv * BLK * 72  # one side of a main page (bytes)
    TPW = 2 * tp  # tokens per wave
    name = (
        f"mxfp8_qkv_norm_rope_nvfp4_insert_reduce_d128_p128_q{nq}_kv{nkv}_iq{niq}"
        f"_rot{rotary_dim}_pairs{tp}_s{sk}"
    )
    USE_TABLE = sk == 1
    name += "_sg_msa_ordered_bf16"
    if USE_TABLE:
        name += "_paired_rope"
    # Whole four-head CTAs keep the sixteen q heads together and the three non-q heads together. The last
    # head slot is padding: every load/store that depends on its row uses ``s < NR`` in ``lives`` below.
    SN = 20  # norm / RoPE wave slots per 2 * tp tokens; V workgroups still come first
    name += "_heads20"
    if sk == 3:
        name += "_vhalo_cta"

    # the first loads' arguments lead: the first 56 bytes arrive preloaded in SGPRs
    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_n: fx.Int32,
        i32_cs_rows: fx.Int32,
        arg_slab: fx.Int64,  # [n, ROW] contiguous BF16
        arg_pos: fx.Int64,  # positions [n] i64
        arg_slot: fx.Int64,  # main slots [n] i64, -1 skips
        arg_islot: fx.Int64,  # index slots [n] i64, -1 skips
        arg_cs: fx.Int64,  # cos_sin_cache [i32_cs_rows, rotary_dim] bf16
        arg_qw: fx.Int64,  # norm weights [128] bf16: q, k, index-q, index-k
        arg_kw: fx.Int64,
        arg_iqw: fx.Int64,
        arg_ikw: fx.Int64,
        arg_q: fx.Int64,  # q_out [n, nq * 128] bf16
        arg_iq: fx.Int64,  # index_q_out rows of niq * 128 e4m3, row stride i32_iq_st
        arg_kv: fx.Int64,  # main pages [blocks, 2 * nkv, 128, 72] u8, stride i64_kv_st
        arg_idx: fx.Int64,  # index pages [blocks, 128, 72] u8, stride i64_idx_st
        arg_ks: fx.Int64,  # k / v global scales, fp32 scalars
        arg_vs: fx.Int64,
        i64_kv_st: fx.Int64,  # bytes
        i64_idx_st: fx.Int64,  # bytes
        i32_iq_st: fx.Int32,  # bytes
        i32_eps: fx.Int32,  # fp32 bits
    ):
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        # V workgroups first (their run chain is the longest), the norm / RoPE workgroups after them
        n_v_wg = (i32_n + 7) // 8
        wid = (fx.Int32(bx) - n_v_wg) * NW + wave
        s = wid % SN
        hl = lane % 32
        hi16 = (hl & 16) != 0
        dim0 = hl * 4
        toks = [(wid // SN) * TPW + t * 2 + lane // 32 for t in range_constexpr(tp)]
        lives = [(tk < i32_n) & (s < NR) for tk in toks]


        slab = buffer_ops.create_buffer_resource_from_addr(
            arg_slab, num_records_bytes=fx.Int64(i32_n) * (ROW * 2)
        )
        sl_r = buffer_ops.create_buffer_resource_from_addr(
            arg_slot, num_records_bytes=fx.Int64(i32_n) * 8
        )

        def row4(tok, col_elem, live):
            # Four consecutive BF16 values in a pair of dwords.
            raw = Vec(buffer_ops.buffer_load(
                slab, (tok * ROW + col_elem + dim0) // 2,
                vec_width=2, dtype=fx.Int32, mask=live,
            ))
            return _bf16x4(raw)

        if fx.Int32(bx) >= n_v_wg:
            is_q = s < nq
            is_k = (s >= nq) & (s < nq + nkv)
            is_ik = s == nq + nkv
            is_kq = is_k | is_ik
            # the head's column (in heads) of the qkv row
            col = (s <= nq + nkv).select(
                is_ik.select(fx.Int32(nq + 2 * nkv + niq), s),
                s - (nq + nkv + 1) + (nq + 2 * nkv),
            )
            w_addr = is_q.select(
                arg_qw, is_k.select(arg_kw, is_ik.select(arg_ikw, arg_iqw))
            )
            wr = buffer_ops.create_buffer_resource_from_addr(
                w_addr, num_records_bytes=D * 2
            )
            pos_r = buffer_ops.create_buffer_resource_from_addr(
                arg_pos, num_records_bytes=fx.Int64(i32_n) * 8
            )
            isl_r = buffer_ops.create_buffer_resource_from_addr(
                arg_islot, num_records_bytes=fx.Int64(i32_n) * 8
            )
            cs_r = buffer_ops.create_buffer_resource_from_addr(
                arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (rotary_dim * 2)
            )
            es, poss, slots = [], [], []
            for t in range_constexpr(tp):
                if const_expr(sk == 3):
                    es.append(row4(toks[t], col * D, lives[t]))
                poss.append(
                    fx.Int32(
                        buffer_ops.buffer_load(
                            pos_r,
                            toks[t] * 2,
                            vec_width=1,
                            dtype=fx.Int32,
                            mask=lives[t],
                        )
                    )
                )
                slot_value = fx.Int32(-1)
                if const_expr(sk == 1):
                    # Most norm waves are q/index-q and need no slot loads or address arithmetic.
                    if is_kq:
                        kslot = fx.Int32(
                            buffer_ops.buffer_load(
                                sl_r,
                                toks[t] * 2,
                                vec_width=1,
                                dtype=fx.Int32,
                                mask=lives[t] & is_k,
                            )
                        )
                        islot = fx.Int32(
                            buffer_ops.buffer_load(
                                isl_r,
                                toks[t] * 2,
                                vec_width=1,
                                dtype=fx.Int32,
                                mask=lives[t] & is_ik,
                            )
                        )
                        slot_value = is_k.select(kslot, islot)
                else:
                    kslot = fx.Int32(
                        buffer_ops.buffer_load(
                            sl_r,
                            toks[t] * 2,
                            vec_width=1,
                            dtype=fx.Int32,
                            mask=lives[t] & is_k,
                        )
                    )
                    islot = fx.Int32(
                        buffer_ops.buffer_load(
                            isl_r,
                            toks[t] * 2,
                            vec_width=1,
                            dtype=fx.Int32,
                            mask=lives[t] & is_ik,
                        )
                    )
                    slot_value = is_k.select(kslot, islot)
                slots.append(slot_value)
            w = _bf16x4(
                Vec(buffer_ops.buffer_load(wr, hl * 2, vec_width=2, dtype=fx.Int32))
            )
            first = dim0 < HALF
            in_rope = dim0 < rotary_dim
            ib = first.select(dim0, dim0 - HALF)
            css = []
            for t in range_constexpr(tp):
                if const_expr(sk == 1):
                    # NeoX pairs (lanes h and h^8) share a cache row. Read cosine in one lane, sine in its
                    # partner, then exchange raw bf16 words; the arithmetic and its rounding remain unchanged.
                    raw = Vec(buffer_ops.buffer_load(
                        cs_r, (poss[t] * rotary_dim + dim0) // 2, vec_width=2,
                        dtype=fx.Int32, mask=lives[t] & in_rope,
                    ))
                    other = [_xor_lane(raw[i], HALF // 4, hi16) for i in range_constexpr(2)]
                    cosv = Vec.from_elements([first.select(raw[i], other[i]) for i in range_constexpr(2)], fx.Int32)
                    sinv = Vec.from_elements([first.select(other[i], raw[i]) for i in range_constexpr(2)], fx.Int32)
                    css.append((_bf16x4(cosv), _bf16x4(sinv)))
                else:
                    cs_off = (poss[t] * rotary_dim + ib) // 2
                    css.append(
                        (
                            _bf16x4(
                                Vec(
                                    buffer_ops.buffer_load(
                                        cs_r,
                                        cs_off,
                                        vec_width=2,
                                        dtype=fx.Int32,
                                        mask=lives[t] & in_rope,
                                    )
                                )
                            ),
                            _bf16x4(
                                Vec(
                                    buffer_ops.buffer_load(
                                        cs_r,
                                        cs_off + HALF // 2,
                                        vec_width=2,
                                        dtype=fx.Int32,
                                        mask=lives[t] & in_rope,
                                    )
                                )
                            ),
                        )
                    )
            if const_expr(sk == 1):
                # Issue position-dependent cache reads before the slab reads in this specialization.
                es = [row4(toks[t], col * D, lives[t]) for t in range_constexpr(tp)]
            eps = i32_eps.bitcast(fx.Float32)
            qvs = []  # every pair first, so the scheduler can interleave them
            for t in range_constexpr(tp):
                cos, sin = css[t]
                e = es[t]
                # SGLang chunk pair order in the four-elements-per-lane layout.
                # Combine columns 8 apart with one rounded low square and one FMA.
                lower = (hl & 2) == 0
                ss_parts = []
                for i in range_constexpr(4):
                    peer = _xor_lane(_bits(e[i]), 2, hi16).bitcast(fx.Float32)
                    lo_val = lower.select(e[i], peer)
                    hi_val = lower.select(peer, e[i])
                    folded = fx.math.fma(hi_val, hi_val, lo_val * lo_val)
                    ss_parts.append(_xsum(folded, 1))
                # Distances 2, 1 stay in registers. Then chunk and quarter sums.
                ss = (ss_parts[0] + ss_parts[2]) + (ss_parts[1] + ss_parts[3])
                for m in (4, 8, 16):
                    ss = _xsum(ss, m)
                r = _rsq(fx.math.fma(ss, fx.Float32(0.0078125), eps))
                nrm = [
                    (e[i] * r) * (fx.Float32(1.0) + w[i]) for i in range_constexpr(4)
                ]
                out = []
                for i in range_constexpr(4):
                    pr = _xor_lane(_bits(nrm[i]), HALF // 4, hi16).bitcast(fx.Float32)
                    ps = pr * sin[i]
                    roped = fx.math.fma(nrm[i], cos[i], first.select(-ps, ps))
                    out.append(in_rope.select(roped, nrm[i]))
                lo, hi = _pk_bf16(out[0], out[1]), _pk_bf16(out[2], out[3])
                qvs.append(Vec.from_elements([lo, hi], fx.Int32))
            if is_q:
                q_r = buffer_ops.create_buffer_resource_from_addr(
                    arg_q, num_records_bytes=fx.Int64(i32_n) * (nq * D * 2)
                )
                for t in range_constexpr(tp):
                    buffer_ops.buffer_store(
                        qvs[t],
                        q_r,
                        toks[t] * (nq * D // 2) + s * (D // 2) + hl * 2,
                        mask=lives[t],
                    )
            if s > nq + nkv:
                iq_r = buffer_ops.create_buffer_resource_from_addr(
                    arg_iq, num_records_bytes=fx.Int64(i32_n) * fx.Int64(i32_iq_st)
                )
                iq_col = (s - (nq + nkv + 1)) * D
                for t in range_constexpr(tp):
                    f = [
                        _minnum(_maxnum(x, _f32(F448N)), _f32(F448))
                        for x in _bf16x4(qvs[t])
                    ]
                    word = _iq_fp8(
                        f[2], f[3], _iq_fp8(f[0], f[1], fx.Int32(0), False), True
                    )
                    buffer_ops.buffer_store(
                        word,
                        iq_r,
                        toks[t] * i32_iq_st + iq_col + dim0,
                        mask=lives[t],
                        offset_is_bytes=True,
                    )
            if is_kq:
                gs = is_k.select(
                    fx.Float32(_gptr(arg_ks, T.f32, 4)[0]), fx.Float32(1.0)
                )
                inv_gs = fx.Float32(1.0) / gs
                quants = [
                    _quant4(_bf16x4(qvs[t]), gs, inv_gs) for t in range_constexpr(tp)
                ]
                aux = buffer_ops.create_buffer_resource_from_addr(
                    arg_q + fx.Int64(i32_n) * (2048 * 2),
                    num_records_bytes=fx.Int64(i32_n) * (3 * D * 2))
                plane = is_k.select(fx.Int32(0), fx.Int32(2))
                for t in range_constexpr(tp):
                    off = (plane * i32_n + toks[t]) * (D // 2) + hl * 2
                    buffer_ops.buffer_store(qvs[t], aux, off, mask=lives[t])
                h = s - nq
                grp = hl // 4
                for t in range_constexpr(tp):
                    slot = slots[t]
                    tp_ = slot & (BLK - 1)
                    page = is_k.select(
                        arg_kv + fx.Int64(slot >> 7) * i64_kv_st,
                        arg_idx + fx.Int64(slot >> 7) * i64_idx_st,
                    )
                    d_off = is_k.select(h * (BLK * 64), fx.Int32(0)) + tp_ * 64 + hl * 2
                    s_off = is_k.select(
                        nkv * BLK * 64 + h * (BLK * 8) + tp_ * 8 + grp,
                        BLK * 64 + tp_ * 8 + grp,
                    )
                    d_ptr = _gptr(page + fx.Int64(d_off), T.i16, 2)
                    s_ptr = _gptr(page + fx.Int64(s_off), T.i8, 1)
                    packed = quants[t][0].to(fx.Int16)
                    sf8 = quants[t][1].to(fx.Int8)
                    if lives[t] & (slot >= is_k.select(fx.Int32(1), fx.Int32(0))):
                        d_ptr[0] = packed
                        if hl % 4 == 0:
                            s_ptr[0] = sf8
        else:
            tok = fx.Int32(bx) * 8 + wave * 2 + lane // 32
            live = tok < i32_n
            slot = fx.Int32(buffer_ops.buffer_load(sl_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live))
            vs = fx.Float32(_gptr(arg_vs, T.f32, 4)[0])
            xs = row4(tok, (nq + nkv) * D, live)
            aux_v = buffer_ops.create_buffer_resource_from_addr(
                arg_q + fx.Int64(i32_n) * (2048 * 2),
                num_records_bytes=fx.Int64(i32_n) * (3 * D * 2))
            vo = Vec.from_elements([_pk_bf16(xs[0],xs[1]), _pk_bf16(xs[2],xs[3])], fx.Int32)
            buffer_ops.buffer_store(vo, aux_v, (i32_n + tok) * (D // 2) + hl * 2, mask=live)
            codes, sf = _quant4(xs, vs, fx.Float32(1.0) / vs)
            tp_ = slot & (BLK - 1)
            page = arg_kv + fx.Int64(slot >> 7) * i64_kv_st + fx.Int64(SIDE)
            dp = _gptr(page + fx.Int64(tp_ * 64 + hl * 2), T.i16, 2)
            sp = _gptr(page + fx.Int64(BLK * 64 + tp_ * 8 + hl // 4), T.i8, 1)
            if live & (slot > 0):
                dp[0] = codes.to(fx.Int16)
                if hl % 4 == 0:
                    sp[0] = sf.to(fx.Int8)

    @flyc.jit
    def launch_qkv_reduce_insert(
        arg_slab: fx.Int64,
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
        i32_n: fx.Int32,
        i32_iq_st: fx.Int32,
        i64_kv_st: fx.Int64,
        i64_idx_st: fx.Int64,
        i32_cs_rows: fx.Int32,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        waves = (i32_n + (TPW - 1)) // TPW * SN
        kernel(
            i32_n,
            i32_cs_rows,
            arg_slab,
            arg_pos,
            arg_slot,
            arg_islot,
            arg_cs,
            arg_qw,
            arg_kw,
            arg_iqw,
            arg_ikw,
            arg_q,
            arg_iq,
            arg_kv,
            arg_idx,
            arg_ks,
            arg_vs,
            i64_kv_st,
            i64_idx_st,
            i32_iq_st,
            i32_eps,
        ).launch(
            grid=(fx.Int64((waves + (NW - 1)) // NW + (i32_n + 7) // 8), 1, 1),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch_qkv_reduce_insert.kernel_name = name
    launch_qkv_reduce_insert.compile_hints = PRELOAD_HINTS
    return launch_qkv_reduce_insert

import struct
import torch
from functools import lru_cache
from sgl_amd_mono.ops.common.tensor_shim import _run_compiled
_msa_launcher=lru_cache(maxsize=1)(compile_reduce_insert)

def _reduce(qkv, ins, eps):
    slab, sk = qkv, 1
    (qw, kw, iqw, ikw, cs, pos, slot, islot, kv, idx, ks, vs, q, iq) = ins
    if not (slab.ndim == 2 and slab.shape[1] == 2560 and slab.dtype == torch.bfloat16
            and slab.is_contiguous() and slab.data_ptr() % 16 == 0):
        raise ValueError("Expected contiguous BF16 TP4 projection")
    m = slab.shape[0]
    if not (m >= 1 and sk==1 and q.dtype==torch.bfloat16
            and q.shape==(m,2048) and q.is_contiguous() and q.storage_offset()==0
            and q.untyped_storage().nbytes() == m*2432*2):
        raise ValueError("Require the full live Q/K/V/index-K backing allocation")
    tp = 1
    _run_compiled(
        _msa_launcher(tp, sk),
        slab.data_ptr(), q.data_ptr(), iq.data_ptr(), qw.data_ptr(), kw.data_ptr(), iqw.data_ptr(), ikw.data_ptr(),
        cs.data_ptr(), pos.data_ptr(), slot.data_ptr(), islot.data_ptr(), kv.data_ptr(), idx.data_ptr(), ks.data_ptr(),
        vs.data_ptr(), m, iq.stride(0), kv.stride(0), idx.stride(0), cs.shape[0],
        struct.unpack("<i", struct.pack("<f", eps))[0], torch.cuda.current_stream(),
    )

