# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Three-query NVFP4 sparse prefill union with the fp8 query, K / V and chunk-P rule of ``fp8/kernel.py`` (gfx950).

Four waves attend 32 keys each and three queries share each dequantized page. Two 48 KiB LDS exchanges combine the
dimension halves in wave order; the fourth wave contributes partials and joins every barrier but stores nothing.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .flydsl_utils import (
    _as_f32,
    _dequant_fp8,
    _exp2,
    _global_i32_ptr,
    _join4,
    _load_page,
    _maxf_nn,
    _mfma128,
    _mfma_fp8,
    _pack_fp8,
    _page_offsets,
    _pk_bf16,
    _pk_fp8,
    _xlane4,
    _xlane4_or,
)

BLK = 128  # tokens per page (one sparse block)
D = 128
HG = 16  # query heads per KV head = the MFMA N dimension
NW = 4  # waves per workgroup; wave w owns keys [KPW w, KPW w + KPW) of every page
KPW = BLK // NW
TOK_PER_WG = 3  # query tokens per workgroup (served at Hkv 1, T 1088-1536)
assert TOK_PER_WG == 3
TOPK__16 = 16  # selected pages per token
NDT = D // 16  # d-tiles of O^T
NKS = D // 32  # k-steps of S^T
TINY_F32 = 1.1754943508222875e-38
PACK_ROW_PER_HEAD = 132
RAW = 2 * 4 + 1 + 8 + 2  # NVFP4 dwords a lane loads per page
M_FLOOR = -8.0e37  # Finite initial references remove the per-chunk -inf-to-zero select.
REF_SPAN = 32.0  # a P chunk's reference is >= the running max - REF_SPAN (decode's)


def compile_nvfp4_fp8mfma_gqa16_d128_p128_top16_tq3_dsplit(pack=False, rounds=2, quant=False, q_bf16=False):
    """Three-query FP8 union with a dimension-split output combine."""
    wpe = 2
    assert rounds == 2
    name = "nvfp4_fp8mfma_sparse_gqa16_d128_p128_top16_tq3"
    name += ("_pack" if pack else "_quant" if quant else "") + ("_qbf16" if q_bf16 else "")
    name += "_dsplit"

    @fx.struct
    class Shared:
        # the NVFP4 -> E4M3 table at LDS offset 0, so a lookup address is the scale byte x 8 (one SDWA shift); LLVM
        # places each field by alignment, then size (both descending), so the table's larger alignment puts it first
        lut: fx.Array[fx.Int64, 256, 32]
        o: fx.Array[fx.Int32, NW * TOK_PER_WG * (NDT // 2) * 64 * 4, 16]
        ml: fx.Array[fx.Float32, NW * TOK_PER_WG * 2 * 64]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        arg_q: fx.Int64,  # [T, H, 128] packed E4M3 bytes
        arg_cache: fx.Int64,  # [pages, 2 Hkv, 128, 72] uint8
        arg_topk: fx.Int64,  # [Hkv, T, 16] int32 logical blocks, -1 = none
        arg_bt: fx.Int64,  # [reqs, stride] int32
        arg_req: fx.Int64,  # [T] int32
        arg_pos: fx.Int64,  # [T] int32
        arg_out: fx.Int64,  # [T, H, 128] bf16 (quant: the codes)
        arg_ks: fx.Int64,  # fp32 global K scale
        arg_vs: fx.Int64,  # fp32 global V scale
        arg_lut: fx.Int64,
        arg_pack: fx.Int64,
        i32_T: fx.Int32,
        i32_H: fx.Int32,
        i32_hkv: fx.Int32,
        i32_topk_hs: fx.Int32,  # topk stride over KV heads (elements)
        i32_bt_s: fx.Int32,
        i32_page_byte: fx.Int32,  # cache page stride (bytes)
        f32_c: fx.Float32,  # sm_scale * log2(e)
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        lp = _global_i32_ptr(arg_lut)
        lut_word = Vec.from_elements(
            [fx.Int32(lp[tx * 2 + i]) for i in range_constexpr(2)], fx.Int32
        )
        smem.lut.ptr[tx] = lut_word.bitcast(fx.Int64)[0]
        bidx, kvh = fx.block_idx.x, fx.block_idx.y
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n, g = lane % 16, lane // 16
        topk = _global_i32_ptr(arg_topk)
        bt = _global_i32_ptr(arg_bt)
        req_p = _global_i32_ptr(arg_req)
        pos_p = _global_i32_ptr(arg_pos)
        f32p = fx.PointerType.get(
            T.f32, address_space=fx.AddressSpace.Global, alignment=4
        )
        c = f32_c * fx.Float32(fx.inttoptr(f32p, fx.Int64(arg_ks))[0])
        v_scale = fx.Float32(fx.inttoptr(f32p, fx.Int64(arg_vs))[0])
        neg_inf = fx.Float32(float("-inf"))
        topk_base__0 = kvh * i32_topk_hs

        lds = fx.logical_divide(
            fx.make_view(
                fx.recast_iter(fx.Int32, smem.o.ptr),
                fx.make_layout(NW * TOK_PER_WG * (NDT // 2) * 64 * 4, 1),
            ),
            fx.make_layout(4, 1),
        )
        lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        qr = buffer_ops.create_buffer_resource_from_addr(
            arg_q, num_records_bytes=fx.Int64(i32_T) * fx.Int64(i32_H) * D * (2 if q_bf16 else 1)
        )

        # Q occupies the combine's LDS during the page loop
        qp = fx.recast_iter(fx.Int64, smem.o.ptr)
        # per token: its own block's page, the causal limit on this wave's key offsets
        diag, lim = [], []
        for t in range_constexpr(TOK_PER_WG):
            tok = bidx * TOK_PER_WG + t
            ok = tok < i32_T
            tc = ok.select(tok, fx.Int32(0))
            pos = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(pos_p[tc])))
            req = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(req_p[tc])))
            diag.append(
                fx.Int32(
                    fx.rocdl.readfirstlane(
                        T.i32, fx.Int32(bt[req * i32_bt_s + pos // BLK])
                    )
                )
            )
            lim.append(pos % BLK - w * KPW)
        # waves 0-2 stage one query each; every wave reads all three from LDS
        tq = w
        tok_q = bidx * TOK_PER_WG + tq
        tc_q = (tok_q < i32_T).select(tok_q, fx.Int32(0))
        q_row = (tc_q * i32_H + kvh * HG + n) * (D // 4) + g * 8
        if w < TOK_PER_WG:
            for ks in range_constexpr(NKS):
                if const_expr(q_bf16):
                    vals = Vec(buffer_ops.buffer_load(qr, q_row * 2 + ks * 4,
                        vec_width=4, dtype=fx.Int32)).bitcast(fx.BFloat16).to(fx.Float32)
                    packed = _pack_fp8([vals[j].maximumf(fx.Float32(-448.0)).minimumf(fx.Float32(448.0))
                        for j in (0,2,4,6,1,3,5,7)])
                else:
                    packed = Vec(buffer_ops.buffer_load(qr, q_row + ks * 2,
                        vec_width=2, dtype=fx.Int32)).bitcast(fx.Int64)[0]
                qp[(tq * NKS + ks) * 64 + lane] = packed
        # the Q and LUT writes share the barrier after the first page load

        offs = _page_offsets(i32_hkv, kvh, w, n, g)

        def load_page(page):
            return _load_page(page, arg_cache, i32_page_byte, *offs)

        # lane = (token lane // 16, slot lane % 16): the page it selected (-1: none)
        lane_tok = bidx * TOK_PER_WG + lane // TOPK__16
        lane_tok_ok = (lane_tok < i32_T) & (lane // TOPK__16 < TOK_PER_WG)
        lane_tok_clamped = lane_tok_ok.select(lane_tok, fx.Int32(0))
        blk = fx.Int32(
            topk[topk_base__0 + lane_tok_clamped * TOPK__16 + lane % TOPK__16]
        )
        lane_blk_ok = lane_tok_ok & (blk >= 0)
        lane_page = fx.Int32(
            bt[
                fx.Int32(req_p[lane_tok_clamped]) * i32_bt_s
                + lane_blk_ok.select(blk, fx.Int32(0))
            ]
        )
        lane_page = lane_blk_ok.select(lane_page, fx.Int32(-1))
        # the union in lane order; the walk drops every lane of the page it visits
        valid = fx.Int64(fx.rocdl.ballot(T.i64, lane_page >= 0))
        first = (valid != fx.Int64(0)).select(
            fx.Int32(fx.math.cttz(valid).to(fx.Int32)), fx.Int32(0)
        )

        def page_at(mask):
            """Page of the lowest union lane left in ``mask`` (the first page again when it is empty)."""
            idx = (mask != fx.Int64(0)).select(
                fx.Int32(fx.math.cttz(mask).to(fx.Int32)), first
            )
            pg = fx.Int32(fx.rocdl.readlane(T.i32, lane_page, idx))
            return (pg >= 0).select(pg, fx.Int32(0))

        page0 = page_at(valid)
        raw0 = load_page(page0)
        fx.rocdl.sched_barrier(0)
        fx.gpu.barrier()  # Q / LUT ready; the first page is already in flight
        umask = valid

        zero4 = Vec.filled(4, 0.0, fx.Float32)
        # page offset of S^T tile st, row 4 g + e within this wave's 32 keys
        key_off = [
            8 * g + 4 * st + e for st in range_constexpr(2) for e in range_constexpr(4)
        ]
        # the whole packed query tile stays in registers (8 per query and lane) after the Q / LUT barrier: reloading it
        # at each selected page puts an LDS wait right before the score MFMAs; two workgroups per CU still fit
        q_all = [
            [fx.Int64(qp[(t * NKS + ks) * 64 + lane]) for ks in range_constexpr(NKS)]
            for t in range_constexpr(TOK_PER_WG)
        ]
        # iteration u loads page u + 1 and dequantizes page u
        init = [umask, page0]
        init += [fx.Float32(M_FLOOR) for _ in range_constexpr(TOK_PER_WG)] + [
            fx.Float32(0.0) for _ in range_constexpr(TOK_PER_WG)
        ]
        init += [zero4 for _ in range_constexpr(TOK_PER_WG * NDT)]
        init += raw0
        init += [fx.Float32(M_FLOOR) for _ in range_constexpr(TOK_PER_WG)]  # running maxima
        n_st = 2 + 2 * TOK_PER_WG + TOK_PER_WG * NDT
        results = init
        rem_test = umask
        while rem_test != fx.Int64(0):
            st_ = results
            rem = fx.Int64(st_[0])
            page = fx.Int32(st_[1])
            m = [fx.Float32(st_[2 + t]) for t in range_constexpr(TOK_PER_WG)]
            l_run = [
                fx.Float32(st_[2 + TOK_PER_WG + t]) for t in range_constexpr(TOK_PER_WG)
            ]
            o = [
                [
                    Vec(st_[2 + 2 * TOK_PER_WG + t * NDT + dt])
                    for dt in range_constexpr(NDT)
                ]
                for t in range_constexpr(TOK_PER_WG)
            ]
            raw = [fx.Int32(st_[n_st + i]) for i in range_constexpr(RAW)]
            r_run = [fx.Float32(st_[n_st + RAW + t]) for t in range_constexpr(TOK_PER_WG)]
            duplicates = fx.Int64(fx.rocdl.ballot(T.i64, lane_page == page))
            rem = rem & ~duplicates
            page_next = page_at(rem)
            raw_next = load_page(page_next)
            kf, vf = _dequant_fp8(raw, smem)
            hits = duplicates
            for t in range_constexpr(TOK_PER_WG):
                m_t, r_t, l_t, o_t = m[t], r_run[t], l_run[t], o[t]
                if (
                    hits.shrui(fx.Int64(TOPK__16 * t))
                    & fx.Int64(0xFFFF)
                ) != fx.Int64(0):
                    qf = q_all[t]
                    a = []
                    for st in range_constexpr(2):
                        acc = _mfma128(_join4(kf[st]), _join4(qf), zero4)
                        a += [acc[e] for e in range_constexpr(4)]
                    if page == diag[t]:
                        a = [
                            (key_off[i] <= lim[t]).select(a[i], neg_inf)
                            for i in range_constexpr(8)
                        ]
                    mx = a[0]
                    for i in range_constexpr(1, 8):
                        mx = _maxf_nn(mx, a[i])
                    # maxima in scaled units: max(a) * c == max(a * c) (c > 0); P against its chunk's own max (this
                    # wave's 32 keys of the page, ``reference.fp8_chunk_attend``), O and the sum against the last
                    # chunk's, at most REF_SPAN below the running max
                    mc = _xlane4(mx, _maxf_nn) * c
                    r_t = _maxf_nn(r_t, mc)
                    m_new = (mc == neg_inf).select(
                        m_t, _maxf_nn(mc, r_t - fx.Float32(REF_SPAN))
                    )
                    alpha = _exp2(m_t - m_new)
                    p = [_exp2(fx.math.fma(x, c, -m_new)) for x in a]
                    ps = p[0]
                    for i in range_constexpr(1, 8):
                        ps = ps + p[i]
                    l_t = l_t * alpha + ps
                    pf = _pack_fp8([x * fx.Float32(448.0) for x in p])
                    # alpha is exactly 1 unless some row's reference moved: rescale only then
                    if fx.Int64(fx.rocdl.ballot(T.i64, m_new != m_t)) != fx.Int64(0):
                        av = Vec.filled(4, alpha, fx.Float32)
                        o_t = [x * av for x in o_t]
                    o_t = [_mfma_fp8(vf[dt], pf, o_t[dt]) for dt in range_constexpr(NDT)]
                    m_t = m_new
                m[t], r_run[t], l_run[t], o[t] = m_t, r_t, l_t, o_t
            state = (
                [rem, page_next] + m + l_run + [x for token_out in o for x in token_out] + raw_next
                + r_run
            )
            results = state
            rem_test = rem

        # the 48 KiB partial tile serves twice, once per half of D; three waves finalize one query each
        ml = smem.ml.ptr
        for t in range_constexpr(TOK_PER_WG):
            ml[((w * TOK_PER_WG + t) * 2) * 64 + lane] = fx.Float32(results[2 + t])
            ml[((w * TOK_PER_WG + t) * 2 + 1) * 64 + lane] = fx.Float32(
                results[2 + TOK_PER_WG + t]
            )
        fx.gpu.barrier()  # ML ready and every wave past its Q reads
        t = (w < TOK_PER_WG).select(w, fx.Int32(0))
        ms = [
            fx.Float32(ml[((ww * TOK_PER_WG + t) * 2) * 64 + lane])
            for ww in range_constexpr(NW)
        ]
        big = ms[0]
        for ww in range_constexpr(1, NW):
            big = _maxf_nn(big, ms[ww])
        big = (big == neg_inf).select(fx.Float32(0.0), big)
        wt = [
            fx.Float32(fx.math.exp2(ms[ww] - big)) for ww in range_constexpr(NW)
        ]
        l_tot = fx.Float32(0.0)
        for ww in range_constexpr(NW):
            l_w = ml[((ww * TOK_PER_WG + t) * 2 + 1) * 64 + lane]
            l_tot = l_tot + fx.Float32(l_w) * wt[ww]
        l_tot = _xlane4(l_tot, lambda a, b: a + b)
        inv = (l_tot > fx.Float32(0.0)).select(
            v_scale / (l_tot * fx.Float32(448.0)), fx.Float32(0.0)
        )
        acc = [zero4 for _ in range_constexpr(NDT)]
        for rnd in range_constexpr(2):
            for tt in range_constexpr(TOK_PER_WG):
                for dd in range_constexpr(NDT // 2):
                    dt = rnd * (NDT // 2) + dd
                    r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    ri = 2 + 2 * TOK_PER_WG + tt * NDT + dt
                    r.store(Vec(results[ri]).bitcast(fx.Int32))
                    fx.copy(
                        lds_atom,
                        r,
                        fx.slice(
                            lds,
                            (None, ((w * TOK_PER_WG + tt) * (NDT // 2) + dd) * 64 + lane),
                        ),
                    )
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
                fx.gpu.barrier()  # all reads complete before overwriting the tile
        # lane (n, g) holds dims 8 (4 g + e) + dt of head n: dims [32 g, 32 g + 32) in order
        tok = bidx * TOK_PER_WG + t
        words = [
            [
                _pk_bf16(acc[2 * j][e] * inv, acc[2 * j + 1][e] * inv)
                for j in range_constexpr(4)
            ]
            for e in range_constexpr(4)
        ]
        if const_expr(pack or quant):
            # the lane's 32 dims are one MXFP8 group of the bf16 output (``reference.mxfp8_quantize``)
            xs = []
            for e in range_constexpr(4):
                for j in range_constexpr(4):
                    xs.append(_as_f32(words[e][j] << 16))
                    xs.append(_as_f32(words[e][j] & fx.Int32(-65536)))
            amax = fx.Float32(TINY_F32)
            for x in xs:
                amax = fx.arith.maximumf(amax, fx.math.absf(x))
            lg = fx.math.log2(amax / fx.Float32(448.0))
            sb = fx.math.ceil(lg) + fx.Float32(127.0)
            sb = fx.arith.minimumf(
                fx.arith.maximumf(sb, fx.Float32(0.0)), fx.Float32(254.0)
            )
            rs = fx.Float32(fx.math.exp2(fx.Float32(127.0) - sb))
            dws = []
            for b in range_constexpr(8):
                x4 = [x * rs for x in xs[4 * b : 4 * b + 4]]
                lo = _pk_fp8(x4[0], x4[1], fx.Int32(0), False)
                dws.append(_pk_fp8(x4[2], x4[3], lo, True))
            if const_expr(quant):
                k_row = i32_H * D
                head = kvh * HG + n
                qcr = buffer_ops.create_buffer_resource_from_addr(
                    arg_out, num_records_bytes=fx.Int64(i32_T) * fx.Int64(k_row)
                )
                q_off = (tok * k_row + head * D + g * 32) // 4
                for h in range_constexpr(2):
                    val = Vec.from_elements(dws[4 * h : 4 * h + 4], fx.Int32)
                    buffer_ops.buffer_store(
                        val, qcr, q_off + h * 4, mask=(tok < i32_T) & (w < TOK_PER_WG)
                    )
                # AITER scales: [M / 32, K / 256, 4, 16, 2, 2]
                gi = head * 4 + g
                s_off = (
                    (
                        (((tok // 32) * (k_row // 256) + gi // 8) * 4 + gi % 4)
                        * 16
                        + tok % 16
                    )
                    * 2
                    + (gi % 8) // 4
                ) * 2 + (tok % 32) // 16
                rows32 = (i32_T + 31) // 32 * 32
                qsr = buffer_ops.create_buffer_resource_from_addr(
                    arg_pack,
                    num_records_bytes=fx.Int64(rows32) * fx.Int64(k_row // 32),
                )
                buffer_ops.buffer_store(
                    sb.to(fx.Int32).to(fx.Int8), qsr, s_off, mask=(tok < i32_T) & (w < TOK_PER_WG)
                )
            else:
                row_dw = i32_H * (PACK_ROW_PER_HEAD // 4)
                pack_bytes = (
                    fx.Int64(i32_T) * fx.Int64(i32_H) * PACK_ROW_PER_HEAD
                )
                packr = buffer_ops.create_buffer_resource_from_addr(
                    arg_pack, num_records_bytes=pack_bytes
                )
                p_row = tok * row_dw + (kvh * HG + n) * (D // 4) + g * 8
                for h in range_constexpr(2):
                    val = Vec.from_elements(dws[4 * h : 4 * h + 4], fx.Int32)
                    buffer_ops.buffer_store(
                        val, packr, p_row + h * 4, mask=(tok < i32_T) & (w < TOK_PER_WG)
                    )
                # the head's four scale bytes: one dword after the codes
                sdw = _xlane4_or(sb.to(fx.Int32) << (g * 8))
                buffer_ops.buffer_store(
                    sdw,
                    packr,
                    tok * row_dw + i32_H * (D // 4) + kvh * HG + n,
                    mask=((tok < i32_T) & (w < TOK_PER_WG)) & (g == 0),
                )
        else:
            outr = buffer_ops.create_buffer_resource_from_addr(
                arg_out,
                num_records_bytes=fx.Int64(i32_T) * fx.Int64(i32_H) * (D * 2),
            )
            o_row = (tok * i32_H + kvh * HG + n) * (D // 2) + g * 16
            for e in range_constexpr(4):
                val = Vec.from_elements(words[e], fx.Int32)
                buffer_ops.buffer_store(
                    val, outr, o_row + e * 4, mask=(tok < i32_T) & (w < TOK_PER_WG)
                )

    @flyc.jit
    def launch_fp8_tq3_walk(
        arg_q: fx.Int64,
        arg_cache: fx.Int64,
        arg_topk: fx.Int64,
        arg_bt: fx.Int64,
        arg_req: fx.Int64,
        arg_pos: fx.Int64,
        arg_out: fx.Int64,
        arg_ks: fx.Int64,
        arg_vs: fx.Int64,
        arg_lut: fx.Int64,
        arg_pack: fx.Int64,
        i32_T: fx.Int32,
        i32_H: fx.Int32,
        i32_hkv: fx.Int32,
        i32_topk_hs: fx.Int32,
        i32_bt_s: fx.Int32,
        i32_page_b: fx.Int32,
        f32_c: fx.Float32,
        stream: fx.Stream,
    ):
        kernel(
            arg_q,
            arg_cache,
            arg_topk,
            arg_bt,
            arg_req,
            arg_pos,
            arg_out,
            arg_ks,
            arg_vs,
            arg_lut,
            arg_pack,
            i32_T,
            i32_H,
            i32_hkv,
            i32_topk_hs,
            i32_bt_s,
            i32_page_b,
            f32_c,
            value_attrs={
                "rocdl.waves_per_eu": wpe,
                "rocdl.flat_work_group_size": "256,256",
            },
        ).launch(
            grid=((i32_T + TOK_PER_WG - 1) // TOK_PER_WG, i32_hkv, 1),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch_fp8_tq3_walk.kernel_name = name
    return launch_fp8_tq3_walk
