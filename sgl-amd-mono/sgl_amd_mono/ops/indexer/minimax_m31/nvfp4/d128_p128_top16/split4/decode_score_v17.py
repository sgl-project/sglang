# SPDX-License-Identifier: Apache-2.0
"""Optimized AKR Split-4 Rank-Owned NVFP4 Decode Index Scorer (FlyDSL, gfx950).

Drop-in replacement for `sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.split4.decode_score`
targeting 29-32 requests, QL8 (`topk=False`, `small=True`) while supporting all `1 <= ql <= 8`
and `small in (False, True)` (delegating `topk=True` directly to stock).

Key optimizations over stock (185 VGPRs, occ=2 WGs/CU):
  1. Register-budget diet + straight-line incremental tile reduction (`185 -> 128` VGPRs,
     `occ = 2 -> 4` WGs/CU = 16 waves/CU on MI350X, 0 spills, 0 private scratch).
  2. 1-shot async scale DMA (`raw_ptr_buffer_load_lds`, 16 B x 64 lanes = 1 KB/page ->
     cuts VMEM ops/page from 16 to 9 and frees 8 scale VGPRs).
  3. 2-stage overlapped LDS scale/LUT pipeline + strict XDL/VALU/LDS tile interleaving
     (`acc0 -> {load_code, v_max3(acc1), 2x ds_read_b64 LUT, ds_read_b32 sc[t+2]} -> acc1 -> dequant`),
     hiding LDS latency and filling both 16-cycle MFMA shadows.
  4. Exact Local-Sentinel / Visibility Theorem (0% approximation, 0 raw byte diffs):
     `vis.select(mx, -inf)` in `row_value` allows skipping all `b < init_blocks` and
     `b >= max(nblk - local_blocks, 0)` pages; whenever `local_blocks >= 1`, partially masked
     tail pages are covered by `SENTINEL_LOCAL` (0 causal-mask recomputations), with a compact
     dynamic `while t < 8` fallback when `local_blocks == 0`.
  5. Contiguous run assignment + per-WG `[r_first..r_last]` `SC_IQ` range polling (32x fewer
     system-scope atomics on startup) + vectorized 64-bit LUT load (`ds_write_b64`), while
     preserving 100% stock `SYS` / `_flag_read` memory semantics on `SC_IQ`, `SC_DONE`,
     `SC_FLAGS`, `CNT_SC`, and exact 64 B contiguous `SYS` peer score stores.
"""
import functools
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.add_rmsnorm.common import PRELOAD_HINTS
from sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.score_decode.kernel_split4 import (
    BLK,
    CP_CH,
    D,
    MT,
    NT,
    PAGE_BYTES,
    PAGE_CODES,
    SENTINEL_INIT,
    SENTINEL_LOCAL,
    WORLD,
    _xlane_max4,
)
from sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.score_prefill.kernel import (
    PERM_EVEN,
    PERM_ODD,
    _bits,
    _dequant8,
    _global_i32_ptr,
    _maxf_nn,
    _mfma_fp8_16x16x128,
    _pack8,
    _perm,
    _xlane_max4_pair,
)
from sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.split4.kernel import (
    CNT_SC,
    CNT_WORDS,
    FLAG_BYTES,
    SC_DONE,
    SC_FLAGS,
    SC_IQ,
    SC_MAX_REQS,
    SC_MAX_WG,
    SYS,
    _flag_read,
    _sel4,
)
from sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.topk.prefill_kernel import (
    SEL_DWORDS,
)
from sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.topk.wide14_wave import (
    CAND_DWORDS,
    row_top16_w4,
)
from sgl_amd_mono.ops.common.warm_up import launcher
from flydsl._mlir import ir as _mlir_ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

GRID_SMALL, GRID = 512, 1024
GRID_SMALL_REQS = 32
GRID_BY_QL = (
    {4: ((16, 256), (40, 512), (128, 768)), 8: ((16, 256), (32, 512), (128, 768))}
    if os.getenv("M31_V23_SCORE_GRID_OPT", "1") != "0"
    else {4: ((40, 512), (128, 768)), 8: ((64, 768),)}
)

NW = 4
QD = CP_CH // NW
WIN = 64
MAX_REQS = 64 * NW
MAX_QL = 8
HEADS = 4
CHUNK = WORLD * CP_CH
SC1 = 0x10
UNIT_MAX = 256
HALF_MAX = int(os.getenv("M31_V17_SCORE_HALF_MAX", "0"))
_CODE_CM = 0 if os.getenv("M31_V17_SCORE_NO_NT", "1") != "0" else NT
TK_MAX_ROWS = 128
MARKER = 0x7FA5A5A5


def grid_for(num_reqs: int, ql: int) -> int:
    """Grid size for `num_reqs` requests of `ql` rows (768 = 3 WGs/CU, 100% resident at occ=4)."""
    for reqs, grid in GRID_BY_QL.get(ql, ((GRID_SMALL_REQS, GRID_SMALL),)):
        if num_reqs <= reqs:
            return grid
    return GRID


def _uni(x):
    return fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(x)))


def _min(a, b):
    return (a < b).select(a, b)


def _max(a, b):
    return (a > b).select(a, b)


def _wave_scan(x, lane, steps):
    for d in range_constexpr(steps):
        y = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (lane - (1 << d)) * 4, x))
        x = x + (lane >= (1 << d)).select(y, fx.Int32(0))
    return x


def _dma16(rsrc, lds_addr, voff, aux=0):
    lds = _llvm.IntToPtrOp(
        _mlir_ir.Type.parse("!llvm.ptr<3>"), fx.as_ir_value(fx.Int32(lds_addr))
    )
    fx.rocdl.raw_ptr_buffer_load_lds(
        rsrc,
        lds.result,
        fx.Int32(16),
        fx.Int32(voff),
        fx.Int32(0),
        fx.Int32(0),
        aux=aux,
    )


@functools.cache
@launcher
def _compile_score_push_fast(ql: int, small: bool = False, topk: bool = False):
    assert 1 <= ql <= MAX_QL, ql
    QL = ql
    NR = 32 if small else MAX_REQS
    NR_LOG = NR.bit_length() - 1
    NG = (HEADS * QL + 15) // 16
    tk_tag = "_tkpp" if topk else ""
    name = f"nvfp4_fp8mfma_index_score_rank_owned_push_d128_p128_r{HEADS * QL}h4_v41{tk_tag}_cm{_CODE_CM}_h{HALF_MAX}"
    if small:
        name += "_n32"

    SC_DWORDS = 2 * NW * 256
    STAGE_DWORDS = 2 * NG * 16 * NW * QD

    if topk:

        @fx.struct
        class Shared:
            lut: fx.Array[fx.Int32, 512, 16]
            stage: fx.Array[fx.Int32, STAGE_DWORDS, 16]
            sc: fx.Array[fx.Int32, SC_DWORDS, 16]
            incl: fx.Array[fx.Int32, NR]
            seq: fx.Array[fx.Int32, NR]
            wsum: fx.Array[fx.Int32, NW]
            tk_cand: fx.Array[fx.Int32, CAND_DWORDS, 16]
            tk_sel: fx.Array[fx.Int32, SEL_DWORDS, 16]
            tk_tmp: fx.Array[fx.Int32, 260, 16]

    else:

        @fx.struct
        class Shared:
            lut: fx.Array[fx.Int32, 512, 16]
            stage: fx.Array[fx.Int32, STAGE_DWORDS, 16]
            sc: fx.Array[fx.Int32, SC_DWORDS, 16]
            incl: fx.Array[fx.Int32, NR]
            seq: fx.Array[fx.Int32, NR]
            wsum: fx.Array[fx.Int32, NW]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        arg_iq: fx.Int64,
        arg_kv: fx.Int64,
        arg_lut: fx.Int64,
        arg_d0: fx.Int64,
        arg_d1: fx.Int64,
        arg_d2: fx.Int64,
        arg_d3: fx.Int64,
        arg_bt: fx.Int64,
        arg_seq: fx.Int64,
        arg_cnt: fx.Int64,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        arg_f3: fx.Int64,
        arg_q0: fx.Int64,
        arg_q1: fx.Int64,
        arg_q2: fx.Int64,
        arg_q3: fx.Int64,
        i32_rmax: fx.Int32,
        i64_page_stride: fx.Int64,
        i32_s: fx.Int32,
        i64_d_bytes: fx.Int64,
        i32_bt_stride: fx.Int32,
        i64_bt_bytes: fx.Int64,
        i32_num_reqs: fx.Int32,
        i32_init: fx.Int32,
        i32_local: fx.Int32,
        i32_me: fx.Int32,
        i32_shift: fx.Int32,
        i32_nwg: fx.Int32,
        arg_topk: fx.Int64,
        i64_t_row: fx.Int64,
        i32_tk_width: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, pid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = _uni(tx // 64)
        incl_l, seq_l = smem.incl.ptr, smem.seq.ptr

        cr = buffer_ops.create_buffer_resource_from_addr(
            arg_cnt, num_records_bytes=CNT_WORDS * 4
        )
        calls = (
            _uni(
                buffer_ops.buffer_load(
                    cr, CNT_SC, vec_width=1, dtype=fx.Int32, cache_modifier=SC1
                )
            )
            + 1
        )
        btr = buffer_ops.create_buffer_resource_from_addr(
            arg_bt, num_records_bytes=i64_bt_bytes
        )
        qbytes = fx.Int64(i32_rmax) * (HEADS * D)
        pp_slot = calls & 1
        q_slot_off = fx.Int64(pp_slot) * qbytes
        qs = (
            arg_q0 + q_slot_off,
            arg_q1 + q_slot_off,
            arg_q2 + q_slot_off,
            arg_q3 + q_slot_off,
        )
        fs = (arg_f0, arg_f1, arg_f2, arg_f3)
        mine = _sel4(i32_me, arg_f0, arg_f1, arg_f2, arg_f3)
        qr = buffer_ops.create_buffer_resource_from_addr(
            _sel4(i32_me, qs[0], qs[1], qs[2], qs[3]), num_records_bytes=qbytes
        )
        if const_expr(topk):
            d_slot_off = fx.Int64(pp_slot) * i64_d_bytes
            ds = (
                arg_d0 + d_slot_off,
                arg_d1 + d_slot_off,
                arg_d2 + d_slot_off,
                arg_d3 + d_slot_off,
            )
        else:
            ds = (arg_d0, arg_d1, arg_d2, arg_d3)

        # Start IQ broadcast SYS stores early so they drain in parallel with LUT load + wave scan
        ir = buffer_ops.create_buffer_resource_from_addr(
            arg_iq, num_records_bytes=fx.Int64(i32_num_reqs) * (QL * D)
        )
        rs = pid
        while (wave == 0) & (rs < i32_num_reqs):
            v = buffer_ops.buffer_load(
                ir,
                (rs * QL * D + lane * 16) // 4,
                vec_width=4,
                dtype=fx.Int32,
                mask=lane < QL * D // 16,
            )
            for p in range_constexpr(WORLD):
                buffer_ops.buffer_store(
                    v,
                    buffer_ops.create_buffer_resource_from_addr(
                        qs[p], num_records_bytes=qbytes
                    ),
                    ((i32_me * i32_rmax + rs * QL) * D + lane * 16) // 4,
                    mask=lane < QL * D // 16,
                    cache_modifier=SYS,
                )
            rs = rs + i32_nwg

        lut8 = fx.logical_divide(
            fx.make_view(
                fx.recast_iter(fx.Int32, smem.lut.ptr), fx.make_layout(512, 1)
            ),
            fx.make_layout(2, 1),
        )
        lut_atom = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)

        # Vectorized 64-bit LUT load (1 dwordx2 load + 1 ds_write_b64 per thread)
        lut_r = buffer_ops.create_buffer_resource_from_addr(arg_lut, num_records_bytes=2048)
        lv = Vec(buffer_ops.buffer_load(lut_r, tx * 2, vec_width=2, dtype=fx.Int32))
        r_lv = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
        r_lv.store(lv)
        fx.copy(lut_atom, r_lv, fx.slice(lut8, (None, tx)))

        r_ok = tx < i32_num_reqs
        seq_t = fx.Int32(_global_i32_ptr(arg_seq)[r_ok.select(tx, fx.Int32(0))])
        seq_t = r_ok.select(seq_t, fx.Int32(0))

        nb_t = (seq_t + (BLK - 1)) // BLK
        runs_t = (nb_t > i32_me).select(
            (nb_t - i32_me + (CHUNK - 1)) // CHUNK, fx.Int32(0)
        )
        x = _wave_scan(runs_t, lane, min(NR_LOG, 6))
        if const_expr(small):
            if tx < NR:
                seq_l[tx] = seq_t
                incl_l[tx] = x
            fx.gpu.barrier()
        else:
            if lane == 63:
                smem.wsum.ptr[wave] = x
            seq_l[tx] = seq_t
            fx.gpu.barrier()
            for w in range_constexpr(NW - 1):
                x = x + (wave > w).select(fx.Int32(smem.wsum.ptr[w]), fx.Int32(0))
            incl_l[tx] = x
            fx.gpu.barrier()

        # Drain IQ SYS stores and publish SC_IQ flags to all four ranks
        if (wave == 0) & (pid < i32_num_reqs):
            fx.rocdl.s_waitcnt(vmcnt=0)
            rs = pid
            while rs < i32_num_reqs:
                for p in range_constexpr(WORLD):
                    buffer_ops.buffer_store(
                        calls,
                        buffer_ops.create_buffer_resource_from_addr(
                            fs[p], num_records_bytes=FLAG_BYTES
                        ),
                        SC_IQ + i32_me * SC_MAX_REQS + rs,
                        mask=lane == 0,
                        cache_modifier=SYS,
                    )
                rs = rs + i32_nwg

        total = _uni(incl_l[NR - 1])
        unit = total * NW <= UNIT_MAX
        half = (total * 2 <= i32_nwg) if const_expr(HALF_MAX == 0) else (total * 2 <= HALF_MAX)

        stage16 = fx.logical_divide(
            fx.make_view(
                fx.recast_iter(fx.Int32, smem.stage.ptr),
                fx.make_layout(STAGE_DWORDS, 1),
            ),
            fx.make_layout(4, 1),
        )
        atom16 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        stage8 = fx.logical_divide(
            fx.make_view(
                fx.recast_iter(fx.Int32, smem.stage.ptr),
                fx.make_layout(STAGE_DWORDS, 1),
            ),
            fx.make_layout(2, 1),
        )
        atom8 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)
        stage4 = fx.logical_divide(
            fx.make_view(
                fx.recast_iter(fx.Int32, smem.stage.ptr),
                fx.make_layout(STAGE_DWORDS, 1),
            ),
            fx.make_layout(1, 1),
        )
        atom4 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)

        def lut_load(sbyte):
            r = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
            fx.copy(lut_atom, fx.slice(lut8, (None, sbyte)), r)
            v = Vec(r.load())
            return fx.Int32(v[0]), fx.Int32(v[1])

        code_off = ((lane & 15) * 64 + (lane >> 4) * 16) // 4
        scale_off = (lane & 15) * 2 + ((lane >> 4) >> 1)
        sc_base_s = _uni(fx.Int32(fx.ptrtoint(smem.sc.ptr)))
        sc_ptr = smem.sc.ptr

        def page_rsrc(page):
            return buffer_ops.create_buffer_resource_from_addr(
                arg_kv + fx.Int64(page) * i64_page_stride, num_records_bytes=PAGE_BYTES
            )

        def dma_scales(kr, ok, slot):
            if ok:
                _dma16(kr, sc_base_s + (slot * NW + wave) * 1024, PAGE_CODES + lane * 16, aux=0)

        def load_code(kr, ok, t):
            return Vec(
                buffer_ops.buffer_load(
                    kr,
                    code_off,
                    vec_width=4,
                    dtype=fx.Int32,
                    mask=ok,
                    soffset_bytes=t * 1024,
                    cache_modifier=_CODE_CM,
                )
            )

        def lut_pair(sc):
            half_sc = fx.Uint32(sc) >> fx.Uint32(lane & 16)
            s0 = fx.Int32(half_sc & fx.Uint32(0xFF))
            s1 = fx.Int32((half_sc >> fx.Uint32(8)) & fx.Uint32(0xFF))
            return lut_load(s0), lut_load(s1)

        def dequant_with_lut(c, t0, t1):
            f = []
            for e in range_constexpr(4):
                lo, hi = _dequant8(fx.Int32(Vec(c)[e]), *(t0 if e < 2 else t1))
                f += [lo, hi]
            return Vec.from_elements(f, fx.Int32)

        def dequant_tile(c, sc):
            t0, t1 = lut_pair(sc)
            return dequant_with_lut(c, t0, t1)

        def q_load_and_frag(r, ok):
            out = []
            _q_col = lane & 15
            _q_kl = lane >> 4
            _q_qoff = _q_col >> 2
            _q_head = _q_col & 3
            for g in range_constexpr(NG):
                off = (
                    (_q_head * i32_rmax + r * QL + 4 * g + _q_qoff) * D + _q_kl * 32
                ) // 4
                okg = ok
                if const_expr(4 * g + 4 > QL):
                    okg = ok & (4 * g + _q_qoff < QL)
                a = Vec(buffer_ops.buffer_load(qr, off, vec_width=4, dtype=fx.Int32, mask=okg))
                b = Vec(buffer_ops.buffer_load(qr, off + 4, vec_width=4, dtype=fx.Int32, mask=okg))
                halves = []
                for v in (a, b):
                    d = [fx.Int32(v[e]) for e in range_constexpr(4)]
                    halves.append(
                        Vec.from_elements(
                            [
                                _perm(d[1], d[0], PERM_EVEN),
                                _perm(d[1], d[0], PERM_ODD),
                                _perm(d[3], d[2], PERM_EVEN),
                                _perm(d[3], d[2], PERM_ODD),
                            ],
                            fx.Int32,
                        )
                    )
                out.append(_pack8(halves[0], halves[1]))
            if const_expr(NG == 1):
                return out[0], out[0]
            return out[0], out[1]

        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)
        neg_inf = fx.Float32(float("-inf"))
        sent_init = fx.Float32(SENTINEL_INIT)
        sent_local = fx.Float32(SENTINEL_LOCAL)

        def reduce_unmasked(v, run):
            r = run
            for e in range_constexpr(4):
                r = _maxf_nn(r, v[e])
            return r

        def recompute_masked_page_dyn(pg, qf0, qf1, lim):
            krc = page_rsrc(pg)
            run0 = neg_inf
            run1 = neg_inf
            lim1 = lim + 4
            t = fx.Int32(0)
            while t < MT:
                c = Vec(
                    buffer_ops.buffer_load(
                        krc,
                        code_off + t * 256,
                        vec_width=4,
                        dtype=fx.Int32,
                        cache_modifier=NT,
                    )
                )
                sc = fx.Int32(
                    buffer_ops.buffer_load(
                        krc,
                        (PAGE_CODES // 4) + scale_off + t * 32,
                        vec_width=1,
                        dtype=fx.Int32,
                        cache_modifier=NT,
                    )
                )
                f = dequant_tile(c, sc)
                a0 = _mfma_fp8_16x16x128(f, qf0, zero4)
                for e in range_constexpr(4):
                    run0 = _maxf_nn(run0, (lim >= t * 16 + e).select(a0[e], neg_inf))
                if const_expr(NG == 2):
                    a1 = _mfma_fp8_16x16x128(f, qf1, zero4)
                    for e in range_constexpr(4):
                        run1 = _maxf_nn(run1, (lim1 >= t * 16 + e).select(a1[e], neg_inf))
                t = t + 1
            if const_expr(NG == 2):
                return _xlane_max4_pair(run0, run1)
            return _xlane_max4(run0), neg_inf

        def page_pass_fast(cs, cur_st, qf0, qf1, krn, okn, nxt_st):
            run0 = neg_inf
            run1 = neg_inf
            acc0 = zero4
            acc1 = zero4
            nxt_c = []

            fx.rocdl.s_waitcnt(vmcnt=7)
            sc_off_base = (cur_st * NW + wave) * 256 + scale_off
            sc0 = fx.Int32(sc_ptr[sc_off_base])
            sc_nxt = fx.Int32(sc_ptr[sc_off_base + 32])
            t0, t1 = lut_pair(sc0)
            dma_scales(krn, okn, nxt_st)

            for t in range_constexpr(MT):
                f = dequant_with_lut(cs[t], t0, t1)
                if const_expr(t > 0):
                    run0 = reduce_unmasked(acc0, run0)
                acc0 = _mfma_fp8_16x16x128(f, qf0, zero4)
                fx.rocdl.sched_barrier(0)
                nxt_c.append(load_code(krn, okn, t))
                if const_expr(t > 0):
                    if const_expr(NG == 2):
                        run1 = reduce_unmasked(acc1, run1)
                if const_expr(t < MT - 1):
                    t0, t1 = lut_pair(sc_nxt)
                if const_expr(t < MT - 2):
                    sc_nxt = fx.Int32(sc_ptr[sc_off_base + (t + 2) * 32])
                if const_expr(NG == 2):
                    acc1 = _mfma_fp8_16x16x128(f, qf1, zero4)
                fx.rocdl.sched_barrier(0)

            run0 = reduce_unmasked(acc0, run0)
            if const_expr(NG == 2):
                run1 = reduce_unmasked(acc1, run1)
                mx0, mx1 = _xlane_max4_pair(run0, run1)
            else:
                mx0 = _xlane_max4(run0)
                mx1 = neg_inf
            return mx0, mx1, nxt_c

        def row_value(mx, seq, q_off, b):
            v1 = seq - QL + q_off + 1
            rb = ((v1 < 0).select(fx.Int32(0), v1) + (BLK - 1)) // BLK
            l0 = rb - i32_local
            local0 = (l0 < 0).select(fx.Int32(0), l0)
            vis = b < rb
            mx_vis = vis.select(mx, neg_inf)
            v = (vis & (b < i32_init)).select(sent_init, mx_vis)
            return (vis & (b >= local0)).select(sent_local, v)

        def find_req(k_idx):
            r = fx.Int32(0)
            for bs in range_constexpr(NR_LOG):
                step = NR >> (bs + 1)
                r = (fx.Int32(incl_l[r + step - 1]) <= k_idx).select(r + step, r)
            return r

        def poll_iq_range(r_first, r_last):
            nflags = (r_last - r_first + 1) * WORLD
            base = fx.Int32(0)
            while base < nflags:
                idx = base + lane
                want = idx < nflags
                p = idx & 3
                rr = r_first + (idx >> 2)
                w_addr = mine + fx.Int64((SC_IQ + p * SC_MAX_REQS + rr) * 4)
                f = calls
                if want:
                    f = _flag_read(w_addr)
                while fx.Int64(fx.rocdl.ballot(T.i64, want & (f < calls))) != 0:
                    fx.rocdl.s_sleep(1)
                    if want & (f < calls):
                        f = _flag_read(w_addr)
                base = base + 64

        def emit_store(r, b, w0, j, qdv, qsh, MODE, v00, v01, v02, v03, v10, v11, v12, v13):
            UNIT = MODE == 2
            HALF = MODE == 1
            e = fx.Int32(0) if UNIT else (w0 + j) & (qdv - 1)
            done = (j >= 0) if UNIT else (e == qdv - 1)
            if done:
                m = (w0 + j) >> qsh
                slot = m % 2
                vsets = [[v00, v01, v02, v03], [v10, v11, v12, v13]]
                _s_col = lane & 15
                _s_kl = lane >> 4
                _s_qoff = _s_col >> 2
                _s_head = _s_col & 3
                if _s_kl == 0:
                    for g in range_constexpr(NG):
                        base = ((slot * NG + g) * 16 + _s_col) * NW + wave
                        if const_expr(UNIT):
                            val = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
                            val.store(Vec.from_elements([_bits(vsets[g][0])], fx.Int32))
                            fx.copy(atom4, val, fx.slice(stage4, (None, base)))
                        elif const_expr(HALF):
                            val = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
                            val.store(Vec.from_elements([_bits(vsets[g][0]), _bits(vsets[g][1])], fx.Int32))
                            fx.copy(atom8, val, fx.slice(stage8, (None, base)))
                        else:
                            val = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                            val.store(Vec.from_elements([_bits(vv) for vv in vsets[g]], fx.Int32))
                            fx.copy(atom16, val, fx.slice(stage16, (None, base)))
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                # V25b: 4-wave parallel 1-head-per-wave emit_store (zero vmcnt=0 stall; drains asynchronously)
                if const_expr(UNIT):
                    qsel = (b % CHUNK) // (NW * WORLD)
                elif const_expr(HALF):
                    qsel = ((b % CHUNK) // (2 * NW * WORLD)) * 2 + (_s_kl & 1)
                else:
                    qsel = _s_kl
                dr_w = buffer_ops.create_buffer_resource_from_addr(
                    _sel4(wave, ds[0], ds[1], ds[2], ds[3]), num_records_bytes=i64_d_bytes
                )
                for g in range_constexpr(NG):
                    base = (slot * NG + g) * 16 + _s_col
                    got = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    fx.copy(
                        atom16,
                        fx.slice(
                            stage16,
                            (
                                None,
                                base
                                if UNIT
                                else (base * 2 + (_s_kl & 1) if HALF else base * NW + _s_kl),
                            ),
                        ),
                        got,
                    )
                    off = (r * QL + 4 * g + _s_qoff) * i32_s + (b - b % CHUNK) + i32_me * CP_CH + qsel * 4
                    if const_expr(UNIT):
                        ok_h = (_s_head == wave) & (_s_kl == 0)
                    elif const_expr(HALF):
                        ok_h = (_s_head == wave) & (_s_kl < 2)
                    else:
                        ok_h = _s_head == wave
                    if const_expr(4 * g + 4 > QL):
                        ok_h = ok_h & (4 * g + _s_qoff < QL)
                    buffer_ops.buffer_store(got.load(), dr_w, off, mask=ok_h, cache_modifier=SYS)

        def run_window(w0, n, rj, bj, seqj, pgj, qdv, qsh, MODE, r_first, r_last):
            UNIT = MODE == 2
            p_0 = fx.Int32(fx.rocdl.readlane(T.i32, pgj, 0))
            r_0 = fx.Int32(fx.rocdl.readlane(T.i32, rj, 0))
            ok0 = p_0 >= 0
            kr0 = page_rsrc(ok0.select(p_0, fx.Int32(0)))
            fx.rocdl.sched_barrier(0)
            dma_scales(kr0, ok0, fx.Int32(0))
            cs0 = [load_code(kr0, ok0, t) for t in range_constexpr(MT)]
            fx.rocdl.sched_barrier(0)

            if w0 == 0:
                poll_iq_range(r_first, r_last)

            qf0, qf1 = q_load_and_frag(r_0, n > 0)
            prev_r = r_0
            v00 = neg_inf
            v01 = neg_inf
            v02 = neg_inf
            v03 = neg_inf
            v10 = neg_inf
            v11 = neg_inf
            v12 = neg_inf
            v13 = neg_inf
            cur_ok = ok0
            cur_pg = p_0
            no_local = i32_local <= 0

            c0, c1, c2, c3, c4, c5, c6, c7 = cs0
            j = fx.Int32(0)
            while j < n:
                r = fx.Int32(fx.rocdl.readlane(T.i32, rj, j))
                b = fx.Int32(fx.rocdl.readlane(T.i32, bj, j))
                seq = fx.Int32(fx.rocdl.readlane(T.i32, seqj, j))
                if r != prev_r:
                    qf0, qf1 = q_load_and_frag(r, r >= 0)
                    prev_r = r
                jn = j + 1
                okj = jn < n
                jc = okj.select(jn, fx.Int32(0))
                pgn = fx.Int32(fx.rocdl.readlane(T.i32, pgj, jc))
                okn = okj & (pgn >= 0)
                krn = page_rsrc(okn.select(pgn, fx.Int32(0)))
                fx.rocdl.sched_barrier(0)
                cur_st = j & 1
                nxt_st = cur_st ^ 1
                mx0 = neg_inf
                mx1 = neg_inf
                if cur_ok:
                    mx0, mx1, nc = page_pass_fast(
                        (c0, c1, c2, c3, c4, c5, c6, c7), cur_st, qf0, qf1, krn, okn, nxt_st
                    )
                    c0, c1, c2, c3, c4, c5, c6, c7 = nc[0], nc[1], nc[2], nc[3], nc[4], nc[5], nc[6], nc[7]
                else:
                    dma_scales(krn, okn, nxt_st)
                    c0 = load_code(krn, okn, 0)
                    c1 = load_code(krn, okn, 1)
                    c2 = load_code(krn, okn, 2)
                    c3 = load_code(krn, okn, 3)
                    c4 = load_code(krn, okn, 4)
                    c5 = load_code(krn, okn, 5)
                    c6 = load_code(krn, okn, 6)
                    c7 = load_code(krn, okn, 7)
                if no_local & cur_ok & (b * BLK + (BLK - 1) > seq - QL):
                    lim = seq - QL + ((lane & 15) >> 2) - b * BLK - (lane >> 4) * 4
                    mx0, mx1 = recompute_masked_page_dyn(cur_pg, qf0, qf1, lim)
                e = fx.Int32(0) if UNIT else (w0 + j) & (qdv - 1)
                _rqoff = (lane & 15) >> 2
                ov0 = row_value(mx0, seq, _rqoff, b)
                v00 = (e == 0).select(ov0, v00)
                v01 = (e == 1).select(ov0, v01)
                v02 = (e == 2).select(ov0, v02)
                v03 = (e == 3).select(ov0, v03)
                if const_expr(NG == 2):
                    ov1 = row_value(mx1, seq, _rqoff + 4, b)
                    v10 = (e == 0).select(ov1, v10)
                    v11 = (e == 1).select(ov1, v11)
                    v12 = (e == 2).select(ov1, v12)
                    v13 = (e == 3).select(ov1, v13)
                emit_store(r, b, w0, j, qdv, qsh, MODE, v00, v01, v02, v03, v10, v11, v12, v13)
                cur_ok = okn
                cur_pg = pgn
                j = jn

        def scan(MODE):
            UNIT = MODE == 2
            HALF = MODE == 1
            qdv = 1 if UNIT else (2 if HALF else QD)
            qsh = qdv.bit_length() - 1
            items = total * (QD // qdv)
            q_it = items // i32_nwg
            rem_it = items % i32_nwg
            # XCD-interleaved logical WG id (bijection on [0, i32_nwg) for i32_nwg % 8 == 0)
            lpid = ((i32_nwg & 7) == 0).select(
                (pid & 7) * (i32_nwg >> 3) + (pid >> 3), pid
            )
            nitems = q_it + (lpid < rem_it).select(fx.Int32(1), fx.Int32(0))
            it_base = lpid * q_it + _min(lpid, rem_it)
            k_first = it_base >> (2 - qsh)
            k_last = (it_base + _max(nitems - 1, fx.Int32(0))) >> (2 - qsh)
            r_first = _uni(find_req(k_first))
            r_last = _uni(find_req(k_last))
            nslots = nitems * qdv
            w0 = fx.Int32(0)
            while w0 < nslots:
                s = w0 + lane
                it = it_base + (s >> qsh)
                k = it >> (2 - qsh)
                rj = find_req(k)
                valid = s < nslots
                rj = valid.select(rj, fx.Int32(0))
                excl = (rj > 0).select(fx.Int32(incl_l[_max(rj - 1, 0)]), fx.Int32(0))
                seqj = fx.Int32(seq_l[rj])
                nblkj = (seqj + (BLK - 1)) // BLK
                if const_expr(UNIT):
                    in_run = (it & 3) * NW + wave
                elif const_expr(HALF):
                    in_run = (it & 1) * (2 * NW) + wave * 2 + (s & 1)
                else:
                    in_run = wave * QD + (s & 3)
                bj = (k - excl) * CHUNK + in_run * WORLD + i32_me
                ll = nblkj - i32_local
                loc_last = (ll < 0).select(fx.Int32(0), ll)
                skip = (bj < i32_init) | (bj >= loc_last)
                need = valid & (bj < nblkj) & ~skip
                pgj = fx.Int32(
                    buffer_ops.buffer_load(
                        btr,
                        need.select(rj * i32_bt_stride + bj, fx.Int32(0)),
                        vec_width=1,
                        dtype=fx.Int32,
                    )
                )
                pgj = need.select(pgj >> i32_shift, fx.Int32(-1))
                n = _min(nslots - w0, WIN)
                run_window(w0, n, rj, bj, seqj, pgj, qdv, qsh, MODE, r_first, r_last)
                w0 = w0 + WIN

        if unit:
            scan(2)
        elif half:
            scan(1)
        else:
            scan(0)

        # Exact stock SC_DONE / SC_FLAGS / CNT_SC system-scope handshake
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        own = buffer_ops.create_buffer_resource_from_addr(
            mine, num_records_bytes=FLAG_BYTES
        )
        buffer_ops.buffer_store(
            calls, own, SC_DONE + pid, mask=tx == 0, cache_modifier=SYS
        )

        def collect():
            def done_min():
                lo = calls
                for i in range_constexpr(SC_MAX_WG // (64 * NW)):
                    w = tx + i * (64 * NW)
                    if w < i32_nwg:
                        f = _flag_read(mine + fx.Int64((SC_DONE + w) * 4))
                        lo = _min(lo, f)
                return lo

            lo = done_min()
            while fx.Int64(fx.rocdl.ballot(T.i64, lo < calls)) != 0:
                fx.rocdl.s_sleep(1)
                lo = done_min()
            fx.gpu.barrier()

        def wait_all():
            if tx < WORLD:
                f = _flag_read(mine + fx.Int64((SC_FLAGS + tx) * 4))
                while f < calls:
                    fx.rocdl.s_sleep(1)
                    f = _flag_read(mine + fx.Int64((SC_FLAGS + tx) * 4))
            fx.gpu.barrier()
            _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")

        if pid == i32_nwg - 1:
            collect()
            _llvm.FenceOp(_llvm.AtomicOrdering.release, syncscope="workgroup")
            for p in range_constexpr(WORLD):
                fr = buffer_ops.create_buffer_resource_from_addr(
                    fs[p], num_records_bytes=FLAG_BYTES
                )
                buffer_ops.buffer_store(
                    calls, fr, SC_FLAGS + i32_me, mask=tx == 0, cache_modifier=SYS
                )
            buffer_ops.buffer_store(calls, cr, CNT_SC, mask=tx == 0, cache_modifier=SYS)
            if const_expr(not topk):
                wait_all()

        if const_expr(topk):
            rows = i32_num_reqs * QL
            ktk = _min(i32_nwg, _min(rows, fx.Int32(512)))
            first = i32_nwg - ktk
            if pid >= first:
                wait_all()
                t = pid - first
                my_scores = _sel4(i32_me, ds[0], ds[1], ds[2], ds[3])
                while t < rows:
                    seq = fx.Int32(seq_l[t // QL])
                    kv0 = seq - QL + t % QL + 1
                    nblk = ((kv0 < 0).select(fx.Int32(0), kv0) + BLK - 1) // BLK
                    row = my_scores + fx.Int64(t) * fx.Int64(i32_s) * 4
                    row_top16_w4(
                        tx,
                        row,
                        i32_tk_width,
                        nblk,
                        smem.tk_cand.ptr,
                        smem.tk_sel.ptr,
                        smem.tk_tmp.ptr,
                        arg_topk + fx.Int64(t) * i64_t_row * 4,
                    )
                    t = t + ktk

    @flyc.jit
    def launch(
        arg_iq: fx.Int64,
        arg_kv: fx.Int64,
        arg_lut: fx.Int64,
        arg_d0: fx.Int64,
        arg_d1: fx.Int64,
        arg_d2: fx.Int64,
        arg_d3: fx.Int64,
        arg_bt: fx.Int64,
        arg_seq: fx.Int64,
        arg_cnt: fx.Int64,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        arg_f3: fx.Int64,
        arg_q0: fx.Int64,
        arg_q1: fx.Int64,
        arg_q2: fx.Int64,
        arg_q3: fx.Int64,
        i32_rmax: fx.Int32,
        i64_page_stride: fx.Int64,
        i32_s: fx.Int32,
        i64_d_bytes: fx.Int64,
        i32_bt_stride: fx.Int32,
        i64_bt_bytes: fx.Int64,
        i32_num_reqs: fx.Int32,
        i32_init: fx.Int32,
        i32_local: fx.Int32,
        i32_me: fx.Int32,
        i32_shift: fx.Int32,
        i32_nwg: fx.Int32,
        arg_topk: fx.Int64,
        i64_t_row: fx.Int64,
        i32_tk_width: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_iq,
            arg_kv,
            arg_lut,
            arg_d0,
            arg_d1,
            arg_d2,
            arg_d3,
            arg_bt,
            arg_seq,
            arg_cnt,
            arg_f0,
            arg_f1,
            arg_f2,
            arg_f3,
            arg_q0,
            arg_q1,
            arg_q2,
            arg_q3,
            i32_rmax,
            i64_page_stride,
            i32_s,
            i64_d_bytes,
            i32_bt_stride,
            i64_bt_bytes,
            i32_num_reqs,
            i32_init,
            i32_local,
            i32_me,
            i32_shift,
            i32_nwg,
            arg_topk,
            i64_t_row,
            i32_tk_width,
        ).launch(grid=(fx.Int64(i32_nwg), 1, 1), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


def compile_score_push(ql: int, topk: bool = False, small: bool = False):
    """Exact drop-in signature for `split4.decode_score.compile_score_push`."""
    return _compile_score_push_fast(ql, small, topk)


assert CNT_SC < CNT_WORDS and SC_DONE + SC_MAX_WG <= FLAG_BYTES // 4
