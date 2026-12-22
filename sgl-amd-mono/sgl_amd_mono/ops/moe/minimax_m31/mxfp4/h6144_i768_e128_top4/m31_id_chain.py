"""Final Bit-Exact Verification-Step MXFP4 MoE Chain (MI350X gfx950, 0 byte diffs).

Standalone module in mxfp4_chain/ — leaves frozen 2001227 (mid_g6.py) and p1_idrows_*.py 100% untouched.

Combines every verified winner from jobs 2001245 & 2001247 plus three targeted refinements:
1. MXFP4 Expert Sort (`compile_sort_final`, 240 & 256 rows):
   - Skips dead `pad_w` LDS zeroing (-12 KiB LDS writes; padding rows are masked off in GEMM2)
   - Pipelines ALL `ds_read_b128` back-to-back BEFORE all `buffer_store_dwordx4` (fixing 2001245 serialization)
   - Supports both 256T (`vec4` 128b loads) and 512T (`vec2` 64b loads, 8 waves/CU, CH=2) with PRELOAD_HINTS.
2. Partial Reduction (`compile_reduce_vec`, 32, 64, 240, 256 rows):
   - Uses native `Vec(8, Float32)` vector IR (matching stock's 43-VGPR codegen) + hoisted 5x dwordx4 loads
     + `load_cm=2` (`nt` streaming) at 240/256 + `store_cm=0` + PRELOAD_HINTS.
3. 240 & 256-Row Gate (`G8`: `compile_g8_gate_final`) + Down (`D4`: `compile_d4_down_final`):
   - `G8`: `sh_bm=64`, `24 KiB` 2-wave parallel shared epilogue (`par2`, 7->3 barriers) + hoisted `sb_all`
     (`-24..-60 us/57` over Frozen G6 while keeping occ=1 L2 discipline).
   - `D4`: DPP-packed (`0xB1`) BF16-in-LDS transpose (`16->8` ds_write_b32, `4->2` ds_read_b128, zero
     post-LDS math, 1-barrier `sh_bm=32` inside `16 KiB` LDS) + `pf=3` + `sorted_w` (`-29..-49 us/57`,
     4/6 CLEAN over Frozen D3 in job 2001245; also tests `sh_bm=64` 1-barrier 32 KiB BF16-LDS).
4. 32 & 64-Row ID-Rows (`compile_id_gate_final` + `compile_id_down_final`):
   - Early-exit 3-barrier coop routing + `bpre/spre` overlap + rolling `sb` (from 2001247) + `par2`
     parallel shared epilogue at 64 rows + `sh_pf=1/2` at 32 rows, paired with `D4` (`pf=3`, NO
     `ds_bpermute` register overhead) for both 32 (`sh_bm=16, sh_tn=128`) and 64 (`sh_bm=32, sh_tn=256`).
"""
import functools
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.common.warm_up import launcher
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.gemm1_a4w4_small import (
    H, I, E, _raw, _mfma as _mfma4, _hold as _hold4, _lds_ptr, _fp4, _swiglu,
)
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.shared_gemm1_a8w8 import (
    _mfma as _mfma8, _hold as _hold8,
)
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.shared_quant import _e8m0_fp8, _fp8
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.sort_a16w4 import max_sorted_rows
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.common.utils import _lds_atomic_add_i32, wave_incl_scan_i32
from sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.add_rmsnorm.common import (
    PRELOAD_HINTS, pk_bf16, swap_xor1,
)

COOP_ROWS_OFF = 12288
COOP_LDS_BYTES = 12288 + (16 + 256) * 4  # 13,376 B


def _ubfe8(word, shift_bits):
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32, "llvm.amdgcn.ubfe.i32",
            [_raw(fx.Int32(word)), _raw(fx.Int32(shift_bits)), _raw(fx.Int32(8))],
            [], [],
        )
    )


def _load8_cm(rsrc, off, soff, plane=16, cm=0):
    lo = Vec(buffer_ops.buffer_load(rsrc, off, vec_width=4, dtype=fx.Int32, soffset_bytes=soff, cache_modifier=cm))
    hi = Vec(buffer_ops.buffer_load(rsrc, off + plane, vec_width=4, dtype=fx.Int32, soffset_bytes=soff, cache_modifier=cm))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


def _swiglu_quant_store_shared_cm(vals, row0, col, l16, q16, tok0, m, qr, ss, q_cm=1):
    y = [
        [_swiglu(fx.Float32(vals[ni * 2][v]), fx.Float32(vals[ni * 2 + 1][v])) for v in range_constexpr(4)]
        for ni in range_constexpr(2)
    ]
    amax = fx.math.absf(y[0][0])
    for ni in range_constexpr(2):
        for v in range_constexpr(4):
            z = fx.math.absf(y[ni][v])
            amax = (amax > z).select(amax, z)
    for sh in range_constexpr(2):
        z = amax.shuffle_xor(16 << sh, 64)
        amax = (amax > z).select(amax, z)
    e = _e8m0_fp8(amax)
    scale = (e << 23).bitcast(fx.Float32)
    row = row0 + l16
    for ni in range_constexpr(2):
        pk = _fp8(fx.Int32(0), y[ni][0], y[ni][1], scale, False)
        pk = _fp8(pk, y[ni][2], y[ni][3], scale, True)
        off = row * I + col + ni * 16 + q16 * 4
        buffer_ops.buffer_store(pk, qr, off // 4, mask=tok0 < m, cache_modifier=q_cm)
    buffer_ops.buffer_store(
        e.to(fx.Int8), ss, row * (I // 32) + col // 32,
        offset_is_bytes=True, mask=(tok0 < m) & (q16 == 0), cache_modifier=q_cm,
    )


def _d4_pack_and_store_lds(base, flat_vec, w_rows, row_base_mi, wave, j, l16, q16, row_dw, has_weight=True):
    odd = (l16 & 1) == 1
    v = Vec(flat_vec)
    if const_expr(has_weight):
        x = [fx.Float32(v[ii]) * w_rows[ii] for ii in range_constexpr(4)]
    else:
        x = [fx.Float32(v[ii]) for ii in range_constexpr(4)]
    s0 = odd.select(x[0], x[2]).bitcast(fx.Int32)
    s1 = odd.select(x[1], x[3]).bitcast(fx.Int32)
    r0_i, r1_i = swap_xor1([s0, s1])
    r0_f, r1_f = r0_i.bitcast(fx.Float32), r1_i.bitcast(fx.Float32)
    lo0 = odd.select(r0_f, x[0])
    hi0 = odd.select(x[2], r0_f)
    lo1 = odd.select(r1_f, x[1])
    hi1 = odd.select(x[3], r1_f)
    pk0 = pk_bf16(lo0, hi0)
    pk1 = pk_bf16(lo1, hi1)
    r_even = q16 * 4 + (l16 & 1) * 2
    swz = ((r_even >> 1) & 3) * 8
    col_dw = (wave * (row_dw // 4) + j * 8 + (l16 >> 1)) ^ swz
    off0 = ((row_base_mi + r_even) * row_dw + col_dw) * 4
    off1 = ((row_base_mi + r_even + 1) * row_dw + col_dw) * 4
    llvm.StoreOp(_raw(pk0), _lds_ptr(base, off0), alignment=4)
    llvm.StoreOp(_raw(pk1), _lds_ptr(base, off1), alignment=4)


# ===========================================================================
# 1. Optimized MXFP4 Expert Sort (256T & 512T, no pad_w, pipelined stores)
# ===========================================================================
@functools.cache
@launcher
def compile_sort_final(*, threads=512, store_cm=1, skip_pad_w=True):
    assert threads in (256, 512)
    bm_shift = 4
    MS = max_sorted_rows(256, 128, 4, 16)  # 2944
    CH = (MS // 4 + threads - 1) // threads  # 3 for 256T, 2 for 512T
    TAB = CH * threads * 4  # 3072 for 256T, 4096 for 512T
    PPT = 1024 // threads  # 4 for 256T, 2 for 512T
    NB_MAX = 192
    name = f"neon_sort_final_t{threads}_cm{store_cm}_spw{int(skip_pad_w)}"

    @fx.struct
    class Shared:
        count: fx.Array[fx.Int32, E + threads]
        scan: fx.Array[fx.Int32, E]
        nvs: fx.Array[fx.Int32, 4]
        blk: fx.Array[fx.Int32, NB_MAX]
        tab: fx.Array[fx.Int32, 2 * TAB, 16]

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        topk_ids: fx.Tensor, topk_w: fx.Tensor,
        sorted_ids: fx.Tensor, sorted_w: fx.Tensor,
        sorted_eids: fx.Tensor, num_valid: fx.Tensor, n_tok: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        count, scan, blk, tab = smem.count.ptr, smem.scan.ptr, smem.blk.ptr, smem.tab.ptr
        n_pairs = n_tok * 4
        active = (n_pairs < E).select(n_pairs, fx.Int32(E))
        ms_rows = ((n_pairs + active * 15 + 15) >> bm_shift) << bm_shift
        in_ids_r = buffer_ops.create_buffer_resource(topk_ids, max_size=False, num_records_bytes=n_pairs * 4)
        in_w_r = buffer_ops.create_buffer_resource(topk_w, max_size=False, num_records_bytes=n_pairs * 4)
        ids_r = buffer_ops.create_buffer_resource(sorted_ids, max_size=False, num_records_bytes=ms_rows * 4)
        w_r = buffer_ops.create_buffer_resource(sorted_w, max_size=False, num_records_bytes=ms_rows * 4)
        e_r = buffer_ops.create_buffer_resource(sorted_eids, max_size=False, num_records_bytes=(ms_rows >> bm_shift) * 4)

        p_base = tx * PPT
        valid = p_base < n_pairs
        e_vec = Vec(buffer_ops.buffer_load(in_ids_r, p_base, vec_width=PPT, dtype=fx.Int32, mask=valid))
        w_vec = Vec(buffer_ops.buffer_load(in_w_r, p_base, vec_width=PPT, dtype=fx.Int32, mask=valid))

        lds16 = fx.logical_divide(
            fx.make_view(fx.recast_iter(fx.Int32, smem.tab.ptr), fx.make_layout(2 * TAB, 1)),
            fx.make_layout(4, 1),
        )
        lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)

        def lds_store16(tile, vec4):
            r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
            r.store(vec4)
            fx.copy(lds_atom, r, fx.slice(lds16, (None, tile)))

        def lds_load16(tile):
            r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
            fx.copy(lds_atom, fx.slice(lds16, (None, tile)), r)
            return Vec(r.load())

        pad_ids = Vec.from_elements([n_tok] * 4, fx.Int32)
        for j in range_constexpr(CH):
            lds_store16(tx + j * threads, pad_ids)
        if const_expr(not skip_pad_w):
            pad_w = Vec.filled(4, 0, fx.Int32)
            for j in range_constexpr(CH):
                lds_store16(tx + (j + CH) * threads, pad_w)
        if tx < E:
            count[tx] = 0
        fx.gpu.barrier()

        ranks = []
        for s in range_constexpr(PPT):
            slot = valid.select(fx.Int32(e_vec[s]), fx.Int32(E) + tx)
            ranks.append(_lds_atomic_add_i32(count + slot, 1))
        fx.gpu.barrier()

        if wave == 0:
            c0, c1 = fx.Int32(count[lane * 2]), fx.Int32(count[lane * 2 + 1])
            p0, p1 = (c0 + 15) & ~15, (c1 + 15) & ~15
            pair_end = wave_incl_scan_i32(p0 + p1)
            pair_start = pair_end - (p0 + p1)
            scan[lane * 2] = pair_start
            scan[lane * 2 + 1] = pair_start + p0
            if lane == 63:
                num_valid[0] = pair_end
                smem.nvs.ptr[0] = pair_end
        fx.gpu.barrier()

        nv = fx.Int32(smem.nvs.ptr[0])
        if valid:
            for s in range_constexpr(PPT):
                p = p_base + s
                e = fx.Int32(e_vec[s])
                r = fx.Int32(scan[e]) + ranks[s]
                tab[r] = (p >> 2) | ((p & 3) << 24)
                tab[r + TAB] = fx.Int32(w_vec[s])
                if (r & 15) == 0:
                    blk[r >> bm_shift] = e
        fx.gpu.barrier()

        # Pipeline ALL LDS reads back-to-back FIRST, then ALL global stores back-to-back!
        tiles = []
        for j in range_constexpr(CH):
            t = tx + j * threads
            tiles.append((t, lds_load16(t), lds_load16(t + CH * threads)))
        n_blks = nv >> bm_shift
        if tx < n_blks:
            buffer_ops.buffer_store(fx.Int32(blk[tx]), e_r, tx, cache_modifier=store_cm)
        for t, vi, vw in tiles:
            in_rows = t * 4 < nv
            buffer_ops.buffer_store(vi, ids_r, t * 4, mask=in_rows, cache_modifier=store_cm)
            buffer_ops.buffer_store(vw, w_r, t * 4, mask=in_rows, cache_modifier=store_cm)

    @flyc.jit
    def launch_fn(
        topk_ids: fx.Tensor, topk_w: fx.Tensor, sorted_ids: fx.Tensor, sorted_w: fx.Tensor,
        sorted_eids: fx.Tensor, num_valid: fx.Tensor, n_tok: fx.Int32, stream: fx.Stream,
    ):
        kernel(topk_ids, topk_w, sorted_ids, sorted_w, sorted_eids, num_valid, n_tok).launch(
            grid=(1, 1, 1), block=(threads, 1, 1), stream=stream
        )

    launch_fn.kernel_name = name
    launch_fn.compile_hints = PRELOAD_HINTS
    return launch_fn


# ===========================================================================
# 2. Partial Reduction (Vec(8, f32) IR + hoisted loads + load_cm=2 + PRELOAD)
# ===========================================================================
@functools.cache
@launcher
def compile_reduce_vec(*, nt=256, load_cm=2, store_cm=0, hoist=True, preload=True):
    assert 768 % nt == 0
    chunks_per_row = 768 // nt
    name = f"neon_red_vec_nt{nt}_l{load_cm}_s{store_cm}_h{int(hoist)}_p{int(preload)}"

    @flyc.kernel(name=name, known_block_size=[nt, 1, 1])
    def kernel(P: fx.Tensor, S: fx.Tensor, O: fx.Tensor, m: fx.Int32):
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        row, chunk = bid // chunks_per_row, bid % chunks_per_row
        col = chunk * (nt * 8) + tx * 8
        pr = buffer_ops.create_buffer_resource(P, max_size=False, num_records_bytes=m * 4 * H * 2)
        sr = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=m * H * 2)
        out = buffer_ops.create_buffer_resource(O, max_size=False, num_records_bytes=m * H * 2)
        if const_expr(hoist):
            ps = [
                buffer_ops.buffer_load(pr, ((row * 4 + k) * H + col) // 2, vec_width=4, dtype=fx.Int32, cache_modifier=load_cm)
                for k in range_constexpr(4)
            ]
            sh_raw = buffer_ops.buffer_load(sr, (row * H + col) // 2, vec_width=4, dtype=fx.Int32, cache_modifier=load_cm)
            acc = Vec.filled(8, 0.0, fx.Float32)
            for k in range_constexpr(4):
                acc = acc + Vec(ps[k]).bitcast(fx.BFloat16).to(fx.Float32)
            sh = Vec(sh_raw).bitcast(fx.BFloat16).to(fx.Float32)
        else:
            acc = Vec.filled(8, 0.0, fx.Float32)
            for k in range_constexpr(4):
                v = Vec(buffer_ops.buffer_load(pr, ((row * 4 + k) * H + col) // 2, vec_width=4, dtype=fx.Int32, cache_modifier=load_cm)).bitcast(fx.BFloat16).to(fx.Float32)
                acc = acc + v
            sh = Vec(buffer_ops.buffer_load(sr, (row * H + col) // 2, vec_width=4, dtype=fx.Int32, cache_modifier=load_cm)).bitcast(fx.BFloat16).to(fx.Float32)
        buffer_ops.buffer_store((acc + sh).to(fx.BFloat16).bitcast(fx.Int32), out, (row * H + col) // 2, cache_modifier=store_cm)

    @flyc.jit
    def launch_fn(P: fx.Tensor, S: fx.Tensor, O: fx.Tensor, m: fx.Int32, stream: fx.Stream):
        kernel(P, S, O, m).launch(grid=(m * chunks_per_row, 1, 1), block=(nt, 1, 1), stream=stream)

    launch_fn.kernel_name = name
    if preload:
        launch_fn.compile_hints = PRELOAD_HINTS
    return launch_fn


# ===========================================================================
# 3. 240 & 256-Row Gate (`G8`: sh_bm=64, par2 24KiB LDS, hoist_sb) & Down (`D4`)
# ===========================================================================
@functools.cache
def compile_shared_gate_g8(*, ep_mode="par2"):
    sh_bm, mr, kt, n_nb, tn = 64, 4, 12, 24, 32

    @flyc.jit
    def tile(base, bid, A, AS, W, WS, Q, S, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        mb = bid // n_nb
        nb_raw = bid % n_nb
        nb = (nb_raw % 8) * 3 + (nb_raw // 8)
        if mb * sh_bm < m:
            col = nb * tn
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * H)
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=2 * I * H)
            ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=m * I)
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=m * (I // 32))
            tok = [mb * sh_bm + mi * 16 + l16 for mi in range_constexpr(mr)]
            ad = [(tok[mi] * H + kk * (kt * 128) + q16 * 16) // 4 for mi in range_constexpr(mr)]
            sd = [tok[mi] * (H // 32) // 4 + kk * kt for mi in range_constexpr(mr)]
            wd = [[((col // 16 + ni + gu * 48) * 48 * 2048 + q16 * 256 + l16 * 16) // 4 + kk * kt * 512
                   for gu in range_constexpr(2)] for ni in range_constexpr(2)]
            swd = [((col // 32 + gu * 24) * 24) * 64 + q16 * 16 + l16 + kk * (kt // 2) * 64 for gu in range_constexpr(2)]
            q16_8 = q16 * 8

            def load_step(k_idx):
                bb = [[_load8_cm(wr, wd[ni][gu], k_idx * 2048, 256, cm=1) for gu in range_constexpr(2)] for ni in range_constexpr(2)]
                aa = [_load8_cm(ar, ad[mi], k_idx * 128, 16, cm=0) for mi in range_constexpr(mr)]
                return aa, bb

            def load_sb(c2):
                return [buffer_ops.buffer_load(ws, swd[gu], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256) for gu in range_constexpr(2)]

            sa_v4s = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0)) for mi in range_constexpr(mr)]
            sb_cur = load_sb(0)
            ring = [load_step(0)]
            acc = [[[None] * 2 for _ in range(2)] for _ in range(mr)]
            for k in range_constexpr(kt):
                if const_expr(k > 0 and k % 4 == 0):
                    sa_v4s = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=(k // 4) * 16)) for mi in range_constexpr(mr)]
                if const_expr(k + 1 < kt):
                    ring.append(load_step(k + 1))
                aa, bb = ring.pop(0)
                sb = sb_cur
                if const_expr(k % 2 == 1 and (k // 2) + 1 < 6):
                    sb_cur = load_sb((k // 2) + 1)
                for mi in range_constexpr(mr):
                    sa = _ubfe8(sa_v4s[mi][k % 4], q16_8)
                    for ni in range_constexpr(2):
                        for gu in range_constexpr(2):
                            acc[mi][ni][gu] = _mfma8(aa[mi], bb[ni][gu], acc[mi][ni][gu], sa, sb[gu], (k % 2) * 2 + ni, True)

            flat = _hold8([acc[mi][ni][gu] for mi in range(mr) for ni in range(2) for gu in range(2)])
            if const_expr(ep_mode == "par2"):
                for p in range_constexpr(2):
                    m0, m1 = p * 2, p * 2 + 1
                    if kk != 0:
                        s0 = kk - 1
                        for j in range_constexpr(4):
                            llvm.StoreOp(_raw(flat[m0 * 4 + j]), _lds_ptr(base, ((s0 * 4 + j) * 64 + lane) * 16), alignment=16)
                    if kk != 1:
                        s1 = 3 + (kk < 1).select(kk, kk - 1)
                        for j in range_constexpr(4):
                            llvm.StoreOp(_raw(flat[m1 * 4 + j]), _lds_ptr(base, ((s1 * 4 + j) * 64 + lane) * 16), alignment=16)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    if kk == 0:
                        vals = [Vec(flat[m0 * 4 + j]) for j in range_constexpr(4)]
                        for k_w in range_constexpr(1, 4):
                            for j in range_constexpr(4):
                                other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (((k_w - 1) * 4 + j) * 64 + lane) * 16), alignment=16))
                                vals[j] = vals[j] + other
                        _swiglu_quant_store_shared_cm(vals, mb * sh_bm + m0 * 16, col, l16, q16, tok[m0], m, qr, ss, q_cm=1)
                    if kk == 1:
                        vals = []
                        for j in range_constexpr(4):
                            t0 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((3 * 4 + j) * 64 + lane) * 16), alignment=16))
                            t1 = Vec(flat[m1 * 4 + j])
                            t2 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((4 * 4 + j) * 64 + lane) * 16), alignment=16))
                            t3 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((5 * 4 + j) * 64 + lane) * 16), alignment=16))
                            vals.append(((t0 + t1) + t2) + t3)
                        _swiglu_quant_store_shared_cm(vals, mb * sh_bm + m1 * 16, col, l16, q16, tok[m1], m, qr, ss, q_cm=1)
                    if const_expr(p == 0):
                        fx.gpu.barrier()
            else:
                for mi in range_constexpr(4):
                    if kk != mi:
                        s_idx = mi * 3 + (kk < mi).select(kk, kk - 1)
                        for j in range_constexpr(4):
                            llvm.StoreOp(_raw(flat[mi * 4 + j]), _lds_ptr(base, ((s_idx * 4 + j) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                for mi in range_constexpr(4):
                    if kk == mi:
                        vals = []
                        for j in range_constexpr(4):
                            terms = []
                            for src_w in range_constexpr(4):
                                if const_expr(src_w == mi):
                                    terms.append(Vec(flat[mi * 4 + j]))
                                else:
                                    s_idx = mi * 3 + (src_w if src_w < mi else src_w - 1)
                                    terms.append(Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((s_idx * 4 + j) * 64 + lane) * 16), alignment=16)))
                            vals.append(((terms[0] + terms[1]) + terms[2]) + terms[3])
                        _swiglu_quant_store_shared_cm(vals, mb * sh_bm + mi * 16, col, l16, q16, tok[mi], m, qr, ss, q_cm=1)

    return tile


@functools.cache
def compile_routed_gate_g8():
    bm, tn, kt, n_nb, pf = 16, 32, 12, 24, 3

    @flyc.jit
    def routed_tile(base, rb, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        nr = fx.Int32(NV[0])
        mb = rb // n_nb
        nb_raw = rb % n_nb
        nb = (nb_raw % 8) * 3 + (nb_raw // 8)
        if mb * bm < nr:
            expert = fx.Int32(EIDS[mb])
            col = nb * tn
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * (H // 2))
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=I * H, base_byte_offset=fx.Int64(expert) * (I * H))
            ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=E * I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * (I // 2))
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
            tok = fx.Int32(IDS[mb * bm + l16]) & 0xFFFFFF
            ad = (tok * (H // 2) + kk * (kt * 64) + q16 * 16) // 4
            sd = tok * (H // 32) // 4 + kk * kt
            wd = [[(((col // 16 + ni) * 2 + gu) * 48 * 1024 + q16 * 256 + l16 * 16) // 4 + kk * kt * 256
                   for gu in range_constexpr(2)] for ni in range_constexpr(2)]
            swd = [((expert * 48 + col // 16 + ni) * 24) * 64 + q16 * 16 + l16 + kk * (kt // 2) * 64 for ni in range_constexpr(2)]
            q16_8 = q16 * 8

            def load_step(k_idx):
                bb = [[buffer_ops.buffer_load(wr, wd[ni][gu], vec_width=4, dtype=fx.Int32, soffset_bytes=k_idx * 1024, cache_modifier=2)
                       for gu in range_constexpr(2)] for ni in range_constexpr(2)]
                aa = buffer_ops.buffer_load(ar, ad, vec_width=4, dtype=fx.Int32, soffset_bytes=k_idx * 64)
                return aa, bb

            sa_v4s = [Vec(buffer_ops.buffer_load(sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=g4 * 16)) for g4 in range_constexpr(3)]
            sb_all = [[buffer_ops.buffer_load(ws, swd[ni], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256) for ni in range_constexpr(2)] for c2 in range_constexpr(6)]
            ring = [load_step(k) for k in range_constexpr(pf)]
            acc = [[None] * 2 for _ in range(2)]
            for k in range_constexpr(kt):
                if const_expr(k + pf < kt):
                    ring.append(load_step(k + pf))
                aa, bb = ring.pop(0)
                sb = sb_all[k // 2]
                sa = _ubfe8(sa_v4s[k // 4][k % 4], q16_8)
                for ni in range_constexpr(2):
                    for gu in range_constexpr(2):
                        acc[ni][gu] = _mfma4(aa, bb[ni][gu], acc[ni][gu], sa, sb[ni], (k % 2) * 2 + gu, True)

            flat = _hold4([acc[ni][gu] for ni in range(2) for gu in range(2)])
            if kk != 0:
                for j in range_constexpr(4):
                    llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, (((wave - 1) * 4 + j) * 64 + lane) * 16), alignment=16)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if kk == 0:
                vals = [Vec(v) for v in flat]
                for k_w in range_constexpr(1, 4):
                    for j in range_constexpr(4):
                        other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (((k_w - 1) * 4 + j) * 64 + lane) * 16), alignment=16))
                        vals[j] = vals[j] + other
                y = [[_swiglu(fx.Float32(vals[ni * 2][v]), fx.Float32(vals[ni * 2 + 1][v])) for v in range_constexpr(4)] for ni in range_constexpr(2)]
                amax = fx.math.absf(y[0][0])
                for ni in range_constexpr(2):
                    for v in range_constexpr(4):
                        z = fx.math.absf(y[ni][v])
                        amax = (amax > z).select(amax, z)
                for sh in range_constexpr(2):
                    z = amax.shuffle_xor(16 << sh, 64)
                    amax = (amax > z).select(amax, z)
                e = (amax.bitcast(fx.Int32) - fx.Int32(0xE00000)) >> 23
                e = (e > 1).select(e, fx.Int32(1))
                scale = (e << 23).bitcast(fx.Float32)
                row = mb * bm + l16
                for ni in range_constexpr(2):
                    pk = _fp4(fx.Int32(0), y[ni][0], y[ni][1], scale, 0)
                    pk = _fp4(pk, y[ni][2], y[ni][3], scale, 1)
                    off = row * (I // 2) + col // 2 + ni * 8 + q16 * 2
                    buffer_ops.buffer_store(pk.to(fx.Int16), qr, off, offset_is_bytes=True, mask=tok < m, cache_modifier=1)
                buffer_ops.buffer_store(e.to(fx.Int8), ss, row * (I // 32) + col // 32, offset_is_bytes=True, mask=(tok < m) & (q16 == 0), cache_modifier=1)

    return routed_tile


@functools.cache
@launcher
def compile_g8_gate_final(*, ep_mode="par2"):
    bm = 16
    lds = 24576 if ep_mode == "par2" else 49152
    sh_tile = compile_shared_gate_g8(ep_mode=ep_mode)
    routed_tile = compile_routed_gate_g8()
    name = f"neon_g8_final_sh64_{ep_mode}_hsb1"

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
        Q: fx.Tensor, S: fx.Tensor, IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W8: fx.Tensor, WS8: fx.Tensor, Q8: fx.Tensor, S8: fx.Tensor,
        m: fx.Int32, rows: fx.Int32, nsh: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        if bid < nsh:
            sh_tile(base, bid, A8, AS8, W8, WS8, Q8, S8, m, m)
        if bid >= nsh:
            routed_tile(base, bid - nsh, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows)

    @flyc.jit
    def launch_fn(
        A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
        Q: fx.Tensor, S: fx.Tensor, IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W8: fx.Tensor, WS8: fx.Tensor, Q8: fx.Tensor, S8: fx.Tensor,
        m: fx.Int32, rows: fx.Int32, nsh: fx.Int32, stream: fx.Stream,
    ):
        kernel(A, AS, W, WS, Q, S, IDS, EIDS, NV, A8, AS8, W8, WS8, Q8, S8, m, rows, nsh).launch(
            grid=(rows // bm * 24 + nsh, 1, 1), block=(256, 1, 1), stream=stream
        )

    launch_fn.kernel_name = name
    launch_fn.compile_hints = PRELOAD_HINTS
    return launch_fn


@functools.cache
def compile_routed_down_d4(*, pf=3, id_rows=False):
    tn, bm, ni, n_sb, n_nb, row_dw = 256, 16, 4, 2, 24, 128

    @flyc.jit
    def routed_tile(base, rb, A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb = rb // n_nb
        nb_raw = rb % n_nb
        nb = (nb_raw % 8) * 3 + (nb_raw // 8)
        if const_expr(id_rows):
            record = fx.Int32(EIDS[mb])
            blocks = fx.Int32(EIDS[rows // 16])
            fx.rocdl.sched_barrier(0)
            active = mb < blocks
            expert = record & 127
        else:
            nr = fx.Int32(NV[0])
            active = mb * bm < nr
            expert = fx.Int32(EIDS[mb])

        if active:
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=rows * (I // 2))
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=rows * (I // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=H * I // 2, base_byte_offset=fx.Int64(expert) * (H * I // 2))
            sw = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=E * H * (I // 32))
            out = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * 4 * H * 2)
            ad = ((mb * bm + l16) * (I // 2) + q16 * 16) // 4
            sd = (mb * bm + l16) * (I // 32) // 4
            wd = [((nb * 16 + wave * ni + j) * 6 * 1024 + q16 * 256 + l16 * 16) // 4 for j in range_constexpr(ni)]
            swd_u = [((expert * (H // 32) + nb * 8 + wave * 2 + jp) * 3) * 64 + q16 * 16 + l16 for jp in range_constexpr(n_sb)]
            q16_8 = q16 * 8
            sa_v4 = Vec(buffer_ops.buffer_load(sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=0))
            sa_v2 = Vec(buffer_ops.buffer_load(sr, sd, vec_width=2, dtype=fx.Int32, soffset_bytes=16))
            sa_words = [sa_v4[0], sa_v4[1], sa_v4[2], sa_v4[3], sa_v2[0], sa_v2[1]]
            sb_all = [[buffer_ops.buffer_load(sw, swd_u[jp], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256) for jp in range_constexpr(n_sb)] for c2 in range_constexpr(3)]

            def load(k):
                bb = [buffer_ops.buffer_load(wr, wd[j], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 1024, cache_modifier=2) for j in range_constexpr(ni)]
                aa = buffer_ops.buffer_load(ar, ad, vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64)
                return aa, bb, sb_all[k // 2]

            acc = [None] * ni
            ring = [load(k) for k in range_constexpr(pf)]
            for k in range_constexpr(6):
                if const_expr(k + pf < 6):
                    ring.append(load(k + pf))
                aa, bb, sb_u = ring.pop(0)
                sa = _ubfe8(sa_words[k], q16_8)
                for j in range_constexpr(ni):
                    acc[j] = _mfma4(aa, bb[j], acc[j], sa, sb_u[j // 2], (k % 2) * 2 + j % 2)

            if const_expr(id_rows):
                # For id_rows (WT is unsorted topk_weights[m,4]), keep exact FP32 LDS transpose (ZERO indirect WT loads before _hold!)
                flat = _hold4([acc[j] for j in range(ni)])
                swz_w = (q16 & 1) * 16
                for j in range_constexpr(ni):
                    v = Vec(flat[j])
                    col_sw = (wave * 64 + j * 16 + l16) ^ swz_w
                    for ii in range_constexpr(4):
                        llvm.StoreOp(_raw(v[ii]), _lds_ptr(base, ((q16 * 4 + ii) * tn + col_sw) * 4))
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                row, t16 = tx // 16, tx % 16
                packed = fx.Int32(IDS[mb * bm + row])
                token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                pair = (token < m).select(token * 4 + slot, fx.Int32(0))
                weight = fx.Float32(WT[pair])
                swz_r = ((row // 4) & 1) * 16
                for c in range_constexpr(2):
                    col = t16 * 8 + c * 128
                    col_sw = col ^ swz_r
                    v0 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (row * tn + col_sw) * 4), alignment=16))
                    v1 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (row * tn + col_sw + 4) * 4), alignment=16))
                    p0, p1 = Vec((v0 * weight).to(fx.BFloat16).bitcast(fx.Int32)), Vec((v1 * weight).to(fx.BFloat16).bitcast(fx.Int32))
                    pk4 = Vec.from_elements([p0[0], p0[1], p1[0], p1[1]], fx.Int32)
                    buffer_ops.buffer_store(pk4, out, ((token * 4 + slot) * H + nb * tn + col) // 2, mask=token < m, cache_modifier=1)
            else:
                # Sorted WT: 4 contiguous WT loads + DPP-packed BF16-in-LDS (6/6 winner over D3 in 2001245!)
                w_rows = [fx.Float32(WT[mb * bm + q16 * 4 + ii]) for ii in range_constexpr(4)]
                flat = _hold4([acc[j] for j in range(ni)])
                for j in range_constexpr(ni):
                    _d4_pack_and_store_lds(base, flat[j], w_rows, 0, wave, j, l16, q16, row_dw, has_weight=True)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                row, t16 = tx // 16, tx % 16
                packed = fx.Int32(IDS[mb * bm + row])
                token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                swz_r = ((row >> 1) & 3) * 8
                for c in range_constexpr(2):
                    col_dw = t16 * 4 + c * 64
                    col_sw = col_dw ^ swz_r
                    pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, (row * row_dw + col_sw) * 4), alignment=16))
                    buffer_ops.buffer_store(pk4, out, ((token * 4 + slot) * H + nb * tn + t16 * 8 + c * 128) // 2, mask=token < m, cache_modifier=1)

    return routed_tile


@functools.cache
def compile_shared_down_d4(*, sh_bm=32, sh_tn=256):
    assert sh_bm in (16, 32, 64) and sh_tn in (128, 256)
    mr, ni = sh_bm // 16, sh_tn // 64
    n_sb = max(1, ni // 2)
    n_nb = H // sh_tn
    row_dw = sh_tn // 2

    @flyc.jit
    def tile(base, bid, A, AS, W, WS, OUT, m):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb = bid // n_nb
        nb_raw = bid % n_nb
        nb = (nb_raw % 8) * (n_nb // 8) + (nb_raw // 8)
        if mb * sh_bm < m:
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * I)
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (I // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=H * I)
            sw = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=H * (I // 32))
            out = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * H * 2)
            ad = [((mb * sh_bm + mi * 16 + l16) * I + q16 * 16) // 4 for mi in range_constexpr(mr)]
            sd = [(mb * sh_bm + mi * 16 + l16) * (I // 32) // 4 for mi in range_constexpr(mr)]
            wd = [((nb * (sh_tn // 16) + wave * ni + j) * 6 * 2048 + q16 * 256 + l16 * 16) // 4 for j in range_constexpr(ni)]
            swd_u = [((nb * (sh_tn // 32) + wave * n_sb + jp) * 3) * 64 + q16 * 16 + l16 for jp in range_constexpr(n_sb)]
            q16_8 = q16 * 8
            sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0)) for mi in range_constexpr(mr)]
            sa_v2 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=2, dtype=fx.Int32, soffset_bytes=16)) for mi in range_constexpr(mr)]
            sa_words = [[sa_v4[mi][0], sa_v4[mi][1], sa_v4[mi][2], sa_v4[mi][3], sa_v2[mi][0], sa_v2[mi][1]] for mi in range_constexpr(mr)]
            sb_all = [[buffer_ops.buffer_load(sw, swd_u[jp], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256) for jp in range_constexpr(n_sb)] for c2 in range_constexpr(3)]
            acc = [[None] * ni for _ in range(mr)]
            if const_expr(mr == 1):
                def load1(k_idx):
                    bb = [_load8_cm(wr, wd[j], k_idx * 2048, 256, 1) for j in range_constexpr(ni)]
                    aa = _load8_cm(ar, ad[0], k_idx * 128, 16, 0)
                    return aa, bb
                ring = [load1(0), load1(1)]
                for k in range_constexpr(6):
                    if const_expr(k + 2 < 6):
                        ring.append(load1(k + 2))
                    aa_m, bb = ring.pop(0)
                    sb_cur = sb_all[k // 2]
                    sa_m = _ubfe8(sa_words[0][k], q16_8)
                    for j in range_constexpr(ni):
                        acc[0][j] = _mfma8(aa_m, bb[j], acc[0][j], sa_m, sb_cur[j // 2], (k % 2) * 2 + j % 2)
            else:
                for k in range_constexpr(6):
                    sb_cur = sb_all[k // 2]
                    bb = [_load8_cm(wr, wd[j], k * 2048, 256, 1) for j in range_constexpr(ni)]
                    aa_next = _load8_cm(ar, ad[0], k * 128, 16, 0)
                    for mi in range_constexpr(mr):
                        aa_m = aa_next
                        if const_expr(mi + 1 < mr):
                            aa_next = _load8_cm(ar, ad[mi + 1], k * 128, 16, 0)
                        sa_m = _ubfe8(sa_words[mi][k], q16_8)
                        for j in range_constexpr(ni):
                            acc[mi][j] = _mfma8(aa_m, bb[j], acc[mi][j], sa_m, sb_cur[j // 2], (k % 2) * 2 + j % 2)
            flat = _hold8([acc[mi][j] for mi in range(mr) for j in range(ni)])
            for mi in range_constexpr(mr):
                for j in range_constexpr(ni):
                    _d4_pack_and_store_lds(base, flat[mi * ni + j], None, mi * 16, wave, j, l16, q16, row_dw, has_weight=False)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            row, t16 = tx // 16, tx % 16
            swz_r = ((row >> 1) & 3) * 8
            n_c = sh_tn // 128
            for mi in range_constexpr(mr):
                token = mb * sh_bm + mi * 16 + row
                for c in range_constexpr(n_c):
                    col_dw = t16 * 4 + c * 64
                    col_sw = col_dw ^ swz_r
                    pk4 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, ((mi * 16 + row) * row_dw + col_sw) * 4), alignment=16))
                    buffer_ops.buffer_store(pk4, out, (token * H + nb * sh_tn + t16 * 8 + c * 128) // 2, mask=token < m, cache_modifier=1)

    return tile


@functools.cache
@launcher
def compile_d4_down_final(*, sh_bm=32, pf=3):
    bm = 16
    lds = sh_bm * 256 * 2  # 16 KiB for sh_bm=32, 32 KiB for sh_bm=64 (1 barrier!)
    sh_tile = compile_shared_down_d4(sh_bm=sh_bm, sh_tn=256)
    routed_tile = compile_routed_down_d4(pf=pf, id_rows=False)
    name = f"neon_d4_final_bm16_sh{sh_bm}_pf{pf}"

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
        OUT: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W8: fx.Tensor, WS8: fx.Tensor, OUT8: fx.Tensor,
        m: fx.Int32, rows: fx.Int32, nsh: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        if bid < nsh:
            sh_tile(base, bid, A8, AS8, W8, WS8, OUT8, m)
        if bid >= nsh:
            routed_tile(base, bid - nsh, A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows)

    @flyc.jit
    def launch_fn(
        A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
        OUT: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W8: fx.Tensor, WS8: fx.Tensor, OUT8: fx.Tensor,
        m: fx.Int32, rows: fx.Int32, nsh: fx.Int32, stream: fx.Stream,
    ):
        kernel(A, AS, W, WS, OUT, IDS, WT, EIDS, NV, A8, AS8, W8, WS8, OUT8, m, rows, nsh).launch(
            grid=(rows // bm * 24 + nsh, 1, 1), block=(256, 1, 1), stream=stream
        )

    launch_fn.kernel_name = name
    launch_fn.compile_hints = PRELOAD_HINTS
    return launch_fn


# ===========================================================================
# 4. 32 & 64-Row ID-Rows Final (early-exit coop + bpre + par2 + D4 shared Down)
# ===========================================================================
@functools.cache
def compile_shared_gate_id_final(*, sh_bm=32, sh_pf=1, ep_mode="par2"):
    assert sh_bm in (16, 32)
    mr, kt, n_nb, tn = sh_bm // 16, 12, 24, 32

    @flyc.jit
    def tile(base, bid, A, AS, W, WS, Q, S, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        mb = bid // n_nb
        nb_raw = bid % n_nb
        nb = (nb_raw % 8) * 3 + (nb_raw // 8)
        if mb * sh_bm < m:
            col = nb * tn
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * H)
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=2 * I * H)
            ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=m * I)
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=m * (I // 32))
            tok = [mb * sh_bm + mi * 16 + l16 for mi in range_constexpr(mr)]
            ad = [(tok[mi] * H + kk * (kt * 128) + q16 * 16) // 4 for mi in range_constexpr(mr)]
            sd = [tok[mi] * (H // 32) // 4 + kk * kt for mi in range_constexpr(mr)]
            wd = [[((col // 16 + ni + gu * 48) * 48 * 2048 + q16 * 256 + l16 * 16) // 4 + kk * kt * 512
                   for gu in range_constexpr(2)] for ni in range_constexpr(2)]
            swd = [((col // 32 + gu * 24) * 24) * 64 + q16 * 16 + l16 + kk * (kt // 2) * 64 for gu in range_constexpr(2)]
            q16_8 = q16 * 8

            def load_bb(k_idx):
                return [[_load8_cm(wr, wd[ni][gu], k_idx * 2048, 256, cm=1) for gu in range_constexpr(2)] for ni in range_constexpr(2)]

            def load_sb(c2):
                return [buffer_ops.buffer_load(ws, swd[gu], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256) for gu in range_constexpr(2)]

            acc = [[[None] * 2 for _ in range(2)] for _ in range(mr)]
            if const_expr(mr == 1 and sh_pf == 2):
                bb0, bb1 = load_bb(0), load_bb(1)
                sb_cur = load_sb(0)
                aa_ring = [_load8_cm(ar, ad[0], 0, 16, cm=0), _load8_cm(ar, ad[0], 128, 16, cm=0)]
                sa_v4 = Vec(buffer_ops.buffer_load(sr, sd[0], vec_width=4, dtype=fx.Int32, soffset_bytes=0))
                for k in range_constexpr(kt):
                    if const_expr(k > 0 and k % 4 == 0):
                        sa_v4 = Vec(buffer_ops.buffer_load(sr, sd[0], vec_width=4, dtype=fx.Int32, soffset_bytes=(k // 4) * 16))
                    bb, bb0 = bb0, bb1
                    if const_expr(k + 2 < kt):
                        bb1 = load_bb(k + 2)
                    sb = sb_cur
                    if const_expr(k % 2 == 1 and (k // 2) + 1 < 6):
                        sb_cur = load_sb((k // 2) + 1)
                    if const_expr(k + 2 < kt):
                        aa_ring.append(_load8_cm(ar, ad[0], (k + 2) * 128, 16, cm=0))
                    aa = aa_ring.pop(0)
                    sa = _ubfe8(sa_v4[k % 4], q16_8)
                    for ni in range_constexpr(2):
                        for gu in range_constexpr(2):
                            acc[0][ni][gu] = _mfma8(aa, bb[ni][gu], acc[0][ni][gu], sa, sb[gu], (k % 2) * 2 + ni, True)
            else:
                bb_cur = load_bb(0)
                aa_next0 = _load8_cm(ar, ad[0], 0, 16, cm=0)
                sb_cur, sb_nxt = load_sb(0), load_sb(1)
                sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0)) for mi in range_constexpr(mr)]
                for k in range_constexpr(kt):
                    if const_expr(k > 0 and k % 4 == 0):
                        sa_v4 = [Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=(k // 4) * 16)) for mi in range_constexpr(mr)]
                    bb = bb_cur
                    if const_expr(k + 1 < kt):
                        bb_cur = load_bb(k + 1)
                    if const_expr(k > 0 and k % 2 == 0):
                        sb_cur = sb_nxt
                        if const_expr((k // 2) + 1 < 6):
                            sb_nxt = load_sb((k // 2) + 1)
                    sb = sb_cur
                    aa_cur = aa_next0
                    for mi in range_constexpr(mr):
                        if const_expr(mi + 1 < mr):
                            aa_step = _load8_cm(ar, ad[mi + 1], k * 128, 16, cm=0)
                        elif const_expr(k + 1 < kt):
                            aa_next0 = _load8_cm(ar, ad[0], (k + 1) * 128, 16, cm=0)
                        sa = _ubfe8(sa_v4[mi][k % 4], q16_8)
                        for ni in range_constexpr(2):
                            for gu in range_constexpr(2):
                                acc[mi][ni][gu] = _mfma8(aa_cur, bb[ni][gu], acc[mi][ni][gu], sa, sb[gu], (k % 2) * 2 + ni, True)
                        if const_expr(mi + 1 < mr):
                            aa_cur = aa_step

            flat = _hold8([acc[mi][ni][gu] for mi in range(mr) for ni in range(2) for gu in range(2)])
            if const_expr(mr == 2 and ep_mode == "par2"):
                if kk != 0:
                    s0 = kk - 1
                    for j in range_constexpr(4):
                        llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((s0 * 4 + j) * 64 + lane) * 16), alignment=16)
                if kk != 1:
                    s1 = 3 + (kk < 1).select(kk, kk - 1)
                    for j in range_constexpr(4):
                        llvm.StoreOp(_raw(flat[4 + j]), _lds_ptr(base, ((s1 * 4 + j) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                if kk == 0:
                    vals = [Vec(flat[j]) for j in range_constexpr(4)]
                    for k_w in range_constexpr(1, 4):
                        for j in range_constexpr(4):
                            other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (((k_w - 1) * 4 + j) * 64 + lane) * 16), alignment=16))
                            vals[j] = vals[j] + other
                    _swiglu_quant_store_shared_cm(vals, mb * sh_bm, col, l16, q16, tok[0], m, qr, ss, q_cm=1)
                if kk == 1:
                    vals = []
                    for j in range_constexpr(4):
                        t0 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((3 * 4 + j) * 64 + lane) * 16), alignment=16))
                        t1 = Vec(flat[4 + j])
                        t2 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((4 * 4 + j) * 64 + lane) * 16), alignment=16))
                        t3 = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, ((5 * 4 + j) * 64 + lane) * 16), alignment=16))
                        vals.append(((t0 + t1) + t2) + t3)
                    _swiglu_quant_store_shared_cm(vals, mb * sh_bm + 16, col, l16, q16, tok[1], m, qr, ss, q_cm=1)
            else:
                for mi in range_constexpr(mr):
                    if const_expr(mi > 0):
                        fx.gpu.barrier()
                    if kk != 0:
                        for j in range_constexpr(4):
                            llvm.StoreOp(_raw(flat[mi * 4 + j]), _lds_ptr(base, (((wave - 1) * 4 + j) * 64 + lane) * 16), alignment=16)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    if kk == 0:
                        vals = [Vec(flat[mi * 4 + j]) for j in range_constexpr(4)]
                        for k_w in range_constexpr(1, 4):
                            for j in range_constexpr(4):
                                other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (((k_w - 1) * 4 + j) * 64 + lane) * 16), alignment=16))
                                vals[j] = vals[j] + other
                        _swiglu_quant_store_shared_cm(vals, mb * sh_bm + mi * 16, col, l16, q16, tok[mi], m, qr, ss, q_cm=1)

    return tile


@functools.cache
def compile_routed_gate_id_final():
    n_nb, kt, pf = 24, 12, 3

    @flyc.jit
    def routed_tile(base, rb, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        mb = rb // n_nb
        nb_raw = rb % n_nb
        nb = (nb_raw % 8) * 3 + (nb_raw // 8)
        n_pairs = m * 4
        ir_ = buffer_ops.create_buffer_resource(IDS, max_size=False, num_records_bytes=n_pairs * 4)
        v1 = fx.Int32(buffer_ops.buffer_load(ir_, tx, vec_width=1, dtype=fx.Int32))
        p_id = (tx < n_pairs).select(v1, fx.Int32(-1))
        if tx < 128:
            llvm.StoreOp(_raw(fx.Int32(0)), _lds_ptr(base, tx * 4), alignment=4)
        if tx < 16:
            llvm.StoreOp(_raw(m), _lds_ptr(base, COOP_ROWS_OFF + tx * 4), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        slot1 = (p_id >= 0).select(p_id, fx.Int32(128) + tx)
        llvm.AtomicRMWOp(llvm.AtomicBinOp.add, _lds_ptr(base, slot1 * 4), _raw(fx.Int32(1)),
                         llvm.AtomicOrdering.monotonic, syncscope="workgroup", alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if wave == 0:
            cc = Vec(llvm.load(T.vec(2, T.i32), _lds_ptr(base, lane * 8), alignment=8))
            b0, b1 = (fx.Int32(cc[0]) + 15) >> 4, (fx.Int32(cc[1]) + 15) >> 4
            end = wave_incl_scan_i32(b0 + b1)
            start = end - b0 - b1
            total = fx.Int32(fx.rocdl.readlane(T.i32, end, fx.Int32(63)))
            has = (mb >= start) & (mb < end)
            mask = fx.Int64(fx.rocdl.ballot(T.i64, has))
            winner = (mask != fx.Int64(0)).select(fx.math.cttz(mask).to(fx.Int32), fx.Int32(0))
            second = mb >= start + b0
            local_e = lane * 2 + second.select(fx.Int32(1), fx.Int32(0))
            local_s = second.select(start + b0, start)
            exp0 = fx.Int32(fx.rocdl.readlane(T.i32, local_e, winner))
            org0 = fx.Int32(fx.rocdl.readlane(T.i32, local_s, winner))
            if lane == 0:
                llvm.StoreOp(_raw(exp0), _lds_ptr(base, 1536), alignment=4)
                llvm.StoreOp(_raw((mb - org0) * 16), _lds_ptr(base, 1540), alignment=4)
                llvm.StoreOp(_raw(total), _lds_ptr(base, 1544), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        expert = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1536), alignment=4))
        first = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1540), alignment=4))
        blocks = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1544), alignment=4))

        if (tx == 0) & (nb == 0):
            if mb == 0:
                EIDS[rows // 16] = blocks
            if mb < blocks:
                EIDS[mb] = expert

        if mb < blocks:
            col = nb * 32
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * (H // 2))
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=I * H, base_byte_offset=fx.Int64(expert) * (I * H))
            ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=E * I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * (I // 2))
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
            wd = [[(((col // 16 + ni) * 2 + gu) * 48 * 1024 + q16 * 256 + l16 * 16) // 4 + kk * kt * 256
                   for gu in range_constexpr(2)] for ni in range_constexpr(2)]
            swd = [((expert * 48 + col // 16 + ni) * 24) * 64 + q16 * 16 + l16 + kk * (kt // 2) * 64 for ni in range_constexpr(2)]
            q16_8 = q16 * 8
            bpre = [[buffer_ops.buffer_load(wr, wd[ni][gu], vec_width=4, dtype=fx.Int32, cache_modifier=2)
                     for gu in range_constexpr(2)] for ni in range_constexpr(2)]
            spre = [buffer_ops.buffer_load(ws, swd[ni], vec_width=1, dtype=fx.Int32) for ni in range_constexpr(2)]

            match = p_id == expert
            bal = rocdl.ballot(T.i64, _raw(match))
            lo = arith.trunci(T.i32, bal)
            hi = arith.trunci(T.i32, arith.shrui(bal, arith.constant(32, type=T.i64)))
            below = fx.Int32(rocdl.mbcnt_hi(T.i32, hi, rocdl.mbcnt_lo(T.i32, lo, _raw(fx.Int32(0)))))
            tot_w = fx.Int32(fx.rocdl.readlane(T.i32, below + match.select(fx.Int32(1), fx.Int32(0)), fx.Int32(63)))
            if lane == 0:
                llvm.StoreOp(_raw(tot_w), _lds_ptr(base, 1552 + wave * 4), alignment=4)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            p0 = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1552), alignment=4))
            p1 = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1556), alignment=4))
            p2 = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1560), alignment=4))
            w_off = (wave > 0).select(p0, fx.Int32(0)) + (wave > 1).select(p1, fx.Int32(0)) + (wave > 2).select(p2, fx.Int32(0))
            r_pos = w_off + below - first
            slot2 = (match & (r_pos >= 0) & (r_pos < 16)).select(r_pos, fx.Int32(16) + tx)
            llvm.StoreOp(_raw((tx >> 2) | ((tx & 3) << 24)), _lds_ptr(base, COOP_ROWS_OFF + slot2 * 4), alignment=4)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            packed = fx.Int32(llvm.load(T.i32, _lds_ptr(base, COOP_ROWS_OFF + l16 * 4), alignment=4))

            if (tx < 16) & (nb == 0):
                NV[mb * 16 + tx] = packed
            tok = packed & 0xFFFFFF
            ad = (tok * (H // 2) + kk * (kt * 64) + q16 * 16) // 4
            sd = tok * (H // 32) // 4 + kk * kt
            sa_all = [buffer_ops.buffer_load(sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=c4 * 16) for c4 in range_constexpr(3)]

            def load(k):
                bb = bpre if k == 0 else [
                    [buffer_ops.buffer_load(wr, wd[ni][gu], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 1024, cache_modifier=2)
                     for gu in range_constexpr(2)] for ni in range_constexpr(2)
                ]
                aa = buffer_ops.buffer_load(ar, ad, vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64)
                sb = spre if k == 0 else (
                    [buffer_ops.buffer_load(ws, swd[ni], vec_width=1, dtype=fx.Int32, soffset_bytes=(k // 2) * 256) for ni in range_constexpr(2)]
                    if k % 2 == 0 else None
                )
                return aa, bb, sb

            acc = [[None] * 2 for _ in range(2)]
            ring = [load(k) for k in range_constexpr(pf)]
            sb_live = None
            for k in range_constexpr(kt):
                if const_expr(k + pf < kt):
                    ring.append(load(k + pf))
                aa, bb, sb = ring.pop(0)
                if const_expr(k % 2 == 0):
                    sb_live = sb
                sa = _ubfe8(Vec(sa_all[k // 4])[k % 4], q16_8)
                for ni in range_constexpr(2):
                    for gu in range_constexpr(2):
                        acc[ni][gu] = _mfma4(aa, bb[ni][gu], acc[ni][gu], sa, sb_live[ni], (k % 2) * 2 + gu, True)

            flat = _hold4([acc[ni][gu] for ni in range(2) for gu in range(2)])
            if kk != 0:
                for j in range_constexpr(4):
                    llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, (((wave - 1) * 4 + j) * 64 + lane) * 16), alignment=16)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if kk == 0:
                vals = [Vec(v) for v in flat]
                for k_w in range_constexpr(1, 4):
                    for j in range_constexpr(4):
                        other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(base, (((k_w - 1) * 4 + j) * 64 + lane) * 16), alignment=16))
                        vals[j] = vals[j] + other
                y = [[_swiglu(fx.Float32(vals[ni * 2][v]), fx.Float32(vals[ni * 2 + 1][v])) for v in range_constexpr(4)] for ni in range_constexpr(2)]
                amax = fx.math.absf(y[0][0])
                for ni in range_constexpr(2):
                    for v in range_constexpr(4):
                        z = fx.math.absf(y[ni][v])
                        amax = (amax > z).select(amax, z)
                for sh in range_constexpr(2):
                    z = amax.shuffle_xor(16 << sh, 64)
                    amax = (amax > z).select(amax, z)
                e = (amax.bitcast(fx.Int32) - fx.Int32(0xE00000)) >> 23
                e = (e > 1).select(e, fx.Int32(1))
                scale = (e << 23).bitcast(fx.Float32)
                row = mb * 16 + l16
                for ni in range_constexpr(2):
                    pk = _fp4(fx.Int32(0), y[ni][0], y[ni][1], scale, 0)
                    pk = _fp4(pk, y[ni][2], y[ni][3], scale, 1)
                    off = row * (I // 2) + col // 2 + ni * 8 + q16 * 2
                    buffer_ops.buffer_store(pk.to(fx.Int16), qr, off, offset_is_bytes=True, mask=tok < m, cache_modifier=1)
                buffer_ops.buffer_store(e.to(fx.Int8), ss, row * (I // 32) + col // 32, offset_is_bytes=True, mask=(tok < m) & (q16 == 0), cache_modifier=1)

    return routed_tile


@functools.cache
@launcher
def compile_id_gate_final(*, sh_bm=32, sh_pf=1, ep_mode="par2"):
    bm = 16
    s_lds = 24576 if (sh_bm == 32 and ep_mode == "par2") else 12288
    lds = max(COOP_LDS_BYTES, s_lds)
    sh_tile = compile_shared_gate_id_final(sh_bm=sh_bm, sh_pf=sh_pf, ep_mode=ep_mode)
    routed_tile = compile_routed_gate_id_final()
    name = f"neon_id_g1_final_sh{sh_bm}_p{sh_pf}_{ep_mode}"

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
        Q: fx.Tensor, S: fx.Tensor, IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W8: fx.Tensor, WS8: fx.Tensor, Q8: fx.Tensor, S8: fx.Tensor,
        m: fx.Int32, rows: fx.Int32, nsh: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        if bid < nsh:
            sh_tile(base, bid, A8, AS8, W8, WS8, Q8, S8, m, m)
        if bid >= nsh:
            routed_tile(base, bid - nsh, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows)

    @flyc.jit
    def launch_fn(
        A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
        Q: fx.Tensor, S: fx.Tensor, IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W8: fx.Tensor, WS8: fx.Tensor, Q8: fx.Tensor, S8: fx.Tensor,
        m: fx.Int32, rows: fx.Int32, nsh: fx.Int32, stream: fx.Stream,
    ):
        kernel(A, AS, W, WS, Q, S, IDS, EIDS, NV, A8, AS8, W8, WS8, Q8, S8, m, rows, nsh).launch(
            grid=(rows // bm * 24 + nsh, 1, 1), block=(256, 1, 1), stream=stream
        )

    launch_fn.kernel_name = name
    launch_fn.compile_hints = PRELOAD_HINTS
    return launch_fn


@functools.cache
@launcher
def compile_id_down_final(*, sh_bm=32, sh_tn=256, pf=3):
    bm = 16
    lds = max(16 * 256 * 4, sh_bm * sh_tn * 2)  # 16 KiB (routed FP32 LDS + 1-barrier BF16 shared LDS!)
    sh_tile = compile_shared_down_d4(sh_bm=sh_bm, sh_tn=sh_tn)
    routed_tile = compile_routed_down_d4(pf=pf, id_rows=True)
    name = f"neon_id_d4_final_sh{sh_bm}_tn{sh_tn}_pf{pf}"

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
        OUT: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W8: fx.Tensor, WS8: fx.Tensor, OUT8: fx.Tensor,
        m: fx.Int32, rows: fx.Int32, nsh: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        if bid < nsh:
            sh_tile(base, bid, A8, AS8, W8, WS8, OUT8, m)
        if bid >= nsh:
            routed_tile(base, bid - nsh, A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows)

    @flyc.jit
    def launch_fn(
        A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
        OUT: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
        A8: fx.Tensor, AS8: fx.Tensor, W8: fx.Tensor, WS8: fx.Tensor, OUT8: fx.Tensor,
        m: fx.Int32, rows: fx.Int32, nsh: fx.Int32, stream: fx.Stream,
    ):
        kernel(A, AS, W, WS, OUT, IDS, WT, EIDS, NV, A8, AS8, W8, WS8, OUT8, m, rows, nsh).launch(
            grid=(rows // bm * 24 + nsh, 1, 1), block=(256, 1, 1), stream=stream
        )

    launch_fn.kernel_name = name
    launch_fn.compile_hints = PRELOAD_HINTS
    return launch_fn
