"""Hypothesis G5: Balanced XCD chunking (using NV[0], +-1 WG balance) + kk!=0 LDS skip + lean sh_vec + kernarg preload."""
import functools
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.common.warm_up import launcher
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.gemm1_a4w4_small import (
    H, I, E, _raw, _mfma as _mfma4, _hold as _hold4, _lds_ptr, _fp4, _swiglu,
)
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.shared_gemm1_a8w8 import (
    _mfma as _mfma8, _hold as _hold8, _load8, _swiglu_quant_store,
)
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.sort_a16w4 import moe_sort_a16w4
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.common.launch import _run_compiled
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.gemm2_a4w4_small import (
    compile_gemm2_shared_first as get_gemm2_sf,
)

PRELOAD_HINTS = {
    "llvm_options": {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
}


@functools.cache
def compile_routed_g5(*, pf=3, hoist=True, bb_first=True, xcd_bal=True, skip_w0_lds=True, w_cm=2):
    n_nb = 24
    kt = 12
    bm = 16
    tn = 32

    @flyc.jit
    def routed_tile(base, rb, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        nr = fx.Int32(NV[0])
        total_b = nr // bm
        total_wgs = total_b * n_nb

        if const_expr(xcd_bal):
            # Exact +-1 WG balanced partition of active workgroups [0..total_wgs-1] across 8 XCDs!
            # All 24 N-blocks of each mb stay contiguous on 1 XCD (24x XCD-L2 activation reuse)
            # AND consecutive mb blocks of hot experts stay on the same XCD!
            xcd = rb % 8
            pos = rb // 8
            base_w = total_wgs // 8
            rem = total_wgs % 8
            my_cnt = base_w + (xcd < rem).select(fx.Int32(1), fx.Int32(0))
            min_xr = (xcd < rem).select(xcd, rem)
            flat_idx = xcd * base_w + min_xr + pos
            active = pos < my_cnt
            mb = flat_idx // n_nb
            nb = flat_idx % n_nb
        else:
            mb = rb // n_nb
            nb = rb % n_nb
            active = mb * bm < nr

        if active:
            expert = fx.Int32(EIDS[mb])
            col = nb * tn
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * (H // 2))
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
            wr = buffer_ops.create_buffer_resource(
                W, max_size=False, num_records_bytes=I * H, base_byte_offset=fx.Int64(expert) * (I * H)
            )
            ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=E * I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * (I // 2))
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))

            tok = fx.Int32(IDS[mb * bm + l16]) & 0xFFFFFF
            ad = (tok * (H // 2) + kk * (kt * 64) + q16 * 16) // 4
            sd = tok * (H // 32) // 4 + kk * kt
            wd = [
                [
                    (((col // 16 + ni) * 2 + gu) * 48 * 1024 + q16 * 256 + l16 * 16) // 4 + kk * kt * 256
                    for gu in range_constexpr(2)
                ]
                for ni in range_constexpr(2)
            ]
            swd = [
                ((expert * 48 + col // 16 + ni) * 24) * 64 + q16 * 16 + l16 + kk * (kt // 2) * 64
                for ni in range_constexpr(2)
            ]

            if const_expr(hoist):
                sa_all = [
                    buffer_ops.buffer_load(sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=c4 * 16)
                    for c4 in range_constexpr(3)
                ]
                sb_all = [
                    [
                        buffer_ops.buffer_load(ws, swd[ni], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256)
                        for ni in range_constexpr(2)
                    ]
                    for c2 in range_constexpr(6)
                ]

                def load(k):
                    if const_expr(bb_first):
                        bb = [
                            [
                                buffer_ops.buffer_load(
                                    wr, wd[ni][gu], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 1024, cache_modifier=w_cm
                                )
                                for gu in range_constexpr(2)
                            ]
                            for ni in range_constexpr(2)
                        ]
                        aa = buffer_ops.buffer_load(ar, ad, vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64)
                    else:
                        aa = buffer_ops.buffer_load(ar, ad, vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64)
                        bb = [
                            [
                                buffer_ops.buffer_load(
                                    wr, wd[ni][gu], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 1024, cache_modifier=w_cm
                                )
                                for gu in range_constexpr(2)
                            ]
                            for ni in range_constexpr(2)
                        ]
                    return aa, bb, sb_all[k // 2]
            else:
                sa_words = []

                def load(k):
                    aa = buffer_ops.buffer_load(ar, ad, vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64)
                    if const_expr(k % 4 == 0):
                        sa_words.append(
                            buffer_ops.buffer_load(sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=k * 4)
                        )
                    sa = (fx.Int32(Vec(sa_words[-1])[k % 4]) >> (q16 * 8)) & 255
                    bb = [
                        [
                            buffer_ops.buffer_load(
                                wr, wd[ni][gu], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 1024, cache_modifier=w_cm
                            )
                            for gu in range_constexpr(2)
                        ]
                        for ni in range_constexpr(2)
                    ]
                    sb = [
                        buffer_ops.buffer_load(ws, swd[ni], vec_width=1, dtype=fx.Int32, soffset_bytes=(k // 2) * 256)
                        for ni in range_constexpr(2)
                    ]
                    return aa, sa, bb, sb

            acc = [[None] * 2 for _ in range(2)]
            ring = [load(k) for k in range_constexpr(pf)]
            for k in range_constexpr(kt):
                if const_expr(k + pf < kt):
                    ring.append(load(k + pf))
                if const_expr(hoist):
                    aa, bb, sb = ring.pop(0)
                    sa = (fx.Int32(Vec(sa_all[k // 4])[k % 4]) >> (q16 * 8)) & 255
                else:
                    aa, sa, bb, sb = ring.pop(0)
                for ni in range_constexpr(2):
                    for gu in range_constexpr(2):
                        acc[ni][gu] = _mfma4(aa, bb[ni][gu], acc[ni][gu], sa, sb[ni], (k % 2) * 2 + gu, True)

            flat = _hold4([acc[ni][gu] for ni in range(2) for gu in range(2)])
            if const_expr(skip_w0_lds):
                if kk != 0:
                    for j in range_constexpr(4):
                        llvm.StoreOp(
                            _raw(flat[j]), _lds_ptr(base, (((wave - 1) * 4 + j) * 64 + lane) * 16), alignment=16
                        )
            else:
                for j in range_constexpr(4):
                    llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((wave * 4 + j) * 64 + lane) * 16), alignment=16)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if kk == 0:
                vals = [Vec(v) for v in flat]
                for k_w in range_constexpr(1, 4):
                    slot_w = (k_w - 1) if const_expr(skip_w0_lds) else k_w
                    for j in range_constexpr(4):
                        other = Vec(
                            llvm.load(
                                T.vec(4, T.f32), _lds_ptr(base, ((slot_w * 4 + j) * 64 + lane) * 16), alignment=16
                            )
                        )
                        vals[j] = vals[j] + other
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
                e = (amax.bitcast(fx.Int32) - fx.Int32(0xE00000)) >> 23
                e = (e > 1).select(e, fx.Int32(1))
                scale = (e << 23).bitcast(fx.Float32)
                row = mb * bm + l16
                for ni in range_constexpr(2):
                    pk = _fp4(fx.Int32(0), y[ni][0], y[ni][1], scale, 0)
                    pk = _fp4(pk, y[ni][2], y[ni][3], scale, 1)
                    off = row * (I // 2) + col // 2 + ni * 8 + q16 * 2
                    buffer_ops.buffer_store(pk.to(fx.Int16), qr, off, offset_is_bytes=True, mask=tok < m)
                buffer_ops.buffer_store(
                    e.to(fx.Int8), ss, row * (I // 32) + col // 32, offset_is_bytes=True, mask=(tok < m) & (q16 == 0)
                )

    return routed_tile


@functools.cache
def compile_shared_g5(*, lds16=True, sh_hoist_sb=True, skip_w0_lds=True, sh_vec_cur=False):
    bm = 64
    pf = 1
    kt = 12
    mr = 4
    tn = 32

    @flyc.jit
    def tile(base, bid, A, AS, W, WS, Q, S, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        mb, nb = bid // (I // tn), bid % (I // tn)
        if mb * bm < m:
            col = nb * tn
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * H)
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=2 * I * H)
            ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=m * I)
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=m * (I // 32))
            tok = [mb * bm + mi * 16 + l16 for mi in range_constexpr(mr)]
            ad = [(tok[mi] * H + kk * (kt * 128) + q16 * 16) // 4 for mi in range_constexpr(mr)]
            sd = [tok[mi] * (H // 32) // 4 + kk * kt for mi in range_constexpr(mr)]
            wd = [
                [
                    ((col // 16 + ni + gu * 48) * 48 * 2048 + q16 * 256 + l16 * 16) // 4 + kk * kt * 512
                    for gu in range_constexpr(2)
                ]
                for ni in range_constexpr(2)
            ]
            swd = [
                ((col // 32 + gu * 24) * 24) * 64 + q16 * 16 + l16 + kk * (kt // 2) * 64
                for gu in range_constexpr(2)
            ]

            sb_all = (
                [
                    [
                        buffer_ops.buffer_load(ws, swd[gu], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256)
                        for gu in range_constexpr(2)
                    ]
                    for c2 in range_constexpr(6)
                ]
                if const_expr(sh_hoist_sb)
                else []
            )
            sa_cur = [None] * mr

            def load(k):
                aa = [_load8(ar, ad[mi], k * 128) for mi in range_constexpr(mr)]
                if const_expr(sh_vec_cur):
                    if const_expr(k % 4 == 0):
                        for mi in range_constexpr(mr):
                            sa_cur[mi] = buffer_ops.buffer_load(
                                sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 4
                            )
                    sa = [(fx.Int32(Vec(sa_cur[mi])[k % 4]) >> (q16 * 8)) & 255 for mi in range_constexpr(mr)]
                else:
                    sa = [
                        (
                            fx.Int32(buffer_ops.buffer_load(sr, sd[mi], vec_width=1, dtype=fx.Int32, soffset_bytes=k * 4))
                            >> (q16 * 8)
                        )
                        & 255
                        for mi in range_constexpr(mr)
                    ]
                bb = [[_load8(wr, wd[ni][gu], k * 2048, 256) for gu in range_constexpr(2)] for ni in range_constexpr(2)]
                sb = (
                    sb_all[k // 2]
                    if const_expr(sh_hoist_sb)
                    else [
                        buffer_ops.buffer_load(ws, swd[gu], vec_width=1, dtype=fx.Int32, soffset_bytes=(k // 2) * 256)
                        for gu in range_constexpr(2)
                    ]
                )
                return aa, sa, bb, sb

            acc = [[[None] * 2 for _ in range(2)] for _ in range(mr)]
            ring = [load(k) for k in range_constexpr(pf)]
            for k in range_constexpr(kt):
                if const_expr(k + pf < kt):
                    ring.append(load(k + pf))
                aa, sa, bb, sb = ring.pop(0)
                for mi in range_constexpr(mr):
                    for ni in range_constexpr(2):
                        for gu in range_constexpr(2):
                            acc[mi][ni][gu] = _mfma8(
                                aa[mi], bb[ni][gu], acc[mi][ni][gu], sa[mi], sb[gu], (k % 2) * 2 + ni, True
                            )

            flat = _hold8([acc[mi][ni][gu] for mi in range(mr) for ni in range(2) for gu in range(2)])

            if const_expr(lds16):
                for mi in range_constexpr(mr):
                    if const_expr(skip_w0_lds):
                        if kk != 0:
                            for j in range_constexpr(4):
                                llvm.StoreOp(
                                    _raw(flat[mi * 4 + j]),
                                    _lds_ptr(base, (((wave - 1) * 4 + j) * 64 + lane) * 16),
                                    alignment=16,
                                )
                    else:
                        for j in range_constexpr(4):
                            llvm.StoreOp(
                                _raw(flat[mi * 4 + j]),
                                _lds_ptr(base, ((wave * 4 + j) * 64 + lane) * 16),
                                alignment=16,
                            )
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    if kk == 0:
                        vals = [Vec(flat[mi * 4 + j]) for j in range_constexpr(4)]
                        for k_w in range_constexpr(1, 4):
                            slot_w = (k_w - 1) if const_expr(skip_w0_lds) else k_w
                            for j in range_constexpr(4):
                                other = Vec(
                                    llvm.load(
                                        T.vec(4, T.f32),
                                        _lds_ptr(base, ((slot_w * 4 + j) * 64 + lane) * 16),
                                        alignment=16,
                                    )
                                )
                                vals[j] = vals[j] + other
                        _swiglu_quant_store(vals, 1, mb * bm + mi * 16, col, l16, q16, [tok[mi]], m, qr, ss)
                    if const_expr(mi + 1 < mr):
                        fx.gpu.barrier()
            else:
                for j in range_constexpr(mr * 4):
                    llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((wave * mr * 4 + j) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                if kk == 0:
                    vals = [Vec(v) for v in flat]
                    for k_w in range_constexpr(1, 4):
                        for j in range_constexpr(mr * 4):
                            other = Vec(
                                llvm.load(
                                    T.vec(4, T.f32),
                                    _lds_ptr(base, ((k_w * mr * 4 + j) * 64 + lane) * 16),
                                    alignment=16,
                                )
                            )
                            vals[j] = vals[j] + other
                    _swiglu_quant_store(vals, mr, mb * bm, col, l16, q16, tok, m, qr, ss)

    return tile


ARMS = {
    "act":           dict(pf=3, lds16=False, hoist=False, bb_first=False, xcd_bal=False, skip_w0=False, sh_sb=False, sh_vec=False, w_cm=2, preload=False),
    "g5_bbf":        dict(pf=3, lds16=True,  hoist=True,  bb_first=True,  xcd_bal=False, skip_w0=False, sh_sb=True,  sh_vec=False, w_cm=2, preload=False),
    "g5_xcd_bal":    dict(pf=3, lds16=True,  hoist=True,  bb_first=True,  xcd_bal=True,  skip_w0=False, sh_sb=True,  sh_vec=False, w_cm=2, preload=False),
    "g5_xcd_pf4":    dict(pf=4, lds16=True,  hoist=True,  bb_first=True,  xcd_bal=True,  skip_w0=False, sh_sb=True,  sh_vec=False, w_cm=2, preload=False),
    "g5_xcd_opt":    dict(pf=3, lds16=True,  hoist=True,  bb_first=True,  xcd_bal=True,  skip_w0=True,  sh_sb=True,  sh_vec=True,  w_cm=2, preload=True),
    "g5_xcd_opt_p4": dict(pf=4, lds16=True,  hoist=True,  bb_first=True,  xcd_bal=True,  skip_w0=True,  sh_sb=True,  sh_vec=True,  w_cm=2, preload=True),
    "g5_xcd_opt_w0": dict(pf=3, lds16=True,  hoist=True,  bb_first=True,  xcd_bal=True,  skip_w0=True,  sh_sb=True,  sh_vec=True,  w_cm=0, preload=True),
    "g5_opt_noxcd":  dict(pf=3, lds16=True,  hoist=True,  bb_first=True,  xcd_bal=False, skip_w0=True,  sh_sb=True,  sh_vec=True,  w_cm=2, preload=True),
}


@functools.cache
@launcher
def compile_variant_shared_first(arm_name: str):
    cfg = ARMS[arm_name]
    pf = cfg["pf"]
    bm = 16
    sh_bm = 64
    if not cfg["lds16"]:
        lds = 4 * 4 * 4 * 64 * 16
    elif cfg["skip_w0"]:
        lds = 3 * 4 * 64 * 16  # 12 KiB (only waves 1, 2, 3 write!)
    else:
        lds = 4 * 4 * 64 * 16  # 16 KiB
    name = f"neon_g5_{arm_name}_bm16_tn32_kw4_pf{pf}_shbm64"

    sh_tile = compile_shared_g5(
        lds16=cfg["lds16"], sh_hoist_sb=cfg["sh_sb"], skip_w0_lds=cfg["skip_w0"], sh_vec_cur=cfg["sh_vec"]
    )
    routed_tile = compile_routed_g5(
        pf=pf, hoist=cfg["hoist"], bb_first=cfg["bb_first"], xcd_bal=cfg["xcd_bal"],
        skip_w0_lds=cfg["skip_w0"], w_cm=cfg["w_cm"],
    )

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
    if cfg["preload"]:
        launch_fn.compile_hints = PRELOAD_HINTS
    return launch_fn


def a4w4_experts_neon(x_quant, w13, w2, scales, topk_weights, topk_ids, *, shared, arm: str):
    xq, xs = x_quant
    n = xq.shape[0]
    bm = 16
    sh_bm = 64
    ids, wt, eids, nv = moe_sort_a16w4(topk_ids, topk_weights, 128, bm)
    rows = ids.numel()
    q = torch.empty((rows, 384), device=xq.device, dtype=torch.uint8)
    s = torch.empty((rows, 24), device=xq.device, dtype=torch.uint8)
    out = torch.empty((n, 4, 6144), device=xq.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream()
    q8, s8, sw = shared
    hq = torch.empty((n, 768), device=xq.device, dtype=torch.uint8)
    hs = torch.empty((n, 24), device=xq.device, dtype=torch.uint8)
    nsh = (n + sh_bm - 1) // sh_bm * 24
    _run_compiled(
        compile_variant_shared_first(arm),
        xq.view(-1), xs.view(torch.uint8).view(-1), w13.view(-1), scales.w13.view(-1),
        q.view(-1), s.view(-1), ids, eids, nv,
        q8.view(-1), s8.view(-1), sw.w13.view(-1), sw.s13.view(-1), hq.view(-1), hs.view(-1),
        n, rows, nsh, stream,
    )
    sh_out = torch.empty((n, 6144), device=xq.device, dtype=torch.bfloat16)
    g2_bm = min(sh_bm, bm)
    _run_compiled(
        get_gemm2_sf(tn=256, bm=bm, sh_tn=256, sh_bm=g2_bm),
        q.view(-1), s.view(-1), w2.view(-1), scales.w2.view(-1), out.view(-1),
        ids, wt, eids, nv, hq.view(-1), hs.view(-1), sw.w2.view(-1), sw.s2.view(-1), sh_out.view(-1),
        n, rows, (n + g2_bm - 1) // g2_bm * (6144 // 256), stream,
    )
    return out, sh_out
