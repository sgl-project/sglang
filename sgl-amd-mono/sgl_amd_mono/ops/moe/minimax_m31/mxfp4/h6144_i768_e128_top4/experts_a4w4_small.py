# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Mega-Stack V1 W4A4 expert host on 16/32-row blocks (to 448 tokens) with shared-first routing."""
import os
import torch
from .sort_a16w4 import moe_sort_a16w4
from .common.launch import _run_compiled

INLINE_SORT_MAX = 16
ID_ROWS_FROM, ID_ROWS_MAX = 17, 64
_ENABLE_V1_MOE = os.getenv("M31_V1_MOE", "1") != "0"
_ENABLE_V8_ID_CHAIN = os.getenv("M31_V8_ID_CHAIN", "1") != "0"
_ENABLE_V16_FUSED_MOE = os.getenv("M31_V16_FUSED_MOE", "1") != "0"
_V24_SMALL_MAX = int(os.getenv("M31_V24_MOE_SMALL_MAX", "768"))


def id_rows_for(n):
    return _ENABLE_V8_ID_CHAIN and n in (32, 64)


def id_pairs_for(n):
    return 64 if n <= 16 else 128 if n <= 32 else 256 if n <= 64 else 512


def a4w4_experts(x_quant, w13, w2, scales, topk_weights, topk_ids, *, shared, kw=None, pf=3, tn=256, bm=None,
                 inline=None, id_rows=False):
    xq, xs = x_quant
    n = xq.shape[0]
    selected_kw, selected_bm = small_config_for(n, id_rows=id_rows)
    if kw is None:
        kw = selected_kw
    if bm is None:
        bm = selected_bm
    if inline is None:
        inline = n <= INLINE_SORT_MAX and not id_rows

    if inline:
        assert n <= 16 and bm == 16
        from .gemm1_a4w4_inline_sort import compile_gemm1_shared_first
        from .gemm2_a4w4_inline_sort import compile_gemm2_shared_first as get_gemm2_sf
        ids, wt, eids, nv = topk_ids.data_ptr(), topk_weights.view(-1), topk_ids.view(-1), topk_ids.view(-1)
        rows = n * 4 * 16
    elif id_rows:
        assert n <= ID_ROWS_MAX and kw == 4 and bm == 16
        from .gemm1_a4w4_id_rows import compile_gemm1_shared_first
        from .gemm2_a4w4_id_rows import compile_gemm2_shared_first as get_gemm2_sf
        from .sort_a16w4 import max_sorted_rows
        rows = max_sorted_rows(n, 128, 4, bm)
        eids = torch.empty(rows // 16 + 1, device=xq.device, dtype=torch.int32)
        nv = torch.empty(rows, device=xq.device, dtype=torch.int32)
        ids, wt = topk_ids.view(-1), topk_weights.view(-1)
    else:
        from .gemm1_a4w4_small import compile_gemm1_shared_first
        from .gemm2_a4w4_small import compile_gemm2_shared_first as get_gemm2_sf
        _fused_min_s = 17 if os.getenv("M31_V45_MOE_FUSED_LOWBS", "1") != "0" else (129 if os.getenv("M31_V16_FUSED_BM32_256", "1") != "0" else 257)
        _sh_tn_s = shared_g2_columns_for(n)
        _use_compact_pm = (
            _ENABLE_V16_FUSED_MOE
            and kw == 4 and tn == 256 and _sh_tn_s == 256
            and _fused_min_s <= n <= _V24_SMALL_MAX and bm == 32
            and os.getenv("M31_V18_MOE_PAIR", "1") != "0"
            and os.getenv("M31_V18_MOE_COMPACT_PAIR", "1") != "0"
            and os.getenv("M31_V18_MOE_WCM", "2") != "cond"
        )
        ids, wt, eids, nv = moe_sort_a16w4(topk_ids, topk_weights, 128, bm, pair_meta=_use_compact_pm)
        rows = ids.numel()

    q = torch.empty((rows, 384), device=xq.device, dtype=torch.uint8)
    s = torch.empty((rows, 24), device=xq.device, dtype=torch.uint8)
    out = torch.empty((n, 4, 6144), device=xq.device, dtype=torch.bfloat16)
    routing_args = (ids,) if inline else (ids, eids, nv)
    ids2 = nv if id_rows else ids
    stream = torch.cuda.current_stream()
    q8, s8, sw = shared
    hq = torch.empty((n, 768), device=xq.device, dtype=torch.uint8)
    hs = torch.empty((n, 24), device=xq.device, dtype=torch.uint8)
    sh_tn = shared_g2_columns_for(n)
    sh_out = torch.empty((n, 6144), device=xq.device, dtype=torch.bfloat16)

    if inline and _ENABLE_V16_FUSED_MOE and os.getenv("M31_V28_MOE_INLINE_FUSED", "1") != "0" and tn == 256:
        from .m31_moe_inline_fused import a4w4_experts_inline_fused
        _kw = 1
        _tn2 = 512 if n <= 8 else 256
        _pf1 = 3
        return a4w4_experts_inline_fused(
            xq, xs, w13, w2, scales, topk_ids, wt, q8, s8, sw,
            rows=rows, q=q, s=s, out=out, hq=hq, hs=hs, sh_out=sh_out,
            stream=stream, kw=_kw, tn2=_tn2, pf1=_pf1, pf2=2, w_cm=2, ws_cm=0, sh_cm=0,
        )

    if _ENABLE_V8_ID_CHAIN and id_rows and not inline and n in (32, 64) and (bm, tn, kw, pf) == (16, 256, 4, 3) and sh_tn == 256:
        from .m31_id_chain import compile_id_gate_final, compile_id_down_final
        _sh_bm = n // 2
        _id_sh_tn = 128 if n == 32 else 256
        _up = compile_id_gate_final(sh_bm=_sh_bm, sh_pf=1, ep_mode="ser" if n == 32 else "par2")
        _down = compile_id_down_final(sh_bm=_sh_bm, sh_tn=_id_sh_tn, pf=3)
        _run_compiled(_up, xq.view(-1), xs.view(torch.uint8).view(-1), w13.view(-1), scales.w13.view(-1),
                      q.view(-1), s.view(-1), *routing_args, q8.view(-1), s8.view(-1),
                      sw.w13.view(-1), sw.s13.view(-1), hq.view(-1), hs.view(-1), n, rows, 48, stream)
        _nsh_down = (n + _sh_bm - 1) // _sh_bm * (6144 // _id_sh_tn)
        _run_compiled(_down, q.view(-1), s.view(-1), w2.view(-1), scales.w2.view(-1), out.view(-1),
                      ids2, wt, eids, nv, hq.view(-1), hs.view(-1), sw.w2.view(-1), sw.s2.view(-1),
                      sh_out.view(-1), n, rows, _nsh_down, stream)
        return out, sh_out

    _fused_min = 17 if os.getenv("M31_V45_MOE_FUSED_LOWBS", "1") != "0" else (129 if os.getenv("M31_V16_FUSED_BM32_256", "1") != "0" else 257)
    if _ENABLE_V16_FUSED_MOE and not inline and not id_rows and kw == 4 and tn == 256 and sh_tn == 256 and _fused_min <= n <= _V24_SMALL_MAX and bm == 32:
        if os.getenv("M31_V23_MOE_KW1", "1") != "0" and _use_compact_pm:
            from .m31_moe_fused_bm32_kw1 import a4w4_experts_fused_kw
            _sh_kw = 4 if n <= 128 else (2 if n <= 224 else 1)
            _kw1 = 2 if 225 <= n <= 304 else 1
            return a4w4_experts_fused_kw(
                xq, xs, w13, w2, scales, ids2, wt, eids, nv, q8, s8, sw,
                rows=rows, q=q, s=s, out=out, hq=hq, hs=hs, sh_out=sh_out, stream=stream,
                kw1=_kw1, tn2=512, w_cm=2, ws_cm=0, sh_cm=0, pf2_g1=False, pf2_g2=True,
                sh_kw=_sh_kw, sh_bm=32, sh_tn2=512, sh_spread=True,
            )
        from .m31_moe_fused_bm32 import a4w4_experts_fused
        return a4w4_experts_fused(
            xq, xs, w13, w2, scales, ids2, wt, eids, nv, q8, s8, sw,
            bm=32, rows=rows, q=q, s=s, out=out, hq=hq, hs=hs, sh_out=sh_out, stream=stream,
        )
    if _ENABLE_V1_MOE and not inline and not id_rows and kw == 4 and tn == 256 and sh_tn == 256:
        if 129 <= n <= 256 and bm == 16:
            # G5 gate (occ=4, 16 KiB LDS, sh_bm=64) + D3 down (sh_bm=32, XOR-16 LDS, dwordx4)
            from .m31_gate_g5 import compile_variant_shared_first
            from .m31_g5_down import compile_neon_down_shared_first
            nsh1 = (n + 63) // 64 * 24
            _run_compiled(compile_variant_shared_first("g5_bbf"), xq.view(-1),
                          xs.view(torch.uint8).view(-1), w13.view(-1), scales.w13.view(-1), q.view(-1), s.view(-1),
                          *routing_args, q8.view(-1), s8.view(-1), sw.w13.view(-1), sw.s13.view(-1),
                          hq.view(-1), hs.view(-1), n, rows, nsh1, stream)
            nsh2 = (n + 31) // 32 * 24
            _run_compiled(compile_neon_down_shared_first(), q.view(-1), s.view(-1), w2.view(-1),
                          scales.w2.view(-1), out.view(-1), ids2, wt, eids, nv,
                          hq.view(-1), hs.view(-1), sw.w2.view(-1), sw.s2.view(-1), sh_out.view(-1),
                          n, rows, nsh2, stream)
            return out, sh_out
        if 257 <= n <= 448 and bm == 32:
            # moe_small_final: bm=32 dyn_skip=True, sh_bm=32 sh_kw=4 sh_pf=1; GEMM2 sh_bm=16 out_cm=2
            from .m31_moe_small_final import (
                compile_gemm1_shared_first as mf_g1,
                compile_gemm2_shared_first as mf_g2,
            )
            nsh1 = (n + 31) // 32 * 24
            _run_compiled(mf_g1(kw=4, pf=3, bm=32, sh_bm=32, sh_kw=4, sh_pf=1, dyn_skip=True),
                          xq.view(-1), xs.view(torch.uint8).view(-1), w13.view(-1), scales.w13.view(-1),
                          q.view(-1), s.view(-1), *routing_args, q8.view(-1), s8.view(-1),
                          sw.w13.view(-1), sw.s13.view(-1), hq.view(-1), hs.view(-1), n, rows, nsh1, stream)
            nsh2 = (n + 15) // 16 * 24
            _run_compiled(mf_g2(tn=256, bm=32, pf=3, sh_bm=16, sh_tn=256, sh_pf=1, out_cm=2, dyn_skip=True),
                          q.view(-1), s.view(-1), w2.view(-1), scales.w2.view(-1), out.view(-1),
                          ids2, wt, eids, nv, hq.view(-1), hs.view(-1), sw.w2.view(-1), sw.s2.view(-1),
                          sh_out.view(-1), n, rows, nsh2, stream)
            return out, sh_out
        if 97 <= n <= 128 and bm == 16:
            # moe_small_final at 97..128: override sh_kw=4 (avoids sh_kw==2 assert)
            from .m31_moe_small_final import (
                compile_gemm1_shared_first as mf_g1,
                compile_gemm2_shared_first as mf_g2,
            )
            nsh1 = (n + 15) // 16 * 24
            _run_compiled(mf_g1(kw=4, pf=2, bm=16, sh_bm=16, sh_kw=4, sh_pf=1, dyn_skip=False),
                          xq.view(-1), xs.view(torch.uint8).view(-1), w13.view(-1), scales.w13.view(-1),
                          q.view(-1), s.view(-1), *routing_args, q8.view(-1), s8.view(-1),
                          sw.w13.view(-1), sw.s13.view(-1), hq.view(-1), hs.view(-1), n, rows, nsh1, stream)
            nsh2 = (n + 15) // 16 * 24
            _run_compiled(mf_g2(tn=256, bm=16, pf=3, sh_bm=16, sh_tn=256, sh_pf=1, out_cm=0, dyn_skip=False),
                          q.view(-1), s.view(-1), w2.view(-1), scales.w2.view(-1), out.view(-1),
                          ids2, wt, eids, nv, hq.view(-1), hs.view(-1), sw.w2.view(-1), sw.s2.view(-1),
                          sh_out.view(-1), n, rows, nsh2, stream)
            return out, sh_out

    sh_bm, sh_kw, sh_pf = shared_fold_tile_for(n)
    assert kw == 4 and (bm == 16 or not inline) and ((sh_bm, sh_kw, sh_pf) == (16, 4, 2) or not inline)
    nsh = (n + sh_bm - 1) // sh_bm * (24 // (4 // sh_kw))
    g1_kw = {} if inline else {"sh_bm": sh_bm, "sh_kw": sh_kw, "sh_pf": sh_pf}
    if id_rows:
        g1_kw["pairs"] = id_pairs_for(n)
    _run_compiled(compile_gemm1_shared_first(kw=kw, pf=pf, bm=bm, **g1_kw), xq.view(-1),
                  xs.view(torch.uint8).view(-1), w13.view(-1), scales.w13.view(-1), q.view(-1), s.view(-1),
                  *routing_args, q8.view(-1), s8.view(-1), sw.w13.view(-1), sw.s13.view(-1),
                  hq.view(-1), hs.view(-1), n, rows, nsh, stream)
    g2_bm = shared_fold_down_rows_for(sh_bm, bm)
    g2_kw = {} if inline else {"sh_bm": g2_bm}
    _run_compiled(get_gemm2_sf(tn=tn, bm=bm, sh_tn=sh_tn, **g2_kw), q.view(-1), s.view(-1), w2.view(-1),
                  scales.w2.view(-1), out.view(-1), ids2, wt, *((eids, nv) if not inline else ()),
                  hq.view(-1), hs.view(-1), sw.w2.view(-1), sw.s2.view(-1), sh_out.view(-1),
                  n, rows, (n + g2_bm - 1) // g2_bm * (6144 // sh_tn), stream)
    return out, sh_out


def shared_g2_columns_for(n):
    return 64 if n <= 16 else 256


def shared_fold_tile_for(n):
    if n <= 96:
        return 16, 4, 2
    if n <= 128:
        return 16, 2, 2
    return (64, 4, 1) if n <= 384 else (64, 2, 1)


def shared_fold_down_rows_for(sh_bm, bm):
    return min(sh_bm, bm)


def small_config_for(n, *, id_rows=None):
    if id_rows is None:
        id_rows = id_rows_for(n)
    if n <= INLINE_SORT_MAX or id_rows:
        return 4, 16
    if os.getenv("M31_V45_MOE_FUSED_LOWBS", "1") != "0" and _ENABLE_V16_FUSED_MOE:
        return 4, 32
    _bm16_max = 128 if os.getenv("M31_V16_FUSED_BM32_256", "1") != "0" else 256
    return 4, (16 if n <= _bm16_max else 32)
