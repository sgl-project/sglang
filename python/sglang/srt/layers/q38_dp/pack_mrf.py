# Vendored from TRT-LLM (tensorrt_llm/_torch/kernels/blackwell/moe_route_front.py, dashboard image), Apache-2.0.
# L47: helpers + route_one_token only (lines 1-338).
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MoE decode route front (512 experts, top-10) for DecodeFront's steps above the one-launch front
(``decode_front.route_front_steps``: from ``ROUTER_MAX_TOKENS + 1`` rows, or from ``FUSED_FRONT_MAX_TOKENS + 1``
where the model declares the TP decode kernels).

After the router GEMM (the stock one; with the decode kernels, the CuTe router GEMM for ``ROUTER_MAX_TOKENS + 1`` to
``ROUTER_GEMM_MAX_TOKENS`` rows; constants of ``decode_front``), routing +
trtllm-gen pre-routed tables + NVFP4 quantization of the MoE input run in one launch of thread-block clusters.
:mod:`moe_decode_front` covers the smaller steps with a single routing CTA. Outputs are
bitwise: ids / BF16 weights as :mod:`moe_decode_front`, xq / xsf as ``fp4_quantize`` (linear scale layout), tables
(``prerouted_table_sizes`` order) as the Triton route kernel's up to the row order inside an expert's block. ``lean``
builds the same tables with a cheaper count exchange and releases its dependent (FC1) at kernel start.

``ids_in`` (the routing-only launch, clusters of 16): the rows arrive already routed by their owners
(:func:`route_one_token`, the same statements as the routing warps here) as ``IDS_ROW_SLOTS`` 16-bit slots a row,
and the routing cluster only builds the masks, picks and tables from them.
"""

from __future__ import annotations

from typing import Optional, Union

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op

from .pack_mdf import (
    _SORT16,
    _add,
    _asm,
    _below,
    _bit,
    _div_bf16,
    _exp_tr,
    _f32,
    _gdc_launch,
    _gdc_wait,
    _i32,
    _i64,
    _key1,
    _key_val,
    _ld_f32,
    _ld_shared,
    _max_u32,
    _min_u32,
    _nvfp4_block,
    _popc,
    _red_or_shared,
    _redux_max_u32,
    _scan_add,
    _sel_eq,
    _sel_eq_f,
    _sel_lt,
    _smem_addr,
    _SmemAllocator,
    _st_b16,
    _st_b32,
    _st_shared,
    _st_u8,
    _st_v2,
    _struct,
    _sub,
    _unpack,
    max_num_tiles,
)


@dsl_user_op
def _keys2(word: Int32, idx: Int32, *, loc=None, ip=None):
    """Top-k keys of the two BF16 logits in ``word`` (expert ``idx`` in the low half, ``idx + 1`` in the high
    half): ``twiddle(bits) << 16 | (65535 - expert)``, unsigned order = value order, ties -> smaller expert.
    twiddle: negative -> bits ^ 0xFFFF, else bits | 0x8000."""
    out = _asm(
        _struct(2),
        [_i32(word, loc, ip), _i32(idx, loc, ip)],
        "{\n\t.reg .b32 lo, hi, t, m, bb;\n\t.reg .pred p;\n\t"
        "and.b32 lo, $2, 65535;\n\tshr.u32 hi, $2, 16;\n\t"
        "and.b32 t, lo, 32768;\n\tsetp.ne.u32 p, t, 0;\n\tselp.b32 m, 65535, 32768, p;\n\t"
        "xor.b32 lo, lo, m;\n\t"
        "and.b32 t, hi, 32768;\n\tsetp.ne.u32 p, t, 0;\n\tselp.b32 m, 65535, 32768, p;\n\t"
        "xor.b32 hi, hi, m;\n\t"
        "mov.b32 bb, 65535;\n\tsub.u32 bb, bb, $3;\n\t"
        "shl.b32 lo, lo, 16;\n\tor.b32 $0, lo, bb;\n\t"
        "sub.u32 bb, bb, 1;\n\tshl.b32 hi, hi, 16;\n\tor.b32 $1, hi, bb;\n\t}",
        "=r,=r,r,r",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack(out, 2, loc, ip)


ROUTE_CLUSTER = 8
ROUTE_THREADS = 1024
# Clusters of 16 (route mode; a non-portable size, which the DSL allows on every kernel) take 257..512 tokens with
# the same one-warp-per-token routing and 32-bit per-CTA token masks (TPC = ceil(M / 16) <= 32). The launcher then
# uses 3 quantization clusters, so the grid stays at 64 CTAs. 513..1024 tokens: TPC <= 64, two tokens per warp
# (the full-sort routing path) and two-word per-expert token masks. 1025..2048 tokens (`WIDE_MAX_ROWS`): TPC <= 128,
# three or four tokens per warp (only on the one-token fast path, ``fast2``, or over routed rows, ``ids_in``) and three
# or four mask words per expert.
ROUTE_CLUSTER_WIDE = 16
#: The most rows a launch takes (clusters of 16, four tokens a warp, four mask words an expert).
WIDE_MAX_ROWS = 2048


@dsl_user_op
def _cluster_arrive_release(*, loc=None, ip=None) -> None:
    _asm(None, [], "barrier.cluster.arrive.release.aligned;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _cluster_wait_acquire(*, loc=None, ip=None) -> None:
    _asm(None, [], "barrier.cluster.wait.acquire.aligned;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _bulk_push(
    dst: Int32, mbar: Int32, src: Int32, rank: Int32, nbytes: Int32, *, loc=None, ip=None
) -> None:
    """cp.async.bulk of ``nbytes`` from this CTA's shared memory ``src`` to ``dst`` in cluster CTA ``rank``,
    completing transaction bytes on that CTA's mbarrier ``mbar`` (dst / mbar are this CTA's offsets, mapped)."""
    _asm(
        None,
        [
            _i32(dst, loc, ip),
            _i32(mbar, loc, ip),
            _i32(src, loc, ip),
            _i32(rank, loc, ip),
            _i32(nbytes, loc, ip),
        ],
        "{\n\t.reg .b32 rd, rb;\n\tmapa.shared::cluster.u32 rd, $0, $3;\n\tmapa.shared::cluster.u32 rb, $1, $3;\n\t"
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [rd], [$2], $4, [rb];\n\t}",
        "r,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_commit(*, loc=None, ip=None) -> None:
    _asm(None, [], "cp.async.bulk.commit_group;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _ld_dsmem_b32(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
    """The word at shared-memory address ``addr`` of cluster CTA ``rank``."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(addr, loc, ip), _i32(rank, loc, ip)],
            "{\n\t.reg .b32 ra;\n\tmapa.shared::cluster.u32 ra, $1, $2;\n\t"
            "ld.shared::cluster.b32 $0, [ra];\n\t}",
            "=r,r,r,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_cg_v4w(addr: Int64, *, loc=None, ip=None):
    out = _asm(
        _struct(4),
        [_i64(addr, loc, ip)],
        "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        loc=loc,
        ip=ip,
    )
    return _unpack(out, 4, loc, ip)


@dsl_user_op
def _ld_u16(addr: Int64, *, loc=None, ip=None) -> Int32:
    """The 16-bit word at ``addr``, zero-extended (after the dependency wait: its producer is an earlier grid)."""
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip)],
            "{\n\t.reg .u16 h;\n\tld.global.u16 h, [$1];\n\tcvt.u32.u16 $0, h;\n\t}",
            "=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cluster_arrive_relaxed(*, loc=None, ip=None) -> None:
    _asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _shfl_idx_f32(x: Float32, src: int, *, loc=None, ip=None) -> Float32:
    """``x`` of lane ``src`` (whole warp)."""
    return Float32(
        _asm(
            T.f32(),
            [_f32(x, loc, ip)],
            f"shfl.sync.idx.b32 $0, $1, {src}, 31, 0xffffffff;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _vote_any(x: Int32, *, loc=None, ip=None) -> Int32:
    """1 if ``x != 0`` in any lane of the warp, else 0."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(x, loc, ip)],
            "{\n\t.reg .pred p, q;\n\tsetp.ne.u32 p, $1, 0;\n\tvote.sync.any.pred q, p, 0xffffffff;\n\t"
            "selp.u32 $0, 1, 0, q;\n\t}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


def _cas(a, b):
    """(max, min) of two keys (unsigned)."""
    return _max_u32(a, b), _min_u32(a, b)


def _merge22(x, y):
    """Two descending pairs -> the descending 4."""
    c0, m1 = _cas(x[0], y[0])
    m2, c3 = _cas(x[1], y[1])
    c1, c2 = _cas(m1, m2)
    return (c0, c1, c2, c3)


def _top4of8(a, b):
    """The 4 largest of two descending 4s, descending (bitonic: max(a_i, b_3-i), then a 4-element bitonic sort)."""
    t0 = _max_u32(a[0], b[3])
    t1 = _max_u32(a[1], b[2])
    t2 = _max_u32(a[2], b[1])
    t3 = _max_u32(a[3], b[0])
    u0, u2 = _cas(t0, t2)
    u1, u3 = _cas(t1, t3)
    v0, v1 = _cas(u0, u1)
    v2, v3 = _cas(u2, u3)
    return (v0, v1, v2, v3)


#: ``ids_in``'s row: 16-bit slots ``[0, top_k)`` the experts, ``[top_k, 2 top_k)`` their BF16 weight bits, then
#: zeros to three 16-byte vectors (the attention-DP packed gather carries a row's routing as those vectors).
IDS_ROW_SLOTS = 24
IDS_ROW_BYTES = 2 * IDS_ROW_SLOTS


@cute.jit
def _topk_sorted(packed, e0, sel: cute.Tensor, val: cute.Tensor, top_k: cutlass.Constexpr) -> None:
    """Full per-lane sort + pop top-k into sel / val: fallback of :func:`route_one_token`."""
    keys = cute.make_rmem_tensor(cute.make_layout((16,)), Int32)
    for jw in cutlass.range_constexpr(8):
        keys[2 * jw] = _key1(packed[jw], e0 + 2 * jw)
        keys[2 * jw + 1] = _key1(packed[jw] >> Int32(16), e0 + 2 * jw + 1)
    for pi in cutlass.range_constexpr(len(_SORT16)):
        i, jj, imax = _SORT16[pi]
        x = keys[i]
        y = keys[jj]
        hi = _max_u32(x, y)
        lo = _min_u32(x, y)
        if const_expr(imax):
            keys[i] = hi
            keys[jj] = lo
        else:
            keys[i] = lo
            keys[jj] = hi
    for k in cutlass.range_constexpr(top_k):
        head = keys[0]
        gmax = _redux_max_u32(head)
        sel[k] = Int32(65535) - (gmax & Int32(65535))
        val[k] = _key_val(gmax)
        if const_expr(k < top_k - 1):
            for jk in cutlass.range_constexpr(top_k - 1):
                keys[jk] = _sel_eq(head, gmax, keys[jk + 1], keys[jk])


@cute.jit
def route_one_token(packed, lane, top_k: cutlass.Constexpr):
    """One token's top-k by one whole warp, from its 512 BF16 logits (``packed``: the 8 words of lane ``lane``'s
    16 logits, experts ``16 lane ..``): each lane keeps only its 4 largest keys; a lane that runs dry before the last
    round (holds >= 5 of the top 10) sends the warp to the full sort. Returns (expert id, BF16 Renormalize weight
    bits) of pick ``lane`` (lanes < top_k). The routing warps of :class:`MoeRouteFrontKernel` run it; the
    attention-DP packed gather runs it on a row's owner for ``ids_in``."""
    e0 = lane * 16
    pairs = []
    for jw in cutlass.range_constexpr(8):
        klo, khi = _keys2(packed[jw], e0 + 2 * jw)
        pairs.append(_cas(klo, khi))
    quads = []
    for qd in cutlass.range_constexpr(4):
        quads.append(_merge22(pairs[2 * qd], pairs[2 * qd + 1]))
    c0, c1, c2, c3 = _top4of8(_top4of8(quads[0], quads[1]), _top4of8(quads[2], quads[3]))
    sel = cute.make_rmem_tensor(cute.make_layout((top_k,)), Int32)
    val = cute.make_rmem_tensor(cute.make_layout((top_k,)), Float32)
    zero = Int32(0)
    bad = Int32(0)
    for k in cutlass.range_constexpr(top_k):
        gmax = _redux_max_u32(c0)
        sel[k] = Int32(65535) - (gmax & Int32(65535))
        val[k] = _key_val(gmax)
        if const_expr(k < top_k - 1):
            # the owner lane's candidates move up by one (keys are unique)
            c0, c1, c2, c3 = (
                _sel_eq(c0, gmax, c1, c0),
                _sel_eq(c0, gmax, c2, c1),
                _sel_eq(c0, gmax, c3, c2),
                _sel_eq(c0, gmax, zero, c3),
            )
        if const_expr(k == top_k - 2):
            bad = _vote_any(_sel_eq(c0, zero, Int32(1), zero))
    if bad != 0:
        _topk_sorted(packed, e0, sel, val, top_k)
    my_sel = sel[0]
    my_v = val[0]
    for k in cutlass.range_constexpr(top_k - 1):
        my_sel = _sel_eq(lane, Int32(k + 1), sel[k + 1], my_sel)
        my_v = _sel_eq_f(lane, Int32(k + 1), val[k + 1], my_v)
    my_e = _exp_tr(_sub(my_v, val[0]))
    ex = []
    for k in cutlass.range_constexpr(top_k):
        ex.append(_shfl_idx_f32(my_e, k))
    ssum = _add(
        _add(_add(_add(ex[0], ex[8]), ex[4]), _add(ex[2], ex[6])),
        _add(_add(_add(ex[1], ex[9]), ex[5]), _add(ex[3], ex[7])),
    )
    return my_sel, _div_bf16(my_e, ssum)


