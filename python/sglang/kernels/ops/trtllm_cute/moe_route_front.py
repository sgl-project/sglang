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

from .moe_decode_front import (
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
def _ld_b32(addr: Int64, *, loc=None, ip=None) -> Int32:
    """L44: the 32-bit word at ``addr`` (int32 expert ids of the a2a dispatch)."""
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip)], "ld.global.b32 $0, [$1];", "=r,l,~{memory}", loc=loc, ip=ip))


#: FX: the packed-ids buffer's armed word (two 0x8000 halves: expert 32768 and a -0.0 weight, never a real word, which
#: is >= 0: expert < 512, weight bits of a value >= +0.0)
FX_MARKER = -2147450880


@dsl_user_op
def _poll_rlx_b32(addr: Int64, spin_ns: int, *, loc=None, ip=None) -> Int32:
    """FX: the word at ``addr`` once it is not the marker (a real packed word is >= 0), by gpu-scope relaxed loads;
    trap once ``spin_ns`` (trace-time int) has passed since the first miss."""
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip)],
            "{\n\t.reg .pred p;\n\t.reg .b64 t0, t1;\n\t"
            "ld.relaxed.gpu.global.b32 $0, [$1];\n\tsetp.ge.s32 p, $0, 0;\n\t@p bra FX_DONE;\n\t"
            "mov.u64 t0, %globaltimer;\n\t"
            "FX_LOOP:\n\t"
            "ld.relaxed.gpu.global.b32 $0, [$1];\n\tsetp.ge.s32 p, $0, 0;\n\t@p bra FX_DONE;\n\t"
            "mov.u64 t1, %globaltimer;\n\tsub.u64 t1, t1, t0;\n\t"
            f"setp.gt.u64 p, t1, {int(spin_ns)};\n\t@p trap;\n\tbra FX_LOOP;\n\t"
            "FX_DONE:\n\t}",
            "=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_rlx_b32(addr: Int64, *, loc=None, ip=None) -> Int32:
    """FX twin (fuzz power check only): one relaxed load, no poll."""
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip)], "ld.relaxed.gpu.global.b32 $0, [$1];", "=r,l,~{memory}",
                      loc=loc, ip=ip))


@dsl_user_op
def _st_rlx_b32(addr: Int64, value: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_i64(addr, loc, ip), _i32(value, loc, ip)], "st.relaxed.gpu.global.b32 [$0], $1;", "l,r,~{memory}",
         loc=loc, ip=ip)


@dsl_user_op
def _cp_f32_bf16(src: Int64, dst: Int64, *, loc=None, ip=None) -> None:
    """L44: the FP32 routing weight at ``src`` stored as BF16 at ``dst`` (the DA body's finalize reads BF16 weights)."""
    _asm(None, [_i64(src, loc, ip), _i64(dst, loc, ip)],
         "{\n\t.reg .f32 f;\n\t.reg .b16 h;\n\tld.global.f32 f, [$0];\n\tcvt.rn.bf16.f32 h, f;\n\tst.global.b16 [$1], h;\n\t}",
         "l,l,~{memory}", loc=loc, ip=ip)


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


def _shape_error(
    *,
    num_rows: int,
    k_extent: int,
    num_experts: int,
    top_k: int,
    num_local: int,
    tile: int,
    a_stride: int,
    quant_clusters: int = 7,
    threads: int = ROUTE_THREADS,
    cluster: int = ROUTE_CLUSTER,
    lean: bool = False,
    ids_in: bool = False,
    fast2: Union[bool, int] = False,
) -> Optional[str]:
    """Why :class:`MoeRouteFrontKernel` does not take these arguments, or None."""
    if threads % 32 or not 256 <= threads <= 1024:
        return f"threads={threads} must be a multiple of 32 in [256, 1024]"
    if cluster not in (ROUTE_CLUSTER, ROUTE_CLUSTER_WIDE):
        return f"cluster={cluster} must be {ROUTE_CLUSTER} or {ROUTE_CLUSTER_WIDE}"
    # token-mask words per expert: up to 4 / 1
    max_tpc = 128 if cluster == ROUTE_CLUSTER_WIDE else 32
    if not 1 <= num_rows <= cluster * max_tpc:
        return f"num_rows={num_rows} must be in [1, {cluster * max_tpc}] with clusters of {cluster}"
    if top_k != 10:
        return "the renormalization tree is the route kernel's top-10 tree"
    if num_experts != 32 * 16:
        return "one warp per token holds 16 logits per lane: 512 experts"
    if num_local % 32 or not 32 <= num_local <= min(num_experts, threads):
        return f"num_local={num_local} must be a multiple of 32 in [32, {threads}]"
    if tile & (tile - 1) or not 8 <= tile <= 256:
        return f"tile={tile} must be a power of two in [8, 256]"
    if k_extent % 16 or a_stride % 8 or a_stride < k_extent:
        return "x rows must be 16-byte aligned blocks of 16"
    if quant_clusters < 1:
        return "at least one quantization cluster"
    tpc = -(-num_rows // cluster)
    mw = -(-tpc // 32)
    if num_local * mw > threads:
        return "one thread per token-mask word: num_local * ceil(TPC / 32) <= threads"
    tpw = -(-tpc // (threads // 32))
    if tpw > 4:
        return "at most four tokens per warp"
    if tpw > 2 and not (ids_in or int(fast2)):
        return "three or four tokens a warp only on the one-token fast path (fast2) or over routed rows (ids_in)"
    if lean and (cluster != ROUTE_CLUSTER or mw != 1 or tpw != 1):
        return "the lean table build takes clusters of 8 with one token per warp (<= 256 rows)"
    if ids_in and lean:
        return "routed rows (ids_in) take the default table build, not the lean one"
    return None


class MoeRouteFrontKernel:
    """Route-only big front: router logits [M, E] BF16 from the stock GEMM -> top-k ids / BF16 weights, the
    trtllm-gen pre-routed tables (``prerouted_table_sizes`` order, token order inside an expert's block) and the
    launch of ``1 + quant_clusters`` clusters of C CTAs (``threads`` each, default 1024; C = ``cluster``: 8, or 16
    for 257..1024 tokens):

    * cluster 0 routes: CTA c takes tokens [c TPC, (c + 1) TPC) (TPC = ceil(M / C) <= 32, or <= 64 with clusters of
      16), one warp per token (two interleaved when TPC > #warps; the routing arithmetic of :mod:`moe_decode_front`);
      the local picks set the token's bit in the CTA's per-expert token mask (shared memory; ceil(TPC / 32)
      words per expert). After a cluster barrier every routing CTA reads the
      cluster's per-expert counts through distributed shared memory, scans the CTAs per expert (``tile``) and writes
      the expanded -> permuted / permuted -> token entries of its own picks (CTA 0 also the CTA tables and totals);
    * the other clusters NVFP4-quantize x (``fp4_quantize`` arithmetic, linear scale layout).

    No CTA waits for another cluster, so nothing needs the clusters co-resident. PDL: everything after
    ``griddepcontrol.wait``; every CTA releases its dependents after a barrier that follows its last global
    access.

    ``lean`` (clusters of 8, one token per warp): before the dependency wait one thread arms a receive mbarrier for
    the cluster's count vectors; after routing each CTA bulk-copies its counts into every peer's receive buffer
    (instead of the cluster barrier + 8 remote loads) and sums the 8 vectors in slot order, the same integer sums.
    It releases its dependent (FC1) at kernel start: FC1's grid is resident while this kernel runs, and its
    ``griddepcontrol.wait`` still waits for this grid's completion. ``lean_wait`` moves that release to right
    after each CTA's ``griddepcontrol.wait`` (the same bits): FC1's persistent grid, one CTA an SM, then parks on
    the SMs only once the predecessor has completed, so side-stream kernels launched meanwhile (the shared
    expert's activation and down projection) are not held off the SMs until FC1 drains.

    ``early`` (the default table build, with PDL): the kernel's first statement is ``griddepcontrol.wait``, before
    any global access or branch (the experts' input scale too), and every CTA releases its dependent (FC1) right
    after it instead of after its last global access. As with ``lean``, FC1's own wait still holds its reads until
    this grid has completed; only FC1's launch and prologue move ahead.

    ``fast2`` (two tokens a warp, past 512 rows): each of a warp's tokens is routed on the one-token fast path
    instead of both on the full per-lane sort, the same bits. ``fast2=2`` also loads the warp's second token's
    logits before its first token is routed (8 more registers a thread), so the second load is off the first
    token's dependency chain.

    ``route_only``: only cluster 0 is launched (the routing, the tables); the caller has the NVFP4 rows already
    (no CTA waits for another cluster, so the routing cluster runs alone unchanged).

    ``ids_in`` (with ``route_only``, not ``lean``): ``logits_ptr`` holds each token's routing, not its logits: a row
    of ``IDS_ROW_SLOTS`` 16-bit slots (experts, then their BF16 weight bits) that :func:`route_one_token` formed
    from the token's logits. Each routing warp stores them out and runs the same mask / pick statements, so the
    experts, weights and tables are the bits the routing warps write from those logits.

    ``fx`` (MOED5 FX; with ``ids_in`` + ``packed32``, PDL, not ``lean``; the value is the poll bound in ns): no
    dependency wait at entry. Each routing lane polls its pick's packed word (gpu-scope relaxed loads) until it is
    not :data:`FX_MARKER`, re-arms it with the marker, and runs the same statements on it, so the table work
    overlaps the pack's tail. A CTA releases its dependent (FC1 / D3) once its tokens have arrived and waits for
    the grid dependency just before it exits, so this grid's completion still implies the pack's (D3's own wait
    keeps covering the pack's NVFP4 rows). The buffer must be armed, and every word must be written by exactly one
    pack launch before this launch (``pack_gather.PackGather(fx=)``); a poll past the bound traps.
    ``fx_nopoll`` (tests only): the twin that reads each word once without polling."""

    @staticmethod
    def supports(**kw: Union[int, bool]) -> bool:
        """Whether the constructor takes these keyword arguments (``use_pdl`` aside): ``__init__``'s integer shape
        arguments and its ``lean`` / ``ids_in`` / ``use_pdl`` / ``fast2`` flags."""
        kw.pop("use_pdl", None)
        return _shape_error(**kw) is None

    def __init__(
        self,
        *,
        num_rows: int,
        k_extent: int,
        num_experts: int,
        top_k: int,
        num_local: int,
        tile: int,
        a_stride: int,
        use_pdl: bool,
        quant_clusters: int = 7,
        threads: int = ROUTE_THREADS,
        cluster: int = ROUTE_CLUSTER,
        lean: bool = False,
        fast2: Union[bool, int] = False,
        route_only: bool = False,
        ids_in: bool = False,
        early: bool = False,
        lean_wait: bool = False,
        ids32: bool = False,
        packed32: bool = False,
        fx: int = 0,
        fx_nopoll: bool = False,
    ) -> None:
        # L44: ids32 = ids_in over int32 [rows, top_k] expert ids (no weight slots; weights not written)
        self.ids32 = bool(ids32)
        # L44: packed32 = ids_in over FlashInfer packed int32 [rows, top_k] (expert << 16 | BF16 weight bits)
        self.packed32 = bool(packed32)
        if ids32 and packed32:
            raise ValueError("ids32 and packed32 are exclusive")
        if ids_in and not route_only:
            raise ValueError("routed rows (ids_in) take the routing-only launch")
        self.fx = int(fx)
        self.fx_nopoll = bool(fx_nopoll)
        if self.fx and not (ids_in and packed32 and route_only and use_pdl and not lean):
            raise ValueError("fx polls packed ids: ids_in + packed32 + route_only, with PDL, not lean")
        if self.fx_nopoll and not self.fx:
            raise ValueError("fx_nopoll is the fx twin")
        if int(fast2) not in (0, 1, 2):
            raise ValueError(f"fast2={fast2!r} must be 0 / False, 1 / True or 2")
        err = _shape_error(
            num_rows=num_rows,
            k_extent=k_extent,
            num_experts=num_experts,
            top_k=top_k,
            num_local=num_local,
            tile=tile,
            a_stride=a_stride,
            quant_clusters=quant_clusters,
            threads=threads,
            cluster=cluster,
            lean=lean,
            ids_in=ids_in,
            fast2=fast2,
        )
        if err is not None:
            raise ValueError(err)
        self.num_rows = num_rows
        self.k_extent = k_extent
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_local = num_local
        self.tile = tile
        self.a_stride = a_stride
        self.use_pdl = use_pdl
        self.threads = threads
        self.cluster = cluster
        self.tpc = -(-num_rows // cluster)
        self.mw = -(-self.tpc // 32)  # token-mask words per expert (TPC > 32: two)
        self.warps = threads // 32
        self.tpw = -(-self.tpc // self.warps)
        # Two tokens a warp, each routed on the one-token fast path (`_route_warp_fast`) instead
        # of both on the full per-lane sort (`_route_warp`): the same bits, fewer issued sorts.
        # 2: the second token's logits are loaded before the first token is routed.
        self.fast2 = int(fast2) if self.tpw >= 2 else 0
        # The release right after the kernel's first statement, the wait (the lean form releases at
        # its start already).
        self.early = bool(early) and use_pdl and not lean and not self.fx
        # The lean form's release after the wait instead of at kernel start.
        self.lean_wait = bool(lean_wait) and use_pdl and lean
        self.quant_clusters = quant_clusters
        self.route_only = route_only
        self.ids_in = ids_in
        self.ctas = cluster if route_only else cluster * (1 + quant_clusters)
        self.q_ctas = cluster * quant_clusters
        self.blocks = num_rows * (k_extent // 16)
        self.q_passes = -(-self.blocks // (self.q_ctas * threads))
        self.max_ctas = max_num_tiles(num_rows, top_k, num_local, tile)
        self.max_ctas_per_expert = -(-num_rows // tile)
        self.off_p2t = num_rows * top_k
        self.off_cte = self.off_p2t + (self.max_ctas + 1) * tile
        self.off_ctl = self.off_cte + self.max_ctas
        self.off_nct = self.off_ctl + self.max_ctas
        self.off_npd = self.off_nct + 1
        # shared memory words: mask [NL * MW], count, prefix (earlier CTAs), total, block offset [NL] each, warp
        # sums [32], picks [TPC * K]
        nl = num_local
        mw = self.mw
        self.o_mask = 0
        self.o_cnt = mw * nl
        self.o_pre = (mw + 1) * nl
        self.o_tot = (mw + 2) * nl
        self.o_offs = (mw + 3) * nl
        self.o_wsum = (mw + 4) * nl
        self.o_pick = (mw + 4) * nl + 32
        self.smem_words = self.o_pick + self.tpc * top_k + 16
        self.lean = lean
        if lean:
            # receive buffer: cluster x num_local count words (16-byte aligned), then the mbarrier (8-byte aligned)
            self.o_rbuf = -(-self.smem_words // 4) * 4
            self.o_mbar = self.o_rbuf + self.cluster * self.num_local
            self.smem_words = self.o_mbar + 4
            self.cnt_bytes = self.num_local * 4

    @cute.jit
    def __call__(
        self,
        logits_ptr: Int64,
        x_ptr: Int64,
        gs_ptr: Int64,
        xq_ptr: Int64,
        xsf_ptr: Int64,
        ids_ptr: Int64,
        wts_ptr: Int64,
        tab_ptr: Int64,
        local_start: Int32,
        stream,
    ) -> None:
        self.kernel(
            logits_ptr,
            x_ptr,
            gs_ptr,
            xq_ptr,
            xsf_ptr,
            ids_ptr,
            wts_ptr,
            tab_ptr,
            local_start,
        ).launch(
            grid=[self.ctas, 1, 1],
            block=[self.threads, 1, 1],
            cluster=[self.cluster, 1, 1],
            smem=self.smem_words * 4,
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        logits_ptr: Int64,
        x_ptr: Int64,
        gs_ptr: Int64,
        xq_ptr: Int64,
        xsf_ptr: Int64,
        ids_ptr: Int64,
        wts_ptr: Int64,
        tab_ptr: Int64,
        local_start: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if const_expr(self.lean):
            if const_expr(self.use_pdl and not self.lean_wait):
                _gdc_launch()
            smem = _SmemAllocator()
            # the word buffer (everything up to o_mbar), then the mbarrier in its own 8-byte allocation; smem_words
            # counts 4 words for it, so the launch's shared-memory size covers both
            buf = smem.allocate_tensor(Int32, cute.make_layout((self.o_mbar,)), byte_alignment=16)
            mbar = smem.allocate_tensor(Int64, cute.make_layout((1,)), byte_alignment=8)
            base = _smem_addr(buf.iterator)
            if bidx < self.cluster:
                self._route_cta_lean(
                    logits_ptr,
                    ids_ptr,
                    wts_ptr,
                    tab_ptr,
                    local_start,
                    mbar.iterator,
                    base,
                    bidx,
                    tidx,
                )
            else:
                self._quant_cta(x_ptr, gs_ptr, xq_ptr, xsf_ptr, bidx - self.cluster, tidx)
        else:
            if const_expr(self.early):
                # Before any global access or branch: no CTA reads anything the predecessor still
                # writes, and every CTA's dependent may be scheduled from here on.
                _gdc_wait()
                _gdc_launch()
            smem = _SmemAllocator()
            buf = smem.allocate_tensor(
                Int32, cute.make_layout((self.smem_words,)), byte_alignment=16
            )
            base = _smem_addr(buf.iterator)
            if bidx < self.cluster:
                self._route_cta(
                    logits_ptr, ids_ptr, wts_ptr, tab_ptr, local_start, base, bidx, tidx
                )
            else:
                self._quant_cta(x_ptr, gs_ptr, xq_ptr, xsf_ptr, bidx - self.cluster, tidx)

    @cute.jit
    def _quant_cta(
        self, x_ptr: Int64, gs_ptr: Int64, xq_ptr: Int64, xsf_ptr: Int64, qc, tidx
    ) -> None:
        bpr: cutlass.Constexpr = self.k_extent // 16
        # static (the experts' input scale): before the wait, except with `early`, whose wait is the
        # kernel's first statement
        gs = _ld_f32(gs_ptr)
        if const_expr(self.use_pdl and not self.early):
            _gdc_wait()
            if const_expr(self.lean_wait):
                _gdc_launch()
        for p in cutlass.range_constexpr(self.q_passes):
            blk = (p * self.q_ctas + qc) * self.threads + tidx
            if blk < self.blocks:
                row = blk // bpr
                cb = blk % bpr
                src = x_ptr + (Int64(row) * Int64(self.a_stride) + Int64(cb) * Int64(16)) * Int64(2)
                w0, w1, w2, w3 = _ld_cg_v4w(src)
                w4, w5, w6, w7 = _ld_cg_v4w(src + Int64(16))
                lo, hi, sf = _nvfp4_block(w0, w1, w2, w3, w4, w5, w6, w7, gs)
                _st_v2(
                    xq_ptr + Int64(row) * Int64(self.k_extent // 2) + Int64(cb) * Int64(8), lo, hi
                )
                _st_u8(xsf_ptr + Int64(row) * Int64(bpr) + Int64(cb), sf)
        cute.arch.sync_threads()
        if const_expr(self.use_pdl and not self.early):
            _gdc_launch()

    @cute.jit
    def _route_cta(
        self,
        logits_ptr: Int64,
        ids_ptr: Int64,
        wts_ptr: Int64,
        tab_ptr: Int64,
        local_start: Int32,
        base: Int32,
        c,
        tidx,
    ) -> None:
        num_local: cutlass.Constexpr = self.num_local
        top_k: cutlass.Constexpr = self.top_k
        tile: cutlass.Constexpr = self.tile
        tpc: cutlass.Constexpr = self.tpc
        warp = tidx // 32
        lane = tidx % 32
        smask = base + Int32(self.o_mask * 4)
        scnt = base + Int32(self.o_cnt * 4)
        spre = base + Int32(self.o_pre * 4)
        stot = base + Int32(self.o_tot * 4)
        soffs = base + Int32(self.o_offs * 4)
        swsum = base + Int32(self.o_wsum * 4)
        spick = base + Int32(self.o_pick * 4)
        mw: cutlass.Constexpr = self.mw
        if tidx < num_local * mw:
            _st_shared(smask + tidx * 4, Int32(0))
        # this CTA's tokens [c TPC, c TPC + n_tok)
        t_first = c * tpc
        n_tok = cutlass.min(Int32(tpc), Int32(self.num_rows) - t_first)
        if const_expr(self.use_pdl and not self.early and not self.fx):
            _gdc_wait()
        cute.arch.sync_threads()
        my_sel = Int32(0)
        my_w = Int32(0)
        if const_expr(self.ids_in):
            # tokens warp (and warp + #warps), routed by their owners; stored here
            for rr in cutlass.range_constexpr(self.tpw):
                ids_tok = warp + Int32(self.warps * rr)
                if ids_tok < n_tok:
                    self._route_warp_ids(
                        logits_ptr,
                        ids_ptr,
                        wts_ptr,
                        local_start,
                        smask,
                        spick,
                        t_first,
                        ids_tok,
                        lane,
                    )
            if const_expr(self.fx):
                # FX: this CTA's tokens have arrived; FC1 / D3 may be scheduled (its wait still holds its reads)
                cute.arch.sync_threads()
                _gdc_launch()
        elif const_expr(self.tpw == 1):
            # one token per warp; its ids / weights are stored after the cluster barrier (the barrier's release
            # then only waits for shared memory)
            if warp < n_tok:
                my_sel, my_w = self._route_warp_fast(
                    logits_ptr, local_start, smask, spick, t_first, warp, lane
                )
        elif const_expr(self.fast2 == 2):
            # tokens warp + 2 p #warps and warp + (2 p + 1) #warps (pair p; one pair up to 1024 rows) on the
            # fast path, each pair's second token's logits loaded first (from a row of this CTA: n_tok > 16
            # here, so its last row when it has none)
            for pp in cutlass.range_constexpr(-(-self.tpw // 2)):
                pre_first = warp + Int32(self.warps * 2 * pp)
                pre_tok = pre_first + Int32(self.warps)
                pre_logits = self._load_logits(
                    logits_ptr, t_first + cutlass.min(pre_tok, n_tok - Int32(1)), lane
                )
                if pre_first < n_tok:
                    pre_sel, pre_w = self._route_loaded(
                        self._load_logits(logits_ptr, t_first + pre_first, lane),
                        local_start,
                        smask,
                        spick,
                        pre_first,
                        lane,
                    )
                    if lane < top_k:
                        pre_o = Int64(t_first + pre_first) * Int64(top_k) + Int64(lane)
                        _st_b32(ids_ptr + pre_o * Int64(4), pre_sel)
                        _st_b16(wts_ptr + pre_o * Int64(2), pre_w)
                if pre_tok < n_tok:
                    pre_sel2, pre_w2 = self._route_loaded(
                        pre_logits, local_start, smask, spick, pre_tok, lane
                    )
                    if lane < top_k:
                        pre_o2 = Int64(t_first + pre_tok) * Int64(top_k) + Int64(lane)
                        _st_b32(ids_ptr + pre_o2 * Int64(4), pre_sel2)
                        _st_b16(wts_ptr + pre_o2 * Int64(2), pre_w2)
        elif const_expr(self.fast2):
            # tokens warp, warp + #warps (, warp + 2 #warps, warp + 3 #warps past 1024 rows), one after
            # the other on the fast path; stored here
            for rr in cutlass.range_constexpr(self.tpw):
                fast_tok = warp + Int32(self.warps * rr)
                if fast_tok < n_tok:
                    fast_sel, fast_w = self._route_warp_fast(
                        logits_ptr, local_start, smask, spick, t_first, fast_tok, lane
                    )
                    if lane < top_k:
                        fast_o = Int64(t_first + fast_tok) * Int64(top_k) + Int64(lane)
                        _st_b32(ids_ptr + fast_o * Int64(4), fast_sel)
                        _st_b16(wts_ptr + fast_o * Int64(2), fast_w)
        else:
            if warp < n_tok:
                self._route_warp(
                    logits_ptr,
                    ids_ptr,
                    wts_ptr,
                    local_start,
                    smask,
                    spick,
                    t_first,
                    n_tok,
                    warp,
                    lane,
                )
        cute.arch.sync_threads()
        if tidx < num_local:
            if const_expr(mw == 1):
                _st_shared(scnt + tidx * 4, _popc(_ld_shared(smask + tidx * 4)))
            elif const_expr(mw == 2):
                _st_shared(
                    scnt + tidx * 4,
                    _popc(_ld_shared(smask + (tidx * 2) * 4))
                    + _popc(_ld_shared(smask + (tidx * 2 + 1) * 4)),
                )
            else:
                # three or four mask words an expert (past 1024 rows)
                wcnt = Int32(0)
                for wi in cutlass.range_constexpr(mw):
                    wcnt = wcnt + _popc(_ld_shared(smask + (tidx * Int32(mw) + Int32(wi)) * 4))
                _st_shared(scnt + tidx * 4, wcnt)
        # The 8 CTAs' counts through distributed shared memory.
        _cluster_arrive_release()
        _cluster_wait_acquire()
        if const_expr(self.tpw == 1 and not self.ids_in):
            if warp < n_tok:
                if lane < top_k:
                    o = Int64(t_first + warp) * Int64(top_k) + Int64(lane)
                    _st_b32(ids_ptr + o * Int64(4), my_sel)
                    _st_b16(wts_ptr + o * Int64(2), my_w)
        tot = Int32(0)
        nct = Int32(0)
        e = tidx
        if e < num_local:
            cnts = []
            for k in cutlass.range_constexpr(self.cluster):
                cnts.append(_ld_dsmem_b32(scnt + e * 4, Int32(k)))
            pre = Int32(0)
            for k in cutlass.range_constexpr(self.cluster):
                tot = tot + cnts[k]
                pre = pre + _sel_lt(Int32(k), c, cnts[k], Int32(0))
            _st_shared(spre + e * 4, pre)
            _st_shared(stot + e * 4, tot)
            nct = (tot + Int32(tile - 1)) // Int32(tile)
        # every peer's counts are read (the matching wait is at the end: this CTA's counts stay until then)
        _cluster_arrive_relaxed()
        # Exclusive scan of the per-expert CTA counts (one expert per thread).
        incl = nct
        for d in cutlass.range_constexpr(5):
            incl = _scan_add(incl, 1 << d)
        if lane == 31:
            _st_shared(swsum + warp * 4, incl)
        cute.arch.sync_threads()
        n_warps_exp: cutlass.Constexpr = -(-num_local // 32)  # warps holding experts
        wpre = Int32(0)
        total = Int32(0)
        for w in cutlass.range_constexpr(n_warps_exp):
            ws = _ld_shared(swsum + w * 4)
            wpre = wpre + _sel_lt(Int32(w), warp, ws, Int32(0))
            total = total + ws
        offs = incl - nct + wpre
        if e < num_local:
            _st_shared(soffs + e * 4, offs)
            if c == 0:
                for cc in cutlass.range_constexpr(self.max_ctas_per_expert):
                    if Int32(cc) < nct:
                        cta_i = offs + Int32(cc)
                        _st_b32(tab_ptr + Int64(self.off_cte + cta_i) * Int64(4), e)
                        _st_b32(
                            tab_ptr + Int64(self.off_ctl + cta_i) * Int64(4),
                            cutlass.min((cta_i + 1) * Int32(tile), offs * Int32(tile) + tot),
                        )
        if c == 0:
            if tidx == 0:
                _st_b32(tab_ptr + Int64(self.off_nct) * Int64(4), total)
                _st_b32(tab_ptr + Int64(self.off_npd) * Int64(4), total * Int32(tile))
        cute.arch.sync_threads()
        # This CTA's picks: expanded -> permuted, permuted -> token (token order inside a block).
        for u in cutlass.range_constexpr(-(-(tpc * top_k) // self.threads)):
            i = tidx + u * self.threads
            if i < n_tok * top_k:
                tl = i // top_k
                tok = t_first + tl
                pick = _ld_shared(spick + i * 4)
                perm = Int32(-1)
                if pick >= Int32(0):
                    if const_expr(mw == 1):
                        rank = _ld_shared(spre + pick * 4) + _popc(
                            _ld_shared(smask + pick * 4) & _below(tl)
                        )
                    elif const_expr(mw > 2):
                        # tokens before tl over three or four words: every word below tl // 32 whole,
                        # word tl // 32 below tl % 32, none above
                        rank = _ld_shared(spre + pick * 4)
                        for wi in cutlass.range_constexpr(mw):
                            mw_wi = _ld_shared(smask + (pick * Int32(mw) + Int32(wi)) * 4)
                            mw_below = _sel_lt(
                                tl,
                                Int32(32 * wi + 32),
                                _popc(mw_wi & _below(tl - Int32(32 * wi))),
                                _popc(mw_wi),
                            )
                            rank = rank + _sel_lt(tl, Int32(32 * wi), Int32(0), mw_below)
                    else:
                        # tokens before tl: in word 0 (all of word 0 from tl 32 on), in word 1 below tl - 32
                        mw_w0 = _ld_shared(smask + (pick * 2) * 4)
                        mw_w1 = _ld_shared(smask + (pick * 2 + 1) * 4)
                        mw_lo = _sel_lt(tl, Int32(32), _popc(mw_w0 & _below(tl)), _popc(mw_w0))
                        mw_hi = _sel_lt(
                            tl, Int32(32), Int32(0), _popc(mw_w1 & _below(tl - Int32(32)))
                        )
                        rank = _ld_shared(spre + pick * 4) + mw_lo + mw_hi
                    perm = _ld_shared(soffs + pick * 4) * Int32(tile) + rank
                    _st_b32(tab_ptr + Int64(self.off_p2t + perm) * Int64(4), tok)
                _st_b32(
                    tab_ptr + (Int64(tok) * Int64(top_k) + Int64(i - tl * top_k)) * Int64(4), perm
                )
        _cluster_wait_acquire()  # every peer has read this CTA's counts
        cute.arch.sync_threads()
        if const_expr(self.use_pdl and not self.early and not self.fx):
            _gdc_launch()
        if const_expr(self.fx):
            # FX: this grid completes only after the pack (its predecessor) has, as with the entry wait
            _gdc_wait()

    @cute.jit
    def _route_cta_lean(
        self,
        logits_ptr: Int64,
        ids_ptr: Int64,
        wts_ptr: Int64,
        tab_ptr: Int64,
        local_start: Int32,
        mbar_ptr: cute.Pointer,
        base: Int32,
        c,
        tidx,
    ) -> None:
        num_local: cutlass.Constexpr = self.num_local
        top_k: cutlass.Constexpr = self.top_k
        tile: cutlass.Constexpr = self.tile
        tpc: cutlass.Constexpr = self.tpc
        cluster: cutlass.Constexpr = self.cluster
        cnt_bytes: cutlass.Constexpr = self.cnt_bytes
        warp = tidx // 32
        lane = tidx % 32
        smask = base + Int32(self.o_mask * 4)
        scnt = base + Int32(self.o_cnt * 4)
        spre = base + Int32(self.o_pre * 4)
        stot = base + Int32(self.o_tot * 4)
        soffs = base + Int32(self.o_offs * 4)
        swsum = base + Int32(self.o_wsum * 4)
        spick = base + Int32(self.o_pick * 4)
        srbuf = base + Int32(self.o_rbuf * 4)
        smbar = _smem_addr(mbar_ptr)
        if tidx < num_local:
            _st_shared(smask + tidx * 4, Int32(0))
        # The receive mbarrier, before the dependency wait: off the critical path while the router GEMM runs.
        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(mbar_ptr, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(mbar_ptr, cluster * cnt_bytes)
            cute.arch.mbarrier_init_fence()
        _cluster_arrive_release()  # peers copy into this CTA only after the matching wait below
        # this CTA's tokens [c TPC, c TPC + n_tok)
        t_first = c * tpc
        n_tok = cutlass.min(Int32(tpc), Int32(self.num_rows) - t_first)
        if const_expr(self.use_pdl):
            _gdc_wait()
            if const_expr(self.lean_wait):
                _gdc_launch()
        cute.arch.sync_threads()
        my_sel = Int32(0)
        my_w = Int32(0)
        if warp < n_tok:
            my_sel, my_w = self._route_warp_fast(
                logits_ptr, local_start, smask, spick, t_first, warp, lane
            )
        cute.arch.sync_threads()
        if tidx < num_local:
            _st_shared(scnt + tidx * 4, _popc(_ld_shared(smask + tidx * 4)))
        # Every peer's mbarrier is initialized (they all arrived at their start); the counts are written by generic
        # stores and read by the bulk-copy (async) proxy.
        _cluster_wait_acquire()
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        if warp == 0:
            with cute.arch.elect_one():
                for k in cutlass.range_constexpr(cluster):
                    _bulk_push(
                        srbuf + c * Int32(cnt_bytes), smbar, scnt, Int32(k), Int32(cnt_bytes)
                    )
                _bulk_commit()
        if warp < n_tok:
            if lane < top_k:
                o = Int64(t_first + warp) * Int64(top_k) + Int64(lane)
                _st_b32(ids_ptr + o * Int64(4), my_sel)
                _st_b16(wts_ptr + o * Int64(2), my_w)
        cute.arch.mbarrier_wait(mbar_ptr, 0)
        _cluster_arrive_relaxed()  # this CTA's counts have arrived (waited at the end)
        tot = Int32(0)
        nct = Int32(0)
        e = tidx
        if e < num_local:
            cnts = []
            for k in cutlass.range_constexpr(cluster):
                cnts.append(_ld_shared(srbuf + (Int32(k * num_local) + e) * 4))
            pre = Int32(0)
            for k in cutlass.range_constexpr(cluster):
                tot = tot + cnts[k]
                pre = pre + _sel_lt(Int32(k), c, cnts[k], Int32(0))
            _st_shared(spre + e * 4, pre)
            _st_shared(stot + e * 4, tot)
            nct = (tot + Int32(tile - 1)) // Int32(tile)
        # Exclusive scan of the per-expert CTA counts (one expert per thread): as _route_cta.
        incl = nct
        for d in cutlass.range_constexpr(5):
            incl = _scan_add(incl, 1 << d)
        if lane == 31:
            _st_shared(swsum + warp * 4, incl)
        cute.arch.sync_threads()
        n_warps_exp: cutlass.Constexpr = -(-num_local // 32)
        wpre = Int32(0)
        total = Int32(0)
        for w in cutlass.range_constexpr(n_warps_exp):
            ws = _ld_shared(swsum + w * 4)
            wpre = wpre + _sel_lt(Int32(w), warp, ws, Int32(0))
            total = total + ws
        offs = incl - nct + wpre
        if e < num_local:
            _st_shared(soffs + e * 4, offs)
            if c == 0:
                for cc in cutlass.range_constexpr(self.max_ctas_per_expert):
                    if Int32(cc) < nct:
                        cta_i = offs + Int32(cc)
                        _st_b32(tab_ptr + Int64(self.off_cte + cta_i) * Int64(4), e)
                        _st_b32(
                            tab_ptr + Int64(self.off_ctl + cta_i) * Int64(4),
                            cutlass.min((cta_i + 1) * Int32(tile), offs * Int32(tile) + tot),
                        )
        if c == 0:
            if tidx == 0:
                _st_b32(tab_ptr + Int64(self.off_nct) * Int64(4), total)
                _st_b32(tab_ptr + Int64(self.off_npd) * Int64(4), total * Int32(tile))
        cute.arch.sync_threads()
        # This CTA's picks: expanded -> permuted, permuted -> token (token order inside a block): as _route_cta.
        for u in cutlass.range_constexpr(-(-(tpc * top_k) // self.threads)):
            i = tidx + u * self.threads
            if i < n_tok * top_k:
                tl = i // top_k
                tok = t_first + tl
                pick = _ld_shared(spick + i * 4)
                perm = Int32(-1)
                if pick >= Int32(0):
                    rank = _ld_shared(spre + pick * 4) + _popc(
                        _ld_shared(smask + pick * 4) & _below(tl)
                    )
                    perm = _ld_shared(soffs + pick * 4) * Int32(tile) + rank
                    _st_b32(tab_ptr + Int64(self.off_p2t + perm) * Int64(4), tok)
                _st_b32(
                    tab_ptr + (Int64(tok) * Int64(top_k) + Int64(i - tl * top_k)) * Int64(4), perm
                )
        # Every peer received this CTA's counts, so no outgoing copy still reads them (the bulk wait_group does not
        # track copies that complete on an mbarrier).
        _cluster_wait_acquire()
        cute.arch.sync_threads()
        if const_expr(self.use_pdl):
            _gdc_launch()

    @cute.jit
    def _route_warp_fast(
        self, logits_ptr: Int64, local_start: Int32, smask: Int32, spick: Int32, t_first, warp, lane
    ):
        """Token ``t_first + warp``: the same bits as :meth:`_route_warp`, but each lane keeps only its 4 largest
        keys; a lane that runs dry before the last round (holds >= 5 of the top 10) sends the warp to the full
        sort. Returns (expert id, BF16 weight bits) of pick ``lane`` (lanes < top_k). ``warp`` is the token's index
        in the CTA (up to 2 x #warps - 1 with ``fast2``)."""
        return self._route_loaded(
            self._load_logits(logits_ptr, t_first + warp, lane),
            local_start,
            smask,
            spick,
            warp,
            lane,
        )

    @cute.jit
    def _load_logits(self, logits_ptr: Int64, tok, lane):
        """Token ``tok``'s 16 BF16 logits of lane ``lane`` (experts 16 lane .. 16 lane + 15) as 8 words."""
        num_experts: cutlass.Constexpr = self.num_experts
        e0 = lane * 16
        src = logits_ptr + (Int64(tok) * Int64(num_experts) + Int64(e0)) * Int64(2)
        p0, p1, p2, p3 = _ld_cg_v4w(src)
        p4, p5, p6, p7 = _ld_cg_v4w(src + Int64(16))
        return (p0, p1, p2, p3, p4, p5, p6, p7)

    @cute.jit
    def _route_loaded(self, packed, local_start: Int32, smask: Int32, spick: Int32, tl, lane):
        """:meth:`_route_warp_fast` on CTA token ``tl``'s loaded logits ``packed``: the fast top-k, then the pick
        into the expert's mask word ``tl // 32`` and the CTA's pick list."""
        top_k: cutlass.Constexpr = self.top_k
        num_local: cutlass.Constexpr = self.num_local
        my_sel, my_w = route_one_token(packed, lane, top_k)
        if lane < top_k:
            lid = my_sel - local_start
            pick = _sel_lt(lid, Int32(num_local), lid, Int32(-1))
            if pick >= Int32(0):
                if const_expr(self.mw == 1):
                    _red_or_shared(smask + pick * 4, _bit(tl))
                else:
                    # token tl's bit in word tl // 32 of the expert's mask words (`fast2`)
                    _red_or_shared(
                        smask + (pick * Int32(self.mw) + tl // Int32(32)) * 4,
                        _bit(tl % Int32(32)),
                    )
            _st_shared(spick + (tl * top_k + lane) * 4, pick)
        return my_sel, my_w

    @cute.jit
    def _route_warp_ids(
        self,
        idw_ptr: Int64,
        ids_ptr: Int64,
        wts_ptr: Int64,
        local_start: Int32,
        smask: Int32,
        spick: Int32,
        t_first,
        tl,
        lane,
    ) -> None:
        """``ids_in``: token ``t_first + tl``'s experts and weight bits from its row of slots
        (``IDS_ROW_SLOTS``), stored out, then the routing warps' mask / pick statements."""
        top_k: cutlass.Constexpr = self.top_k
        num_local: cutlass.Constexpr = self.num_local
        if lane < top_k:
            o = Int64(t_first + tl) * Int64(top_k) + Int64(lane)
            if const_expr(self.packed32):
                if const_expr(self.fx_nopoll):
                    pk = _ld_rlx_b32(idw_ptr + o * Int64(4))
                elif const_expr(self.fx):
                    pk = _poll_rlx_b32(idw_ptr + o * Int64(4), self.fx)
                else:
                    pk = _ld_b32(idw_ptr + o * Int64(4))
                if const_expr(self.fx):
                    _st_rlx_b32(idw_ptr + o * Int64(4), Int32(FX_MARKER))
                my_sel = pk >> Int32(16)
                _st_b32(ids_ptr + o * Int64(4), my_sel)
                _st_b16(wts_ptr + o * Int64(2), pk & Int32(0xFFFF))
            elif const_expr(self.ids32):
                my_sel = _ld_b32(idw_ptr + o * Int64(4))
                # ids32: ids_ptr carries the dispatch's FP32 weights in, wts_ptr takes the BF16 weights out
                _cp_f32_bf16(ids_ptr + o * Int64(4), wts_ptr + o * Int64(2))
            else:
                row = idw_ptr + Int64(t_first + tl) * Int64(IDS_ROW_BYTES)
                my_sel = _ld_u16(row + Int64(lane) * Int64(2))
                my_w = _ld_u16(row + (Int64(top_k) + Int64(lane)) * Int64(2))
                _st_b32(ids_ptr + o * Int64(4), my_sel)
                _st_b16(wts_ptr + o * Int64(2), my_w)
            lid = my_sel - local_start
            pick = _sel_lt(lid, Int32(num_local), lid, Int32(-1))
            if pick >= Int32(0):
                # token tl's bit in word tl // 32 of the expert's ceil(TPC / 32) mask words
                _red_or_shared(
                    smask + (pick * Int32(self.mw) + tl // Int32(32)) * 4, _bit(tl % Int32(32))
                )
            _st_shared(spick + (tl * top_k + lane) * 4, pick)

    @cute.jit
    def _route_warp(
        self,
        logits_ptr: Int64,
        ids_ptr: Int64,
        wts_ptr: Int64,
        local_start: Int32,
        smask: Int32,
        spick: Int32,
        t_first,
        n_tok,
        warp,
        lane,
    ) -> None:
        """Tokens warp and warp + #warps (when TPC > #warps; clamped to the first, not stored when absent):
        logits from global memory (16 per lane), top-k / renormalization bitwise moe_decode_front, ids / BF16 weights
        out, local picks into the CTA's token masks and pick list."""
        top_k: cutlass.Constexpr = self.top_k
        num_local: cutlass.Constexpr = self.num_local
        num_experts: cutlass.Constexpr = self.num_experts
        tpw: cutlass.Constexpr = self.tpw
        e0 = lane * 16
        tl1 = warp
        if const_expr(tpw == 2):
            tl1 = _sel_lt(warp + Int32(self.warps), n_tok, warp + Int32(self.warps), warp)
        keys = cute.make_rmem_tensor(cute.make_layout((16 * tpw,)), Int32)
        for rr in cutlass.range_constexpr(tpw):
            tl = warp
            if const_expr(rr == 1):
                tl = tl1
            src = logits_ptr + (Int64(t_first + tl) * Int64(num_experts) + Int64(e0)) * Int64(2)
            p0, p1, p2, p3 = _ld_cg_v4w(src)
            p4, p5, p6, p7 = _ld_cg_v4w(src + Int64(16))
            packed = (p0, p1, p2, p3, p4, p5, p6, p7)
            for jw in cutlass.range_constexpr(8):
                keys[16 * rr + 2 * jw] = _key1(packed[jw], e0 + 2 * jw)
                keys[16 * rr + 2 * jw + 1] = _key1(packed[jw] >> Int32(16), e0 + 2 * jw + 1)
            for pi in cutlass.range_constexpr(len(_SORT16)):
                i, jj, imax = _SORT16[pi]
                x = keys[16 * rr + i]
                y = keys[16 * rr + jj]
                hi = _max_u32(x, y)
                lo = _min_u32(x, y)
                if const_expr(imax):
                    keys[16 * rr + i] = hi
                    keys[16 * rr + jj] = lo
                else:
                    keys[16 * rr + i] = lo
                    keys[16 * rr + jj] = hi
        sel = cute.make_rmem_tensor(cute.make_layout((top_k * tpw,)), Int32)
        val = cute.make_rmem_tensor(cute.make_layout((top_k * tpw,)), Float32)
        for k in cutlass.range_constexpr(top_k):
            for rr in cutlass.range_constexpr(tpw):
                head = keys[16 * rr]
                gmax = _redux_max_u32(head)
                sel[top_k * rr + k] = Int32(65535) - (gmax & Int32(65535))
                val[top_k * rr + k] = _key_val(gmax)
                if const_expr(k < top_k - 1):
                    for jk in cutlass.range_constexpr(top_k - 1):
                        keys[16 * rr + jk] = _sel_eq(
                            head, gmax, keys[16 * rr + jk + 1], keys[16 * rr + jk]
                        )
        for rr in cutlass.range_constexpr(tpw):
            tl = warp
            active = Int32(1)
            if const_expr(rr == 1):
                tl = tl1
                active = _sel_eq(tl1, warp, Int32(0), Int32(1))
            vmax = val[top_k * rr]
            ex = cute.make_rmem_tensor(cute.make_layout((top_k,)), Float32)
            for k in cutlass.range_constexpr(top_k):
                ex[k] = _exp_tr(_sub(val[top_k * rr + k], vmax))
            ssum = _add(
                _add(_add(_add(ex[0], ex[8]), ex[4]), _add(ex[2], ex[6])),
                _add(_add(_add(ex[1], ex[9]), ex[5]), _add(ex[3], ex[7])),
            )
            my_sel = sel[top_k * rr]
            my_e = ex[0]
            for k in cutlass.range_constexpr(top_k - 1):
                my_sel = _sel_eq(lane, Int32(k + 1), sel[top_k * rr + k + 1], my_sel)
                my_e = _sel_eq_f(lane, Int32(k + 1), ex[k + 1], my_e)
            if active != Int32(0):
                if lane < top_k:
                    o = Int64(t_first + tl) * Int64(top_k) + Int64(lane)
                    _st_b32(ids_ptr + o * Int64(4), my_sel)
                    _st_b16(wts_ptr + o * Int64(2), _div_bf16(my_e, ssum))
                    lid = my_sel - local_start
                    pick = _sel_lt(lid, Int32(num_local), lid, Int32(-1))
                    if pick >= Int32(0):
                        # token tl's bit in word tl // 32 of the expert's ceil(TPC / 32) mask words
                        _red_or_shared(
                            smask + (pick * Int32(self.mw) + tl // Int32(32)) * 4,
                            _bit(tl % Int32(32)),
                        )
                    _st_shared(spick + (tl * top_k + lane) * 4, pick)
