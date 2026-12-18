# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense projections of 17..256 decode rows on tcgen05: `y[M, N] = x[M, K] @ W^T`, bf16 out.

Two operand modes, one kernel:

- FP8: `W` is e4m3 codes `[N, K]` with one fp32 scale (or one per weight row); the bf16
  activation is quantized first by `fp8_row_quant` -- one launch, one e4m3 scale per row
  (`max |x[m, :]| / 448`) -- and the GEMM applies `scale_x[m] * scale_w` in its epilogue.
- bf16: `W` is the bf16 weight and `x` is read as it is.

CuTe DSL (tcgen05), swap-AB: the MMA's A operand is 128 weight rows (`BM`), its B the
activation rows (N = the call's rows rounded up to 32 / 64 / 128 / 256, rows past M
zero-filled by TMA), so the ring holds mostly weight bytes. One CTA a 128-row weight tile and
`K / KS` of K; the `KS` CTAs of one tile are a thread-block cluster. A TMA warp streams the
weight tile and the activation rows into a ring of shared-memory stages (a rolling window of
weight k-tiles past the ring is prefetched to L2), one MMA warp accumulates in tensor memory,
eight epilogue warps (two a TMEM lane quadrant, alternate column tiles) read the accumulator.
With `KS = 1` they scale it, round it to bf16 into shared memory transposed (over the drained
ring), and every warp stores the tile in 16-byte rows. With `KS > 1` the tile is cut into
units of 32 weight rows x 4 activation rows owned round-robin by the cluster's ranks: each
CTA pushes its fp32 partial of a unit into the owner's mailbox (`st.async`, counted on the
owner's mbarrier), and the owner sums the `KS` partials in rank order -- deterministic -- and
stores them. The mailbox is shared memory of its own, or the drained ring behind a cluster
barrier when it is large (256 rows).

Programmatic dependent launch: the weight stages that fit the ring are issued before
`griddepcontrol.wait` (the weight is static), the activation after it; dependents are released
at kernel start, and the CTA gives up its tensor-memory allocation permit as soon as it has
allocated, so a CTA of the next launch is scheduled beside it (two CTAs an SM) and fills its
own ring meanwhile. `fp8_row_quant` releases its dependents at its start, so the GEMM after it
launches and streams its weight while the quantization runs.

Inject mode (`mid_mm_inject`, compile-time `inj` = C, bf16 split-K only): the output projection
of an attention-DP block also performs the next hyper-connection site's injection. The owner of
a unit (32 weight rows = 32 hidden columns, 4 activation rows) sums its `KS` partials in rank
order as above and rounds them to bf16 (`b`, the bits the plain GEMM stores), but does not store
`b`. For each of the unit's rows and the C streams it stores the injected residual
`hc'[r, s H + n] = bf16(fma(inject[r, s], b, hc[r, s H + n]))` (the statement of
`qwen4_exp_hc_inject_norm`, so `hc'` is bitwise that op's residual), the stream before its rstd
`y[r, s H + n] = bf16(hc' * (1 + w[s H + n]))`, and the unit's sum of `hc'^2` into
`ss[r, s, n // 32]` (fp32, a fixed order). The norm is a reduction over the whole row, which
no CTA owns, so the rstd is left to the consumers (the first projection's `ss` form). `hc` and
`inject` are the previous launches' outputs: the store loop reads them behind the accumulator,
so behind the TMA warp's grid-dependency wait, with coherent loads.

Conv mode (`mid_mm_conv_bf16`, compile-time `conv` = (conv_dim C, rows a request T = 4, pad slot
id), bf16 operands, KS = 1 only): the GDN verify step's input projection with the lean conv
(`ops/ssm/gdn_conv_lean.py`) as its epilogue. A CTA whose weight tile lies below C (q|k|v; C is
a multiple of 128, so a tile is the conv's or not) has its eight epilogue warps read, after the
kernel's grid-dependency wait and under the mainloop, the slot and the `xsave` row of each
request, the tile's taps `w[n0:n0+128, 0:4]` and the requests' windows `pool[slot, n0:n0+128,
0:3]` into registers: an item is (request, 8 channels), a thread holds at most two. After the
tile is staged in shared memory (the projection columns exactly as the plain kernel stores
them) those threads run `gdn_conv_lean`'s statements on it -- bf16 products (`mul.rn.bf16x2`),
fp32 accumulation from +0 in tap order, `acc / (1 + ex2.approx(acc * -log2 e))` with
`div.full.f32`, one rounding (the instruction sequence the Triton kernel compiles to) -- and
store the conv output rows to `o [rows, C]` and the raw rows to `xsave[xrow, t]`, 16 bytes a
store. The tile's projection columns are not stored to `out` (the caller takes z | a | b from
it). A request on the pad slot writes neither. Every other tile (z | a | b) is the plain
kernel, statement for statement; no shared memory is added. An item costs about 1.4 us of its
thread's time, so the epilogue of a conv tile is 1.4 us longer up to 16 requests (one item a
thread) and 2.8 us from 17, against the ~2 us `gdn_conv_lean` launch it replaces (GB300 micro).
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import torch
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from sglang.kernels.ops.gemm.mid_rows.custom_pipeline import PipelineTmaUmma, PipelineUmmaAsync
from sglang.kernels.ops.gemm.mid_rows.utils import make_ptr
from sglang.kernels.ops.gemm.mid_rows._op import Cell, OpWrapper, true_fp32_matmul
from sglang.kernels.ops.gemm.mid_rows.archs import SERVED_ARCHS

#: Rows one launch takes: the largest MMA N.
MAX_ROWS = 256
E4M3_MAX = 448.0
#: Floor of a row's maximum: an all-zero row quantizes to zeros at this scale.
AMAX_FLOOR = 1e-12
_SMEM_CAP = int(os.environ.get("SGLANG_Q38_MID_ROWS_SMEM_CAP", "232448")) - 1024
#: Diagnosis only (DENSE3): SGLANG_Q38_MIDMM_NOFILL=1 at import completes each ring stage's transaction
#: count without TMA (MMAs read stale shared memory), so a launch times the MMA issue alone. Hangs as of DENSE3.
NOFILL = os.environ.get("SGLANG_Q38_MIDMM_NOFILL", "0") == "1"
# nmw 2 end-of-CTA drain of the stage-release commits: "tma" (producer waits both last tiles), "mma" (each MMA warp waits its own last), "both", "none".
NMW2_DRAIN = os.environ.get("SGLANG_Q38_MIDMM_NMW2_DRAIN", "both")
# SGLANG_Q38_MID_ROWS_RING107=1 (DENSE4 R107): KS = 1 rings at MMA rows <= 64 (=2: <= 96; the in_proj) may
# use sm_107's 327 KB of shared memory; every other plan keeps the 227 KB ring it had. The compiled-kernel caches
# key on the ring depth a plan gets (`cap=_ring(...)`), so toggling RING107_CAP (one-boot A/B) never reuses a ring.
RING107_ROWS = {"1": 64, "2": 96}.get(os.environ.get("SGLANG_Q38_MID_ROWS_RING107", "0"), 0)
RING107_CAP = (334848 if RING107_ROWS else 232448) - 1024


# ------------------------------------------------------------------------------------------
# inline PTX
# ------------------------------------------------------------------------------------------


def _asm(ret, args, text, cons, loc, ip, side=False):
    return llvm.inline_asm(
        ret,
        [a.ir_value(loc=loc, ip=ip) for a in args],
        text,
        cons,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _unpack(res, n, ty, loc, ip):
    mlir_ty = T.i32() if ty is cutlass.Int32 else T.f32()
    return [ty(llvm.extractvalue(mlir_ty, res, [i], loc=loc, ip=ip)) for i in range(n)]


@dsl_user_op
def _ldg_v4(addr, *, loc=None, ip=None):
    """16 bytes from global as four words."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [cutlass.Int64(addr)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldg_f32(addr, *, loc=None, ip=None):
    """One fp32 from global by a coherent load. Not `ld.global.nc`: the activation scales are
    the previous launch's output, read after a `griddepcontrol.wait` that is not the kernel's
    first statement, and ptxas may hoist a non-coherent load above such a wait (it treats the
    data as read-only for the kernel's lifetime). `test_modeling_v2_mid_rows_mm_sass.py` holds
    every variant to no non-coherent global load."""
    return cutlass.Float32(
        _asm(T.f32(), [cutlass.Int64(addr)], "ld.global.f32 $0, [$1];", "=f,l", loc, ip, True)
    )


@dsl_user_op
def _stg_f32(addr, v, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int64(addr), cutlass.Float32(v)],
        "{ st.global.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,f",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _stg_bf16(addr, v, *, loc=None, ip=None):
    """`v` rounded to bf16, to global."""
    _asm(
        T.i32(),
        [cutlass.Int64(addr), cutlass.Float32(v)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $2; st.global.b16 [$1], h; mov.u32 $0, 0; }",
        "=r,l,f",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _stg_v2(addr, a, b, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int64(addr), cutlass.Int32(a), cutlass.Int32(b)],
        "{ st.global.v2.b32 [$1], {$2, $3}; mov.u32 $0, 0; }",
        "=r,l,r,r",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _stg_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int64(addr)] + [cutlass.Int32(v) for v in (a, b, c, d)],
        "{ st.global.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,l,r,r,r,r",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _stg_v4f(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int64(addr)] + [cutlass.Float32(v) for v in (a, b, c, d)],
        "{ st.global.v4.f32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,l,f,f,f,f",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _ldg_v4f_cg(addr, *, loc=None, ip=None):
    """16 bytes from global at L2 (`.cg`: not cached in L1), four fp32."""
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [cutlass.Int64(addr)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Float32, loc, ip)


@dsl_user_op
def _cluster_arrive_release(*, loc=None, ip=None):
    """Cluster barrier arrive with release semantics: this thread's earlier global stores are
    visible to every cluster thread past its `_cluster_wait_acquire`."""
    _asm(T.i32(), [], "{ barrier.cluster.arrive.release; mov.u32 $0, 0; }", "=r", loc, ip, True)


@dsl_user_op
def _cluster_wait_acquire(*, loc=None, ip=None):
    _asm(T.i32(), [], "{ barrier.cluster.wait.acquire; mov.u32 $0, 0; }", "=r", loc, ip, True)


@dsl_user_op
def _cluster_arrive_relaxed_na(*, loc=None, ip=None):
    _asm(T.i32(), [], "{ barrier.cluster.arrive.relaxed; mov.u32 $0, 0; }", "=r", loc, ip, True)


@dsl_user_op
def _stg_b32(addr, a, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int64(addr), cutlass.Int32(a)],
        "{ st.global.b32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,r",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _lds_b32(saddr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(T.i32(), [cutlass.Int32(saddr)], "ld.shared.b32 $0, [$1];", "=r,r", loc, ip, True)
    )


@dsl_user_op
def _bf16x2(lo, hi, *, loc=None, ip=None):
    """Two fp32 rounded to bf16, `lo` in the low half."""
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Float32(lo), cutlass.Float32(hi)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _sts_v4f(saddr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int32(saddr)] + [cutlass.Float32(v) for v in (a, b, c, d)],
        "{ st.shared.v4.f32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,r,f,f,f,f",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _sts_f32(saddr, v, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int32(saddr), cutlass.Float32(v)],
        "{ st.shared.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,f",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _sts_bf16(saddr, v, *, loc=None, ip=None):
    """`v` rounded to bf16, to shared memory."""
    _asm(
        T.i32(),
        [cutlass.Int32(saddr), cutlass.Float32(v)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $2; st.shared.b16 [$1], h; mov.u32 $0, 0; }",
        "=r,r,f",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _lds_v4f(saddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [cutlass.Int32(saddr)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Float32, loc, ip)


@dsl_user_op
def _lds_v4(saddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [cutlass.Int32(saddr)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _st_async_v4f(raddr, rbar, a, b, c, d, *, loc=None, ip=None):
    """Four fp32 into a cluster peer's shared memory (`raddr`, from `mapa`), crediting 16
    bytes to the peer's mbarrier `rbar`."""
    _asm(
        T.i32(),
        [cutlass.Int32(raddr), cutlass.Int32(rbar)] + [cutlass.Float32(v) for v in (a, b, c, d)],
        "{ .reg .b32 x, y, z, w; mov.b32 x, $3; mov.b32 y, $4; mov.b32 z, $5; mov.b32 w, $6; "
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [$1], {x, y, z, w}, [$2]; "
        "mov.u32 $0, 0; }",
        "=r,r,r,f,f,f,f",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _mbar_expect_tx(addr, nbytes, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int32(addr), cutlass.Int32(nbytes)],
        "{ mbarrier.arrive.expect_tx.shared::cta.b64 _, [$1], $2; mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _mbar_complete_tx(addr, nbytes, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int32(addr), cutlass.Int32(nbytes)],
        "{ mbarrier.complete_tx.shared::cta.b64 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _l49_sigmoid(x, *, loc=None, ip=None):
    """L49: `tl.sigmoid` as Triton compiles it: mul by -log2(e), ex2.approx, add 1, div.full."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(x)],
            "{ .reg .f32 t; mul.f32 t, $1, 0fBFB8AA3B; ex2.approx.f32 t, t; "
            "add.f32 t, t, 0f3F800000; div.full.f32 $0, 0f3F800000, t; }",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ldg_bf16(addr, *, loc=None, ip=None):
    """One bf16 from global as fp32 (exact), by a coherent load (see `_ldg_f32`)."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int64(addr)],
            "{ .reg .b16 h; ld.global.b16 h, [$1]; cvt.f32.bf16 $0, h; }",
            "=f,l",
            loc,
            ip,
            True,
        )
    )


@dsl_user_op
def _fma_rn(a, b, c, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b), cutlass.Float32(c)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _mul_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _add_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


#: HC3: the packed inject store's form (`_inj_pair`): 1 = the gate fma on fma.rn.f32x2.bf16x2 (b as bf16x2), the
#: widenings by bit ops; 2 = plain f32x2 only. (Widening by fma(bf16x2, 1, -0) hit an illegal instruction on
#: cc 10.7, hc3 9a147e0b335.)
INJ_PACKV = int(os.environ.get("SGLANG_Q38_HC_FOLD_EPI_PACKV", "1"))


def _inj_pair_text(widened: bool) -> str:
    """PTX of `_inj_pair`: $0 hc' word, $1 y word, $2 sq; $3 b word, then hc (one word, or two fp32 when `widened`),
    g, 1 + w (two fp32), sq."""
    o = 6 if widened else 5  # the operand index of g
    t = ("mov.b64 t, {$4, $5}; " if widened else
         "shl.b32 u0, $4, 16; and.b32 u1, $4, 0xFFFF0000; mov.b64 t, {u0, u1}; ")
    gate = (f"fma.rn.f32x2.bf16x2.f32x2.f32x2 x, $3, gg, t; " if INJ_PACKV == 1 else
            "shl.b32 u0, $3, 16; and.b32 u1, $3, 0xFFFF0000; mov.b64 bb, {u0, u1}; fma.rn.f32x2 x, bb, gg, t; ")
    if INJ_PACKV == 3:  # diagnostic: the scalar path's instructions in one block
        return ("{ .reg .f32 t0, t1, b0, b1, x0, x1, f0, f1, y0, y1, s; .reg .b32 h, v, u0, u1; "
                + ("mov.b32 t0, $4; mov.b32 t1, $5; " if widened else
                   "shl.b32 u0, $4, 16; and.b32 u1, $4, 0xFFFF0000; mov.b32 t0, u0; mov.b32 t1, u1; ")
                + "shl.b32 u0, $3, 16; and.b32 u1, $3, 0xFFFF0000; mov.b32 b0, u0; mov.b32 b1, u1; "
                f"fma.rn.f32 x0, ${o}, b0, t0; fma.rn.f32 x1, ${o}, b1, t1; cvt.rn.bf16x2.f32 h, x1, x0; "
                "shl.b32 u0, h, 16; and.b32 u1, h, 0xFFFF0000; mov.b32 f0, u0; mov.b32 f1, u1; "
                f"mul.rn.f32 y0, f0, ${o + 1}; mul.rn.f32 y1, f1, ${o + 2}; cvt.rn.bf16x2.f32 v, y1, y0; "
                f"fma.rn.f32 s, f0, f0, ${o + 3}; fma.rn.f32 $2, f1, f1, s; mov.b32 $0, h; mov.b32 $1, v; }}")
    return ("{ .reg .b64 gg, t, bb, x, f, w, y; .reg .f32 x0, x1, f0, f1, y0, y1, s; .reg .b32 h, v, u0, u1; "
            + t + f"mov.b64 gg, {{${o}, ${o}}}; mov.b64 w, {{${o + 1}, ${o + 2}}}; " + gate +
            "mov.b64 {x0, x1}, x; cvt.rn.bf16x2.f32 h, x1, x0; "
            "shl.b32 u0, h, 16; and.b32 u1, h, 0xFFFF0000; mov.b64 f, {u0, u1}; "
            "mul.rn.f32x2 y, f, w; mov.b64 {y0, y1}, y; cvt.rn.bf16x2.f32 v, y1, y0; "
            f"mov.b32 f0, u0; mov.b32 f1, u1; fma.rn.f32 s, f0, f0, ${o + 3}; fma.rn.f32 $2, f1, f1, s; "
            "mov.b32 $0, h; mov.b32 $1, v; }")


def _inj_pair_ret(res, loc, ip):
    return (cutlass.Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            cutlass.Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)))


@dsl_user_op
def _inj_pair(bw, xw, g, w1a, w1b, sq, *, loc=None, ip=None):
    """HC3 (EPI_PRE pack bit 4): one column pair of the inject store with the scalar path's values:
    hc' = bf16(fma(g, b, hc)), y = bf16(hc' * (1 + w)), sq += hc'^2 (low column first); the fma and the
    multiply packed f32x2 (`INJ_PACKV`). Returns (hc' word, y word, sq)."""
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.f32()]),
        [cutlass.Int32(bw), cutlass.Int32(xw), cutlass.Float32(g), cutlass.Float32(w1a), cutlass.Float32(w1b),
         cutlass.Float32(sq)],
        _inj_pair_text(False),
        "=r,=r,=f,r,r,f,f,f,f",
        loc,
        ip,
    )
    return _inj_pair_ret(res, loc, ip)


@dsl_user_op
def _inj_pair_w(bw, t0, t1, g, w1a, w1b, sq, *, loc=None, ip=None):
    """`_inj_pair` with hc given widened (`t0`, `t1`: the low and high column, fp32; EPI_PRE bit 8)."""
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.f32()]),
        [cutlass.Int32(bw), cutlass.Float32(t0), cutlass.Float32(t1), cutlass.Float32(g), cutlass.Float32(w1a),
         cutlass.Float32(w1b), cutlass.Float32(sq)],
        _inj_pair_text(True),
        "=r,=r,=f,r,f,f,f,f,f,f",
        loc,
        ip,
    )
    return _inj_pair_ret(res, loc, ip)


@dsl_user_op
def _bf16_half(w, hi: bool, *, loc=None, ip=None):
    """The low or high bf16 of a word, as fp32 (exact)."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int32(w)],
            "{ .reg .b32 t; and.b32 t, $1, 0xFFFF0000; mov.b32 $0, t; }"
            if hi
            else "{ .reg .b32 t; shl.b32 t, $1, 16; mov.b32 $0, t; }",
            "=f,r",
            loc,
            ip,
        )
    )


#: PX late release: named barrier of the TMA warp's arrive and the other nine warps' sync (ids 1, 2 are taken).
_LATE_BAR = 3


@dsl_user_op
def _fence_release_dependents(*, loc=None, ip=None):
    """A gpu-scope release fence, then `griddepcontrol.launch_dependents` (the fenced trigger)."""
    _asm(T.i32(), [], "{ fence.acq_rel.gpu; griddepcontrol.launch_dependents; mov.u32 $0, 0; }", "=r,~{memory}",
         loc, ip, True)


@dsl_user_op
def _bar_arrive_late(nthreads: int, *, loc=None, ip=None):
    _asm(T.i32(), [], f"{{ bar.arrive {_LATE_BAR}, {nthreads}; mov.u32 $0, 0; }}", "=r,~{memory}", loc, ip, True)


@dsl_user_op
def _bar_sync_late(nthreads: int, *, loc=None, ip=None):
    _asm(T.i32(), [], f"{{ bar.sync {_LATE_BAR}, {nthreads}; mov.u32 $0, 0; }}", "=r,~{memory}", loc, ip, True)


@dsl_user_op
def _mapa(addr, rank, *, loc=None, ip=None):
    """This CTA's shared-memory address `addr` in cluster CTA `rank`'s window."""
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Int32(addr), cutlass.Int32(rank)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _absmax_bf16x2(acc, w, *, loc=None, ip=None):
    """Per half, max(acc, |w|) over bf16x2 words (non-negative halves)."""
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Int32(acc), cutlass.Int32(w)],
            "{ .reg .b32 a; and.b32 a, $2, 0x7fff7fff; max.bf16x2 $0, $1, a; }",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _row_amax(v, *, loc=None, ip=None):
    """The warp's largest |x| from per-lane bf16x2 maxima, as fp32: the two halves' larger
    one (as unsigned bits: the halves are non-negative), then `redux.sync.max.u32`."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int32(v)],
            "{ .reg .b32 l, h; and.b32 l, $1, 0xffff; shr.b32 h, $1, 16; max.u32 l, l, h; "
            "redux.sync.max.u32 l, l, 0xffffffff; shl.b32 l, l, 16; mov.b32 $0, l; }",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _e4m3x4(w0, w1, inv, *, loc=None, ip=None):
    """Four bf16 (two words) times `inv`, each rounded to e4m3 (saturating), packed in order."""
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Int32(w0), cutlass.Int32(w1), cutlass.Float32(inv)],
            "{ .reg .b32 t0, t1, t2, t3; .reg .f32 f0, f1, f2, f3; .reg .b16 p, q; "
            "shl.b32 t0, $1, 16; and.b32 t1, $1, 0xffff0000; "
            "shl.b32 t2, $2, 16; and.b32 t3, $2, 0xffff0000; "
            "mov.b32 f0, t0; mov.b32 f1, t1; mov.b32 f2, t2; mov.b32 f3, t3; "
            "mul.rn.f32 f0, f0, $3; mul.rn.f32 f1, f1, $3; "
            "mul.rn.f32 f2, f2, $3; mul.rn.f32 f3, f3, $3; "
            "cvt.rn.satfinite.e4m3x2.f32 p, f1, f0; cvt.rn.satfinite.e4m3x2.f32 q, f3, f2; "
            "mov.b32 $0, {p, q}; }",
            "=r,r,r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _div_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ldg_i32c(addr, *, loc=None, ip=None):
    """one int32 from global."""
    return cutlass.Int32(
        _asm(T.i32(), [cutlass.Int64(addr)], "ld.global.b32 $0, [$1];", "=r,l", loc, ip, True)
    )


@dsl_user_op
def _ldg_i32p(addr, pred, dflt, *, loc=None, ip=None):
    """one int32 from global if `pred` != 0, else `dflt` (nothing read)."""
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Int64(addr), cutlass.Int32(pred), cutlass.Int32(dflt)],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, $3; @p ld.global.b32 $0, [$1]; }",
            "=r,l,r,r",
            loc,
            ip,
            True,
        )
    )


@dsl_user_op
def _ldg_v4p(addr, pred, *, loc=None, ip=None):
    """16 bytes from global as four words if `pred` != 0, else zeros
    (nothing read)."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [cutlass.Int64(addr), cutlass.Int32(pred)],
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; "
        "mov.b32 $3, 0; @p ld.global.v4.b32 {$0, $1, $2, $3}, [$4]; }",
        "=r,=r,=r,=r,l,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _hi16(w, *, loc=None, ip=None):
    """the high half of a word, in the low half."""
    return cutlass.Int32(_asm(T.i32(), [cutlass.Int32(w)], "shr.u32 $0, $1, 16;", "=r,r", loc, ip))


@dsl_user_op
def _conv4_silu_bf16(c0, c1, c2, x, w01, w23, *, loc=None, ip=None):
    """`gdn_conv_lean` / `causal_conv1d_triton_update`'s arithmetic for one
    output of a width-4 window (ops/gemm/fp8_gemv.py's helper, verbatim): the window
    `(c0, c1, c2, x)` (bf16 bits in the low half of each word) times the taps (bf16x2 words
    `(w0 | w1 << 16, w2 | w3 << 16)`), each product rounded to bf16 (`mul.rn.bf16x2`), the
    four summed in fp32 in tap order from +0, then SiLU as
    `acc / (1 + ex2.approx(acc * -log2 e))` with `div.full.f32`. Returns the fp32 result
    (rounded to bf16 by the store)."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int32(v) for v in (c0, c1, c2, x, w01, w23)],
            "{ .reg .b32 u, v; .reg .b16 p0, p1, p2, p3; .reg .f32 s, q, e; "
            "prmt.b32 u, $1, $2, 0x5410; prmt.b32 v, $3, $4, 0x5410; "
            "mul.rn.bf16x2 u, u, $5; mul.rn.bf16x2 v, v, $6; "
            "mov.b32 {p0, p1}, u; mov.b32 {p2, p3}, v; "
            "cvt.f32.bf16 s, p0; add.rn.f32 s, s, 0f00000000; "
            "cvt.f32.bf16 q, p1; add.rn.f32 s, q, s; "
            "cvt.f32.bf16 q, p2; add.rn.f32 s, q, s; "
            "cvt.f32.bf16 q, p3; add.rn.f32 s, q, s; "
            "mul.rn.f32 e, s, 0fBFB8AA3B; ex2.approx.f32 e, e; add.rn.f32 e, e, 0f3F800000; "
            "div.full.f32 $0, s, e; }",
            "=f,r,r,r,r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _prmt(a, b, sel, *, loc=None, ip=None):
    """prmt.b32 of the words `a` (bytes 0-3) and `b` (bytes 4-7) with selector `sel`."""
    return cutlass.Int32(
        _asm(T.i32(), [cutlass.Int32(a), cutlass.Int32(b)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r", loc, ip)
    )


def _pair_half(words, lo_idx, hi_idx):
    """A word whose low half is bf16 `lo_idx` and high half bf16 `hi_idx` of a list of bf16x2 words."""
    a, b = words[lo_idx // 2], words[hi_idx // 2]
    la, hb = 2 * (lo_idx % 2), 4 + 2 * (hi_idx % 2)
    return _prmt(a, b, la | (la + 1) << 4 | hb << 8 | (hb + 1) << 12)


@dsl_user_op
def _conv4_silu_bf16x2(w0, w1, w2, x, t0, t1, t2, t3, *, loc=None, ip=None):
    """`_conv4_silu_bf16` for two channels at once (SGLANG_Q38_GDN_CONV_EPI_FAST): each operand is a
    bf16x2 word holding (channel a | channel b << 16) of one window column or tap. Per channel the same
    values as `_conv4_silu_bf16`: bf16 products (`mul.rn.bf16x2`), the fp32 sum from +0 in tap order with
    `fma.rn.f32x2.bf16x2` (widen(p) * 1 + acc: exact product, one rounding, the add.rn), SiLU as
    `acc / (1 + ex2.approx(acc * -log2 e))` with the multiply and the add packed f32x2 and `div.full.f32`,
    one round to bf16. Returns the bf16x2 result word (channel a low)."""
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Int32(v) for v in (w0, w1, w2, x, t0, t1, t2, t3)],
            "{ .reg .b32 u0, u1, u2, u3; .reg .b64 acc, one, e, m; .reg .f32 a0, a1, e0, e1, r0, r1; "
            "mul.rn.bf16x2 u0, $1, $5; mul.rn.bf16x2 u1, $2, $6; "
            "mul.rn.bf16x2 u2, $3, $7; mul.rn.bf16x2 u3, $4, $8; "
            "mov.b64 one, {0f3F800000, 0f3F800000}; mov.b64 acc, {0f00000000, 0f00000000}; "
            "fma.rn.f32x2.bf16x2.f32x2.f32x2 acc, u0, one, acc; "
            "fma.rn.f32x2.bf16x2.f32x2.f32x2 acc, u1, one, acc; "
            "fma.rn.f32x2.bf16x2.f32x2.f32x2 acc, u2, one, acc; "
            "fma.rn.f32x2.bf16x2.f32x2.f32x2 acc, u3, one, acc; "
            "mov.b64 m, {0fBFB8AA3B, 0fBFB8AA3B}; mul.rn.f32x2 e, acc, m; "
            "mov.b64 {e0, e1}, e; ex2.approx.f32 e0, e0; ex2.approx.f32 e1, e1; "
            "mov.b64 e, {e0, e1}; add.rn.f32x2 e, e, one; mov.b64 {e0, e1}, e; "
            "mov.b64 {a0, a1}, acc; div.full.f32 r0, a0, e0; div.full.f32 r1, a1, e1; "
            "cvt.rn.bf16x2.f32 $0, r1, r0; }",
            "=r,r,r,r,r,r,r,r,r",
            loc,
            ip,
        )
    )


def _half(words, idx):
    """bf16 `idx` of a list of bf16x2 words, as a word whose low half holds
    it (traced inline)."""
    w = words[idx // 2]
    return _hi16(w) if idx % 2 else w


# ------------------------------------------------------------------------------------------
# per-row activation quantization
# ------------------------------------------------------------------------------------------


class _RowQuant:
    """One warp a row: `scale[m] = max(max |x[m, :]|, AMAX_FLOOR) / 448`,
    `q[m, k] = e4m3_satfinite(x[m, k] * (448 / max))`. K a multiple of 256."""

    WARPS = 4

    def __init__(self, k: int, pdl: bool):
        assert k % 256 == 0
        self.k, self.pdl = k, pdl
        self.nv = k // 256  # 16-byte vectors a lane

    @cute.jit
    def __call__(
        self,
        m: cutlass.Int32,
        x_ptr: cute.Pointer,
        x_stride: cutlass.Int32,
        q_t: cute.Tensor,
        s_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(x_ptr.toint(), x_stride, q_t.iterator.toint(), s_ptr.toint(), m).launch(
            grid=[(m + self.WARPS - 1) // self.WARPS, 1, 1],
            block=[32 * self.WARPS, 1, 1],
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x_base: cutlass.Int64,
        x_stride: cutlass.Int32,
        q_base: cutlass.Int64,
        s_base: cutlass.Int64,
        m: cutlass.Int32,
    ):
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
        row = bidx * self.WARPS + warp
        if row < m:
            xr = (
                x_base + cutlass.Int64(row) * cutlass.Int64(x_stride) * 2 + cutlass.Int64(lane * 16)
            )
            vals = [_ldg_v4(xr + v * 512) for v in range(self.nv)]
            mx = cutlass.Int32(0)
            for v in cutlass.range_constexpr(self.nv):
                for j in cutlass.range_constexpr(4):
                    mx = _absmax_bf16x2(mx, vals[v][j])
            amax = cutlass.max(_row_amax(mx), cutlass.Float32(AMAX_FLOOR))
            inv = _div_rn(cutlass.Float32(E4M3_MAX), amax)
            qr = q_base + cutlass.Int64(row) * self.k + cutlass.Int64(lane * 8)
            for v in cutlass.range_constexpr(self.nv):
                _stg_v2(
                    qr + v * 256,
                    _e4m3x4(vals[v][0], vals[v][1], inv),
                    _e4m3x4(vals[v][2], vals[v][3], inv),
                )
            if lane == 0:
                _stg_f32(s_base + cutlass.Int64(row) * 4, _div_rn(amax, cutlass.Float32(E4M3_MAX)))


# ------------------------------------------------------------------------------------------
# GEMM
# ------------------------------------------------------------------------------------------

#: Weight rows one CTA computes: the MMA's M.
BM = 128


@dataclass(frozen=True)
class Plan:
    """`ks` K split (cluster size); `kpb` MMA k-blocks a ring stage (4: 128 bytes of K a row);
    `stages` ring depth; `l2` 1 to prefetch the CTA's weight slice past the ring into L2 at
    the start. A CTA computes `BM` weight rows for every activation row. `red` 1 (KS > 1, plain
    mode): the split-K partials go through L2 (`st.global` to a workspace, a release/acquire
    cluster barrier, the owner reads them in rank order: the mailbox's sum order, same bits)
    instead of the DSMEM mailbox. `cta2` 1 (KS = 1, plain bf16): a CTA pair (cluster 2) runs one
    M = 256 MMA (cta_group::2), each CTA loading its 128 weight rows and half of the activation
    rows, so the activation L2->SM bytes halve; same k order, same accumulator bits. `nmw` 2: two
    MMA-issuing warps take alternate ring stages into their own accumulator and the epilogue adds
    them (acc0 + acc1: a k-order change, not bitwise to `nmw` 1). `trows` < 128 (DENSE3 E2, KS = 1): a CTA takes
    `trows` weight rows (N / trows CTAs, one wave at 80 for N 16480 or 64 for N 13312); the weight is viewed as
    [N / trows][trows][K] for TMA, so the 128-row box's rows past `trows` are out of bounds (zero-filled, not read)
    and the MMA, ring and k order are unchanged: bitwise to the 128-row plan."""

    ks: int = 1
    kpb: int = 4
    stages: int = 4
    l2: int = 1
    epi: int = 16
    red: int = 0
    cta2: int = 0
    nmw: int = 1
    trows: int = 128


def mma_rows(m: int) -> int:
    """The MMA N (activation rows, zero-padded by TMA) a call of `m` rows runs at."""
    for b in (32, 64, 128, 256):
        if m <= b:
            return b
    raise ValueError(f"{m} rows: at most {MAX_ROWS}")


class _MidMm:
    """See the module docstring. Swap-AB: the MMA's A operand is `BM` weight rows, its B the
    activation rows (N = `mpad`). Compile-time: N, K, the plan, `mpad`, the operand mode and
    the weight-scale mode (0 none / 1 one fp32 / 2 one a weight row). Runtime: the row count
    (<= mpad) and the pointers."""

    def __init__(self, *, n, k, plan: Plan, mpad, fp8, w_mode, pdl, inj=0, conv=None, inj_logit=False, rtile=False,
                 inj_pre=False, late=False):
        # ROUTER1 row tiles (`mid_mm_rt`): grid z walks `mpad`-row tiles of the activation, so a CTA's
        # split-K partial stays BM x mpad whatever M is; plain GEMM only.
        self.rtile = bool(rtile)
        # PX (MOED2): dependents are released after the grid-dependency wait (fenced trigger in every warp), so a
        # dependent may read what this kernel's predecessors wrote before its own wait. Plain bf16 GEMM only.
        self.late = bool(late)
        assert not self.late or (pdl and not fp8 and not inj and conv is None), "late release: plain bf16 PDL GEMM"
        assert not (self.rtile and (inj or conv is not None)), "row tiles: the plain GEMM only"
        self.inj_logit = bool(inj_logit)  # L49: the injection operand is a logit z, g = 2 * sigmoid(z)
        # `inj`: the stream count C of the folded injection (`mid_mm_inject`); 0: the plain GEMM.
        self.inj = int(inj)
        if self.inj:
            assert self.inj == 4 and not fp8 and w_mode == 0, "inject mode: bf16, 4 streams"
            assert plan.ks >= 2 and n % BM == 0, "inject mode: split-K, whole weight tiles"
        # HC3 (SGLANG_Q38_HC_FOLD_EPI_PRE): the inject store loop's hc / inject / norm-weight loads (and the gate's
        # sigmoid, 1 + w) are issued before the mailbox wait, `inj_it` items a thread (the most units a rank owns,
        # ceil(mpad / KS), x 32 lanes over the 8 epilogue warps); same arithmetic, so the same bits.
        # Bit 4 of EPI_PRE (with 1 or 2): the store's column pairs on packed f32x2 math (`_inj_pair`), same bits.
        inj_pre = int(inj_pre)
        self.inj_pack = bool(inj_pre & 12) and bool(self.inj)
        # Bit 8 (implies 4): the preload also widens hc to fp32 and computes the store offsets.
        self.inj_pw = bool(inj_pre & 8) and bool(self.inj)
        # Bit 16 (with 8): the store loop by phase over a thread's items (all partial sums, one warp sync, all
        # bf16 slot writes, sync, all hc' / y / ss partials, sync, all ss), so the items' chains overlap.
        self.inj_px = bool(inj_pre & 16) and bool(self.inj)
        assert self.inj_pw or not self.inj_px, "EPI_PRE bit 16: with bit 8"
        inj_pre &= 3
        self.inj_pre = bool(inj_pre) and bool(self.inj)
        assert self.inj_pre or not self.inj_pack, "EPI_PRE bit 4: with the preload (1 or 2)"
        # HC3 (EPI_PRE=2): the same loads at the epilogue warps' start, under the mainloop (`_inj_preload`).
        self.inj_early = self.inj_pre and inj_pre == 2
        self.inj_it = -(-(-(-mpad // plan.ks) * 32) // 256) if self.inj_pre else 0
        # `conv` = (conv_dim, rows a request, pad slot id) or None (`mid_mm_conv_bf16`).
        # `conv_items`: the (request, 8 channels) items an epilogue thread of a conv tile holds
        # (256 threads over `mpad / T` requests x 16 groups).
        self.conv = conv
        self.conv_items = 0
        # SGLANG_Q38_GDN_CONV_EPI_FAST: the conv on channel pairs (`_conv4_silu_bf16x2`), same values
        self.conv_fast = bool(conv is not None and len(conv) > 3 and conv[3])
        # GDND1 SGLANG_Q38_GDN_CONV_EPI_BAL: (request, channel pair) units, mpad / 16 a thread for every
        # thread (one 8-channel item is 4 units), so no thread runs a second item; same values as fast.
        self.conv_bal = bool(self.conv_fast and len(conv) > 4 and conv[4])
        if conv is not None:
            cdim, ct = conv[0], conv[1]
            assert not self.inj and not fp8 and w_mode == 0, "conv mode: bf16, no injection"
            assert plan.ks == 1, "the conv epilogue is the KS = 1 kernel's"
            assert cdim % BM == 0 and 0 < cdim <= n and ct == 4 and mpad % ct == 0
            self.conv_items = -(-((mpad // ct) * (BM // 8)) // 256)
            # one item a thread (mpad <= 64) measured faster as items (GDND1 run d, 16 req: 34.08 vs 34.44 us/layer)
            self.conv_bal = self.conv_bal and self.conv_items > 1
            if self.conv_bal:
                self.conv_items = (mpad // ct) * (BM // 2) // 256
        epi_cols = min(plan.epi, mpad)
        assert mpad % 16 == 0 and 16 <= mpad <= 256 and mpad % epi_cols == 0
        self.n, self.k, self.plan, self.mpad, self.fp8, self.w_mode, self.pdl = (
            n,
            k,
            plan,
            mpad,
            fp8,
            w_mode,
            pdl,
        )
        self.ks = plan.ks
        self.io_dtype = cutlass.Float8E4M3FN if fp8 else cutlass.BFloat16
        self.acc_dtype = cutlass.Float32
        self.epi_cols = epi_cols
        self.cta2 = plan.cta2 == 1
        if self.cta2:
            assert plan.ks == 1 and not self.inj and conv is None and not fp8, "cta2: plain bf16 KS = 1"
            # each CTA holds mpad / 2 activation rows; 72 (mpad 144) aborts in the 2-CTA smem layout (MLIR)
            assert mpad % 32 == 0, "cta2: mpad must be a multiple of 32"
        self.cta_group = tcgen05.CtaGroup.TWO if self.cta2 else tcgen05.CtaGroup.ONE
        self.cluster_shape_mn = (2, 1) if self.cta2 else (1, 1)
        # activation rows a CTA's ring stage holds
        self.bn_cta = mpad // 2 if self.cta2 else mpad
        # Two warps a TMEM lane quadrant: warpgroup h reads the column tiles `sub % 2 == h`.
        self.epilogue_warp_id = tuple(range(8))
        self.mma_warp_id = 8
        self.tma_warp_id = 9
        self.threads = 32 * 10
        # nmw 2 (DENSE3 E1): MMA warps 8 and 9, TMA warp 10. One thread issues a tcgen05 MMA every ~40 ns
        # whatever N; two issuing warps cut MMA-only time 1.7-1.8x (dense/DENSE2.md 3.1).
        self.nmw = plan.nmw
        assert self.nmw in (1, 2)
        if self.nmw == 2:
            assert not self.cta2, "nmw 2: one-CTA MMA"
            self.tma_warp_id = 10
            self.threads = 32 * 11
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.trows = plan.trows
        if self.trows != BM:
            assert 16 <= self.trows < BM and self.trows % 8 == 0 and n % self.trows == 0, (n, self.trows)
            assert plan.ks == 1 and not self.cta2 and conv is None and not inj and not rtile, "trows: plain KS 1"
        self.n_tiles = -(-n // self.trows)
        # The tile staged for the stores, `[mpad][BM]` bf16 (KS = 1, over the drained ring).
        self.stage_bytes = mpad * BM * 2 if plan.ks == 1 else 0
        # The split-K mailbox (KS > 1): the most units a rank owns, KS slots of 512 bytes each;
        # a large one reuses the drained ring (after a cluster barrier: every peer's mainloop is
        # done before any partial lands).
        mbox = -(-mpad // plan.ks) * plan.ks * 512 if plan.ks > 1 else 0
        # L2 reduce: no mailbox; the workspace holds [tile][unit (mpad a tile)][sender][32][4] fp32.
        self.l2red = plan.red == 1 and plan.ks > 1
        if self.l2red:
            assert not self.inj and conv is None, "L2 reduce: plain mode only"
            mbox = 0
        self.ws_bytes = self.n_tiles * plan.ks * mpad * BM * 4 if self.l2red else 0
        self.alias_mbox = mbox > (64 << 10)
        self.mbox_bytes = 0 if self.alias_mbox else mbox
        self.mbox_need = mbox
        # the cluster barriers of those paths are not run by a second MMA warp
        assert self.nmw == 1 or not (self.alias_mbox or self.l2red), "nmw 2: DSMEM mailbox or KS 1 only"

    def _setup(self):
        k_major = utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        tiled_mma = utils.sm100.make_trivial_tiled_mma(
            self.io_dtype,
            self.io_dtype,
            k_major,
            k_major,
            self.acc_dtype,
            self.cta_group,
            (2 * BM if self.cta2 else BM, self.mpad),
        )
        inst_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        self.mma_tiler = (2 * BM if self.cta2 else BM, self.mpad, inst_k * self.plan.kpb)
        self.cta_tile_shape_mnk = (BM, self.mpad, inst_k * self.plan.kpb)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.epi_tile = (BM, self.epi_cols)
        assert self.k % (self.mma_tiler[2] * self.ks) == 0, (self.k, self.mma_tiler, self.ks)
        self.k_tiles = self.k // self.mma_tiler[2] // self.ks
        self.stages = self._stages()
        self.n_pre = self.stages
        self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.io_dtype, self.stages
        )
        self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.io_dtype, self.stages
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.nmw))
        self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(acc_fake, arch="sm_100")
        return tiled_mma

    def _stages(self) -> int:
        """The plan's ring depth, at most the CTA's K tiles and what fits beside the mailbox."""
        bpe = 1 if self.fp8 else 2
        inst_k = 32 if self.fp8 else 16
        kb = inst_k * self.plan.kpb * bpe
        k_tiles = self.k // (inst_k * self.plan.kpb) // self.ks
        cap = max(_SMEM_CAP, RING107_CAP) if self.ks == 1 and self.mpad <= RING107_ROWS else _SMEM_CAP
        fit = (cap - self.mbox_bytes - 4096) // ((BM + self.bn_cta) * kb)
        return max(1, min(self.plan.stages, k_tiles, fit))

    def smem_bytes(self) -> int:
        """Host-side estimate of the dynamic shared memory (ring or staged tile, mailbox)."""
        bpe = 1 if self.fp8 else 2
        inst_k = 32 if self.fp8 else 16
        ring = self._stages() * (BM + self.bn_cta) * inst_k * self.plan.kpb * bpe
        return max(ring, self.stage_bytes, self.mbox_need if self.alias_mbox else 0) + (
            self.mbox_bytes + 1024 + 2048
        )

    @cute.jit
    def __call__(
        self,
        m: cutlass.Int32,
        x_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        out_t: cute.Tensor,
        sx_ptr: cute.Pointer,
        sw_ptr: cute.Pointer,
        hc_ptr: cute.Pointer,
        inj_ptr: cute.Pointer,
        nw_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        ss_ptr: cute.Pointer,
        o_base: cutlass.Int64,
        xs_base: cutlass.Int64,
        cw_base: cutlass.Int64,
        st_base: cutlass.Int64,
        st_stride: cutlass.Int64,
        slot_base: cutlass.Int64,
        xrow_base: cutlass.Int64,
        stream: cuda.CUstream,
    ):
        k = self.k
        if const_expr(self.trows != BM):
            # [tile][trows][K]: the box's rows past `trows` fall outside mode 0 (TMA zero fill, no read)
            a = cute.make_tensor(w_ptr, cute.make_layout((self.trows, k, self.n_tiles), stride=(k, 1, self.trows * k)))
        else:
            a = cute.make_tensor(w_ptr, cute.make_layout((self.n, k, 1), stride=(k, 1, 0)))
        b = cute.make_tensor(x_ptr, cute.make_layout((m, k, 1), stride=(k, 1, 0)))
        tiled_mma = self._setup()
        a_op = utils.sm100.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_smem, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_smem, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        self.num_tma_load_bytes = cute.size_in_bytes(self.io_dtype, a_smem) + cute.size_in_bytes(
            self.io_dtype, b_smem
        )
        if const_expr(self.cta2):
            self.num_tma_load_bytes = self.num_tma_load_bytes * 2
        kern = self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_a,
            tma_atom_b,
            tma_b,
            out_t.iterator.toint(),
            w_ptr.toint(),
            sx_ptr.toint(),
            sw_ptr.toint(),
            hc_ptr.toint(),
            inj_ptr.toint(),
            nw_ptr.toint(),
            y_ptr.toint(),
            ss_ptr.toint(),
            m,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.epi_tile,
            o_base,
            xs_base,
            cw_base,
            st_base,
            st_stride,
            slot_base,
            xrow_base,
        )
        # All of the SM's L1 as shared memory: a CTA of the next launch then fits beside this
        # one (programmatic dependent launch) and streams its weight stages early.
        gz = 1
        if const_expr(self.rtile):
            gz = (m + self.mpad - 1) // self.mpad
        if const_expr(self.ks > 1):
            kern.launch(
                grid=[self.ks, self.n_tiles, gz],
                block=[self.threads, 1, 1],
                cluster=[self.ks, 1, 1],
                stream=stream,
                use_pdl=self.pdl,
                preferred_smem_carveout=100,
            )
        elif const_expr(self.cta2):
            kern.launch(
                grid=[2, -(-self.n_tiles // 2), 1],
                block=[self.threads, 1, 1],
                cluster=[2, 1, 1],
                stream=stream,
                use_pdl=self.pdl,
                preferred_smem_carveout=100,
            )
        else:
            kern.launch(
                grid=[1, self.n_tiles, gz],
                block=[self.threads, 1, 1],
                stream=stream,
                use_pdl=self.pdl,
                preferred_smem_carveout=100,
            )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        out_base: cutlass.Int64,
        w_base: cutlass.Int64,
        sx_base: cutlass.Int64,
        sw_base: cutlass.Int64,
        hc_base: cutlass.Int64,
        inj_base: cutlass.Int64,
        nw_base: cutlass.Int64,
        y_base: cutlass.Int64,
        ss_base: cutlass.Int64,
        m: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
        o_base: cutlass.Int64,
        xs_base: cutlass.Int64,
        cw_base: cutlass.Int64,
        st_base: cutlass.Int64,
        st_stride: cutlass.Int64,
        slot_base: cutlass.Int64,
        xrow_base: cutlass.Int64,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if const_expr(self.pdl and not self.late):
            cute.arch.griddepcontrol_launch_dependents()
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        kr = bidx  # K slice == rank in the (KS, 1, 1) cluster
        nt = bidy  # weight-row tile
        mma_v = 0  # this CTA's half of a cta2 pair (0: the leader, which issues the MMAs)
        if const_expr(self.cta2):
            kr = bidx * 0
            mma_v = bidx
            nt = bidy * 2 + bidx
        ks: cutlass.Constexpr = self.ks
        mpad: cutlass.Constexpr = self.mpad
        n0 = nt * self.trows
        rt = 0
        if const_expr(self.rtile):
            # Row tile `bidz`: activation rows [bidz * mpad, + mpad); every row-indexed address below is
            # relative to the tile, and `m` is the tile's real rows.
            rt = bidz
            row0 = bidz * mpad
            m = cutlass.min(m - row0, mpad)
            out_base = out_base + cutlass.Int64(row0) * self.n * 2
            sx_base = sx_base + cutlass.Int64(row0) * 4

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            red_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        ab_pipe = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        ab_producer, ab_consumer = ab_pipe.make_participants()
        # nmw 2: the accumulator is complete when both MMA warps' commits have arrived.
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.nmw),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, len(self.epilogue_warp_id) * (2 if self.cta2 else 1)
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * (self.nmw + len(self.epilogue_warp_id)),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=self.cta2,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk if self.cta2 else self.cluster_shape_mn, is_relaxed=True)

        sA = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_staged.inner,
        )
        ring_bytes = self.stages * (BM + self.bn_cta) * self.mma_tiler[2] * (1 if self.fp8 else 2)
        if const_expr(self.stage_bytes > ring_bytes):
            smem.allocate_tensor(
                element_type=cutlass.Float32,
                layout=cute.make_layout(((self.stage_bytes - ring_bytes) // 4 + 4,)),
                byte_alignment=16,
            )
        sXt = smem.allocate_tensor(
            element_type=cutlass.Float32, layout=cute.make_layout((256,)), byte_alignment=16
        )
        sx_s = cutlass.Int32(sXt.iterator.toint())
        red_bar = cutlass.Int32(storage.red_mbar.ptr.toint())
        red_mbar_ptr = storage.red_mbar.ptr
        mbox = cutlass.Int32(0)
        if const_expr(ks > 1):
            # The split-K mailbox: units of 32 weight rows x 4 activation rows (fp32, 512
            # bytes), unit u owned by rank u % KS; slot (u // KS, sender) of the owner.
            if const_expr(self.l2red):
                pass
            elif const_expr(self.alias_mbox):
                ring_b = self.stages * (BM + mpad) * self.mma_tiler[2] * (1 if self.fp8 else 2)
                if const_expr(self.mbox_need > ring_b):
                    smem.allocate_tensor(
                        element_type=cutlass.Float32,
                        layout=cute.make_layout(((self.mbox_need - ring_b) // 4 + 4,)),
                        byte_alignment=16,
                    )
                mbox = cutlass.Int32(sA.iterator.toint())
            else:
                sMb = smem.allocate_tensor(
                    element_type=cutlass.Float32,
                    layout=cute.make_layout((self.mbox_bytes // 4,)),
                    byte_alignment=16,
                )
                mbox = cutlass.Int32(sMb.iterator.toint())
            if tidx == 0:
                cute.arch.mbarrier_init(storage.red_mbar.ptr, 1)
            cute.arch.mbarrier_init_fence()
            # Peers st.async into this mailbox only after this CTA's barrier is initialized.
            cute.arch.cluster_arrive_relaxed()
        # The output tile (bf16, KS = 1) or the fp32 partial (KS > 1) reuses the ring (drained
        # once the accumulator is complete): it starts at the A stages, the B stages follow.
        p_base = cutlass.Int32(sA.iterator.toint())

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        k0 = kr * self.k_tiles

        thr_mma = tiled_mma.get_slice(mma_v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.nmw))

        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk if self.cta2 else self.cluster_shape_mn)
        if const_expr(ks > 1):
            cute.arch.cluster_wait()

        if warp_idx == self.tma_warp_id:
            if const_expr(self.trows != BM):
                tAgA_slice = tAgA[(None, 0, None, nt)]
            else:
                tAgA_slice = tAgA[(None, bidy if const_expr(self.cta2) else nt, None, 0)]
            tBgB_slice = tBgB[(None, rt, None, 0)]
            ab_producer.reset()
            # The weight does not depend on the previous kernel: the ring's stages of it
            # stream before the grid-dependency wait, the activation rows after it.
            pre = []
            for kk in cutlass.range_constexpr(self.n_pre):
                handle = ab_producer.acquire_and_advance()
                if const_expr(NOFILL):
                    _mbar_complete_tx(handle.barrier.toint(), self.num_tma_load_bytes)
                else:
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, k0 + kk)],
                        tAsA[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                    )
                pre.append(handle)
            l2a: cutlass.Constexpr = min(self.plan.l2, self.k_tiles - self.n_pre)
            if const_expr(l2a > 0):
                # A rolling window of `l2` weight k-tiles past the ring prefetched towards L2
                # (TMA prefetch): the HBM stream does not wait for ring slots.
                for kk in cutlass.range_constexpr(self.n_pre, self.n_pre + l2a):
                    cute.prefetch(tma_atom_a, tAgA_slice[(None, k0 + kk)])
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            if const_expr(self.late):
                # PX: the predecessors are complete; release the dependents now (fenced), then let the
                # other warps release theirs (they cannot run ahead of this wait).
                _fence_release_dependents()
                _bar_arrive_late(self.threads)
            for kk in cutlass.range_constexpr(self.n_pre):
                handle = pre[kk]
                if const_expr(not NOFILL):
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, k0 + kk)],
                        tBsB[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                    )
            for k_tile in cutlass.range(self.n_pre, self.k_tiles, 1, unroll=1):
                handle = ab_producer.acquire_and_advance()
                if const_expr(NOFILL):
                    _mbar_complete_tx(handle.barrier.toint(), self.num_tma_load_bytes)
                else:
                    if const_expr(l2a > 0):
                        if k_tile + l2a < self.k_tiles:
                            cute.prefetch(tma_atom_a, tAgA_slice[(None, k0 + k_tile + l2a)])
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, k0 + k_tile)],
                        tAsA[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, k0 + k_tile)],
                        tBsB[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                    )
            ab_producer.tail()
            if const_expr(self.nmw == 2 and self.k_tiles >= 2 and NMW2_DRAIN in ("tma", "both")):
                # tail() waits only the last tile's release; the other MMA warp released tile k_tiles - 2.
                kq: cutlass.Constexpr = self.k_tiles - 2
                ab_pipe.sync_object_empty.wait(kq % self.stages, (kq // self.stages) & 1)
            if const_expr(ks > 1 and (self.alias_mbox or self.l2red)):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()
        if const_expr(self.nmw == 2):
            # Warp 8 + c takes ring stages c, c + 2, ... into accumulator c.
            for c in cutlass.range_constexpr(2):
                if warp_idx == self.mma_warp_id + c:
                    tmem.wait_for_alloc()
                    tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                    tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                    tCtAcc = tCtAcc_base[(None, None, None, c)]
                    acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    ab_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
                    if const_expr(c == 1):
                        ab_state.advance()
                    acc_pipeline.producer_acquire(acc_producer_state)
                    num_kblocks = cute.size(tCrA, mode=[2])
                    for i in cutlass.range(0, (self.k_tiles - c + 1) // 2, 1, unroll=1):
                        # With an odd ring the slot's previous tile is the other warp's: wait for its release
                        # first, or the full-barrier parity wait can pass on that tile's (older) phase.
                        ab_pipe.sync_object_empty.wait(ab_state.index, ab_state.phase ^ 1)
                        ab_pipe.consumer_wait(ab_state)
                        for kb in cutlass.range_constexpr(num_kblocks):
                            if const_expr(kb == 0):
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, i != 0)
                            else:
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[(None, None, kb, ab_state.index)],
                                tCrB[(None, None, kb, ab_state.index)],
                                tCtAcc,
                            )
                        ab_pipe.consumer_release(ab_state)
                        ab_state.advance()
                        ab_state.advance()
                    acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                    if const_expr(NMW2_DRAIN in ("mma", "both")):
                        # this warp's last stage release has landed before it leaves
                        kq: cutlass.Constexpr = c + 2 * ((self.k_tiles - c + 1) // 2 - 1)
                        ab_pipe.sync_object_empty.wait(kq % self.stages, (kq // self.stages) & 1)
                    acc_pipeline.producer_tail(acc_producer_state)
        mma1 = self.mma_warp_id if self.nmw == 1 else -1  # nmw 2: the loop above
        if warp_idx == mma1:
            tmem.wait_for_alloc()
            if const_expr(self.late):
                _bar_sync_late(self.threads)
                _fence_release_dependents()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            if mma_v == 0:
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                tCtAcc = tCtAcc_base[(None, None, None, 0)]
                acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                ab_consumer.reset()
                peek = ab_consumer.try_wait()
                acc_pipeline.producer_acquire(acc_producer_state)
                num_kblocks = cute.size(tCrA, mode=[2])
                for k_tile in cutlass.range(0, self.k_tiles, 1, unroll=1):
                    handle = ab_consumer.wait_and_advance(peek)
                    for kb in cutlass.range_constexpr(num_kblocks):
                        if const_expr(kb == 0):
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                        else:
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrA[(None, None, kb, handle.index)],
                            tCrB[(None, None, kb, handle.index)],
                            tCtAcc,
                        )
                    handle.release()
                    peek = cutlass.Boolean(1)
                    if handle.count + 1 < self.k_tiles:
                        peek = ab_consumer.try_wait()
                acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
                if const_expr(ks > 1 and (self.alias_mbox or self.l2red)):
                    cute.arch.cluster_arrive_relaxed()
                acc_pipeline.producer_tail(acc_producer_state)
                if const_expr(ks > 1 and (self.alias_mbox or self.l2red)):
                    cute.arch.cluster_wait()

        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            # This CTA allocates no more tensor memory: a CTA of the next launch may be
            # scheduled on this SM now (programmatic dependent launch).
            tmem.relinquish_alloc_permit()
            q_pre_e = []
            if const_expr(self.inj_early):
                # HC3 EPI_PRE=2: the store loop's hc / inject / norm-weight loads under the mainloop.
                q_pre_e = self._inj_preload(tidx, kr, m, n0, hc_base, inj_base, nw_base)
            # what a thread's conv items hold (filled by the loads, here
            # or behind the tensor-memory barrier below)
            cv_live = []
            cv_b = []
            cv_g = []
            cv_xr = []
            cv_win = []
            cv_tap = []
            if const_expr(self.fp8):
                # The activation scales (the previous launch's output) into shared memory.
                if const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                if tidx < m:
                    _sts_f32(sx_s + tidx * 4, _ldg_f32(sx_base + cutlass.Int64(tidx) * 4))
            tmem.wait_for_alloc()
            if const_expr(self.late):
                _bar_sync_late(self.threads)
                _fence_release_dependents()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            if const_expr(self.conv is not None and self.pdl and not self.fp8):
                # the bf16 mode's epilogue warps have not waited yet (the
                # FP8 mode's did, above, for the activation scales).
                cute.arch.griddepcontrol_wait()
            if const_expr(self.conv is not None):
                # a conv tile's operands (slots, `xsave` rows, taps,
                # windows: data of earlier steps and parameters, as `gdn_conv_lean` reads
                # them). Item f = thread + 256 it: request f // 16, channels n0 +
                # 8 (f % 16) .. + 7. A thread without an item, a tile past conv_dim and a
                # pad-slot request load nothing (predicated; addresses clamped besides).
                nreq = m // self.conv[1]
                n0c = cutlass.min(n0, cutlass.Int32(self.conv[0] - BM))
                # conv_bal: unit f = thread + 256 it: request f // 64, channels n0 + 2 (f % 64), + 1
                for it in cutlass.range_constexpr(self.conv_items if self.conv_bal else 0):
                    cf = tidx + it * 256
                    cfb = cutlass.min(cf // 64, nreq - 1)
                    cfg = cf - (cf // 64) * 64
                    cpi = cutlass.Int32(
                        cutlass.select_(
                            (cf < nreq * 64) & (n0 < self.conv[0]),
                            cutlass.Int32(1),
                            cutlass.Int32(0),
                        )
                    )
                    csl = _ldg_i32p(
                        slot_base + cutlass.Int64(cfb) * 4, cpi, cutlass.Int32(self.conv[2])
                    )
                    clv = csl != self.conv[2]
                    cpl = cutlass.Int32(cutlass.select_(clv, cutlass.Int32(1), cutlass.Int32(0)))
                    cv_live.append(clv)
                    cv_xr.append(
                        _ldg_i32p(xrow_base + cutlass.Int64(cfb) * 4, cpl, cutlass.Int32(0))
                    )
                    cwa = (
                        st_base
                        + (
                            cutlass.Int64(cutlass.max(csl, cutlass.Int32(0))) * st_stride
                            + cutlass.Int64(n0c * 3 + cfg * 6)
                        )
                        * 2
                    )
                    cta = cw_base + cutlass.Int64(n0c + cfg * 2) * 8
                    cv_win.append([_ldg_i32p(cwa + j_ * 4, cpl, cutlass.Int32(0)) for j_ in range(3)])
                    cv_tap.append(_ldg_v4p(cta, cpl))
                    cv_b.append(cfb)
                    cv_g.append(cfg)
                for it in cutlass.range_constexpr(0 if self.conv_bal else self.conv_items):
                    cf = tidx + it * 256
                    cfb = cutlass.min(cf // 16, nreq - 1)
                    cfg = cf - (cf // 16) * 16
                    cpi = cutlass.Int32(
                        cutlass.select_(
                            (cf < nreq * 16) & (n0 < self.conv[0]),
                            cutlass.Int32(1),
                            cutlass.Int32(0),
                        )
                    )
                    csl = _ldg_i32p(
                        slot_base + cutlass.Int64(cfb) * 4, cpi, cutlass.Int32(self.conv[2])
                    )
                    clv = csl != self.conv[2]
                    cpl = cutlass.Int32(cutlass.select_(clv, cutlass.Int32(1), cutlass.Int32(0)))
                    cv_live.append(clv)
                    cv_xr.append(
                        _ldg_i32p(xrow_base + cutlass.Int64(cfb) * 4, cpl, cutlass.Int32(0))
                    )
                    cwa = (
                        st_base
                        + (
                            cutlass.Int64(cutlass.max(csl, cutlass.Int32(0))) * st_stride
                            + cutlass.Int64(n0c * 3 + cfg * 24)
                        )
                        * 2
                    )
                    cta = cw_base + cutlass.Int64(n0c + cfg * 8) * 8
                    cv_win.append([w_ for j_ in range(3) for w_ in _ldg_v4p(cwa + j_ * 16, cpl)])
                    cv_tap.append([w_ for j_ in range(4) for w_ in _ldg_v4p(cta + j_ * 16, cpl)])
                    cv_b.append(cfb)
                    cv_g.append(cfg)
            copy_atom_t2r = utils.sm100.get_tmem_load_op(
                self.cta_tile_shape_mnk,
                utils.LayoutEnum.ROW_MAJOR,
                self.acc_dtype,
                self.acc_dtype,
                epi_tile,
                self.cta2,
            )
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx % BM)
            half = tidx // BM
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
            tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, 0)]
            tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
            tTR_tAcc1 = tTR_tAcc
            if const_expr(self.nmw == 2):
                tTR_tAcc1 = tTR_tAcc_base[(None, None, None, None, None, 1)]
                tTR_tAcc1 = cute.group_modes(tTR_tAcc1, 3, cute.rank(tTR_tAcc1))
            # This thread's accumulator row (a weight row) and first column (an activation
            # row): the 32dp32b load gives a thread one row's `epi_cols` consecutive columns.
            tCcC = thr_mma.partition_C(cute.make_identity_tensor((2 * BM if self.cta2 else BM, mpad)))
            tTR_cC = thr_copy_t2r.partition_D(
                cute.flat_divide(tCcC[((None, None), 0, 0)], epi_tile)
            )
            frag_c = tTR_cC[(None, None, None, 0, 0)]
            crd0 = frag_c[0]
            r_loc = crd0[0]
            c_loc = crd0[1]
            if const_expr(self.cta2):
                # 32dp32b: thread t reads its CTA's TMEM lane t % 128 (one weight row), a whole
                # epilogue tile of columns.
                r_loc = tidx % BM
                c_loc = tidx * 0
            tTR_rAcc = cute.make_rmem_tensor(frag_c.shape, self.acc_dtype)
            tTR_rAcc1 = cute.make_rmem_tensor(frag_c.shape, self.acc_dtype)
            nfrag: cutlass.Constexpr = self.epi_cols
            n = n0 + r_loc
            sw = cutlass.Float32(1.0)
            if const_expr(ks == 1):
                if const_expr(self.w_mode == 1):
                    sw = _ldg_f32(sw_base)
                if const_expr(self.w_mode == 2):
                    if n < self.n:
                        sw = _ldg_f32(sw_base + cutlass.Int64(n) * 4)
            cute.arch.barrier(
                barrier_id=self.epilog_sync_bar_id,
                number_of_threads=32 * len(self.epilogue_warp_id),
            )
            vc = (m + 3) // 4  # 4-row chunks of activation rows that hold real rows
            n_own = (4 * vc - kr + ks - 1) // ks  # units this rank owns
            if const_expr(ks > 1 and not self.l2red):
                if tidx == 0:
                    _mbar_expect_tx(red_bar, n_own * (ks - 1) * 512)
            # L2 reduce: this CTA's partial of unit u goes to ws[nt][u][kr] (512 bytes).
            ws_base = ss_base
            acc_pipeline.consumer_wait(acc_consumer_state)
            if const_expr(ks > 1 and self.alias_mbox):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()
            # The tile goes to shared memory transposed, `[activation row][weight row]` (over
            # the drained ring): bf16 and scaled (KS = 1) or the fp32 partial (KS > 1).
            for sub in cutlass.range_constexpr(mpad // self.epi_cols):
                c0 = sub * self.epi_cols + c_loc
                if (c0 < m) & (half == sub % 2):
                    cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                    if const_expr(self.nmw == 2):
                        cute.copy(tiled_copy_t2r, tTR_tAcc1[(None, None, None, sub)], tTR_rAcc1)
                        tTR_rAcc.store(tTR_rAcc.load() + tTR_rAcc1.load())
                    for q in cutlass.range_constexpr(nfrag // 4):
                        if const_expr(ks == 1):
                            if const_expr(self.fp8):
                                s4 = _lds_v4f(sx_s + (c0 + 4 * q) * 4)
                            for e in cutlass.range_constexpr(4):
                                i = 4 * q + e
                                v = tTR_rAcc[i] * sw
                                if const_expr(self.fp8):
                                    v = v * s4[e]
                                _sts_bf16(p_base + ((c0 + i) * BM + r_loc) * 2, v)
                        else:
                            cq = (c0 // 4) + q
                            if cq * 4 < m:
                                u = (r_loc // 32) * vc + cq
                                owner = u % ks
                                slot = mbox + (((u // ks) * ks + kr) * 32 + r_loc % 32) * 16
                                if const_expr(self.l2red):
                                    _stg_v4f(
                                        ws_base
                                        + (
                                            cutlass.Int64((nt * mpad + u) * ks + kr) * 32
                                            + cutlass.Int64(r_loc % 32)
                                        )
                                        * 16,
                                        tTR_rAcc[4 * q],
                                        tTR_rAcc[4 * q + 1],
                                        tTR_rAcc[4 * q + 2],
                                        tTR_rAcc[4 * q + 3],
                                    )
                                else:
                                    if owner == kr:
                                        _sts_v4f(
                                            slot,
                                            tTR_rAcc[4 * q],
                                            tTR_rAcc[4 * q + 1],
                                            tTR_rAcc[4 * q + 2],
                                            tTR_rAcc[4 * q + 3],
                                        )
                                    else:
                                        _st_async_v4f(
                                            _mapa(slot, owner),
                                            _mapa(red_bar, owner),
                                            tTR_rAcc[4 * q],
                                            tTR_rAcc[4 * q + 1],
                                            tTR_rAcc[4 * q + 2],
                                            tTR_rAcc[4 * q + 3],
                                        )
            with cute.arch.elect_one():
                acc_pipeline.consumer_release(acc_consumer_state)
            acc_consumer_state.advance()
            cute.arch.barrier(
                barrier_id=self.epilog_sync_bar_id,
                number_of_threads=32 * len(self.epilogue_warp_id),
            )
            tmem.free(tmem_ptr)
            if const_expr(self.conv is not None):
                # the lean conv on the staged tile (complete: the barrier
                # above is the epilogue warps', which wrote it). Channel e of the item:
                # window halves 3e .. 3e + 2 of its 12 words, taps words 2e / 2e + 1, row t
                # half e of the 4 staged words. Stores: the conv output row and the raw row,
                # 16 bytes each.
                # conv_bal: every unit computed (clamped operands), its stores predicated: one straight-line
                # block over the thread's units; per pair the fast path's statements.
                if const_expr(self.conv_bal):
                    if n0 < self.conv[0]:
                        bal_x = []
                        bal_r = []
                        for it in cutlass.range_constexpr(self.conv_items):
                            kb = cv_b[it]
                            kg = cv_g[it]
                            cxw = [
                                _lds_b32(p_base + ((kb * self.conv[1] + t_) * BM + 2 * kg) * 2)
                                for t_ in range(self.conv[1])
                            ]
                            cw_ = [_pair_half(cv_win[it], j_, 3 + j_) for j_ in range(3)]
                            ct_ = [_pair_half(cv_tap[it], j_, 4 + j_) for j_ in range(4)]
                            cres = []
                            for t_ in cutlass.range_constexpr(self.conv[1]):
                                cres.append(_conv4_silu_bf16x2(cw_[0], cw_[1], cw_[2], cxw[t_], *ct_))
                                cw_ = [cw_[1], cw_[2], cxw[t_]]
                            bal_x.append(cxw)
                            bal_r.append(cres)
                        for it in cutlass.range_constexpr(self.conv_items):
                            if cv_live[it]:
                                ccol = cutlass.Int64(n0 + 2 * cv_g[it])
                                for t_ in cutlass.range_constexpr(self.conv[1]):
                                    _stg_b32(
                                        xs_base
                                        + ((cutlass.Int64(cv_xr[it]) * self.conv[1] + t_) * self.conv[0] + ccol)
                                        * 2,
                                        bal_x[it][t_],
                                    )
                                for t_ in cutlass.range_constexpr(self.conv[1]):
                                    _stg_b32(
                                        o_base
                                        + (cutlass.Int64(cv_b[it] * self.conv[1] + t_) * self.conv[0] + ccol) * 2,
                                        bal_r[it][t_],
                                    )
                for it in cutlass.range_constexpr(0 if self.conv_bal else self.conv_items):
                    if cv_live[it]:
                        kb = cv_b[it]
                        kg = cv_g[it]
                        cxw = [
                            _lds_v4(p_base + ((kb * self.conv[1] + t_) * BM + 8 * kg) * 2)
                            for t_ in range(self.conv[1])
                        ]
                        ccol = cutlass.Int64(n0 + 8 * kg)
                        # the raw rows first: nothing below changes them
                        for t_ in cutlass.range_constexpr(self.conv[1]):
                            _stg_v4(
                                xs_base
                                + (
                                    (cutlass.Int64(cv_xr[it]) * self.conv[1] + t_) * self.conv[0]
                                    + ccol
                                )
                                * 2,
                                cxw[t_][0],
                                cxw[t_][1],
                                cxw[t_][2],
                                cxw[t_][3],
                            )
                        # 16 outputs (4 channels x T rows) at a time, one instruction of
                        # `_conv4_silu_bf16` after the other over all of them: output
                        # (channel, t) reads elements t .. t + 3 of the channel's
                        # [win0, win1, win2, x0 .. x3].
                        cres = [[] for t_ in range(self.conv[1])]
                        if const_expr(self.conv_fast):
                            # channel pairs (2p, 2p + 1): window columns and taps regrouped into
                            # bf16x2 words; the staged rows already hold the pairs
                            for p_ in cutlass.range_constexpr(4):
                                cw_ = [_pair_half(cv_win[it], 6 * p_ + j_, 6 * p_ + 3 + j_) for j_ in range(3)]
                                ct_ = [_pair_half(cv_tap[it], 8 * p_ + j_, 8 * p_ + 4 + j_) for j_ in range(4)]
                                for t_ in cutlass.range_constexpr(self.conv[1]):
                                    cres[t_].append(
                                        _conv4_silu_bf16x2(cw_[0], cw_[1], cw_[2], cxw[t_][p_], *ct_)
                                    )
                                    cw_ = [cw_[1], cw_[2], cxw[t_][p_]]
                            for t_ in cutlass.range_constexpr(self.conv[1]):
                                _stg_v4(
                                    o_base
                                    + (cutlass.Int64(kb * self.conv[1] + t_) * self.conv[0] + ccol) * 2,
                                    cres[t_][0],
                                    cres[t_][1],
                                    cres[t_][2],
                                    cres[t_][3],
                                )
                        for e_ in cutlass.range_constexpr(0 if self.conv_fast else 8):
                            cc0 = _half(cv_win[it], 3 * e_)
                            cc1 = _half(cv_win[it], 3 * e_ + 1)
                            cc2 = _half(cv_win[it], 3 * e_ + 2)
                            for t_ in cutlass.range_constexpr(self.conv[1]):
                                cxv = _half(cxw[t_], e_)
                                cres[t_].append(
                                    _conv4_silu_bf16(
                                        cc0,
                                        cc1,
                                        cc2,
                                        cxv,
                                        cv_tap[it][2 * e_],
                                        cv_tap[it][2 * e_ + 1],
                                    )
                                )
                                cc0 = cc1
                                cc1 = cc2
                                cc2 = cxv
                        for t_ in cutlass.range_constexpr(0 if self.conv_fast else self.conv[1]):
                            _stg_v4(
                                o_base
                                + (cutlass.Int64(kb * self.conv[1] + t_) * self.conv[0] + ccol) * 2,
                                _bf16x2(cres[t_][0], cres[t_][1]),
                                _bf16x2(cres[t_][2], cres[t_][3]),
                                _bf16x2(cres[t_][4], cres[t_][5]),
                                _bf16x2(cres[t_][6], cres[t_][7]),
                            )
            if const_expr(ks > 1 and self.inj_early):
                self._ks_store(tidx, kr, nt, m, n0, mbox, red_mbar_ptr, hc_base, inj_base, nw_base, out_base, y_base, ss_base, sw_base, sx_s, q_pre_e)
        # The tile's stores (KS = 1): an item is 8 weight rows of one activation row (16 bytes
        # out), consecutive threads take consecutive items (coalesced).
        g8: cutlass.Constexpr = BM // 8
        if const_expr(ks == 1):
            cute.arch.barrier()
            for f in cutlass.range(tidx, m * g8, self.threads, unroll=1):
                c = f // g8
                g = f - c * g8
                n2 = n0 + 8 * g
                keep_ = n2 < self.n
                if const_expr(self.trows != BM):
                    keep_ = keep_ & (8 * g < self.trows)
                if const_expr(self.conv is not None):
                    # a conv tile stored its conv output and raw rows above.
                    keep_ = keep_ & (n0 >= self.conv[0])
                if keep_:
                    w4 = _lds_v4(p_base + (c * BM + 8 * g) * 2)
                    _stg_v4(
                        out_base + (cutlass.Int64(c) * self.n + cutlass.Int64(n2)) * 2,
                        w4[0],
                        w4[1],
                        w4[2],
                        w4[3],
                    )
        else:
            # The owner sums its units' KS partials (its own and the peers', which arrive on
            # the mailbox barrier) in rank order and stores them (`_ks_store`); with the early preload
            # it runs at the end of the epilogue warps' block above instead.
            if const_expr(self.l2red):
                if warp_idx < self.mma_warp_id:
                    # Every rank's partials are in L2 once the cluster barrier completes (the
                    # stores precede each thread's release arrive). The owner then reads its
                    # units' KS partials, all items' loads issued before any sum, and sums in
                    # rank order: the mailbox path's order, so the same bits.
                    _cluster_arrive_release()
                    _cluster_wait_acquire()
                    if const_expr(self.stamp_addr != 0):
                        if tidx == 0:
                            _stamp(st0 + 160)
                    sw3 = cutlass.Float32(1.0)
                    if const_expr(self.w_mode == 1):
                        sw3 = _ldg_f32(sw_base)
                    vc3 = (m + 3) // 4
                    n_it = ((4 * vc3 - kr + ks - 1) // ks) * 32
                    per = 32 * len(self.epilogue_warp_id)
                    iters = -(-(-(-mpad // ks)) * 32 // per)
                    pend = []
                    for it in cutlass.range_constexpr(iters):
                        fl = cutlass.max(cutlass.min(tidx + it * per, n_it - 1), cutlass.Int32(0))
                        jl = fl // 32
                        ul = kr + jl * ks
                        bl = ss_base + (
                            cutlass.Int64((nt * mpad + ul) * ks) * 32 + cutlass.Int64(fl - jl * 32)
                        ) * 16
                        pend.append([_ldg_v4f_cg(bl + s_ * 512) for s_ in range(ks)])
                    for it in cutlass.range_constexpr(iters):
                        f = tidx + it * per
                        j = f // 32
                        ln = f - j * 32
                        u = kr + j * ks
                        w_ = u // vc3
                        cq = u - w_ * vc3
                        n2 = n0 + w_ * 32 + ln
                        if (f < n_it) & (n2 < self.n):
                            parts = pend[it]
                            acc = parts[0]
                            for s_ in cutlass.range_constexpr(1, ks):
                                acc = [acc[e] + parts[s_][e] for e in range(4)]
                            sc = sw3
                            if const_expr(self.w_mode == 2):
                                sc = _ldg_f32(sw_base + cutlass.Int64(n2) * 4)
                            if const_expr(self.fp8):
                                s4 = _lds_v4f(sx_s + cq * 16)
                            for e in cutlass.range_constexpr(4):
                                v = acc[e] * sc
                                if const_expr(self.fp8):
                                    v = v * s4[e]
                                if cq * 4 + e < m:
                                    _stg_bf16(
                                        out_base
                                        + (cutlass.Int64(cq * 4 + e) * self.n + cutlass.Int64(n2))
                                        * 2,
                                        v,
                                    )
                    if const_expr(self.stamp_addr != 0):
                        cute.arch.barrier(
                            barrier_id=self.epilog_sync_bar_id,
                            number_of_threads=32 * len(self.epilogue_warp_id),
                        )
                        if tidx == 0:
                            _stamp(st0 + 176)
            elif const_expr(not self.inj_early):
                if warp_idx < self.mma_warp_id:
                    self._ks_store(tidx, kr, nt, m, n0, mbox, red_mbar_ptr, hc_base, inj_base, nw_base, out_base, y_base, ss_base, sw_base, sx_s, [])

    def _inj_preload(self, tidx, kr, m, n0, hc_base, inj_base, nw_base):
        """HC3: the inject store loop's operands that do not depend on the partials (`inj_it` items a thread):
        hc, inject (and 2 sigmoid(z)), 1 + w. Called behind the mailbox wait's start (EPI_PRE=1) or, early
        (EPI_PRE=2), at the epilogue warps' start so the loads run under the mainloop."""
        ks = self.ks
        q_pre = []
        # HC3: the store loop's operands that do not depend on the partials, loaded
        # behind this thread's own grid-dependency wait while the peers' partials
        # are in flight. Items past the rank's units load the last one's (clamped).
        cute.arch.griddepcontrol_wait()
        q_ncp: cutlass.Constexpr = self.inj
        q_vcp = (m + 3) // 4
        q_lastp = ((4 * q_vcp - kr + ks - 1) // ks) * 32 - 1
        for q_it in range(self.inj_it):
            q_fp = cutlass.min(tidx + q_it * 32 * len(self.epilogue_warp_id), q_lastp)
            q_jp = q_fp // 32
            q_lnp = q_fp - q_jp * 32
            q_up = kr + q_jp * ks
            q_wp = q_up // q_vcp
            q_cqp = q_up - q_wp * q_vcp
            q_sp_ = (q_lnp // 4) % q_ncp
            q_sc0p = cutlass.Int64(q_sp_) * self.n + cutlass.Int64(n0 + q_wp * 32 + (q_lnp % 4) * 8)
            q_wwp = _ldg_v4(nw_base + q_sc0p * 2)
            q_xwp = []
            q_gsp = []
            for q_h in range(2):
                q_rwp = cutlass.Int64(q_cqp * 4 + q_lnp // 16 + 2 * q_h)
                q_xwp.append(_ldg_v4(hc_base + (q_rwp * (q_ncp * self.n) + q_sc0p) * 2))
                q_g_in = _ldg_bf16(inj_base + (q_rwp * q_ncp + cutlass.Int64(q_sp_)) * 2)
                if self.inj_logit:
                    q_g_in = _mul_rn(cutlass.Float32(2.0), _l49_sigmoid(q_g_in))
                q_gsp.append(q_g_in)
            q_w1p = [
                _add_rn(_bf16_half(q_wwp[q_i // 2], q_i % 2 == 1), cutlass.Float32(1.0))
                for q_i in range(8)
            ]
            q_elp = []
            if self.inj_pw:
                q_elp = [(cutlass.Int64(q_cqp * 4 + q_lnp // 16 + 2 * q_h) * (q_ncp * self.n) + q_sc0p) * 2
                         for q_h in range(2)]
                q_xwp = [[_bf16_half(q_xwp[q_h][q_i // 2], q_i % 2 == 1) for q_i in range(8)] for q_h in range(2)]
            q_pre.append((q_xwp, q_gsp, q_w1p, q_elp))
        return q_pre

    @cute.jit
    def _ks_store(self, tidx, kr, nt, m, n0, mbox, red_mbar_ptr, hc_base, inj_base, nw_base, out_base, y_base, ss_base,
                  sw_base, sx_s, q_pre_in):
        """The KS > 1 owner loop (module docstring): mailbox wait, rank-order sums, stores; inject mode included."""
        ks: cutlass.Constexpr = self.ks
        q_pre = q_pre_in
        if const_expr(self.inj_pre and not self.inj_early):
            q_pre = self._inj_preload(tidx, kr, m, n0, hc_base, inj_base, nw_base)
        # The peers' partials arrive by st.async, whose complete-tx releases at cluster
        # scope: a relaxed cluster-scope wait followed by an acquire fence restricted to
        # shared::cluster is the ISA's acquire pattern for it. Unlike .acquire.cluster on
        # the wait itself it makes ptxas emit no L1 invalidate (the mailbox is shared
        # memory, which never lives in L1).
        while not prims.mbarrier_try_wait_parity(
            red_mbar_ptr,
            0,
            scope=prims.MBarrierScope.CLUSTER,
            order=prims.MemOrder.RELAXED,
        ):
            pass
        prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
        sw2 = cutlass.Float32(1.0)
        if const_expr(self.w_mode == 1):
            sw2 = _ldg_f32(sw_base)
        vc2 = (m + 3) // 4
        n_own2 = (4 * vc2 - kr + ks - 1) // ks
        if const_expr(self.inj_px):
            nwp: cutlass.Constexpr = 32 * len(self.epilogue_warp_id)
            p_nc: cutlass.Constexpr = self.inj
            p_ln = tidx % 32
            p_last = n_own2 * 32 - 1
            p_accs = []
            p_ubs = []
            for p_it in cutlass.range_constexpr(self.inj_it):
                # Items past the rank's units read the last one's slot (clamped); only owned items store.
                p_f = cutlass.min(tidx + p_it * nwp, p_last)
                p_j = p_f // 32
                p_base = mbox + ((p_j * ks) * 32 + (p_f - p_j * 32)) * 16
                p_parts = [_lds_v4f(p_base + p_s * 512) for p_s in range(ks)]
                p_acc = p_parts[0]
                for p_s in cutlass.range_constexpr(1, ks):
                    p_acc = [p_acc[p_e] + p_parts[p_s][p_e] for p_e in range(4)]
                p_accs.append(p_acc)
                p_ubs.append(mbox + (p_j * ks) * 512)
            cute.arch.sync_warp()
            for p_it in cutlass.range_constexpr(self.inj_it):
                if tidx + p_it * nwp < n_own2 * 32:
                    for p_e in cutlass.range_constexpr(4):
                        _sts_bf16(p_ubs[p_it] + (p_e * 32 + p_ln) * 2, p_accs[p_it][p_e] * sw2)
            cute.arch.sync_warp()
            p_g = p_ln % 4
            p_sx = (p_ln // 4) % p_nc
            for p_it in cutlass.range_constexpr(self.inj_it):
                if tidx + p_it * nwp < n_own2 * 32:
                    p_xws, p_gss, p_w1, p_els = q_pre[p_it]
                    for p_h in cutlass.range_constexpr(2):
                        p_e_ = p_ln // 16 + 2 * p_h
                        p_bw = _lds_v4(p_ubs[p_it] + (p_e_ * 32 + p_g * 8) * 2)
                        p_hw = []
                        p_yw = []
                        p_sq = cutlass.Float32(0.0)
                        for p_p in cutlass.range_constexpr(4):
                            p_wd, p_yv, p_sq = _inj_pair_w(p_bw[p_p], p_xws[p_h][2 * p_p], p_xws[p_h][2 * p_p + 1],
                                                           p_gss[p_h], p_w1[2 * p_p], p_w1[2 * p_p + 1], p_sq)
                            p_hw.append(p_wd)
                            p_yw.append(p_yv)
                        _stg_v4(out_base + p_els[p_h], p_hw[0], p_hw[1], p_hw[2], p_hw[3])
                        _stg_v4(y_base + p_els[p_h], p_yw[0], p_yw[1], p_yw[2], p_yw[3])
                        _sts_f32(p_ubs[p_it] + 256 + ((p_e_ * p_nc + p_sx) * 4 + p_g) * 4, p_sq)
            cute.arch.sync_warp()
            for p_it in cutlass.range_constexpr(self.inj_it):
                p_f = tidx + p_it * nwp
                if (p_f < n_own2 * 32) & (p_ln < 4 * p_nc):
                    p_j = p_f // 32
                    p_u = kr + p_j * ks
                    p_w_ = p_u // vc2
                    p_cq = p_u - p_w_ * vc2
                    p_p4 = _lds_v4f(p_ubs[p_it] + 256 + p_ln * 16)
                    _stg_f32(
                        ss_base
                        + ((cutlass.Int64(p_cq * 4 + p_ln // p_nc) * p_nc + cutlass.Int64(p_ln % p_nc)) * (self.n // 32)
                           + cutlass.Int64(nt * 4 + p_w_)) * 4,
                        _add_rn(_add_rn(p_p4[0], p_p4[1]), _add_rn(p_p4[2], p_p4[3])),
                    )
        if const_expr(self.inj_pre and not self.inj_px):
            for q_it in cutlass.range_constexpr(self.inj_it):
                q_f = tidx + q_it * 32 * len(self.epilogue_warp_id)
                if q_f < n_own2 * 32:
                    q_j = q_f // 32
                    q_ln = q_f - q_j * 32
                    q_u = kr + q_j * ks
                    q_w_ = q_u // vc2
                    q_cq = q_u - q_w_ * vc2
                    q_base = mbox + ((q_j * ks) * 32 + q_ln) * 16
                    q_parts = [_lds_v4f(q_base + q_s_ * 512) for q_s_ in range(ks)]
                    q_acc = q_parts[0]
                    for q_s_ in cutlass.range_constexpr(1, ks):
                        q_acc = [q_acc[q_e] + q_parts[q_s_][q_e] for q_e in range(4)]
                    q_xws, q_gss, q_w1, q_els = q_pre[q_it]
                    q_ub = mbox + (q_j * ks) * 512
                    q_nc: cutlass.Constexpr = self.inj
                    q_wid: cutlass.Constexpr = self.inj * self.n
                    q_r0 = q_cq * 4
                    cute.arch.sync_warp()
                    for q_e in cutlass.range_constexpr(4):
                        _sts_bf16(q_ub + (q_e * 32 + q_ln) * 2, q_acc[q_e] * sw2)
                    cute.arch.sync_warp()
                    q_g_ = q_ln % 4
                    q_s_ = (q_ln // 4) % q_nc
                    q_col0 = n0 + q_w_ * 32 + q_g_ * 8
                    q_sc0 = cutlass.Int64(q_s_) * self.n + cutlass.Int64(q_col0)
                    for q_h in cutlass.range_constexpr(2):
                        q_e_ = q_ln // 16 + 2 * q_h
                        if const_expr(self.inj_pw):
                            q_el = q_els[q_h]
                        else:
                            q_el = (cutlass.Int64(q_r0 + q_ln // 16 + 2 * q_h) * q_wid + q_sc0) * 2
                        q_bw = _lds_v4(q_ub + (q_e_ * 32 + q_g_ * 8) * 2)
                        q_hw = []
                        q_yw = []
                        q_sq = cutlass.Float32(0.0)
                        for q_p in cutlass.range_constexpr(4 if self.inj_pack else 0):
                            if const_expr(self.inj_pw):
                                q_wd, q_yv, q_sq = _inj_pair_w(q_bw[q_p], q_xws[q_h][2 * q_p], q_xws[q_h][2 * q_p + 1],
                                                               q_gss[q_h], q_w1[2 * q_p], q_w1[2 * q_p + 1], q_sq)
                            else:
                                q_wd, q_yv, q_sq = _inj_pair(q_bw[q_p], q_xws[q_h][q_p], q_gss[q_h], q_w1[2 * q_p],
                                                             q_w1[2 * q_p + 1], q_sq)
                            q_hw.append(q_wd)
                            q_yw.append(q_yv)
                        for q_p in cutlass.range_constexpr(0 if self.inj_pack else 4):
                            q_x0 = _fma_rn(q_gss[q_h], _bf16_half(q_bw[q_p], False), _bf16_half(q_xws[q_h][q_p], False))
                            q_x1 = _fma_rn(q_gss[q_h], _bf16_half(q_bw[q_p], True), _bf16_half(q_xws[q_h][q_p], True))
                            q_wd = _bf16x2(q_x0, q_x1)
                            q_f0 = _bf16_half(q_wd, False)
                            q_f1 = _bf16_half(q_wd, True)
                            q_hw.append(q_wd)
                            q_yw.append(_bf16x2(_mul_rn(q_f0, q_w1[2 * q_p]), _mul_rn(q_f1, q_w1[2 * q_p + 1])))
                            q_sq = _fma_rn(q_f0, q_f0, q_sq)
                            q_sq = _fma_rn(q_f1, q_f1, q_sq)
                        _stg_v4(out_base + q_el, q_hw[0], q_hw[1], q_hw[2], q_hw[3])
                        _stg_v4(y_base + q_el, q_yw[0], q_yw[1], q_yw[2], q_yw[3])
                        _sts_f32(q_ub + 256 + ((q_e_ * q_nc + q_s_) * 4 + q_g_) * 4, q_sq)
                    cute.arch.sync_warp()
                    if q_ln < 4 * q_nc:
                        q_p4 = _lds_v4f(q_ub + 256 + q_ln * 16)
                        _stg_f32(
                            ss_base
                            + ((cutlass.Int64(q_r0 + q_ln // q_nc) * q_nc + cutlass.Int64(q_ln % q_nc)) * (self.n // 32)
                               + cutlass.Int64(nt * 4 + q_w_)) * 4,
                            _add_rn(_add_rn(q_p4[0], q_p4[1]), _add_rn(q_p4[2], q_p4[3])),
                        )
        for f in cutlass.range(
            tidx, (0 if self.inj_pre else n_own2 * 32), 32 * len(self.epilogue_warp_id), unroll=1
        ):
            j = f // 32
            ln = f - j * 32
            u = kr + j * ks
            w_ = u // vc2
            cq = u - w_ * vc2
            n2 = n0 + w_ * 32 + ln
            if n2 < self.n:
                base = mbox + ((j * ks) * 32 + ln) * 16
                parts = [_lds_v4f(base + s_ * 512) for s_ in range(ks)]
                acc = parts[0]
                for s_ in cutlass.range_constexpr(1, ks):
                    acc = [acc[e] + parts[s_][e] for e in range(4)]
                sc = sw2
                if const_expr(self.w_mode == 2):
                    sc = _ldg_f32(sw_base + cutlass.Int64(n2) * 4)
                if const_expr(self.fp8):
                    s4 = _lds_v4f(sx_s + cq * 16)
                if const_expr(self.inj == 0):
                    for e in cutlass.range_constexpr(4):
                        v = acc[e] * sc
                        if const_expr(self.fp8):
                            v = v * s4[e]
                        if cq * 4 + e < m:
                            _stg_bf16(
                                out_base
                                + (cutlass.Int64(cq * 4 + e) * self.n + cutlass.Int64(n2))
                                * 2,
                                v,
                            )
                else:
                    # Inject mode (module docstring): `out_base` is `hc'`; the
                    # unit's first mailbox slot (512 bytes) is dead once every
                    # lane has loaded its partials. Every lane of the warp runs
                    # this (N is a multiple of BM), so the full-mask warp syncs
                    # are safe; the row count is a multiple of 4 (no row guard).
                    ub = mbox + (j * ks) * 512
                    nc: cutlass.Constexpr = self.inj
                    wid: cutlass.Constexpr = self.inj * self.n
                    r0 = cq * 4
                    # Every lane has loaded its partials before any lane
                    # overwrites the slot.
                    cute.arch.sync_warp()
                    # (a) The unit's block output rounded to bf16, as
                    # [row][column], into the slot.
                    for e in cutlass.range_constexpr(4):
                        _sts_bf16(ub + (e * 32 + ln) * 2, acc[e] * sc)
                    cute.arch.sync_warp()
                    # (b) Two items a lane; an item is 8 columns (16 bytes) of
                    # one (row, stream): lane -> (column group g_, stream s_,
                    # row pair).
                    g_ = ln % 4
                    s_ = (ln // 4) % nc
                    col0 = n0 + w_ * 32 + g_ * 8
                    sc0 = cutlass.Int64(s_) * self.n + cutlass.Int64(col0)
                    ww = _ldg_v4(nw_base + sc0 * 2)
                    xws = []
                    gss = []
                    els = []
                    for h in cutlass.range_constexpr(2):
                        rw = cutlass.Int64(r0 + ln // 16 + 2 * h)
                        el = (rw * wid + sc0) * 2
                        els.append(el)
                        xws.append(_ldg_v4(hc_base + el))
                        g_in = _ldg_bf16(inj_base + (rw * nc + cutlass.Int64(s_)) * 2)
                        if const_expr(self.inj_logit):
                            g_in = _mul_rn(cutlass.Float32(2.0), _l49_sigmoid(g_in))
                        gss.append(g_in)
                    w1 = [
                        _add_rn(_bf16_half(ww[i // 2], i % 2 == 1), cutlass.Float32(1.0))
                        for i in range(8)
                    ]
                    for h in cutlass.range_constexpr(2):
                        e_ = ln // 16 + 2 * h
                        bw = _lds_v4(ub + (e_ * 32 + g_ * 8) * 2)
                        hw = []
                        yw = []
                        sq = cutlass.Float32(0.0)
                        for p in cutlass.range_constexpr(4):
                            x0 = _fma_rn(
                                gss[h],
                                _bf16_half(bw[p], False),
                                _bf16_half(xws[h][p], False),
                            )
                            x1 = _fma_rn(
                                gss[h], _bf16_half(bw[p], True), _bf16_half(xws[h][p], True)
                            )
                            wd = _bf16x2(x0, x1)
                            f0 = _bf16_half(wd, False)
                            f1 = _bf16_half(wd, True)
                            hw.append(wd)
                            yw.append(
                                _bf16x2(_mul_rn(f0, w1[2 * p]), _mul_rn(f1, w1[2 * p + 1]))
                            )
                            sq = _fma_rn(f0, f0, sq)
                            sq = _fma_rn(f1, f1, sq)
                        _stg_v4(out_base + els[h], hw[0], hw[1], hw[2], hw[3])
                        _stg_v4(y_base + els[h], yw[0], yw[1], yw[2], yw[3])
                        _sts_f32(ub + 256 + ((e_ * nc + s_) * 4 + g_) * 4, sq)
                    # Every lane's 8-column sums are in the slot before (c).
                    cute.arch.sync_warp()
                    # (c) One lane a (row, stream) sums its four 8-column
                    # sums, ((g0 + g1) + (g2 + g3)).
                    if ln < 4 * nc:
                        p4 = _lds_v4f(ub + 256 + ln * 16)
                        _stg_f32(
                            ss_base
                            + (
                                (cutlass.Int64(r0 + ln // nc) * nc + cutlass.Int64(ln % nc))
                                * (self.n // 32)
                                + cutlass.Int64(nt * 4 + w_)
                            )
                            * 4,
                            _add_rn(_add_rn(p4[0], p4[1]), _add_rn(p4[2], p4[3])),
                        )



# ------------------------------------------------------------------------------------------
# host side
# ------------------------------------------------------------------------------------------


def _env_pdl() -> bool:
    try:
        from sglang.kernels.ops.trtllm_cute.flashinfer_utils import get_env_enable_pdl
    except ImportError:
        return True
    return bool(get_env_enable_pdl())


def _stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


#: The conv mode's runtime words (`o`, `xsave`, taps, pool base and slot stride, slots, `xsave`
#: rows); every other mode passes zeros, never read.
_CONV_WORDS = 7
_NO_CONV = (0,) * _CONV_WORDS


@functools.lru_cache(maxsize=None)
def _compiled_quant(k: int, pdl: bool):
    kern = _RowQuant(k, pdl)
    dev = "cuda"
    x = torch.empty(4, k, dtype=torch.bfloat16, device=dev)
    q = torch.empty(4, k, dtype=torch.uint8, device=dev)
    s = torch.empty(4, dtype=torch.float32, device=dev)
    return cute.compile(
        kern,
        cutlass.Int32(4),
        make_ptr(cutlass.BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Int32(k),
        from_dlpack(q, assumed_align=16).mark_layout_dynamic(leading_dim=1),
        make_ptr(cutlass.Float32, s.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        _stream(),
        options="--opt-level 2 --enable-tvm-ffi",
    )


@functools.lru_cache(maxsize=None)
def _ring(n: int, k: int, plan: Plan, mpad: int, fp8: bool, cap: tuple) -> int:
    """The ring depth `plan` gets under the current caps (`cap` = (RING107_CAP, RING107_ROWS), the cache key)."""
    return _MidMm(n=n, k=k, plan=plan, mpad=mpad, fp8=fp8, w_mode=0, pdl=True)._stages()


@functools.lru_cache(maxsize=None)
def _compiled_mm(n: int, k: int, plan: Plan, mpad: int, fp8: bool, w_mode: int, pdl: bool, rtile: bool = False,
                 late: bool = False, cap: int = 0):
    kern = _MidMm(n=n, k=k, plan=plan, mpad=mpad, fp8=fp8, w_mode=w_mode, pdl=pdl, rtile=rtile, late=late)
    assert kern.smem_bytes() <= max(_SMEM_CAP, RING107_CAP), (plan, kern.smem_bytes())
    dev = "cuda"
    dt = cutlass.Float8E4M3FN if fp8 else cutlass.BFloat16
    x = torch.empty(16, dtype=torch.uint8, device=dev)
    out = torch.empty(4, n, dtype=torch.bfloat16, device=dev)
    s = torch.empty(4, dtype=torch.float32, device=dev)
    return cute.compile(
        kern,
        cutlass.Int32(4),
        make_ptr(dt, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(dt, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=1),
        make_ptr(cutlass.Float32, s.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Float32, s.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        # The inject mode's five pointers and the conv mode's seven words: never read by the
        # plain GEMM.
        *[make_ptr(dt, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16) for _ in range(5)],
        *[cutlass.Int64(0)] * _CONV_WORDS,
        _stream(),
        options="--opt-level 2 --enable-tvm-ffi",
    )


#: Hidden columns of one inject-mode unit: the last dimension of `ss` is N / 32.
INJECT_UNIT_COLS = 32
#: HC3 (SGLANG_Q38_HC_FOLD_EPI_PRE=1): the inject epilogue's loads ahead of the mailbox wait (`_MidMm.inj_pre`).
INJ_PRE = int(os.environ.get("SGLANG_Q38_HC_FOLD_EPI_PRE", "0"))  # 1: ahead of the mailbox wait; 2: under the mainloop


@functools.lru_cache(maxsize=None)
def _compiled_mm_inject(n: int, k: int, plan: Plan, mpad: int, pdl: bool, hc: int, inj_logit: bool = False,
                        inj_pre: int = 0, cap: int = 0):
    """`_compiled_mm` for the bf16 split-K GEMM in inject mode (`inj` = `hc`)."""
    kern = _MidMm(n=n, k=k, plan=plan, mpad=mpad, fp8=False, w_mode=0, pdl=pdl, inj=hc, inj_logit=inj_logit,
                  inj_pre=inj_pre)
    assert kern.smem_bytes() <= max(_SMEM_CAP, RING107_CAP), (plan, kern.smem_bytes())
    dev = "cuda"
    bf, gm = cutlass.BFloat16, cute.AddressSpace.gmem
    x = torch.empty(64, dtype=torch.uint8, device=dev)
    out = torch.empty(4, hc * n, dtype=torch.bfloat16, device=dev)
    s = torch.empty(4, dtype=torch.float32, device=dev)
    return cute.compile(
        kern,
        cutlass.Int32(4),
        make_ptr(bf, x.data_ptr(), gm, assumed_align=16),
        make_ptr(bf, x.data_ptr(), gm, assumed_align=16),
        from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=1),
        make_ptr(cutlass.Float32, s.data_ptr(), gm, assumed_align=4),
        make_ptr(cutlass.Float32, s.data_ptr(), gm, assumed_align=16),
        make_ptr(bf, x.data_ptr(), gm, assumed_align=16),
        make_ptr(bf, x.data_ptr(), gm, assumed_align=16),
        make_ptr(bf, x.data_ptr(), gm, assumed_align=16),
        make_ptr(bf, x.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Float32, s.data_ptr(), gm, assumed_align=16),
        *[cutlass.Int64(0)] * _CONV_WORDS,
        _stream(),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def mid_mm_inject(
    x: torch.Tensor,
    w: torch.Tensor,
    plan: Plan,
    hc: torch.Tensor,
    inject: torch.Tensor,
    norm_w: torch.Tensor,
    pdl: bool = True,
    mpad: int | None = None,
    compile_only: bool = False,
    inject_logit: bool = False,
    pre: bool | int | None = None,
):
    """`x [M, K] @ w [N, K]^T` (bf16, both contiguous) on the split-K GEMM in inject mode, with
    the next hyper-connection site's operands: `hc [M, C N]` the residual, `inject [M, C]` the
    injection, `norm_w [C N]` the site's norm weight (all bf16, contiguous, 16-byte aligned), C
    = 4, M a multiple of 4. Returns fresh `(hc', y, ss)`: bf16 `[M, C N]` twice and fp32
    `[M, C, N / 32]` (module docstring); the projection output itself is not stored.
    `compile_only`: compile the kernel and launch nothing (placeholder operands allowed)."""
    m, k = x.shape
    n = w.shape[0]
    c = inject.shape[1]
    mpad = mma_rows(m) if mpad is None else mpad
    pre = INJ_PRE if pre is None else pre
    fn = _compiled_mm_inject(n, k, plan, mpad, bool(pdl and _env_pdl()), c, bool(inject_logit), int(pre),
                             cap=_ring(n, k, plan, mpad, False, (RING107_CAP, RING107_ROWS)))
    if compile_only:
        return None
    assert x.dtype == w.dtype == hc.dtype == inject.dtype == norm_w.dtype == torch.bfloat16
    assert m % 4 == 0 and m <= mpad and tuple(hc.shape) == (m, c * n) and norm_w.numel() == c * n
    hc_out = torch.empty((m, c * n), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((m, c * n), dtype=torch.bfloat16, device=x.device)
    ss = torch.empty((m, c, n // INJECT_UNIT_COLS), dtype=torch.float32, device=x.device)
    unused = hc_out.data_ptr()  # the FP8 mode's scale pointers: not read
    fn(
        m,
        x.data_ptr(),
        w.data_ptr(),
        hc_out,
        unused,
        unused,
        hc.data_ptr(),
        inject.data_ptr(),
        norm_w.data_ptr(),
        y.data_ptr(),
        ss.data_ptr(),
        *_NO_CONV,
    )
    return hc_out, y, ss


def fp8_row_quant(x: torch.Tensor, pdl: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """`(q [M, K] e4m3 contiguous, scale [M] fp32)` of a bf16 `[M, K]` activation (unit column
    stride, 16-byte aligned rows): `scale = max(max |x[m]|, AMAX_FLOOR) / 448`,
    `q = e4m3_satfinite(x * (448 / max))`."""
    m, k = x.shape
    assert x.dtype == torch.bfloat16 and x.stride(1) == 1 and k % 256 == 0
    assert x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    # The GEMM reads the scales of its whole MMA tile of rows (16-byte vectors): padded.
    s = torch.empty(mma_rows(m) if m <= MAX_ROWS else m, dtype=torch.float32, device=x.device)
    if m:
        _compiled_quant(k, bool(pdl and _env_pdl()))(
            m, x.data_ptr(), x.stride(0), q.view(torch.uint8), s.data_ptr()
        )
    return q, s[:m]


def mid_mm_raw(
    x: torch.Tensor,
    w: torch.Tensor,
    plan: Plan,
    sx: torch.Tensor | None = None,
    sw: torch.Tensor | None = None,
    pdl: bool = True,
    mpad: int | None = None,
    late: bool = False,
) -> torch.Tensor:
    """The GEMM alone: `x [M, K]` (e4m3 with `sx [M]`, or bf16) contiguous, `w [N, K]` of the
    same dtype contiguous, `sw` None / fp32 [1] / fp32 [N]. Returns a fresh bf16 `[M, N]`.
    `mpad`: the MMA N (a multiple of 16, at least `M`); default `mma_rows(M)`. A row's output
    depends on that row alone and TMA zero-fills the tile past `M`, so any `mpad` gives the
    same bits; a smaller one streams fewer activation bytes."""
    m, k = x.shape
    n = w.shape[0]
    fp8 = x.dtype == torch.float8_e4m3fn
    assert w.dtype == x.dtype and w.shape[1] == k and x.is_contiguous() and w.is_contiguous()
    assert 1 <= m <= MAX_ROWS and n % 16 == 0
    assert fp8 == (sx is not None)
    mpad = mma_rows(m) if mpad is None else mpad
    assert m <= mpad <= MAX_ROWS and mpad % 16 == 0, (m, mpad)
    w_mode = 0 if sw is None else (1 if sw.numel() == 1 else 2)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    pdl = bool(pdl and _env_pdl())
    fn = _compiled_mm(n, k, plan, mpad, fp8, w_mode, pdl, False, bool(late and pdl),
                      cap=_ring(n, k, plan, mpad, fp8, (RING107_CAP, RING107_ROWS)))
    dummy = out.data_ptr()
    ws = dummy
    if plan.red == 1 and plan.ks > 1:
        ws = l2red_workspace(x.device, -(-n // BM) * plan.ks * mpad * BM * 4)
    fn(
        m,
        x.data_ptr(),
        w.data_ptr(),
        out,
        dummy if sx is None else sx.data_ptr(),
        dummy if sw is None else sw.data_ptr(),
        dummy,
        dummy,
        dummy,
        dummy,
        ws,
        *_NO_CONV,
    )
    return out


def mid_mm_rt(x: torch.Tensor, w: torch.Tensor, plan: Plan, mtile: int = 64, pdl: bool = True,
              late: bool = False) -> torch.Tensor:
    """ROUTER1: `mid_mm_raw` (bf16) over `mtile`-row tiles of `x` in one launch (grid z = row tiles).
    Each tile is the untiled kernel on its rows (a row's output depends on that row alone), so the
    bits equal `mid_mm_raw(x, w, plan)`; the split-K partial a CTA pushes stays BM x `mtile` fp32
    (32 KB at 64), where the untiled kernel's grows with M (96 KB at 192 rows)."""
    m, k = x.shape
    n = w.shape[0]
    assert x.dtype == w.dtype == torch.bfloat16 and w.shape[1] == k and x.is_contiguous() and w.is_contiguous()
    assert m >= 1 and n % 16 == 0 and mtile in (32, 64, 128)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    pdl = bool(pdl and _env_pdl())
    fn = _compiled_mm(n, k, plan, mtile, False, 0, pdl, True, bool(late and pdl),
                      cap=_ring(n, k, plan, mtile, False, (RING107_CAP, RING107_ROWS)))
    dummy = out.data_ptr()
    fn(m, x.data_ptr(), w.data_ptr(), out, dummy, dummy, dummy, dummy, dummy, dummy, dummy, *_NO_CONV)
    return out


#: The L2 split-K reduce's workspace, one a device (never freed or moved: CUDA graphs hold the
#: address). Launches on one stream reuse it safely: a launch writes it only behind its
#: grid-dependency wait, i.e. after the previous launch completed. Not for concurrent streams.
_L2RED_WS: dict = {}


def l2red_workspace(device, nbytes: int) -> int:
    key = torch.device(device).index if torch.device(device).index is not None else torch.cuda.current_device()
    buf = _L2RED_WS.get(key)
    if buf is None or buf.numel() < nbytes:
        assert not torch.cuda.is_current_stream_capturing(), "allocate the L2-reduce workspace before capture"
        old = buf
        buf = torch.zeros(max(nbytes, 32 << 20), dtype=torch.uint8, device=device)
        _L2RED_WS[key] = buf
        if old is not None:
            _L2RED_WS.setdefault("retired", []).append(old)  # a captured graph may still use it
    return buf.data_ptr()


# ------------------------------------------------------------------------------------------
# conv mode: the GDN verify step's input projection with the lean conv as its epilogue
# ------------------------------------------------------------------------------------------

#: The conv's kernel width (3 pool columns + the new row) and rows a request.
CONV_WIDTH, CONV_ROWS = 4, 4
#: SGLANG_Q38_GDN_CONV_EPI_FAST=1: the epilogue conv on channel pairs (packed f32x2), the same values.
CONV_EPI_FAST = os.environ.get("SGLANG_Q38_GDN_CONV_EPI_FAST", "0") == "1"
#: GDND1 SGLANG_Q38_GDN_CONV_EPI_BAL=1 (with FAST): the epilogue conv as (request, channel pair) units spread evenly
#: over the 256 epilogue threads (mpad / 16 a thread), no second 8-channel item on any thread; the same values.
CONV_EPI_BAL = os.environ.get("SGLANG_Q38_GDN_CONV_EPI_BAL", "0") == "1"


@functools.lru_cache(maxsize=None)
def _compiled_mm_conv(
    n: int, k: int, plan: Plan, mpad: int, pdl: bool, cdim: int, ct: int, pad: int, fast: bool = False,
    bal: bool = False, cap: int = 0
):
    """`_MidMm` in conv mode: the bf16 KS = 1 GEMM with the lean conv on the weight tiles below
    `cdim` (`fast`: on channel pairs)."""
    kern = _MidMm(
        n=n, k=k, plan=plan, mpad=mpad, fp8=False, w_mode=0, pdl=pdl,
        conv=((cdim, ct, pad, 1, 1) if bal else (cdim, ct, pad, 1)) if fast else (cdim, ct, pad),
    )
    assert kern.smem_bytes() <= max(_SMEM_CAP, RING107_CAP), (plan, kern.smem_bytes())
    dev = "cuda"
    bf, gm = cutlass.BFloat16, cute.AddressSpace.gmem
    x = torch.empty(16, dtype=torch.uint8, device=dev)
    out = torch.empty(4, n, dtype=torch.bfloat16, device=dev)
    s = torch.empty(4, dtype=torch.float32, device=dev)
    return cute.compile(
        kern,
        cutlass.Int32(4),
        make_ptr(bf, x.data_ptr(), gm, assumed_align=16),
        make_ptr(bf, x.data_ptr(), gm, assumed_align=16),
        from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=1),
        make_ptr(cutlass.Float32, s.data_ptr(), gm, assumed_align=4),
        make_ptr(cutlass.Float32, s.data_ptr(), gm, assumed_align=16),
        # The inject mode's five pointers: never read in conv mode.
        *[make_ptr(bf, x.data_ptr(), gm, assumed_align=16) for _ in range(5)],
        *[cutlass.Int64(0)] * _CONV_WORDS,
        _stream(),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def conv_ready(conv_w: torch.Tensor, conv_state: torch.Tensor, xsave: torch.Tensor) -> str:
    """Why the conv epilogue cannot read these operands ('' when it can): it loads the taps
    and a slot's window 16 bytes at a time and stores 16-byte rows."""
    if conv_w.dtype != torch.bfloat16 or conv_state.dtype != torch.bfloat16:
        return "the taps or the conv pool are not bf16"
    if conv_w.dim() != 2 or conv_w.shape[1] != CONV_WIDTH or not conv_w.is_contiguous():
        return f"the taps are {tuple(conv_w.shape)}, not contiguous [C, {CONV_WIDTH}]"
    c = conv_w.shape[0]
    if tuple(conv_state.shape[1:]) != (c, CONV_WIDTH - 1) or (
        conv_state.stride(1) != CONV_WIDTH - 1 or conv_state.stride(2) != 1
    ):
        return (
            f"the conv pool view is {tuple(conv_state.shape)} with strides "
            f"{tuple(conv_state.stride())}"
        )
    if conv_w.data_ptr() % 16 or conv_state.data_ptr() % 16 or (conv_state.stride(0) * 2) % 16:
        return "the taps or the conv pool's slots are not 16-byte aligned"
    if xsave.dtype != torch.bfloat16 or not xsave.is_contiguous() or xsave.data_ptr() % 16:
        return "xsave is not a contiguous 16-byte aligned bf16 buffer"
    if tuple(xsave.shape[1:]) != (CONV_ROWS, c):
        return f"xsave is {tuple(xsave.shape)}, not [max_batch, {CONV_ROWS}, {c}]"
    return ""


def mid_mm_conv_bf16(
    x: torch.Tensor,
    w: torch.Tensor,
    plan: Plan,
    conv_w: torch.Tensor,
    conv_state: torch.Tensor,
    slots: torch.Tensor,
    xrows: torch.Tensor,
    xsave: torch.Tensor,
    seqlen: int,
    *,
    mpad: int | None = None,
    pad_slot_id: int = -1,
    pdl: bool = True,
    compile_only: bool = False,
    fast: bool | None = None,
    bal: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The bf16 input projection of a GDN verify step with the lean conv as its epilogue.

    `x [M, K]` bf16 contiguous (16-byte aligned) and `w [N, K]` bf16 contiguous (the
    checkpoint's weight), `plan` a KS = 1 plan, `mpad` the MMA N (None: the op's 32 / 64 / 128 /
    256). `conv_w [C, 4]` bf16 contiguous, `conv_state` one layer's `[slots, C, 3]` pool view,
    `slots` / `xrows` int32 `[>= M / seqlen]` (the pool slot and the `xsave` row of each
    request), `xsave` that layer's `[max_batch, seqlen, C]` buffer: `gdn_conv_lean`'s operands.

    Returns `(conv_out [M, C], out [M, N])`, both fresh bf16: `conv_out` is `gdn_conv_lean`'s
    output over `mid_mm_raw(...)[:, :C]` and `xsave[xrows[b], t]` holds those raw rows;
    `out[:, C:]` is `mid_mm_raw`'s; `out[:, :C]` is NOT written. Rows of a request on
    `pad_slot_id` are written in neither `conv_out` nor `xsave`. The pool is not written. The
    kernel waits (`griddepcontrol.wait`) before it reads `x` or any conv operand.
    `compile_only`: compile the kernel and launch nothing (placeholder operands allowed)."""
    m, k = x.shape
    n = w.shape[0]
    c = conv_w.shape[0]
    if mpad is None:
        mpad = mma_rows(m)
    if fast is None:
        fast = CONV_EPI_FAST
    if bal is None:
        bal = CONV_EPI_BAL
    fn = _compiled_mm_conv(n, k, plan, mpad, bool(pdl and _env_pdl()), c, seqlen, pad_slot_id, bool(fast),
                           bool(fast and bal), cap=_ring(n, k, plan, mpad, False, (RING107_CAP, RING107_ROWS)))
    if compile_only:
        return None
    assert x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and w.shape[1] == k
    assert x.is_contiguous() and w.is_contiguous() and x.data_ptr() % 16 == 0
    assert seqlen == CONV_ROWS and m % seqlen == 0 and 1 <= m <= MAX_ROWS and n % 16 == 0
    assert slots.dtype == torch.int32 and xrows.dtype == torch.int32
    assert slots.is_contiguous() and xrows.is_contiguous()
    assert min(slots.shape[0], xrows.shape[0]) >= m // seqlen
    why = conv_ready(conv_w, conv_state, xsave)
    assert not why, why
    assert m <= mpad and c % BM == 0 and c <= n
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    o = torch.empty((m, c), dtype=torch.bfloat16, device=x.device)
    dummy = out.data_ptr()
    fn(
        m,
        x.data_ptr(),
        w.data_ptr(),
        out,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        o.data_ptr(),
        xsave.data_ptr(),
        conv_w.data_ptr(),
        conv_state.data_ptr(),
        conv_state.stride(0),
        slots.data_ptr(),
        xrows.data_ptr(),
    )
    return o, out


# ------------------------------------------------------------------------------------------
# plans, weights, entry
# ------------------------------------------------------------------------------------------


@dataclass
class MidWeight:
    """A projection weight as `mid_rows_mm` reads it: `w` `[N, K]` contiguous, e4m3 codes with
    `scale` (fp32 `[1]`, or `[N]` one a weight row) or bf16 with `scale` None."""

    w: torch.Tensor
    scale: torch.Tensor | None = None

    @property
    def n(self) -> int:
        return self.w.shape[0]

    @property
    def k(self) -> int:
        return self.w.shape[1]

    @property
    def fp8(self) -> bool:
        return self.w.dtype == torch.float8_e4m3fn


#: Measured plans (GB300, 152 SMs, CUDA-graph chain with PDL over HBM-cold weights; the
#: campaign's bench/gemm_mid) of the qwen3.8-flash-next-nvfp4 tp1 projections, by MMA rows:
#: (N, K, fp8) -> ((largest rows, Plan), ...). The ring depth is clamped to what fits.
_TABLE: dict[tuple[int, int, bool], tuple[tuple[int, Plan], ...]] = {
    # GDN in_proj (q|k|v|z|a|b)
    (16480, 2560, True): ((256, Plan(1, 4, 8, 2)),),
    # attention in-proj (q|gate|k|v|index)
    (14080, 2560, True): ((256, Plan(1, 4, 5, 2)),),
    # GDN out / attention o
    (2560, 6144, True): ((256, Plan(6, 4, 6, 2)),),
    # shared expert gate|up, down; the router (bf16)
    (1280, 2560, False): ((256, Plan(10, 4, 4, 0)),),
    (2560, 640, False): ((256, Plan(5, 4, 2, 0)),),
    (512, 2560, False): ((256, Plan(10, 4, 4, 0)),),
    # vocab head (per-row e4m3 weight)
    (248320, 2560, True): ((64, Plan(1, 4, 4, 0)), (256, Plan(1, 4, 6, 2))),
}


def default_plan(n: int, k: int, m: int, fp8: bool) -> Plan:
    """The table's plan for (N, K, operand mode) at `m` rows, else a heuristic: split over K
    until about one CTA an SM, as deep a ring as fits."""
    for bound, plan in _TABLE.get((n, k, fp8), ()):
        if m <= bound:
            return plan
    kpb = 4
    kt = k // ((32 if fp8 else 16) * kpb)
    tiles = -(-n // BM)
    ks = 1
    for d in range(1, 17):
        if kt % d == 0 and tiles * d <= 152:
            ks = d
    stage = (BM + mma_rows(m)) * 128
    return Plan(ks, kpb, max(2, min(10, (200 << 10) // stage)))


def mid_rows_mm(x: torch.Tensor, mw: MidWeight, plan: Plan | None = None, pdl: bool = True):
    """`x [M, K]` bf16 (unit column stride, 16-byte aligned rows) @ `mw`^T -> fresh bf16
    `[M, N]`, M = 1 .. MAX_ROWS. An e4m3 weight quantizes `x` per row first
    (`fp8_row_quant`)."""
    m = x.shape[0]
    if plan is None:
        plan = default_plan(mw.n, mw.k, m, mw.fp8)
    if mw.fp8:
        q, sx = fp8_row_quant(x, pdl)
        return mid_mm_raw(q, mw.w, plan, sx, mw.scale, pdl)
    if not x.is_contiguous():
        x = x.contiguous()
    return mid_mm_raw(x, mw.w, plan, None, None, pdl)


def precompile(mw: MidWeight, lo: int = 1, hi: int = MAX_ROWS, pdl: bool = True) -> int:
    """Compile every (plan, MMA rows) `mid_rows_mm` reaches over `lo`..`hi` rows of this
    weight's geometry now rather than at a first serving call; returns how many."""
    pdl = bool(pdl and _env_pdl())
    w_mode = 0 if mw.scale is None else (1 if mw.scale.numel() == 1 else 2)
    keys = {(default_plan(mw.n, mw.k, m, mw.fp8), mma_rows(m)) for m in range(lo, hi + 1)}
    for plan, mpad in sorted(keys, key=str):
        _compiled_mm(mw.n, mw.k, plan, mpad, mw.fp8, w_mode, pdl, cap=_ring(mw.n, mw.k, plan, mpad, mw.fp8, (RING107_CAP, RING107_ROWS)))
    if mw.fp8:
        _compiled_quant(mw.k, pdl)
    return len(keys)


# ------------------------------------------------------------------------------------------
# op wrappers
# ------------------------------------------------------------------------------------------


def _mm_cell(why: str, n: int, k: int, m: int, mode: str) -> Cell:
    """`mode`: "tensor" (e4m3, one weight scale), "row" (e4m3, one scale a weight row), or
    "bf16"."""
    return Cell(why=why, spec=dict(n=n, k=k, m=m, mode=mode))


class MidRowsMm(OpWrapper):
    """`mid_rows_mm(x, mw)`: `y[M, N] = x[M, K] @ W^T` in bf16 for 1..MAX_ROWS rows on tcgen05.
    With an e4m3 weight (`MidWeight(codes [N, K], scale)`, one fp32 scale or one a weight row)
    the activation is quantized to e4m3 with one scale a row (`fp8_row_quant`, its own launch)
    and the product is `(q(x) * scale_x[m]) @ (codes * scale_w)^T`; with a bf16 weight it is
    the plain product. fp32 accumulation (tensor memory; split-K partials summed in rank
    order), the scales applied in fp32, one bf16 rounding.

    Lossy (e4m3 operands) against the bf16 projection in the FP8 mode: ~3% relative error per
    output on random operands; a row's activation rounding depends only on its own maximum.

    Fusion boundary: activation quantization + GEMM (two launches) / the GEMM (one)."""

    ARCHS = SERVED_ARCHS

    CELLS: tuple[Cell, ...] = (
        _mm_cell("GDN in_proj, STP con32 (32 rows), e4m3", 16480, 2560, 32, "tensor"),
        _mm_cell(
            "attention in-proj, MTP3 con32 verify (128 rows), e4m3", 14080, 2560, 128, "tensor"
        ),
        _mm_cell("GDN in_proj, 256 rows (MMA N 256), e4m3", 16480, 2560, 256, "tensor"),
        _mm_cell("GDN out / attention o, 17 rows, split-K, e4m3", 2560, 6144, 17, "tensor"),
        _mm_cell(
            "GDN out / attention o, 200 rows, split-K, mailbox over the ring, e4m3",
            2560,
            6144,
            200,
            "tensor",
        ),
        _mm_cell("router, 128 rows, bf16", 512, 2560, 128, "bf16"),
        _mm_cell("shared expert gate|up, 64 rows, bf16", 1280, 2560, 64, "bf16"),
        _mm_cell("shared expert down, 256 rows, bf16", 2560, 640, 256, "bf16"),
        _mm_cell("vocab head, per-row e4m3 weight, 32 rows", 248320, 2560, 32, "row"),
    )

    note = """
    Tier 6 (CuTe DSL written for this target): at 17-256 decode rows cuBLAS(Lt) reaches
    ~0.4-0.6 of HBM bandwidth on these weights, and the per-tensor FP8 entry adds two
    quantization launches.
    Metadata consumed: none. Call sites: the decode target's dense projections in their
    `_MID_MM_ROWS` row ranges (`_dense_mm`), the router and shared expert, the FP8 vocab
    heads above `fp8_gemv`'s rows.
    Preconditions: `x` bf16 `[M, K]`, 1 <= M <= 256, unit column stride; the FP8 mode reads
    any row stride that is a multiple of 8 elements (16-byte aligned rows), the bf16 mode a
    contiguous `x` (others are copied). `mw.w` `[N, K]` contiguous, N a multiple of 16, K a
    multiple of 128 (e4m3) / 64 (bf16) times the plan's K split.
    Launch: grid (KS, ceil(N / 128)), cluster (KS, 1, 1) when KS > 1, 10 warps (8 epilogue,
    MMA, TMA), shared memory up to ~110 KB at 32 rows so two CTAs fit an SM.
    Programmatic dependent launch (TRTLLM_ENABLE_PDL=0 turns it off): the weight stages that
    fit the ring stream before `griddepcontrol.wait`, the activation after it; dependents are
    released at kernel start (the quantization launch releases the GEMM at its start).
    Graph-capturable (current stream, no host sync). Deterministic. Compiled per (N, K, plan,
    MMA rows (32 / 64 / 128 / 256), mode); `precompile` compiles every variant a weight's
    dispatch range reaches.
    """

    def __call__(self, x: torch.Tensor, mw: MidWeight) -> torch.Tensor:
        return mid_rows_mm(x, mw)

    def reference(self, x: torch.Tensor, mw: MidWeight) -> torch.Tensor:
        """fp32 `[M, N]`: the activation quantized as the op does (FP8 mode), both operands
        dequantized, a true fp32 matmul."""
        if mw.fp8:
            q, s = fp8_row_quant(x)
            xd = q.float() * s[:, None]
            wd = mw.w.float() * (mw.scale[:, None] if mw.scale.numel() > 1 else mw.scale)
        else:
            xd, wd = x.float(), mw.w.float()
        with true_fp32_matmul():
            return xd @ wd.t()

    def is_valid(self, x: torch.Tensor, mw: MidWeight) -> None:
        m, k = x.shape
        assert x.dtype == torch.bfloat16 and x.stride(1) == 1, "bf16 x with unit column stride"
        assert 1 <= m <= MAX_ROWS, f"{m} rows: 1..{MAX_ROWS}"
        assert mw.w.is_contiguous() and mw.k == k and mw.n % 16 == 0
        if mw.fp8:
            assert mw.scale is not None and mw.scale.dtype == torch.float32
            assert mw.scale.numel() in (1, mw.n), "one weight scale, or one a weight row"
            assert x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0, "16-byte aligned rows"
            assert k % 256 == 0, "K a multiple of 256 (the quantization's row vectors)"
        else:
            assert mw.w.dtype == torch.bfloat16 and mw.scale is None


class Fp8RowQuant(OpWrapper):
    """`fp8_row_quant(x)`: `(q [M, K] e4m3, scale [M] fp32)` with `scale = max(max |x[m]|,
    AMAX_FLOOR) / 448` and `q = e4m3_satfinite(x * (448 / max))` -- bitwise torch's cast of
    `x * (448 / max)`. One warp a row, one launch; releases its dependents at its start."""

    ARCHS = SERVED_ARCHS

    CELLS: tuple[Cell, ...] = (
        Cell(why="in-projection input, 37 rows", spec=dict(m=37, k=2560)),
        Cell(
            why="output-projection input, 256 rows, row stride K + 64",
            spec=dict(m=256, k=6144, pad=64),
        ),
        Cell(why="one row", spec=dict(m=1, k=2560)),
    )

    note = """
    Call site: `mid_rows_mm`'s FP8 mode. Preconditions: `x` bf16 `[M, K]`, unit column
    stride, row stride a multiple of 8 elements, 16-byte aligned, K a multiple of 256.
    """

    def __call__(self, x: torch.Tensor):
        return fp8_row_quant(x)

    def reference(self, x: torch.Tensor):
        """Both quotients correctly rounded (float64, rounded once), as the kernel's
        `div.rn.f32`."""
        amax = x.float().abs().amax(1).clamp_min(AMAX_FLOOR).double()
        inv = (E4M3_MAX / amax).float()
        return (x.float() * inv[:, None]).to(torch.float8_e4m3fn), (amax / E4M3_MAX).float()


mid_rows_mm_op = MidRowsMm()
fp8_row_quant_op = Fp8RowQuant()
