# SPDX-License-Identifier: Apache-2.0
"""bf16 MFMA tile GEMM stage fed by direct-to-LDS DMA (the wide launch's dense GEMMs).

The pipeline follows aiter's FlyDSL hgemm (``gemm_a16w16_gfx950``, the kernel tgemm
picks for GLM-5.3-Flash's in_proj / o_proj at 16-128 rows): x and W tiles go
global -> LDS with ``buffer_load ... lds`` (no VGPR staging) into a ring of
``stages`` K steps, grouped by ``asyncmark``; a step is computed once its group
lands. LDS rows are BK bf16 with no padding; the 16 B piece index is XORed with
bits 3..5 of the row's piece number (aiter's Swizzle<3,3,3>), so the 16 rows of a
ds_read_b128 land on distinct banks. The DMA writes 64 lanes x 16 B contiguous
LDS per wave, so the swizzle is applied on the global side: the lane that owns
LDS piece g loads logical piece (g % P) ^ ((g >> 3) & 7) of its row.

A task is a [bm token rows x bn weight rows] tile over K columns k0 .. k0 + kt;
the 8 waves form a wm x wn grid of sub-tiles. With ks > 1 a task's partial goes
out through ``emit`` / ``lin`` as in ``kimi_k31.gfx950.stages.tile_mma``.
"""

import flydsl.expr as fx
import msgspec
from flydsl._mlir import ir
from flydsl.expr import const_expr, range_constexpr, rocdl

from sgl_amd_mono.common.ops import CM_NT, mfma_bf16, rsrc, uniform
from sgl_amd_mono.common.plan import THREADS, WAVES
from sgl_amd_mono.kimi_k31.gfx950.stages.tile_mma import _shuffle

STAGES = 4
DMA_BYTES = 16


class Gemm(msgspec.Struct, frozen=True):
    """A GEMM's tiling: bm x bn tasks on a wm x wn wave grid, ks K slices, bk-wide K
    steps in a ring of ``stages``."""

    bm: int
    bn: int
    wm: int
    wn: int
    ks: int
    bk: int
    stages: int


def lds_words(bm, bn, bk=128, stages=STAGES):
    """i32 words of LDS a task uses: the ring of x and W tiles (the shuffled
    epilogue's f32 [bm, bn + 4] tile reuses it)."""
    return max(stages * (bm + bn) * bk // 2, bm * (bn + 4))


def _phys(row, lp, pieces):
    """LDS piece of logical 16 B piece ``lp`` in ``row`` (self-inverse)."""
    return lp ^ (((row * pieces + lp) >> 3) & 7)


def _dma(tid, src, ld, lim, base, k0, rows, bk, lds, aux, rmap=None):
    """Issue one K step's [rows, bk] tile of ``src`` (rows base .., clamped to
    lim - 1) into ``lds`` (i32 words): 64 pieces a wave per round."""
    pieces = bk // 8
    tot = rows * pieces
    assert tot % 64 == 0
    lane, wave = tid % 64, tid // 64
    for i in range_constexpr((tot + THREADS - 1) // THREADS):
        live = min(WAVES, (tot - i * THREADS) // 64)
        # a wave past the tile repeats the last live wave's pieces (same data, same words)
        wv = wave if const_expr(live == WAVES) else fx.min(wave, live - 1)
        g = i * THREADS + wv * 64 + lane
        lp = (g % pieces) ^ ((g >> 3) & 7)
        row = fx.min(base + g // pieces, lim - 1)
        if const_expr(rmap is not None):
            row = rmap(row)
        voff = (fx.Int32(row) * ld + k0 + lp * 8) * 2
        dst = lds + uniform(fx.Int32(i * THREADS * 4) + wv * 256)
        rocdl.raw_ptr_buffer_load_async_lds(
            src,
            fx.to_llvm_ptr(dst),
            fx.Int32(DMA_BYTES).ir_value(),
            fx.Int32(voff).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(0).ir_value(),
            aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), aux),
        )


def _frag(lds, rows_off, row, lp, pieces):
    return fx.Vector(
        fx.ptr_load(
            lds + rows_off + row * (pieces * 4) + _phys(row, lp, pieces) * 4,
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
    )


def dma_tile(
    tid,
    x,
    ldx,
    m,
    m0,
    w,
    ldw,
    n,
    n0,
    k0,
    kt,
    bm,
    bn,
    wm,
    wn,
    ab,
    emit,
    bk=128,
    stages=STAGES,
    lin=None,
    cl=None,
    xcm=0,
    wrow=None,
    wait_x=None,
):
    """One task: K columns k0 .. k0 + kt of the [bm, bn] tile at (m0, n0) through
    the LDS ring ``ab`` (``lds_words(bm, bn, bk, stages)`` i32 words). ``emit(row,
    col, v, live)`` gets 4 output columns n0 + col .. of token row ``row``; with
    ``lin`` the tile is shuffled through the f32 LDS ``cl`` (aliasing ``ab``) into
    lane-contiguous adds. ``xcm``: x's cache policy; W loads are nontemporal.
    ``wait_x()``: x is not ready yet: the first stages - 1 W slabs go out before it
    returns (their own asyncmark groups, ahead of the x slabs': a step still waits
    for all but the last stages - 2 groups)."""
    assert wm * wn == WAVES and kt % bk == 0 and bk in (64, 128)
    lane, wave = tid % 64, tid // 64
    tm, tn = bm // wm, bn // wn
    mt, nt = tm // 16, tn // 16
    assert mt * 16 == tm and nt * 16 == tn
    wy, wx = wave // wn, wave % wn
    pieces = bk // 8
    rw = bk // 2
    xr, wr = rsrc(x), rsrc(w)
    steps = kt // bk
    xw, ww = bm * rw, bn * rw
    sw = xw + ww
    acc = [[fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(nt)] for _ in range(mt)]

    def load_w(j, s):
        _dma(tid, wr, ldw, n, n0, k0 + j * bk, bn, bk, ab + s * sw + xw, CM_NT, wrow)

    def load_x(j, s):
        _dma(tid, xr, ldx, m, m0, k0 + j * bk, bm, bk, ab + s * sw, xcm)

    def load(j, s):
        load_w(j, s)
        load_x(j, s)

    def compute(s):
        for kk in range_constexpr(bk // 32):
            a = [
                _frag(
                    ab,
                    s * sw + xw,
                    wx * tn + b * 16 + lane % 16,
                    kk * 4 + lane // 16,
                    pieces,
                )
                for b in range(nt)
            ]
            for t in range_constexpr(mt):
                xb = _frag(
                    ab,
                    s * sw,
                    wy * tm + t * 16 + lane % 16,
                    kk * 4 + lane // 16,
                    pieces,
                ).bitcast(fx.BFloat16)
                for b in range_constexpr(nt):
                    acc[t][b] = mfma_bf16(a[b].bitcast(fx.BFloat16), xb, acc[t][b])

    pre = min(stages - 1, steps)
    if const_expr(wait_x is None):
        for j in range_constexpr(pre):
            load(j, j)
            rocdl.asyncmark()
    else:
        for j in range_constexpr(pre):
            load_w(j, j)
            rocdl.asyncmark()
        wait_x()
        for j in range_constexpr(pre):
            load_x(j, j)
            rocdl.asyncmark()
    rocdl.sched_barrier(0)
    for j in range_constexpr(steps):
        ahead = j + stages - 1
        rocdl.wait_asyncmark(min(stages - 2, steps - 1 - j))
        rocdl.s_barrier()
        if const_expr(ahead < steps):
            load(ahead, ahead % stages)
            rocdl.asyncmark()
        compute(j % stages)
        rocdl.sched_barrier(0)
    if const_expr(lin is not None):
        _shuffle(tid, lane, wave, acc, cl, bm, bn, tm, tn, wy, wx, m0, lin)
        return
    for t in range_constexpr(mt):
        for b in range_constexpr(nt):
            row = m0 + wy * tm + t * 16 + lane % 16
            col = wx * tn + b * 16 + 4 * (lane // 16)
            emit(row, col, acc[t][b], None)
