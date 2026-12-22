# SPDX-License-Identifier: Apache-2.0
"""The wide launch's router and expert routing (GLM-5.3-Flash, 288 routed experts and
the fused shared expert).

    router  split-K tiles of logits = x_f @ W_r^T, each K slice's f32 partials stored
            to its own [rows, N_EXPERTS] plane (no atomics: every rank must route alike)
    route   a row: the slices summed in a fixed order, sigmoid scores, top-8 of score +
            the f32 bias rounded to bf16 (AITER's tie order), weights score / sum *
            ROUTE_SCALE; slot TOP_K is the shared expert

The logits stay f32 (SGLang's split-K decode router above 16 rows; the narrow kernel's
small-M router rounds them to bf16).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import CM_DEV, hw_exp, hw_rcp, rsrc
from sgl_amd_mono.common.plan import WAVES
from sgl_amd_mono.glm53_flash.gfx950.config import (
    MOE_SLOTS,
    N_EXPERTS,
    ROUTER_CANDIDATES,
    SHARED_EXPERT,
    TOP_K,
)
from sgl_amd_mono.glm53_flash.gfx950.kernel import top8
from sgl_amd_mono.glm53_flash.gfx950.wide.tile_dma import Gemm

# router [rows, 4096] x [288, 4096]^T: 64-column tiles (the last half empty), 16 K slices
RGATE = {
    32: Gemm(32, 64, 2, 4, 16, 64, 4),
    64: Gemm(64, 64, 2, 4, 16, 64, 4),
    128: Gemm(128, 64, 4, 2, 16, 64, 4),
    192: Gemm(96, 64, 2, 4, 16, 64, 4),
}
CAND = ROUTER_CANDIDATES
RED_WORDS = WAVES * CAND * 64


def rgate_cfg(rows):
    return RGATE[min(w for w in RGATE if w >= rows)]


def n_tiles(g):
    return -(-N_EXPERTS // g.bn)


def part_emit(parts, rows, sk, n0):
    """``emit`` storing K slice ``sk``'s f32 partials (device-coherent) to its plane."""
    plane = rows * N_EXPERTS
    r_o = rsrc(parts, (sk + 1) * plane * 4)

    def emit(row, col, v, live):
        ok = (row < rows) & (n0 + col < N_EXPERTS)
        bo.buffer_store(
            v,
            r_o,
            sk * plane + row * N_EXPERTS + n0 + col,
            mask=ok,
            cache_modifier=CM_DEV,
        )

    return emit


@flyc.jit
def route_row(tid, t, rows, ks, parts, bias, ids_out, w_out, logits, red):
    """Row ``t`` (its partials complete): wave w sums K slices w, w + WAVES, .. of its
    lanes' candidates, wave 0 the waves in order (stored to ``logits`` [rows,
    N_EXPERTS] f32, for SGLang's own top-k), then the top-8."""
    lane, wave = tid % 64, tid // 64
    plane = rows * N_EXPERTS
    r_p = rsrc(parts, ks * plane * 4)
    per = ks // WAVES
    cand = [fx.min(lane + 64 * i, N_EXPERTS - 1) for i in range(CAND)]
    got = [
        [
            fx.Float32(
                bo.buffer_load(
                    r_p,
                    (wave + j * WAVES) * plane + t * N_EXPERTS + cand[i],
                    vec_width=1,
                    dtype=T.f32,
                    cache_modifier=CM_DEV,
                )
            )
            for j in range(per)
        ]
        for i in range(CAND)
    ]
    for i in range_constexpr(CAND):
        s = got[i][0]
        for j in range_constexpr(1, per):
            s = s + got[i][j]
        fx.ptr_store(s, red + ((wave * CAND + i) * 64 + lane))
    gpu.barrier()
    if wave == 0:
        r_b = rsrc(bias)
        # the f32 bias as SGLang's grouped top-k holds it: rounded to bf16
        bs = [
            fx.Float32(
                fx.Float32(bo.buffer_load(r_b, cand[i], vec_width=1, dtype=T.f32)).to(
                    fx.BFloat16
                )
            )
            for i in range(CAND)
        ]
        raws = []
        r_l = rsrc(logits, rows * N_EXPERTS * 4)
        for i in range_constexpr(CAND):
            logit = fx.ptr_load(red + i * 64 + lane)
            for w in range_constexpr(1, WAVES):
                logit = logit + fx.ptr_load(red + ((w * CAND + i) * 64 + lane))
            bo.buffer_store(
                logit,
                r_l,
                t * N_EXPERTS + lane + 64 * i,
                mask=lane + 64 * i < N_EXPERTS,
            )
            raws.append(hw_rcp(1.0 + hw_exp(-logit)))
        e, wt = top8(lane, raws, bs)
        sh = lane == TOP_K
        ok = lane < MOE_SLOTS
        # device-coherent: the launch's sort CTA reads them
        bo.buffer_store(
            sh.select(fx.Int32(SHARED_EXPERT), e),
            rsrc(ids_out, rows * MOE_SLOTS * 4),
            t * MOE_SLOTS + lane,
            mask=ok,
            cache_modifier=CM_DEV,
        )
        bo.buffer_store(
            sh.select(fx.Float32(1.0), wt),
            rsrc(w_out, rows * MOE_SLOTS * 4),
            t * MOE_SLOTS + lane,
            mask=ok,
            cache_modifier=CM_DEV,
        )
    gpu.barrier()
