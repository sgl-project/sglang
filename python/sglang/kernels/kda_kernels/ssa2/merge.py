# SPDX-License-Identifier: Apache-2.0
"""Merge selected, compensated and context partitions with the attention sink."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _merge(
    Y,
    YS,
    Ls,
    Ym,
    Lm,
    Ctx,
    Lc,
    Sinks,
    Pos,
    N,
    Heads: tl.constexpr,
    DestStride: tl.constexpr,
    SS0,
    SS1,
    LS0,
    LS1,
    CS0,
    CS1,
    LC0,
    LC1,
    Wide: tl.constexpr,
    R: tl.constexpr,
):
    # One inverse permutation and one global write. The sink has zero value.
    idx = tl.program_id(0) * R + tl.arange(0, R)
    h = tl.program_id(1)
    if Wide:
        idx = idx.to(tl.int64)
    valid = idx < N
    dst = tl.load(Pos + h * N + idx, valid, 0)
    if Wide:
        dst = dst.to(tl.int64)
    a = tl.load(Ls + h * LS0 + idx * LS1, valid, 0.0).to(tl.float32)
    b = tl.load(Lm + h * N + idx, valid, 0.0).to(tl.float32)
    c = tl.load(Lc + h * LC0 + idx * LC1, valid, 0.0).to(tl.float32)
    c = tl.where(c == float("inf"), -float("inf"), c)
    d = tl.load(Sinks + h).to(tl.float32)
    top = tl.maximum(tl.maximum(a, b), tl.maximum(c, d))
    u = tl.exp(a - top)
    v = tl.exp(b - top)
    w = tl.exp(c - top)
    z = 1.0 / (u + v + w + tl.exp(d - top))
    j = tl.arange(0, 128)[None, :]
    s = tl.load(YS + (idx * SS0 + h * SS1)[:, None] + j, valid[:, None], 0.0).to(
        tl.float32
    )
    m = tl.load(Ym + ((idx * Heads + h) * 128)[:, None] + j, valid[:, None], 0.0).to(
        tl.float32
    )
    x = tl.load(Ctx + (idx * CS0 + h * CS1)[:, None] + j, valid[:, None], 0.0).to(
        tl.float32
    )
    y = (s * u[:, None] + m * v[:, None] + x * w[:, None]) * z[:, None]
    tl.store(Y + (dst * DestStride + h * 128)[:, None] + j, y, valid[:, None])


def combine(out, selected, missed, context, sinks, order):
    ys, ls = selected
    ym, lm = missed
    ctx, lc = context
    n, h, _ = ys.shape
    if (
        any(x.shape != (n, h, 128) or x.stride(-1) != 1 for x in (ys, ym, ctx))
        or any(x.shape != (h, n) for x in (ls, lm, lc, order))
        or not all(x.is_contiguous() for x in (order, ym, lm))
        or out.shape[1:] != (h, 128)
        or out.stride()[1:] != (128, 1)
        or sinks.numel() != h
    ):
        raise ValueError("Expected NHD, natural-log HN LSE, and one sink per head")
    _merge[(triton.cdiv(n, 16), h)](
        out,
        ys,
        ls,
        ym,
        lm,
        ctx,
        lc,
        sinks.reshape(-1).contiguous(),
        order,
        n,
        h,
        out.stride(0),
        *ys.stride()[:2],
        *ls.stride(),
        *ctx.stride()[:2],
        *lc.stride(),
        n * max(ys.stride(0), ctx.stride(0), out.stride(0)) >= 2**31,
        16,
        num_warps=2,
    )
