# SPDX-License-Identifier: Apache-2.0
"""Causal KVarN attention with in-register dequantization and split decode."""

import triton
import triton.language as tl

from .quant import _lengths, _read


@triton.jit
def _page(
    X,
    Packed,
    Meta,
    Sink,
    Tail,
    Directory,
    Table,
    req,
    h,
    first,
    prefix,
    start,
    end,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    offset,
    TILE: tl.constexpr,
):
    t = offset + tl.arange(0, TILE)
    d = tl.arange(0, D)
    if first + G <= prefix:
        tid = (tl.load(Table + first) // G).to(tl.int64) * H + h
        slot = tl.load(Directory + S + req) - 1
        if first == 0 and slot >= 0:
            src = (slot.to(tl.int64) * H + h) * G
            tile = tl.load(Sink + (src + t[:, None]) * D + d[None, :])
        else:
            tile = _read(Packed, Meta, tid, G, D, K, B, offset, TILE).to(
                X.dtype.element_ty
            )
    else:
        # The current chunk stays unquantized. A page can straddle its start.
        pos = first + t
        tile = tl.load(
            X + ((start + pos[:, None] - prefix) * H + h) * D + d[None, :],
            (pos[:, None] >= prefix) & (pos[:, None] < end),
            0.0,
        )
        old = tl.load(
            Tail + ((req * H + h) * G + t[:, None]) * D + d[None, :],
            pos[:, None] < prefix,
            0.0,
        )
        tile = tl.where(pos[:, None] < prefix, old, tile)
    return tile


@triton.jit
def _attention(
    Q,
    K,
    V,
    KP,
    KM,
    KS,
    KT,
    VP,
    VM,
    VS,
    VT,
    Directory,
    Table,
    Req,
    Seq,
    Starts,
    Ext,
    Out,
    Partial,
    stride,
    scale,
    NQ: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    VB: tl.constexpr,
    M: tl.constexpr,
    SPLITS: tl.constexpr,
    DECODE: tl.constexpr,
    VERIFY: tl.constexpr = 0,
    STEP: tl.constexpr = -1,
):
    b = tl.program_id(0)
    head = tl.program_id(1)
    idx = tl.program_id(2)
    req = tl.load(Req + b)
    if VERIFY:
        # Each query sees the committed prefix and only its causal chain.
        # The draft runner appends one projected row per step.
        prefix = tl.load(Seq + b)
        start = b * VERIFY
        end = prefix + (STEP + 1 if STEP >= 0 else idx + 1)
    else:
        end, prefix, start = _lengths(Seq, Starts, Ext, b, DECODE)
    r = tl.arange(0, M)
    d = tl.arange(0, D)
    # Bound shared memory for wide heads. Only attention is tiled:
    # page eligibility, metadata and first-page protection use the full group.
    TILE: tl.constexpr = 64 if G == 128 and D == 256 else G
    t = tl.arange(0, TILE)
    ratio: tl.constexpr = NQ // H
    if DECODE or VERIFY:
        h = head
        valid = r < ratio
        query = start + idx if VERIFY and STEP < 0 else b
        row = query * NQ + head * ratio + r
        limit = end
        causal = end - 1 + tl.full((M,), 0, tl.int32)
    else:
        h = head // ratio
        if prefix + idx * M >= end:
            return
        causal = prefix + idx * M + r
        valid = causal < end
        row = (start + idx * M + r) * NQ + head
        limit = tl.minimum(end, prefix + (idx + 1) * M)
    q = tl.load(Q + row[:, None] * D + d[None, :], valid[:, None], 0.0)
    acc = tl.full((M, D), 0.0, tl.float32)
    maximum = tl.full((M,), -float("inf"), tl.float32)
    den = tl.full((M,), 0.0, tl.float32)
    base = Table + req * stride
    lo = idx if DECODE and not VERIFY else 0
    for i in range(lo, tl.cdiv(limit, TILE), SPLITS):
        first = (i * TILE // G) * G
        offset = i * TILE - first
        k = _page(
            K,
            KP,
            KM,
            KS,
            KT,
            Directory,
            base,
            req,
            h,
            first,
            prefix,
            start,
            end,
            H,
            G,
            D,
            S,
            True,
            4,
            offset,
            TILE,
        )
        v = _page(
            V,
            VP,
            VM,
            VS,
            VT,
            Directory,
            base,
            req,
            h,
            first,
            prefix,
            start,
            end,
            H,
            G,
            D,
            S,
            False,
            VB,
            offset,
            TILE,
        )
        score = tl.dot(q, tl.trans(k)) * scale
        score = tl.where(i * TILE + t[None, :] <= causal[:, None], score, -float("inf"))
        new = tl.maximum(maximum, tl.max(score, 1))
        p = tl.exp(score - new[:, None])
        alpha = tl.exp(maximum - new)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        den = den * alpha + tl.sum(p, 1)
        maximum = new
    if SPLITS == 1:
        tl.store(
            Out + row[:, None] * D + d[None, :], acc / den[:, None], valid[:, None]
        )
    else:
        dst = Partial + (row * SPLITS + idx) * (D + 2)
        tl.store(dst[:, None] + d[None, :], acc, valid[:, None])
        tl.store(dst + D, maximum, valid)
        tl.store(dst + D + 1, den, valid)


@triton.jit
def _reduce(Partial, Out, D: tl.constexpr, SPLITS: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, D)
    src = Partial + (row * SPLITS + tl.arange(0, SPLITS)) * (D + 2)
    mx = tl.load(src + D)
    weight = tl.exp(mx - tl.max(mx, 0))
    den = tl.sum(weight * tl.load(src + D + 1), 0)
    acc = tl.sum(weight[:, None] * tl.load(src[:, None] + d[None, :]), 0)
    tl.store(Out + row * D + d, acc / den)
