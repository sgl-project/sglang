# SPDX-License-Identifier: Apache-2.0
"""KVarN page codec. Adapted from jtabet's SGLang #31967 and Huawei CSL
KVarN. K rows are channels, V rows are tokens. Both payloads use adjacent
channel codes per byte so attention can read coalesced rows.
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _rotate(X, H, Y, stride, N, NH: tl.constexpr, D: tl.constexpr, offset=0):
    i = (tl.program_id(0) - offset) * 16 + tl.arange(0, 16)
    j = tl.arange(0, D)
    x = tl.load(
        X + (i[:, None] // NH) * stride + (i[:, None] % NH) * D + j[None, :],
        i[:, None] < N,
        0.0,
    )
    # A full 256 x 256 half-precision matrix exceeds SM86 shared memory.
    # Partition output columns, preserving the full dot product per element.
    if D == 256:
        col = tl.program_id(1) * 128 + tl.arange(0, 128)
    else:
        col = j
    h = tl.load(H + j[:, None] * D + col[None, :])
    tl.store(
        Y + i[:, None] * D + col[None, :], tl.dot(x.to(tl.float16), h), i[:, None] < N
    )


@triton.jit
def _rotate_qkv(
    Q,
    K,
    V,
    Rotation,
    QOut,
    KOut,
    VOut,
    stride_q,
    stride_k,
    stride_v,
    n,
    NQ: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
):
    # Give each projection a disjoint range of CTAs in the same launch.
    # Slices from a fused projection can have different token strides.
    pid = tl.program_id(0)
    q_blocks = tl.cdiv(n * NQ, 16)
    v_start = q_blocks + tl.cdiv(n * H, 16)
    if pid < q_blocks:
        _rotate(Q, Rotation, QOut, stride_q, n * NQ, NQ, D)
    elif pid < v_start:
        _rotate(K, Rotation, KOut, stride_k, n * H, H, D, q_blocks)
    else:
        _rotate(V, Rotation, VOut, stride_v, n * H, H, D, v_start)


@triton.jit
def _std(x, axis: tl.constexpr, n: tl.constexpr):
    mean = tl.sum(x, axis) / n
    return tl.sqrt(tl.maximum((tl.sum(x * x, axis) - n * mean * mean) / (n - 1), 0.0))


@triton.jit
def _spread(s):
    return tl.max(s, 0) / tl.maximum(tl.min(s, 0), 1e-8)


@triton.jit
def _balance(tile, R: tl.constexpr, C: tl.constexpr):
    # Log-domain Sinkhorn, retaining the best iterate including identity.
    lc = tl.full((C,), 0.0, tl.float32)
    lr = tl.full((R,), 0.0, tl.float32)
    col = tl.exp(lc)
    row = tl.exp(lr)
    cur = tile
    best = _spread(_std(cur, 0, R)) + _spread(_std(cur, 1, C))
    bc = col
    br = row
    for _ in range(8):
        lc = tl.clamp(lc + tl.log(tl.clamp(_std(cur, 0, R), 1e-3, 1e3)), -0.3, 10.0)
        col = tl.exp(lc)
        cur = tile / col[None, :] / row[:, None]
        lr = tl.clamp(lr + tl.log(tl.clamp(_std(cur, 1, C), 1e-3, 1e3)), -0.3, 10.0)
        row = tl.exp(lr)
        cur = tile / col[None, :] / row[:, None]
        imb = _spread(_std(cur, 0, R)) + _spread(_std(cur, 1, C))
        bc = tl.where(imb <= best, col, bc)
        br = tl.where(imb <= best, row, br)
        best = tl.minimum(imb, best)
    return tile / bc[None, :] / br[:, None], bc, br


@triton.jit
def _encode(
    x,
    Payload,
    Meta,
    tile_id,
    G: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
):
    R: tl.constexpr = D if K else G
    C: tl.constexpr = G if K else D
    P: tl.constexpr = 8 // B
    if K:
        x = tl.trans(x)
    y, col, row = _balance(x, R, C)
    zero = tl.min(y, 1)
    step = tl.maximum((tl.max(y, 1) - zero) / ((1 << B) - 1), 1e-10)
    q = tl.clamp(
        libdevice.rint((y - zero[:, None]) / step[:, None]), 0, (1 << B) - 1
    ).to(tl.int32)
    m = Meta + tile_id * (2 * R + C)
    tl.store(m + tl.arange(0, R), row * step)
    tl.store(m + R + tl.arange(0, R), row * zero)
    tl.store(m + 2 * R + tl.arange(0, C), col)
    if K:
        q = tl.trans(q)
    packed = tl.sum(
        tl.reshape(q, (G, D // P, P)) << (tl.arange(0, P)[None, None, :] * B), 2
    )
    tl.store(
        Payload
        + tile_id * (G * D // P)
        + tl.arange(0, G)[:, None] * (D // P)
        + tl.arange(0, D // P)[None, :],
        packed,
    )


@triton.jit
def _read(
    Payload,
    Meta,
    tile_id,
    G: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    offset=0,
    TILE: tl.constexpr = 0,
):
    R: tl.constexpr = D if K else G
    C: tl.constexpr = G if K else D
    P: tl.constexpr = 8 // B
    t = offset + tl.arange(0, TILE if TILE else G)
    d = tl.arange(0, D)
    packed = tl.load(
        Payload + tile_id * (G * D // P) + t[:, None] * (D // P) + d[None, :] // P
    )
    q = (packed.to(tl.int32) >> ((d[None, :] % P) * B)) & ((1 << B) - 1)
    m = Meta + tile_id * (2 * R + C)
    rows = d if K else t
    cols = t if K else d
    step = tl.load(m + rows).to(tl.float32)
    zero = tl.load(m + R + rows).to(tl.float32)
    col = tl.load(m + 2 * R + cols).to(tl.float32)
    if K:
        return (q * step[None, :] + zero[None, :]) * col[:, None]
    else:
        return (q * step[:, None] + zero[:, None]) * col[None, :]


@triton.jit
def _lengths(Seq, Starts, Ext, b, DECODE: tl.constexpr):
    end = tl.load(Seq + b)
    if DECODE:
        return end, end - 1, b
    else:
        return end, end - tl.load(Ext + b), tl.load(Starts + b)


@triton.jit
def _flush(
    X,
    Req,
    Seq,
    Starts,
    Ext,
    Loc,
    Tail,
    Sink,
    Directory,
    Payload,
    Meta,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    DECODE: tl.constexpr,
    Counts=None,
    PAIR: tl.constexpr = False,
):
    b = tl.program_id(0)
    lane = tl.program_id(1)
    if PAIR:
        lane = lane // 2
    h = lane
    end, prefix, start = _lengths(Seq, Starts, Ext, b, DECODE)
    first = (prefix // G + tl.program_id(2)) * G
    if first + G > end:
        return
    req = tl.load(Req + b)
    last = start + first + G - 1 - prefix
    page = tl.load(Loc + last) // G
    if page == 0:
        return
    t = tl.arange(0, G)
    d = tl.arange(0, D)
    i = first + t - prefix
    x = tl.load(
        X + ((start + i[:, None]) * H + h) * D + d[None, :], i[:, None] >= 0, 0.0
    )
    old = tl.load(
        Tail + ((req * H + h) * G + t[:, None]) * D + d[None, :], i[:, None] < 0, 0.0
    )
    tile = tl.where(i[:, None] < 0, old, x)
    tid = page.to(tl.int64) * H + h
    if first == 0:
        slot = tl.load(Directory + S + req) - 1
        if slot >= 0:
            dst = (slot.to(tl.int64) * H + h) * G
            tl.store(Sink + (dst + t[:, None]) * D + d[None, :], tile)
    # Keep a packed fallback so reclaiming a retired sink never requires
    # a host synchronization or rewriting a page held in the radix cache.
    _encode(tile.to(tl.float32), Payload, Meta, tid, G, D, K, B)
    if K and Counts is not None:  # noqa: SIM102 - compile out the optional pointer before testing the lane
        if h == 0:
            tl.atomic_add(Counts + (1 if DECODE else 0), 1)


@triton.jit
def _flush_square(
    Xk,
    Xv,
    Req,
    Seq,
    Starts,
    Ext,
    Loc,
    KP,
    KM,
    KS,
    KT,
    VP,
    VM,
    VS,
    VT,
    Directory,
    H: tl.constexpr,
    G: tl.constexpr,
    S: tl.constexpr,
    VB: tl.constexpr,
    DECODE: tl.constexpr,
    Counts,
):
    # Adapt PR #31967's square K/V batching. Adjacent programs own separate
    # tiles and write directly to their respective payload and scale arrays.
    if tl.program_id(1) % 2 == 0:
        _flush(
            Xk,
            Req,
            Seq,
            Starts,
            Ext,
            Loc,
            KT,
            KS,
            Directory,
            KP,
            KM,
            H,
            G,
            G,
            S,
            True,
            4,
            DECODE,
            Counts,
            True,
        )
    else:
        _flush(
            Xv,
            Req,
            Seq,
            Starts,
            Ext,
            Loc,
            VT,
            VS,
            Directory,
            VP,
            VM,
            H,
            G,
            G,
            S,
            False,
            VB,
            DECODE,
            None,
            True,
        )


@triton.jit
def _append_kv(
    Xk,
    Xv,
    Req,
    Seq,
    Starts,
    Ext,
    Loc,
    KT,
    VT,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    DECODE: tl.constexpr,
):
    # Adapt jtabet's joint scatter (SGLang #31967) to private request rows.
    # Both completed-page readers must finish before either tail is replaced.
    b = tl.program_id(0)
    h = tl.program_id(1)
    end, prefix, start = _lengths(Seq, Starts, Ext, b, DECODE)
    if end <= prefix or tl.load(Loc + start) == 0:
        return
    req = tl.load(Req + b)
    d = tl.arange(0, D)
    src = start.to(tl.int64) * H + h
    dst = (req.to(tl.int64) * H + h) * G
    if DECODE:
        i = src * D + d
        j = (dst + prefix % G) * D + d
        tl.store(KT + j, tl.load(Xk + i))
        tl.store(VT + j, tl.load(Xv + i))
    else:
        t = tl.arange(0, G)
        offset = end - end % G + t - prefix
        mask = ((t < end % G) & (offset >= 0))[:, None]
        i = (src + offset[:, None] * H) * D + d[None, :]
        j = (dst + t[:, None]) * D + d[None, :]
        tl.store(KT + j, tl.load(Xk + i, mask, 0.0), mask)
        tl.store(VT + j, tl.load(Xv + i, mask, 0.0), mask)


@triton.jit
def _bind_sinks(
    Directory,
    Table,
    Req,
    Seq,
    Starts,
    Ext,
    Loc,
    stride,
    bs,
    G: tl.constexpr,
    S: tl.constexpr,
    N: tl.constexpr,
    DECODE: tl.constexpr,
):
    # One program owns this layer's directory. Slots are 1-based, 0 means
    # the first page is partial or only its compressed copy remains.
    j = tl.arange(0, N)
    ids = tl.load(Req + j, j < bs, 0)
    ends = tl.load(Seq + j, j < bs, 0)
    starts = j if DECODE else tl.load(Starts + j, j < bs, 0)
    lengths = tl.full((N,), 1, tl.int32) if DECODE else tl.load(Ext + j, j < bs, 0)
    valid = (
        (j < bs)
        & (ends >= G)
        & (tl.load(Loc + starts, (j < bs) & (lengths > 0), 0) != 0)
    )
    pages = tl.load(Table + ids * stride, valid, 0) // G
    prior = tl.load(Directory + S + ids, valid, 0)
    prev_page = tl.load(Directory + prior - 1, prior > 0, 0)
    # Normal decode is a vectorized check. No host reads during replay.
    if tl.max((valid & (pages != prev_page)).to(tl.int32), 0) == 0:
        return
    tags = tl.load(Directory + j, j < S, 0)
    pins = tl.load(Directory + S + j, j < S // 2, 0)
    used = tl.histogram(tl.where(pins > 0, pins - 1, N - 1), N) > 0
    # Protect existing prefix hits before allocating any fresh first pages.
    # Old pins are released on request ID reuse. Even with stale pins,
    # at most R old and R incoming requests need slots in this step.
    for b in range(bs):
        end, prefix, start = _lengths(Seq, Starts, Ext, b, DECODE)
        if end >= G and tl.load(Loc + start, end > prefix, 0) != 0:
            req = tl.load(Req + b)
            page = tl.load(Table + req * stride) // G
            match = (tags == page) & (page != 0)
            used = used | match
            slot = tl.max(tl.where(match, j + 1, 0), 0)
            tl.store(Directory + S + req, slot)
    for b in range(bs):
        end, prefix, start = _lengths(Seq, Starts, Ext, b, DECODE)
        if prefix < G and end >= G and tl.load(Loc + start, end > prefix, 0) != 0:
            req = tl.load(Req + b)
            page = tl.load(Table + req * stride) // G
            if tl.max((tags == page).to(tl.int32), 0) == 0:
                rank = tl.where(tags == 0, j, j + S)
                choice = tl.min(tl.where((j < S) & ~used, rank, 2 * S), 0) % S
                tags = tl.where(j == choice, page.to(tl.int32), tags)
                used = used | (j == choice)
                tl.store(Directory + S + req, choice + 1)
    tl.store(Directory + j, tags, j < S)
