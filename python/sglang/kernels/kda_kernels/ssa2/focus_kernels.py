# SPDX-License-Identifier: Apache-2.0
"""focusEven sampling, posterior fitting and per-token correction for SSA2."""

import math

import torch
import triton
import triton.language as tl

_RD = tl.constexpr(0.08838834764831845)  # 1 / sqrt(128)
_LG = tl.constexpr(0.12751743082459868)  # log2(e) / sqrt(128)
_LN2 = tl.constexpr(0.6931471805599453)


@triton.jit
def _sample(
    K, V, R, KS: tl.constexpr, VS: tl.constexpr, N: tl.constexpr, NB: tl.constexpr
):
    b, h = tl.program_id(0), tl.program_id(1)
    i = tl.arange(0, 32)
    d = tl.arange(0, 128)
    # Use the original K64 sample phases. Clamp only the last incomplete group
    # of four, even if the final parent contains a single token.
    base = b * 128 + i * 4
    t = tl.minimum(base + (2 * b + i // 16) % 4, N - 1).to(tl.int64)
    live = base < N
    LAST: tl.constexpr = (N - 128 * (NB - 1) + 3) // 4
    inv = tl.where(b == NB - 1, 1.0 / LAST, 1.0 / 32.0)
    out = ((h * NB + b) * 32 + i[:, None]) * 256 + d[None, :]
    for j in tl.static_range(2):
        if j == 0:
            x = tl.load(K + t[:, None] * KS + h * 128 + d[None, :], live[:, None], 0.0)
        else:
            x = tl.load(V + t[:, None] * VS + h * 128 + d[None, :], live[:, None], 0.0)
        f = x.to(tl.float32)
        tl.store(
            R + out + j * 128,
            tl.where(live[:, None], f - tl.sum(f, 0)[None, :] * inv, 0.0),
        )


@triton.jit
def _centers(
    K,
    V,
    KC,
    VC,
    KS: tl.constexpr,
    VS: tl.constexpr,
    N: tl.constexpr,
    NB: tl.constexpr,
    BP: tl.constexpr,
):
    b, h = tl.program_id(0), tl.program_id(1)
    i = (b * 128 + tl.arange(0, 64)).to(tl.int64)
    d = tl.arange(0, 128)
    dst = (h * BP + b) * 128 + d
    if b < NB:
        pk = K + i[:, None] * KS + h * 128 + d[None, :]
        pv = V + i[:, None] * VS + h * 128 + d[None, :]
        k = tl.load(pk, i[:, None] < N, 0.0).to(tl.float32)
        v = tl.load(pv, i[:, None] < N, 0.0).to(tl.float32)
        k += tl.load(pk + 64 * KS, i[:, None] + 64 < N, 0.0).to(tl.float32)
        v += tl.load(pv + 64 * VS, i[:, None] + 64 < N, 0.0).to(tl.float32)
        scale = tl.where(b == NB - 1, 1.0 / (N - 128 * (NB - 1)), 1.0 / 128.0)
        tl.store(KC + dst, tl.sum(k, 0) * scale)
        tl.store(VC + dst, tl.sum(v, 0) * scale)
    else:
        tl.store(KC + dst, 0.0)
        tl.store(VC + dst, 0.0)


@triton.jit
def _anchor(
    Q, A, QS: tl.constexpr, NB: tl.constexpr, BP: tl.constexpr, TAIL: tl.constexpr
):
    i = tl.program_id(0)
    length = tl.where(i == NB - 1, TAIL, 128)
    samples = tl.minimum(8, length)
    u = tl.arange(0, 8)
    t = i * 128 + (2 * u + 1) * length // (2 * samples)
    j = tl.arange(0, 1024)
    x = tl.load(
        Q + t[:, None].to(tl.int64) * QS + j[None, :],
        (i < NB) & (u[:, None] < samples),
        0.0,
    )
    tl.store(
        A + ((j // 128) * BP + i) * 128 + j % 128, tl.sum(x.to(tl.float32), 0) / samples
    )


@triton.jit
def _queries(
    Q,
    A,
    X,
    QS: tl.constexpr,
    N: tl.constexpr,
    NB: tl.constexpr,
    BP: tl.constexpr,
    TAIL: tl.constexpr,
):
    # The first 32 CTAs in each GQA group also emit the 64 logit probes.
    i, g = tl.program_id(0), tl.program_id(1)
    if i < BP:
        _anchor(Q + g * 1024, A + g * 8 * BP * 128, QS, NB, BP, TAIL)
    if i < 32:
        h = g * 8 + i // 4
        u = (i % 4) * 16 + tl.arange(0, 16)
        d = tl.arange(0, 128)
        t = ((2 * u + 1) * ((N + 63) // 64) // 128) * 64 + 16 * (u % 4)
        t = tl.minimum(t, tl.maximum(N - 9, 0)).to(tl.int64)
        idx = t[:, None] * QS + h * 128 + d[None, :]
        gap: tl.constexpr = 8 if N > 8 else N - 1
        v = tl.load(Q + idx).to(tl.float32) - tl.load(Q + idx + gap * QS).to(tl.float32)
        tl.store(X + (h * 64 + u[:, None]) * 128 + d[None, :], v * _RD)


@triton.jit
def _panels(
    KC,
    VC,
    Avg,
    Panel,
    G: tl.constexpr,
    NB: tl.constexpr,
    BP: tl.constexpr,
    NS: tl.constexpr,
    SP: tl.constexpr,
    TAIL: tl.constexpr,
):
    b, h = tl.program_id(0), tl.program_id(1)
    # Repeat the same eight grid phases in every GQA group.
    i = b * 16 + tl.arange(0, 16)
    j = (tl.minimum(i, NS - 1).to(tl.int64) * NB + (2 * (h % 8) + 1) * (NB // 16)) // NS
    d = tl.arange(0, 128)
    r = (2 * tl.arange(0, 16) + 1) * NB // 32
    wt = tl.where(r == NB - 1, TAIL * (1.0 / 128.0), 1.0)
    for part in tl.static_range(2):
        g = h // 8 + G * part
        src = (KC if part == 0 else VC) + (h // 8) * BP * 128
        x = tl.load(src + r[:, None] * 128 + d[None, :])
        center = tl.sum(x.to(tl.float32) * wt[:, None], 0) / tl.sum(wt, 0)
        if (b == 0) & (h % 8 == 0):
            tl.store(Avg + g * 128 + d, center)
        x = tl.load(src + j[:, None] * 128 + d[None, :])
        dst = (h * SP + i[:, None]) * 320 + part * 128 + d[None, :]
        tl.store(Panel + dst, x.to(tl.float32) - center[None, :])


@triton.jit
def _exclude(
    Ids,
    P,
    NB: tl.constexpr,
    BP: tl.constexpr,
    NS: tl.constexpr,
    SP: tl.constexpr,
    KEEP: tl.constexpr,
):
    # Invert j -> floor((j*NB+off)/NS). Valid IDs have at most one
    # matching slot. Mark the logits in place, avoiding an H*NB*NB mask.
    i, h = tl.program_id(0), tl.program_id(1)
    off = (2 * (h % 8) + 1) * (NB // 16)
    row = (h * NB + i).to(tl.int64)
    dst = P + (h * BP + i).to(tl.int64) * SP
    for start in tl.range(0, KEEP, 256):
        a = start + tl.arange(0, 256)
        k = tl.load(Ids + row * KEEP + a, a < KEEP, 0)
        if NB * NS < 2147483647 - NB:
            slot = (k * NS + NB - 1 - off) // NB
        else:
            slot = (k.to(tl.int64) * NS + NB - 1 - off) // NB
        hit = (a < KEEP) & (slot >= 0) & (slot < NS) & ((slot * NB + off) // NS == k)
        tl.store(dst + slot, -float("inf"), hit)


@triton.jit
def _posterior(
    P,
    Ids,
    Log,
    NB: tl.constexpr,
    BP: tl.constexpr,
    TAIL: tl.constexpr,
    KEEP: tl.constexpr,
    NS: tl.constexpr,
    SP: tl.constexpr,
    POW: tl.constexpr,
    LOG_TAIL: tl.constexpr,
):
    i, h = tl.program_id(0), tl.program_id(1)
    row = h * BP + i
    ptr = P + row.to(tl.int64) * SP
    j = tl.arange(0, POW)
    if i < NB:
        off = (2 * (h % 8) + 1) * (NB // 16)
        # Only the last slot can coincide with the partial K128.
        tail = (j == NS - 1) & (off >= NB - NS)
        raw = tl.load(ptr + j, j < NS, -float("inf")).to(tl.float32)
        used = tl.sum(tl.where(raw != -float("inf"), tl.where(tail, TAIL, 128), 0), 0)
        logits = raw * _LG + tl.where(tail, LOG_TAIL, 0.0)
        peak = tl.max(logits, 0)
        p = tl.exp2(logits - peak)
        den = tl.sum(p, 0)
        # Sorted rows can only select a short final key at their last index.
        count = (NB - KEEP - 1) * 128 + TAIL
        if KEEP > 0:
            last = tl.load(Ids + (h * NB + i).to(tl.int64) * KEEP + KEEP - 1)
            count = count + tl.where(last == NB - 1, 128 - TAIL, 0)
        z = (peak + tl.log2(den)) * _LN2 + tl.log(128.0 * count / used)
        tl.store(Log + row, z)
        tl.store(ptr + j, p / den, j < SP)
    else:
        tl.store(Log + row, 0.0)
        tl.store(ptr + j, 0.0, j < SP)


@triton.jit
def _sample_row(r, NB: tl.constexpr, TAIL: tl.constexpr, SCALE: tl.constexpr):
    if NB < 3:
        j = 4 * r
    else:
        j = 4 * r + 2
    w = tl.where(j == NB - 1, TAIL * (1.0 / 128.0), 1.0)
    return tl.minimum(j, NB - 1), tl.where(j < NB, w * SCALE, 0.0)


@triton.jit
def _prior(
    P,
    Prior,
    NB: tl.constexpr,
    BP: tl.constexpr,
    SP: tl.constexpr,
    TAIL: tl.constexpr,
    SCALE: tl.constexpr,
    SAMPLES: tl.constexpr,
    POW: tl.constexpr,
):
    h = tl.program_id(1)
    j = tl.program_id(0) * 32 + tl.arange(0, 32)
    acc = tl.full((32,), 0.0, tl.float32)
    for start in tl.range(0, SAMPLES, POW):
        i, w = _sample_row(start + tl.arange(0, POW), NB, TAIL, SCALE)
        off = (h * BP + i[:, None]).to(tl.int64) * SP + j[None, :]
        x = tl.load(P + off, w[:, None] != 0.0, 0.0)
        acc += tl.sum(x.to(tl.float32) * w[:, None], 0)
    tl.store(Prior + h * SP + j, acc)


@triton.jit
def _seed(F, S, Pen, NS: tl.constexpr, SP: tl.constexpr):
    h = tl.program_id(1)
    i = tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.arange(0, 64)
    idx = (2 * i + 1) * NS // 128
    f = tl.load(F + (h * SP + idx[:, None]) * 64 + j[None, :])
    tl.store(S + (h * 64 + i[:, None]) * 64 + j[None, :], f)
    tl.store(Pen + h * 64 + i, 0.5 * tl.sum(f.to(tl.float32) * f.to(tl.float32), 1))


@triton.jit
def _choose(
    F, Seed, Pen, Prior, Joined, B, Part, FINAL: tl.constexpr, SP: tl.constexpr
):
    h, tile = tl.program_id(1), tl.program_id(0)
    i = tile * 32 + tl.arange(0, 32)
    j = tl.arange(0, 64)
    row = h * SP + i
    ptr = row[:, None] * 64 + j[None, :]
    f = tl.load(F + ptr)
    s = tl.load(Seed + (h * 64 + j[:, None]) * 64 + j[None, :])
    logits = tl.dot(f, tl.trans(s)) - tl.load(Pen + h * 64 + j)[None, :]
    idx = tl.argmax(logits, 1)
    take = idx[:, None] == j[None, :]
    if FINAL:
        tl.store(Joined + row[:, None] * 320 + 256 + j[None, :], take.to(tl.float32))
    w = tl.load(Prior + row)
    v = tl.where(take, w[:, None], 0.0).to(tl.bfloat16)
    tl.store(B + ptr, v)
    tl.store(Part + (h * (SP // 32) + tile) * 64 + j, tl.sum(v.to(tl.float32), 0))


@triton.jit
def _finish(
    Sum,
    Parts,
    Out,
    Pen,
    Norm,
    FINAL: tl.constexpr,
    TILES: tl.constexpr,
    POW: tl.constexpr,
):
    i = tl.program_id(0) * 8 + tl.arange(0, 8)
    h = tl.program_id(1)
    u = tl.arange(0, POW)
    x = tl.load(
        Parts + (h * TILES + u[:, None]) * 64 + i[None, :], u[:, None] < TILES, 0.0
    )
    w = tl.sum(x, 0)
    D: tl.constexpr = 256 if FINAL else 64
    j = tl.arange(0, D)
    ptr = (h * 64 + i[:, None]) * D + j[None, :]
    v = tl.load(Sum + ptr) / tl.maximum(w, 1.0e-30)[:, None]
    if FINAL:
        tl.store(Norm + h * 64 + i, w)
        v = v.to(tl.bfloat16).to(tl.float32) * tl.where(j[None, :] < 128, 1.0, 1.12)
    else:
        v = tl.where((w > 0)[:, None], v, tl.load(Out + ptr).to(tl.float32))
        tl.store(Pen + h * 64 + i, tl.sum(v * v, 1) * 0.5)
    tl.store(Out + ptr, v)


@triton.jit
def _signed(
    C,
    Prior,
    Proto,
    Norm,
    Mu,
    Fold,
    K,
    X,
    NB: tl.constexpr,
    BP: tl.constexpr,
    SP: tl.constexpr,
    TAIL: tl.constexpr,
    SCALE: tl.constexpr,
    B: tl.constexpr,
):
    h = tl.program_id(1)
    r = tl.program_id(0) * 16
    i = r + tl.arange(0, 16)
    d = tl.arange(0, 128)
    if r < SP:
        idx = (h * SP + i[:, None]) * 320 + d[None, :]
        k, v = tl.load(C + idx), tl.load(C + idx + 128)
        w = tl.load(Prior + h * SP + i)
    elif r < SP + 64:
        idx = (h * 64 + i[:, None] - SP) * 256 + d[None, :]
        k, v = tl.load(Proto + idx), tl.load(Proto + idx + 128)
        w = -tl.load(Norm + h * 64 + i - SP)
    else:
        j, wt = _sample_row((i - SP - 64) % B, NB, TAIL, SCALE)
        if r < SP + 64 + B:
            idx = (h * BP + j[:, None]) * 320 + d[None, :]
            k, v = tl.load(Mu + idx), tl.load(Mu + idx + 128)
            w = -wt
        else:
            idx = (h * BP + j[:, None]) * 256 + d[None, :]
            k, v = tl.load(Fold + idx), tl.load(Fold + idx + 128)
            w = wt
    off = h * (SP + 64 + 2 * B) + i[:, None]
    tl.store(K + off * 128 + d[None, :], k.to(tl.float32) * w[:, None])
    tl.store(X + off * 256 + d[None, :], k)
    tl.store(X + off * 256 + 128 + d[None, :], v)


@triton.jit
def _save(A, Cov, Jac, Fit, NB: tl.constexpr):
    h = tl.program_id(1)
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    j = i // 128 * 256 + i % 128
    for p in tl.static_range(2):
        u = j + p * 128
        a = tl.load(A + h * 32768 + u) * (1.0 / NB)
        tl.store(Jac + h * 32768 + u, a)
        if p == 1:
            tl.store(
                Fit + h * 16384 + i,
                tl.load(Cov + (h // 8) * 32768 + u).to(tl.float32) + a,
            )


@triton.jit
def _adjust(
    A,
    Avg,
    Mu,
    Fold,
    Deriv,
    Log,
    Bias,
    Mass,
    AtK,
    Weight,
    Jac,
    G: tl.constexpr,
    BP: tl.constexpr,
):
    h = tl.program_id(1)
    row = h * BP + tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.arange(0, 128)
    a = row[:, None] * 128 + j[None, :]
    x = tl.load(A + a).to(tl.float32) * _RD
    m = row[:, None] * 320 + j[None, :]
    dst = row[:, None] * 256 + j[None, :]
    dk = tl.load(Mu + m).to(tl.float32) - tl.load(Fold + dst).to(tl.float32)
    diag = tl.load(Jac + h * 128 * 256 + j * 257).to(tl.float32)
    r = x * diag[None, :]
    bx = tl.load(Avg + (h // 8) * 128 + j)[None, :] + dk - r
    tl.store(Bias + dst, bx * _RD)
    tl.store(Log + row, tl.load(Log + row) + tl.sum(x * (0.5 * r - dk), 1))
    dv = tl.load(Mu + m + 128).to(tl.float32) - tl.load(Fold + dst + 128).to(tl.float32)
    response = tl.load(Deriv + a).to(tl.float32) * _RD
    tl.store(
        Bias + dst + 128, tl.load(Avg + (h // 8 + G) * 128 + j)[None, :] + dv - response
    )
    g = tl.arange(0, 64)
    col = row[:, None] * 64 + g[None, :]
    w = tl.load(Mass + row[:, None] * 320 + g[None, :]).to(tl.float32)
    tl.store(Weight + col, tl.log2(w) - tl.load(AtK + col).to(tl.float32) * _LG)


@triton.jit
def _variance(q, Cov, g):
    d = tl.arange(0, 128)
    kk = tl.load(Cov + (g * 128 + d[:, None]) * 256 + d[None, :])
    quad = tl.sum(tl.dot(q, kk) * q.to(tl.float32), 1)
    # Sage uses gain=0.5 and clips the variance at six before halving.
    delta = quad * (1.4426950408889634 / 256.0) * 0.5
    return tl.minimum(tl.maximum(delta, 0.0), 6.0 * 0.7213475204444817) * _LN2


@triton.jit
def _delta(Q, Cov, Delta, QS: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    t = (tl.program_id(0) * B + tl.arange(0, B)).to(tl.int64)
    h = tl.program_id(1)
    d = tl.arange(0, 128)
    q = tl.load(Q + t[:, None] * QS + h * 128 + d[None, :], t[:, None] < N, 0.0)
    tl.store(Delta + h * N + t, _variance(q, Cov, h // 8), t < N)


@triton.jit
def _predict(
    Q,
    Cov,
    Delta,
    Jac,
    Fit,
    Proto,
    Bias,
    Weight,
    Log,
    Out,
    Lse,
    QS: tl.constexpr,
    YS: tl.constexpr,
    N: tl.constexpr,
    BP: tl.constexpr,
    B: tl.constexpr,
    FUSED: tl.constexpr,
):
    b, h = tl.program_id(0), tl.program_id(1)
    t = (b * B + tl.arange(0, B)).to(tl.int64)
    row = h * BP + b // (128 // B)
    d = tl.arange(0, 128)
    j = tl.arange(0, 64)
    q = tl.load(Q + t[:, None] * QS + h * 128 + d[None, :], t[:, None] < N, 0.0)
    if FUSED:
        delta = _variance(q, Cov, h // 8)
    else:
        delta = tl.load(Delta + h * N + t, t < N, 0.0)
    diag = tl.load(Jac + h * 32768 + d * 257).to(tl.float32) * (1.0 / 256.0)
    shift = tl.load(Bias + row * 256 + d)
    f = q.to(tl.float32)
    corr = tl.sum(f * (f * diag[None, :] + shift[None, :]), 1)
    ptr = Proto + (h * 64 + j[:, None]) * 256 + d[None, :]
    logits = (
        tl.dot(q, tl.trans(tl.load(ptr))) * _LG
        + tl.load(Weight + row * 64 + j)[None, :]
    )
    peak = tl.max(logits, 1)
    p = tl.exp2(logits - peak[:, None])
    den = tl.sum(p, 1)
    z = tl.load(Log + row) + (peak + tl.log2(den)) * _LN2 + corr + delta
    tl.store(Lse + h * N + t, z, t < N)
    # Preserve the decoder's BF16 boundary and order of accumulation.
    p = (p * (11.313708499 / den)[:, None]).to(tl.bfloat16)
    fit = tl.load(Fit + (h * 128 + d[:, None]) * 128 + d[None, :])
    y = tl.dot(q, fit)
    y = tl.dot(p, tl.load(ptr + 128), y)
    y = y * _RD + tl.load(Bias + row * 256 + 128 + d)[None, :]
    tl.store(Out + t[:, None] * YS + h * 128 + d[None, :], y, t[:, None] < N)


def _statistics(k, v, cfg):
    n, nb, bp = cfg[:3]
    groups = k.shape[1]
    r = k.new_empty((groups, nb * 32, 256))
    _sample[(nb, groups)](k, v, r, k.stride(0), v.stride(0), n, nb, num_warps=4)
    cov = torch.bmm(r[:, :, :128].mT, r)
    cov.mul_(1.0 / max(1, (n + 3) // 4 - nb))
    centers = k.new_empty((2, groups, bp, 128))
    _centers[(bp, groups)](
        k, v, centers[0], centers[1], k.stride(0), v.stride(0), n, nb, bp, num_warps=4
    )
    return cov, centers


def _fit(q, centers, cov, ids, cfg):
    n, nb, bp, tail, keep, ns, sp = cfg
    heads, groups = q.shape[1], q.shape[1] // 8
    avg = q.new_empty((2, groups, 128), dtype=torch.float32)
    panel = q.new_empty((heads, sp, 320))
    _panels[(sp // 16, heads)](
        centers[0], centers[1], avg, panel, groups, nb, bp, ns, sp, tail, num_warps=4
    )
    c, keys = panel[:, :, :256], panel[:, :, :128]
    anchors = q.new_empty((heads, bp, 128))
    probes = q.new_empty((heads, 64, 128))
    _queries[(bp, groups)](
        q, anchors, probes, q.stride(0), n, nb, bp, tail, num_warps=8
    )

    log = avg.new_empty((heads, bp))
    p = torch.bmm(anchors, keys.mT)
    if keep:
        _exclude[(nb, heads)](ids, p, nb, bp, ns, sp, keep, num_warps=2)
    _posterior[(bp, heads)](
        p,
        ids,
        log,
        nb,
        bp,
        tail,
        keep,
        ns,
        sp,
        triton.next_power_of_2(sp),
        math.log2(tail / 128.0),
        num_warps=4 if sp <= 2048 else 8,
    )
    prior = avg.new_empty((heads, sp))
    samples = max(1, (nb + 1) // 4)
    scale = nb / (samples - (1.0 - tail / 128.0) * (nb % 4 == 3 or nb == 1))
    _prior[(sp // 32, heads)](
        p,
        prior,
        nb,
        bp,
        sp,
        tail,
        scale,
        samples,
        min(512, triton.next_power_of_2(samples)),
        num_warps=4,
    )

    f = torch.bmm(keys, probes.mT)
    seed = q.new_empty((heads, 64, 64))
    pen = avg.new_empty((heads, 64))
    _seed[(4, heads)](f, seed, pen, ns, sp, num_warps=4)
    weighted = torch.empty_like(f)
    partial = avg.new_empty((heads, sp // 32, 64))
    norm = avg.new_empty((heads, 64))
    proto = q.new_empty((heads, 64, 256))
    for step in range(3):
        last = step == 2
        _choose[(sp // 32, heads)](
            f,
            seed,
            pen,
            prior,
            panel,
            weighted,
            partial,
            last,
            sp,
            num_warps=4,
            num_stages=1,
        )
        tmp = torch.bmm(weighted.mT, c if last else f, out_dtype=torch.float32)
        _finish[(8, heads)](
            tmp,
            partial,
            proto if last else seed,
            pen,
            norm,
            last,
            sp // 32,
            triton.next_power_of_2(sp // 32),
            num_warps=4,
        )
    mu, mass = torch.bmm(p, panel).split((256, 64), -1)
    del p
    folded = torch.bmm(mass, proto)
    blocks = ((samples + 15) // 16) * 16
    total = sp + 64 + 2 * blocks
    left = q.new_empty((heads, total, 128))
    right = q.new_empty((heads, total, 256))
    _signed[(total // 16, heads)](
        panel,
        prior,
        proto,
        norm,
        mu,
        folded,
        left,
        right,
        nb,
        bp,
        sp,
        tail,
        scale,
        blocks,
        num_warps=4,
    )
    mom = torch.bmm(left.mT, right, out_dtype=torch.float32)
    jac = q.new_empty((heads, 128, 256))
    fit = q.new_empty((heads, 128, 128))
    _save[(16, heads)](mom, cov, jac, fit, nb, num_warps=4)
    deriv = torch.bmm(anchors, jac[:, :, 128:])
    score = torch.bmm(anchors, proto[:, :, :128].mT)
    bias = avg.new_empty((heads, bp, 256))
    weight = avg.new_empty((heads, bp, 64))
    _adjust[(bp // 16, heads)](
        anchors,
        avg,
        mu,
        folded,
        deriv,
        log,
        bias,
        mass,
        score,
        weight,
        jac,
        groups,
        bp,
        num_warps=4,
    )
    return jac, fit, proto, bias, weight, log


def _wave(q, k, v, ids, out, lse, cfg, fused):
    cov, centers = _statistics(k, v, cfg)
    jac, fit, proto, bias, weight, log = _fit(q, centers, cov, ids, cfg)
    grid = (triton.cdiv(cfg.n, 64), q.shape[1])
    # SM120 has a smaller shared memory budget. Split off the K-K product.
    delta = None
    if not fused:
        delta = torch.empty_like(lse)
        _delta[grid](q, cov, delta, q.stride(0), cfg.n, 64, num_warps=4, num_stages=1)
    _predict[grid](
        q,
        cov,
        delta,
        jac,
        fit,
        proto,
        bias,
        weight,
        log,
        out,
        lse,
        q.stride(0),
        out.stride(0),
        cfg.n,
        cfg.bp,
        64,
        fused,
        num_warps=4,
        num_stages=1,
    )


def run(q, k, v, ids, cfg):
    heads = q.shape[1]
    out = q.new_empty((cfg.n, heads, 128))
    lse = q.new_empty((heads, cfg.n), dtype=torch.float32)
    fused = torch.cuda.get_device_capability(q.device)[0] in (9, 10)
    # Bound the lifetime and footprint of the sampled posterior. Split
    # only on GQA group boundaries, keeping all eight grid phases.
    width = heads
    while width > 8 and width * cfg.bp * cfg.sp * 2 > 384 * 1024**2:
        width //= 2
    for start in range(0, heads, width):
        h = slice(start, start + width)
        g = slice(start // 8, (start + width) // 8)
        _wave(q[:, h], k[:, g], v[:, g], ids[h], out[:, h], lse[h], cfg, fused)
    return out, lse
