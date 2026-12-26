import math

import torch
import triton
import triton.language as tl


@triton.jit
def _decode(
    Q,
    K,
    T,
    L,
    Y,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    ts: tl.constexpr,
    width: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
):
    row = tl.program_id(1)
    end = tl.minimum(tl.load(L + row), width)
    d = tl.arange(0, D)
    for tile in range(tl.program_id(0), tl.cdiv(end, B), tl.num_programs(0)):
        n = tile * B + tl.arange(0, B)
        page = tl.maximum(0, tl.load(T + row * ts + n // P, n < end, other=0))
        k = tl.load(
            K + ((page * P + n % P) * D)[:, None] + d[None, :],
            (n < end)[:, None],
            other=0,
        ).to(tl.float32)
        score = tl.full((B,), 0, tl.float32)
        for h in tl.static_range(H):
            q = tl.load(Q + row * qs0 + h * qs1 + d).to(tl.float32)
            score += tl.maximum(0.0, tl.sum(k * q[None, :], axis=1))
        tl.store(Y + row * width + n, score * S, n < end)


def decode(q, k, t, l, width, scale=None):
    y = torch.full(
        (q.size(0), width), -float("inf"), device=q.device, dtype=torch.float32
    )
    _decode[(min(512, triton.cdiv(width, 16)), q.size(0))](
        q,
        k,
        t,
        l,
        y,
        q.stride(0),
        q.stride(1),
        t.stride(0),
        width,
        k.size(1),
        q.size(2),
        q.size(1),
        16,
        1 / (scale or math.sqrt(q.size(2))),
    )
    return y


@triton.jit
def _prefill(
    Q,
    K,
    A,
    Z,
    Y,
    M,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    ks: tl.constexpr,
    S: tl.constexpr,
):
    # One matrix product scores four query heads for each of eight query positions.
    qh = tl.program_id(0) * 32 + tl.arange(0, 32)
    n = tl.program_id(1) * 64 + tl.arange(0, 64)
    d = tl.arange(0, D)
    k = tl.load(K + n[None, :] * ks + d[:, None], (n < N)[None, :], other=0).to(
        tl.bfloat16
    )
    q = tl.load(
        Q + (qh // H * qs0 + qh % H * qs1)[:, None] + d[None, :],
        (qh < M * H)[:, None],
        other=0,
    ).to(tl.bfloat16)
    scores = tl.dot(q, k)
    scores = tl.sum(tl.maximum(scores, 0.0).reshape(32 // H, H, 64), 1) * S
    m = tl.program_id(0) * (32 // H) + tl.arange(0, 32 // H)
    a = tl.load(A + m, m < M, other=0)
    z = tl.load(Z + m, m < M, other=0)
    tl.store(
        Y + m[:, None] * N + n[None, :],
        tl.where(
            (n[None, :] >= a[:, None]) & (n[None, :] < z[:, None]),
            scores,
            -float("inf"),
        ),
        (m < M)[:, None] & (n < N)[None, :],
    )


def prefill(q, k, a, z, scale=None):
    m, h, d = q.shape
    n = k.size(0)
    a = a.to(device=q.device, dtype=torch.int32).contiguous()
    z = z.to(device=q.device, dtype=torch.int32).contiguous()
    y = torch.empty((m, n), device=q.device, dtype=torch.float32)
    _prefill[(triton.cdiv(m, 32 // h), triton.cdiv(n, 64))](
        q,
        k,
        a,
        z,
        y,
        m,
        n,
        h,
        d,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        1 / (scale or math.sqrt(d)),
    )
    return y


@triton.jit
def _prefill_relative(
    Q,
    K,
    A,
    Z,
    Y,
    M,
    N,
    W,
    H: tl.constexpr,
    D: tl.constexpr,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    ks: tl.constexpr,
    S: tl.constexpr,
):
    BM: tl.constexpr = 32 // H
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * 64 + tl.arange(0, 64)
    d = tl.arange(0, D)
    a = tl.load(A + m, m < M, other=0)
    z = tl.load(Z + m, m < M, other=0)
    a0 = tl.load(A + tl.program_id(0) * BM, tl.program_id(0) * BM < M, other=0)
    same_start = tl.min(tl.where(m < M, a == a0, 1))
    if same_start != 0:
        qh = tl.program_id(0) * 32 + tl.arange(0, 32)
        k_idx = a0 + j
        k_mask = (j < W) & (k_idx >= 0) & (k_idx < N)
        k = tl.load(K + k_idx[None, :] * ks + d[:, None], k_mask[None, :], other=0).to(
            tl.bfloat16
        )
        q = tl.load(
            Q + (qh // H * qs0 + qh % H * qs1)[:, None] + d[None, :],
            (qh < M * H)[:, None],
            other=0,
        ).to(tl.bfloat16)
        scores = tl.dot(q, k)
        scores = tl.sum(tl.maximum(scores, 0.0).reshape(BM, H, 64), 1) * S
        in_range = (j[None, :] < (z[:, None] - a[:, None])) & (
            (a[:, None] + j[None, :]) < N
        )
        tl.store(
            Y + m[:, None] * W + j[None, :],
            tl.where(in_range, scores, -float("inf")),
            (m < M)[:, None] & (j < W)[None, :],
        )
    else:
        for r_off in tl.static_range(BM):
            r = tl.program_id(0) * BM + r_off
            if r < M:
                ar = tl.load(A + r)
                zr = tl.load(Z + r)
                k_idx = ar + j
                k_mask = (j < W) & (k_idx >= 0) & (k_idx < N)
                kr = tl.load(
                    K + k_idx[:, None] * ks + d[None, :], k_mask[:, None], other=0
                ).to(tl.float32)
                score_r = tl.full((64,), 0.0, tl.float32)
                for h in tl.static_range(H):
                    qr = tl.load(Q + r * qs0 + h * qs1 + d).to(tl.float32)
                    score_r += tl.maximum(0.0, tl.sum(kr * qr[None, :], axis=1))
                in_range = (j < (zr - ar)) & (k_idx < N)
                tl.store(
                    Y + r * W + j,
                    tl.where(in_range, score_r * S, -float("inf")),
                    j < W,
                )


def prefill_relative(q, k, a, z, width, scale=None):
    m, h, d = q.shape
    n = k.size(0)
    a = a.to(device=q.device, dtype=torch.int32).contiguous()
    z = z.to(device=q.device, dtype=torch.int32).contiguous()
    y = torch.empty((m, width), device=q.device, dtype=torch.float32)
    if m > 0 and width > 0:
        _prefill_relative[(triton.cdiv(m, 32 // h), triton.cdiv(width, 64))](
            q,
            k,
            a,
            z,
            y,
            m,
            n,
            width,
            h,
            d,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            1 / (scale or math.sqrt(d)),
        )
    return y
