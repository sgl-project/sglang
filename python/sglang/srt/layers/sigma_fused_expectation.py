"""Sigma's split-vocabulary BF16 projection/prior/softmax/FP32 expectation.

Promoted from the bounded Sigma kernel exercise. Latent width is 16; W and E
are untied. Intermediate-only inference kernel, not a token-sampling head.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _sigma_partial(
    H,
    W,
    E,
    Z,
    P,
    MAX,
    SUM,
    M: tl.constexpr,
    V: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    BM: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    TILES: tl.constexpr,
    PRIOR: tl.constexpr,
):
    split, qb = tl.program_id(0), tl.program_id(1)
    q = qb * BM + tl.arange(0, BM)
    kk = tl.arange(0, BK)
    c = tl.arange(0, 16)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    den = tl.full((BM,), 0.0, tl.float32)
    num = tl.full((BM, 16), 0.0, tl.float32)
    if PRIOR:
        z = tl.load(Z + q[:, None] * 16 + c[None, :], q[:, None] < M, other=0.0)
    first = split * TILES * BV
    for base in tl.range(first, tl.minimum(first + TILES * BV, V), BV):
        v = base + tl.arange(0, BV)
        scores = tl.full((BM, BV), 0.0, tl.float32)
        for i in range(tl.cdiv(D, BK)):
            k = i * BK + kk
            h = tl.load(
                H + q[:, None] * D + k[None, :],
                (q[:, None] < M) & (k[None, :] < D),
                other=0.0,
            )
            w = tl.load(
                W + v[:, None] * D + k[None, :],
                (v[:, None] < V) & (k[None, :] < D),
                other=0.0,
            )
            scores = tl.dot(h, tl.trans(w), scores)
        scores = scores.to(H.dtype.element_ty).to(tl.float32)
        e = tl.load(E + v[:, None] * 16 + c[None, :], v[:, None] < V, other=0.0)
        if PRIOR:
            scores += tl.sum(z[:, None, :] * e[None, :, :], 2)
        scores = tl.where(v[None, :] < V, scores, -float("inf"))
        newmax = tl.maximum(maximum, tl.max(scores, 1))
        scale = tl.exp(maximum - newmax)
        p = tl.exp(scores - newmax[:, None])
        den = den * scale + tl.sum(p, 1)
        num = num * scale[:, None] + tl.dot(p, e, input_precision="tf32x3")
        maximum = newmax
    tl.store(
        P + (q[:, None] * S + split) * 16 + c[None, :],
        num / den[:, None],
        q[:, None] < M,
    )
    tl.store(MAX + q * S + split, maximum, q < M)
    tl.store(SUM + q * S + split, den, q < M)


@triton.jit
def _sigma_merge(P, MAX, SUM, O, S: tl.constexpr, BS: tl.constexpr):
    q = tl.program_id(0)
    s = tl.arange(0, BS)
    c = tl.arange(0, 16)
    m = tl.load(MAX + q * S + s, s < S, other=-float("inf"))
    den = tl.load(SUM + q * S + s, s < S, other=0.0)
    a = den * tl.exp(m - tl.max(m, 0))
    p = tl.load(P + (q * S + s[:, None]) * 16 + c[None, :], s[:, None] < S, other=0.0)
    z = tl.sum(a[:, None] * p, 0) / tl.sum(a, 0)
    tl.store(O + q * 16 + c, z)


@torch.no_grad()
def fused_sigma_expectation(h, w, e, scaled_z=None):
    if h.ndim != 2 or w.ndim != 2 or e.ndim != 2:
        raise ValueError("Expected two-dimensional H, W, E")
    m, d = h.shape
    v = w.shape[0]
    if w.shape != (v, d) or e.shape != (v, 16):
        raise ValueError(
            "Sigma fused expectation requires matching vocabulary and latent width 16"
        )
    if (
        h.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or e.dtype != torch.float32
    ):
        raise ValueError("Expected BF16 H/W and FP32 E")
    tensors = (h, w, e) if scaled_z is None else (h, w, e, scaled_z)
    if any(
        not x.is_cuda or x.device != h.device or not x.is_contiguous() for x in tensors
    ):
        raise ValueError("Inputs must be contiguous CUDA tensors on one device")
    if scaled_z is not None and (
        scaled_z.shape != (m, 16) or scaled_z.dtype != torch.float32
    ):
        raise ValueError("Expected FP32 scaled prior latents [positions,16]")
    if not m or not v or not d:
        raise ValueError("Empty inputs are not supported")
    splits = triton.cdiv(v, 1024)
    partial = torch.empty((m, splits, 16), device=h.device, dtype=torch.float32)
    maximum = torch.empty((m, splits), device=h.device, dtype=torch.float32)
    denominator = torch.empty_like(maximum)
    output = torch.empty((m, 16), device=h.device, dtype=torch.float32)
    _sigma_partial[(splits, triton.cdiv(m, 32))](
        h,
        w,
        e,
        scaled_z if scaled_z is not None else e,
        partial,
        maximum,
        denominator,
        m,
        v,
        d,
        splits,
        32,
        64,
        128,
        16,
        scaled_z is not None,
        num_warps=4,
        num_stages=1,
    )
    _sigma_merge[(m,)](
        partial, maximum, denominator, output, splits, triton.next_power_of_2(splits)
    )
    return output
