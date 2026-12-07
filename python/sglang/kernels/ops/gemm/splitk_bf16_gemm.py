"""BF16 GEMM ``y = x @ W.T`` for few rows (verify widths) on gfx950: K is cut into S chunks so the
grid (N / BN) x S x (M / BM) fills the CUs at any M, and each program streams its own BN x K / S
slice of W once. The S FP32 partials are summed in chunk order by a second kernel, so the result
does not depend on which program finishes first and repeats bit for bit. With one chunk the GEMM
writes the BF16 output itself.

``LAUNCH`` holds the MI355X tuning, (N, K, M bucket) -> (BM, BN, BK, S, warps, stages, waves per EU),
for the buckets where it beats the default path (weights streamed from HBM, CUDA-graph replay):
the [2560, 8192] QKV projection (10.7 vs 14.3 us at 7 rows, 13.2 vs 18.1 at 42, 28.1 vs 29.5 at
280) and the [8192, 2048] O projection (7.4 vs 8.7 us at 7 rows, 9.3 vs 10.5 at 56, 15.8 vs 17.3 at
238).
"""

from typing import Optional

import torch
import triton
import triton.language as tl

# M buckets: a GEMM of m rows takes the launch of the smallest bucket >= m
M_BUCKETS = (7, 14, 21, 28, 42, 56, 105, 168, 238, 280)
LAUNCH = {
    (2560, 8192, 7): (16, 128, 128, 8, 4, 3, 1),
    (2560, 8192, 14): (16, 128, 128, 8, 4, 3, 2),
    (2560, 8192, 21): (32, 128, 128, 8, 8, 3, 1),
    (2560, 8192, 28): (32, 128, 128, 8, 4, 3, 1),
    (2560, 8192, 42): (64, 128, 128, 8, 8, 3, 2),
    (2560, 8192, 56): (64, 128, 128, 8, 8, 3, 1),
    (2560, 8192, 105): (128, 64, 128, 4, 4, 3, 2),
    (2560, 8192, 280): (128, 128, 128, 4, 4, 2, 2),
    (8192, 2048, 7): (16, 32, 256, 1, 4, 3, 1),
    (8192, 2048, 14): (16, 32, 256, 1, 4, 3, 1),
    (8192, 2048, 21): (32, 32, 256, 1, 4, 3, 1),
    (8192, 2048, 28): (32, 32, 256, 1, 4, 3, 2),
    (8192, 2048, 42): (64, 32, 256, 1, 8, 3, 1),
    (8192, 2048, 56): (64, 32, 256, 1, 8, 3, 1),
    (8192, 2048, 168): (128, 64, 128, 1, 8, 3, 1),
    (8192, 2048, 238): (128, 64, 128, 1, 4, 3, 1),
}


# The row count is not specialized on: one build per launch bucket serves every m in it.
@triton.jit(do_not_specialize=["M"])
def _splitk_partials(
    X,
    W,
    P,
    M,
    stride_xm,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    S: tl.constexpr,
):
    pn, ps, pm = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    KS: tl.constexpr = K // S
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    xp = X + m[:, None] * stride_xm + (ps * KS + kk)[None, :]
    wp = W + n[None, :].to(tl.int64) * K + (ps * KS + kk)[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(KS // BK):
        a = tl.load(xp, mask=m[:, None] < M, other=0.0)
        b = tl.load(wp, cache_modifier=".cg")  # streamed: no program reads it again
        acc = tl.dot(a, b, acc)
        xp += BK
        wp += BK
    out = P + ps * M * N + m[:, None] * N + n[None, :]
    tl.store(out, acc.to(P.dtype.element_ty), mask=m[:, None] < M)


@triton.jit(do_not_specialize=["M"])
def _sum_partials(P, Y, M, N: tl.constexpr, S: tl.constexpr, B: tl.constexpr):
    # the S partials of each element, added in chunk order
    MN = M * N
    i = tl.program_id(0) * B + tl.arange(0, B)
    msk = i < MN
    acc = tl.load(P + i, mask=msk, other=0.0)
    for s in tl.static_range(1, S):
        acc += tl.load(P + s * MN + i, mask=msk, other=0.0)
    tl.store(Y + i, acc.to(Y.dtype.element_ty), mask=msk)


def _bucket(m: int):
    return next((b for b in M_BUCKETS if m <= b), None)


def splitk_gemm_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``splitk_gemm`` has a tuned launch for these operands."""
    return (
        x.dim() == 2
        and x.dtype == weight.dtype == torch.bfloat16
        and x.stride(1) == 1
        and weight.is_contiguous()
        and x.shape[1] == weight.shape[1]
        and x.shape[0] > 0
        and (*weight.shape, _bucket(x.shape[0])) in LAUNCH
    )


def splitk_gemm(
    x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """``x @ weight.T`` in BF16 (FP32 accumulation) on the tuned launch (``splitk_gemm_applies``),
    into ``out`` (contiguous BF16 [m, n]) if given."""
    m, k = x.shape
    n = weight.shape[0]
    bm, bn, bk, s, warps, stages, waves = LAUNCH[(n, k, _bucket(m))]
    y = (
        torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        if out is None
        else out
    )
    p = y if s == 1 else torch.empty((s, m, n), device=x.device, dtype=torch.float32)
    _splitk_partials[(n // bn, s, triton.cdiv(m, bm))](
        x,
        weight,
        p,
        m,
        x.stride(0),
        n,
        k,
        bm,
        bn,
        bk,
        s,
        num_warps=warps,
        num_stages=stages,
        waves_per_eu=waves,
        matrix_instr_nonkdim=16,
    )
    if s > 1:
        block = 1024 if m * n >= 1 << 16 else 256
        _sum_partials[(triton.cdiv(m * n, block),)](
            p, y, m, n, s, block, num_warps=4 if block == 1024 else 1
        )
    return y


def warm_splitk_gemm(device: torch.device) -> None:
    """Build every Triton variant ``splitk_gemm`` launches, at load: each tuned
    (N, K) at every row count up to its largest bucket."""
    for n, k in sorted({(n, k) for n, k, _ in LAUNCH}):
        w = torch.zeros((n, k), device=device, dtype=torch.bfloat16)
        top = max(b for nn, kk, b in LAUNCH if (nn, kk) == (n, k))
        for m in range(1, top + 1):
            x = torch.zeros((m, k), device=device, dtype=torch.bfloat16)
            if splitk_gemm_applies(x, w):
                splitk_gemm(x, w)
