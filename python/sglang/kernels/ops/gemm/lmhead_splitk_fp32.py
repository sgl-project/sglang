"""FP32-output LM head for small M on gfx1250: logits[M, N] = X_bf16 @ W_bf16.T with FP32 accumulate.

hipBLASLt picks a large-tile kernel for the Muse TP8 head (M <= 128, N 25256, K 8192, out_dtype fp32) that is
far from bandwidth-bound at decode widths. This split-K Triton GEMM masks N (25256 has no power-of-two tile), writes FP32 partials and
sums them in a fixed order; it differs from the hipBLASLt FP32 output only in the K summation order.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _lmhead_partial(
    X,
    W,
    P,
    M,
    N,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
):
    pn, pm, pk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = pk * (K // SK) + tl.arange(0, BK)
    ap = X + m[:, None] * K + k[None, :]
    bp = W + n[None, :] * K + k[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(K // SK // BK):
        a = tl.load(ap, m[:, None] < M, other=0)
        b = tl.load(bp, n[None, :] < N, other=0.0, cache_modifier=".cg")
        acc = tl.dot(a, b, acc)
        ap += BK
        bp += BK
    tl.store(
        P + pk * M * N + m[:, None] * N + n[None, :],
        acc,
        (m[:, None] < M) & (n[None, :] < N),
    )


@triton.jit
def _lmhead_sum(P, Y, MN, SK: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < MN
    acc = tl.zeros((BLOCK,), tl.float32)
    for s in tl.static_range(SK):
        acc += tl.load(P + s * MN + i, mask=mask, other=0.0)
    tl.store(Y + i, acc, mask=mask)


# (BM-bucket) -> (BN, BK, SK, warps, stages); tuned on gfx1250 at the TP8 head shape.
CONFIGS = {
    16: (64, 128, 1, 4, 3),
    32: (64, 64, 1, 4, 3),
    64: (64, 128, 1, 4, 3),
    128: (64, 128, 1, 4, 3, 128),
}
# [25256, 8192] per TP8 rank: a 128-row tile reads the weight once at 128 rows; there the head is BF16-compute-bound.
MAX_M = 128
# 129..512 rows (wide verify), FP32 out: aiter's FlyDSL gfx1250 a16w16 GEMM. For [25256, 8192] per TP8 rank it is
# far faster than hipBLASLt's FP32-out pick at 256 / 496 rows; the split-K Triton head is slower there. 272-column
# tiles cover a row tile in one wave of workgroups.
WIDE_MAX_M = 512
_WIDE_CONFIG = dict(
    tile_m=256,
    tile_n=272,
    tile_k=32,
    m_warp=4,
    n_warp=1,
    num_buffers=4,
    variant="bandwidth_bound",
)
# 65..128 rows without an explicit launch: the same FlyDSL GEMM with 128 x 192 tiles beats the split-K Triton head.
_MID_CONFIG = dict(
    tile_m=128,
    tile_n=192,
    tile_k=64,
    m_warp=1,
    n_warp=4,
    num_buffers=3,
    variant="compute_bound",
)


def _bm(m: int) -> int:
    return max(16, 1 << (m - 1).bit_length())


def applies(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.dim() == 2
        and 0 < x.shape[0] <= MAX_M
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_contiguous()
        and w.stride(1) == 1
        and w.stride(0) == w.shape[1]
        and x.shape[1] == w.shape[1]
        and _bm(x.shape[0]) in CONFIGS
        and w.shape[1] % (CONFIGS[_bm(x.shape[0])][1] * CONFIGS[_bm(x.shape[0])][2])
        == 0
    )


# gfx950: (BM-bucket) -> (BN, BK, SK, warps, stages, BM), MI355X, [25256, 8192] per TP8 rank, CUDA-graph timed
# (tlx_ports/blas/tune_splitk.py): vs hipBLASLt torch.mm 0.83x at 8 rows, 0.89x at 16, parity at 32 and 64 (FP32 out);
# 0.82x at 8 rows with BF16 out, 0.65x for [8, 8192] x [1280, 8192]^T.
GFX950_CONFIGS = {
    16: (64, 128, 8, 4, 2, 16),
    32: (128, 128, 1, 4, 2, 32),
    64: (128, 128, 1, 8, 2, 64),
}


def gfx950_applies(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Whether ``gfx950_lmhead`` serves ``x @ w.T``: BF16, row-major, 1-64 rows, K a multiple of the config's split."""
    if not (
        x.dim() == 2
        and 0 < x.shape[0] <= 64
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_contiguous()
        and w.stride(1) == 1
        and w.stride(0) == w.shape[1]
        and x.shape[1] == w.shape[1]
    ):
        return False
    bn, bk, sk = GFX950_CONFIGS[_bm(x.shape[0])][:3]
    return x.shape[1] % (bk * sk) == 0


def gfx950_lmhead(
    x: torch.Tensor, w: torch.Tensor, out_dtype=torch.float32
) -> torch.Tensor:
    """``x @ w.T`` with FP32 accumulate on gfx950, stored as ``out_dtype``; the caller checks ``gfx950_applies``."""
    return lmhead_fp32(x, w, cfg=GFX950_CONFIGS[_bm(x.shape[0])], out_dtype=out_dtype)


def wide_applies(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Rows above ``MAX_M`` that ``lmhead_fp32`` serves with an FP32 output (BF16 operands only)."""
    return (
        x.dim() == 2
        and MAX_M < x.shape[0] <= WIDE_MAX_M
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_contiguous()
        and w.stride(1) == 1
        and x.shape[1] == w.shape[1]
    )


def lmhead_fp32(
    x: torch.Tensor, w: torch.Tensor, cfg=None, out_dtype=torch.float32, out=None
) -> torch.Tensor:
    """``x @ w.T`` with FP32 accumulate, stored as ``out_dtype`` (FP32 for the head, BF16 for the DFlash candidates);
    into ``out`` (contiguous ``[M, N]`` of ``out_dtype``) when given, on the split-K Triton path."""
    m, k = x.shape
    n = w.shape[0]
    if m > MAX_M:
        assert out_dtype == torch.float32 and wide_applies(x, w)
        from aiter.ops.flydsl.gemm_a16w16_gfx1250 import gemm_a16w16

        return gemm_a16w16(x, w, dtype=torch.float32, **_WIDE_CONFIG)
    if cfg is None and m > 64:
        from aiter.ops.flydsl.gemm_a16w16_gfx1250 import gemm_a16w16

        return gemm_a16w16(x, w, dtype=out_dtype, **_MID_CONFIG)
    cfg = cfg or CONFIGS[_bm(m)]
    bn, bk, sk, warps, stages = cfg[:5]
    # Row tile: optional 6th entry; 64 by default (larger M then re-reads the weight once per 64-row tile).
    bm = cfg[5] if len(cfg) > 5 else min(_bm(m), 64)
    if sk == 1:
        y = (
            torch.empty((m, n), device=x.device, dtype=out_dtype)
            if out is None
            else out
        )
        _lmhead_partial[(triton.cdiv(n, bn), triton.cdiv(m, bm), 1)](
            x, w, y, m, n, k, bm, bn, bk, 1, num_warps=warps, num_stages=stages
        )
        return y
    p = torch.empty((sk, m, n), device=x.device, dtype=torch.float32)
    _lmhead_partial[(triton.cdiv(n, bn), triton.cdiv(m, bm), sk)](
        x, w, p, m, n, k, bm, bn, bk, sk, num_warps=warps, num_stages=stages
    )
    y = torch.empty((m, n), device=x.device, dtype=out_dtype) if out is None else out
    _lmhead_sum[(triton.cdiv(m * n, 1024),)](p, y, m * n, sk, 1024, num_warps=4)
    return y


# gfx950, BF16 out: (N, K) -> ((last row count, (BN, BK, SK, warps, stages, BM)), ...) for the DFlash draft's decode
# GEMMs, CUDA-graph timed on MI355X against hipBLASLt torch.mm (tlx_ports/blas2/cmp_rm_sk.py, best of 64 tiles per
# row count): the context KV projection [1280, 8192] (a slice of the fused QKV weight) 5.7-9.3 vs 9.4-13.3 us at
# 1..64 rows, the TP8 context fc slice [1024, 40960] 13.7-21.1 vs 16.4-23.6 us at 1..48 rows (hipBLASLt from 64),
# and the DFlash2 selector's hidden projection [256, 8192] (inside the verify graph) 4.5-5.3 vs 6.5-9.3 us at 8..64.
DRAFT_SPLITK = {
    (256, 8192): (
        (32, (16, 256, 16, 4, 2, 16)),
        (64, (64, 256, 16, 4, 3, 16)),
    ),
    (1280, 8192): (
        (1, (128, 256, 16, 8, 2, 16)),
        (2, (64, 256, 8, 4, 3, 16)),
        (4, (16, 256, 8, 4, 2, 16)),
        (8, (32, 256, 8, 4, 2, 16)),
        (12, (32, 256, 16, 4, 2, 16)),
        (16, (64, 256, 8, 4, 3, 16)),
        (32, (16, 256, 8, 4, 2, 32)),
        (64, (64, 128, 8, 4, 3, 64)),
    ),
    (1024, 40960): (
        (2, (64, 256, 16, 4, 3, 16)),
        (4, (16, 256, 8, 4, 3, 16)),
        (8, (64, 256, 16, 4, 3, 16)),
        (16, (64, 128, 16, 4, 3, 16)),
        (32, (128, 128, 32, 4, 3, 32)),
        (48, (64, 128, 16, 4, 3, 64)),
    ),
}


def draft_splitk_applies(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Whether ``draft_splitk`` has a measured tile for ``x @ w.T`` (BF16, row-major, 2-D)."""
    table = DRAFT_SPLITK.get(tuple(w.shape))
    return (
        table is not None
        and x.dim() == 2
        and 0 < x.shape[0] <= table[-1][0]
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_contiguous()
        and w.stride(1) == 1
        and w.stride(0) == w.shape[1]
        and x.shape[1] == w.shape[1]
    )


def draft_splitk(x: torch.Tensor, w: torch.Tensor, out=None) -> torch.Tensor:
    """BF16 ``x @ w.T`` on the split-K Triton GEMM with the DRAFT_SPLITK tile for this row count; the caller checks
    ``draft_splitk_applies``."""
    m = x.shape[0]
    cfg = next(c for last, c in DRAFT_SPLITK[tuple(w.shape)] if m <= last)
    return lmhead_fp32(x, w, cfg=cfg, out_dtype=torch.bfloat16, out=out)
