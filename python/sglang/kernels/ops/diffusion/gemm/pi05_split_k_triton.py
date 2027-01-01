# SPDX-License-Identifier: Apache-2.0
"""INT8 action projections for 50 rows, 1024 outputs and K in {2048, 4096}.

INT32 partial sums cannot overflow at these widths. Reduce before applying
the product of the FP32 scales, then round to BF16 as in int8_scaled_mm.
Checked both shapes for equal BF16 outputs on SM80.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _pi05_mm(
    A,
    W,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    r = pid // (N // BN) * BM + tl.arange(0, BM)
    c = pid % (N // BN) * BN + tl.arange(0, BN)
    k = split * (K // SK) + tl.arange(0, BK)
    acc = tl.full([BM, BN], 0, tl.int32)
    for t in range(K // (SK * BK)):
        a = tl.load(A + tl.where(r < M, r, 0)[:, None] * K + k[None, :])
        w = tl.load(W + c[:, None] * K + k[None, :])
        acc = tl.dot(a, tl.trans(w), acc)
        k += BK
    output = Y + split * M * N + r[:, None] * N + c[None, :]
    tl.store(output, acc, mask=r[:, None] < M)


@triton.jit
def _pi05_reduce(T, SA, SW, Y, N: tl.constexpr, L: tl.constexpr, SK: tl.constexpr):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    acc = tl.load(T + i)
    for j in tl.static_range(1, SK):
        acc += tl.load(T + j * L + i)
    sa = tl.load(SA + i // N)
    sw = tl.load(SW + i % N)
    tl.store(Y + i, (acc.to(tl.float32) * (sa * sw)).to(tl.bfloat16))


def pi05_split_k(a, w, sa, sw):
    """Split short action projections across four CTAs per tile (800 KiB scratch)."""
    if not (
        a.ndim == 2
        and a.shape[0] == 50
        and a.shape[1] in (2048, 4096)
        and w.shape == (1024, a.shape[1])
        and sa.shape == (50, 1)
        and sw.shape == (1024,)
        and a.dtype == w.dtype == torch.int8
        and sa.dtype == sw.dtype == torch.float32
        and a.is_cuda
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(a.device) == (8, 0)
        and all(
            t.device == a.device and t.is_contiguous() and not t.is_neg()
            for t in (a, w, sa, sw)
        )
    ):
        raise ValueError("Invalid Pi0.5 INT8 projection layout")
    m, k = a.shape
    n = w.shape[0]
    splits = 4
    y = a.new_empty((m, n), dtype=torch.bfloat16)
    partial = a.new_empty((splits, m, n), dtype=torch.int32)
    with torch.cuda.device(a.device):
        _pi05_mm[(n // 64, splits)](
            a, w, partial, m, n, k, 64, 64, 128, splits, num_warps=4, num_stages=5
        )
        _pi05_reduce[(m * n // 512,)](partial, sa, sw, y, n, m * n, splits, num_warps=4)
    return y
