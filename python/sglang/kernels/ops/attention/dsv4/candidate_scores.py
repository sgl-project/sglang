"""Index scores of each row over its candidate blocks only."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4.candidate_table import CANDIDATE_BLOCK_SIZE
from sglang.kernels.ops.attention.dsv4.index_score_reduce import reduce_head_scores
from sglang.srt.utils.device import is_cuda


@triton.jit
def _seq_sum_4(x, BN: tl.constexpr):
    """Left-to-right sum of 4 register columns without shared memory."""
    even, odd = tl.split(tl.reshape(x, (BN, 2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    return ((x0 + x1) + x2) + x3


@triton.jit
def _seq_sum_8(x, BN: tl.constexpr):
    """Left-to-right sum of 8 register columns without shared memory."""
    even, odd = tl.split(tl.reshape(x, (BN, 4, 2)))
    e04, e26 = tl.split(tl.reshape(even, (BN, 2, 2)))
    o15, o37 = tl.split(tl.reshape(odd, (BN, 2, 2)))
    x0, x4 = tl.split(e04)
    x2, x6 = tl.split(e26)
    x1, x5 = tl.split(o15)
    x3, x7 = tl.split(o37)
    return ((((((x0 + x1) + x2) + x3) + x4) + x5) + x6) + x7


@triton.jit
def _seq_sum_16(x, BN: tl.constexpr):
    """Left-to-right sum of 16 register columns without shared memory."""
    even, odd = tl.split(tl.reshape(x, (BN, 8, 2)))
    ee, eo = tl.split(tl.reshape(even, (BN, 4, 2)))
    oe, oo = tl.split(tl.reshape(odd, (BN, 4, 2)))
    e08, e4c = tl.split(tl.reshape(ee, (BN, 2, 2)))
    e2a, e6e = tl.split(tl.reshape(eo, (BN, 2, 2)))
    o19, o5d = tl.split(tl.reshape(oe, (BN, 2, 2)))
    o3b, o7f = tl.split(tl.reshape(oo, (BN, 2, 2)))
    x0, x8 = tl.split(e08)
    x4, x12 = tl.split(e4c)
    x2, x10 = tl.split(e2a)
    x6, x14 = tl.split(e6e)
    x1, x9 = tl.split(o19)
    x5, x13 = tl.split(o5d)
    x3, x11 = tl.split(o3b)
    x7, x15 = tl.split(o7f)
    lo = ((((((x0 + x1) + x2) + x3) + x4) + x5) + x6) + x7
    return (((((((lo + x8) + x9) + x10) + x11) + x12) + x13) + x14) + x15


@triton.jit
def _reduce_heads_vt4(prod_t, BH: tl.constexpr, BN: tl.constexpr):
    """Reduce [BN, BH] in Torch Reduce.cuh (vt0=4) interleaved accumulator order."""
    # Split each 4-head group into interleaved lanes (0, 1, 2, 3) in registers via
    # two binary splits over the last dimension, avoiding tl.gather / SMEM spills.
    even02, odd13 = tl.split(tl.reshape(prod_t, (BN, BH // 4, 2, 2)))
    g0, g2 = tl.split(even02)
    g1, g3 = tl.split(odd13)
    if BH == 16:
        acc0 = _seq_sum_4(g0, BN)
        acc1 = _seq_sum_4(g1, BN)
        acc2 = _seq_sum_4(g2, BN)
        acc3 = _seq_sum_4(g3, BN)
    elif BH == 32:
        acc0 = _seq_sum_8(g0, BN)
        acc1 = _seq_sum_8(g1, BN)
        acc2 = _seq_sum_8(g2, BN)
        acc3 = _seq_sum_8(g3, BN)
    else:
        acc0 = _seq_sum_16(g0, BN)
        acc1 = _seq_sum_16(g1, BN)
        acc2 = _seq_sum_16(g2, BN)
        acc3 = _seq_sum_16(g3, BN)
    return ((acc0 + acc1) + acc2) + acc3


@triton.jit
def _candidate_matmul(
    Q,
    K,
    W,
    B,
    L,
    Out,
    LC,
    N,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    QS2: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    WS0: tl.constexpr,
    WS1: tl.constexpr,
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
    BN: tl.constexpr,
):
    """Fused candidate K @ Q^T -> ReLU*W -> exact vt0=4 head reduction -> validity mask."""
    row = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    h = tl.arange(0, BH)
    d = tl.arange(0, BD)
    block = tl.load(B + row * BS0 + (n // BLOCK) * BS1, n < N, -1).to(tl.int64)
    pos = block * BLOCK + n % BLOCK
    length = tl.load(L + row)
    valid = (n < N) & (block >= 0) & (pos < length) & (pos < LC)
    q = tl.load(
        Q + row * QS0 + h[:, None] * QS1 + d[None, :] * QS2,
        (h[:, None] < H) & (d[None, :] < D),
        0,
    )
    k = tl.load(
        K + pos[:, None] * KS0 + d[None, :] * KS1, valid[:, None] & (d[None, :] < D), 0
    )
    w = tl.load(W + row * WS0 + h * WS1, h < H, 0).to(tl.float32)
    # Compute K @ Q^T directly as [BN, BH] so head reduction sits along the last axis.
    score_t = tl.dot(k, tl.trans(q)).to(tl.bfloat16).to(tl.float32)
    prod_t = (tl.maximum(score_t, 0.0) * w[None, :]).to(tl.bfloat16).to(tl.float32)
    prod_t = tl.where(h[None, :] < H, prod_t, 0.0)
    reduced = _reduce_heads_vt4(prod_t, BH, BN).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + row * N + n, tl.where(valid, reduced, float("-inf")), n < N)


@triton.jit
def _candidate_matmul_unfused(
    Q,
    K,
    B,
    L,
    S,
    LC,
    N,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    QS2: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    h = tl.arange(0, BH)
    d = tl.arange(0, BD)
    block = tl.load(B + row * BS0 + (n // BLOCK) * BS1, n < N, -1).to(tl.int64)
    pos = block * BLOCK + n % BLOCK
    length = tl.load(L + row)
    valid = (n < N) & (block >= 0) & (pos < length) & (pos < LC)
    q = tl.load(
        Q + row * QS0 + h[:, None] * QS1 + d[None, :] * QS2,
        (h[:, None] < H) & (d[None, :] < D),
        0,
    )
    k = tl.load(
        K + pos[:, None] * KS0 + d[None, :] * KS1, valid[:, None] & (d[None, :] < D), 0
    )
    score = tl.dot(q, tl.trans(k)).to(tl.bfloat16)
    tl.store(
        S + row * H * N + h[:, None] * N + n[None, :],
        score,
        (h[:, None] < H) & (n[None, :] < N),
    )


@triton.jit
def _mask_scores(
    S,
    B,
    L,
    LC,
    N,
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    BLOCK: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    block = tl.load(B + row * BS0 + (n // BLOCK) * BS1, n < N, -1).to(tl.int64)
    pos = block * BLOCK + n % BLOCK
    length = tl.load(L + row)
    valid = (block >= 0) & (pos < length) & (pos < LC)
    value = tl.load(S + row * N + n, n < N, 0)
    tl.store(S + row * N + n, tl.where(valid, value, float("-inf")), n < N)


def _fused_tile_config(device: torch.device, width: int) -> tuple[int, int, int]:
    """Return (BN, num_warps, num_stages) sized for the target GPU's shared memory."""
    if width <= 64:
        return 64, 4, 2
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 10:
        if width <= 128:
            return 128, 4, 3
        return 256, 8, 3
    if major >= 9:
        return 128, 4, 2
    return 64, 4, 2


def can_use_candidate_scores(q, k, weights, candidate_width: int, lc: int) -> bool:
    """Whether candidate scoring supports these operands and reduces the score width."""
    return (
        candidate_width > 0
        and candidate_width * 2 <= lc
        and q.is_cuda
        and is_cuda()
        and q.dtype == k.dtype == weights.dtype == torch.bfloat16
        and 0 < q.shape[1] <= 64
        and q.shape[2] == 128
    )


def candidate_scores(q, k, weights, blocks, lens, block_size=CANDIDATE_BLOCK_SIZE):
    rows, heads, dim = q.shape
    width = blocks.shape[1] * block_size
    assert q.dtype == k.dtype == weights.dtype == torch.bfloat16
    assert blocks.shape[0] == lens.shape[0] == rows and k.shape[1] == dim
    if rows == 0 or width == 0:
        return torch.empty((rows, width), dtype=torch.float32, device=q.device)

    bh = max(16, triton.next_power_of_2(heads))
    if bh <= 64 and width > 1:
        bn, num_warps, num_stages = _fused_tile_config(q.device, width)
        scores = torch.empty((rows, width), dtype=torch.float32, device=q.device)
        _candidate_matmul[(rows, triton.cdiv(width, bn))](
            q,
            k,
            weights,
            blocks,
            lens,
            scores,
            k.shape[0],
            width,
            *q.stride(),
            *k.stride(),
            *weights.stride(),
            *blocks.stride(),
            heads,
            dim,
            block_size,
            bh,
            triton.next_power_of_2(dim),
            bn,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
        return scores

    per_head = torch.empty((rows, heads, width), dtype=torch.bfloat16, device=q.device)
    _candidate_matmul_unfused[(rows, triton.cdiv(width, 64))](
        q,
        k,
        blocks,
        lens,
        per_head,
        k.shape[0],
        width,
        *q.stride(),
        *k.stride(),
        *blocks.stride(),
        heads,
        dim,
        block_size,
        bh,
        triton.next_power_of_2(dim),
        64,
        num_warps=4,
    )
    scores = reduce_head_scores(per_head, weights, overwrite_scores=True)
    _mask_scores[(rows, triton.cdiv(width, 256))](
        scores,
        blocks,
        lens,
        k.shape[0],
        width,
        *blocks.stride(),
        block_size,
        256,
        num_warps=4,
    )
    return scores
