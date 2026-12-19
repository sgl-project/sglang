"""``joint_router_pooler_topk`` at 1-16 rows in one launch (gfx950): the joint ``[pooler; router_hi; router_lo]``
split-K GEMM fused with ``_joint_epilogue``'s top-8 routing and the pooled expert input's RMSNorm / MXFP4
quantization, bitwise equal to ``_dense_partial`` (block_n 64, block_k 128, split_k 8) + ``_joint_finish``.

1. Every program computes one split-K partial of a ``BM x 64`` tile with the main loop
   ``SGLANG_USE_TLX_SPLITK_LOOP`` selects and takes the tile's ticket (``splitk_tile``).
2. The last of a tile's 8 programs sums the partials per element in ``_joint_epilogue``'s order into an FP32 row
   buffer: pooler columns ``((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))`` (its ``[8, 4096]`` layout holds the
   splits in one thread), router columns ``((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7))``.
3. The last ``ceil(M / 4)`` router tiles each route 4 rows (one per wave) once the router tiles are summed, and the
   last ``M`` pooler tiles each normalize one row once the pooler tiles are summed.

Only the step-3 programs wait, at most 20, each after finishing its own tile, and every other program completes
without waiting, so the waits cannot deadlock while the device can hold more than 20 programs
(``splitk_tile.fused_splitk_supported``). The counters are reset by their last user.
"""

import torch
import triton
import triton.language as tl
from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_quant_op

from sglang.kernels.jit.utils.tlx_runtime import tlx_missing
from sglang.kernels.ops.gemm.splitk_tile import (
    lds_bases,
    tile_counters,
    triton_splitk_partial,
    use_tlx_loop,
    wait_stores,
)

try:
    from sglang.kernels.ops.gemm.tlx_splitk import tlx_splitk_partial
except ImportError as e:  # no TLX: only the Triton loop is compiled
    if not tlx_missing(e):
        raise
    tlx_splitk_partial = None

N = 4608
K = 8192
D = 64
SK = 8
TILES = N // D
MAX_ROWS = 16
# (BM, BK, warps, stages): the Triton entry is the reference launch, so its partials have the reference bits; both
# need 4 warps, which give the row programs _joint_epilogue's layouts and one routed row per wave. ``stages`` is
# num_stages for the Triton loop and the LDS buffer count for the TLX loop.
TRITON_LAUNCH = (16, 128, 4, 2)
TLX_LAUNCH = (16, 64, 4, 3)


@triton.jit
def _pairs01(part, BM: tl.constexpr, D: tl.constexpr):
    """``((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))`` of ``part [8, BM, D]``."""
    a = tl.sum(tl.reshape(part, (4, 2, BM * D)), axis=1)
    b = tl.sum(tl.reshape(a, (2, 2, BM * D)), axis=1)
    return tl.reshape(tl.sum(b, axis=0), (BM, D))


@triton.jit
def _pairs04(part, BM: tl.constexpr, D: tl.constexpr):
    """``((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7))`` of ``part [8, BM, D]``."""
    a = tl.sum(tl.reshape(part, (2, 4 * BM * D)), axis=0)
    b = tl.sum(tl.reshape(a, (2, 2 * BM * D)), axis=0)
    return tl.reshape(tl.sum(tl.reshape(b, (2, BM * D)), axis=0), (BM, D))


_FLOAT32_MAX = tl.constexpr(3.4028234663852886e38)


@triton.jit
def _route_rows(
    S,
    BIAS,
    SCORES,
    IDS,
    row0,
    M: tl.constexpr,
    BM: tl.constexpr,
    MULT: tl.constexpr,
    SCALE: tl.constexpr,
):
    """``_joint_epilogue``'s routing of rows ``row0 .. row0 + BM - 1`` from the summed router halves, one row per wave
    (BM = num_warps). Every step after the logits is exact (elementwise sigmoid and bias, first maximum, a selected score
    that sums one value and zeros, slots added in order), so the reference's bits do not depend on the layout."""
    m = row0 + tl.arange(0, BM)
    n = tl.arange(0, 256)
    rmask = (m < M)[:, None]
    base = S + m[:, None] * 4608 + n[None, :]
    logits = tl.load(base + 4096, rmask, other=0, cache_modifier=".cv") + tl.load(
        base + 4352, rmask, other=0, cache_modifier=".cv"
    )
    scores = tl.sigmoid(logits * MULT)
    biased = scores + tl.load(BIAS + n)[None, :]
    # NaN and -inf (a non-finite activation) rank as the lowest float, above the -inf that marks selected experts:
    # every row gets 8 distinct ids in [0, 255], where tl.argmax repeats ids on such rows. NaN-free rows are unchanged.
    biased = tl.where(biased >= -_FLOAT32_MAX, biased, -_FLOAT32_MAX)
    slots = tl.arange(0, 8)[None, :]
    ids = tl.full((BM, 8), 0, tl.int32)
    selected = tl.full((BM, 8), 0, tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    for j in tl.static_range(8):
        # tl.argmax (first maximum) as two single-operand reductions, which lower to DPP; a (value, index) argmax
        # reduction does not and costs about twice as much. Equal for NaN-free rows (-0.0 == 0.0 in both).
        best = tl.max(biased, axis=1)
        idx = tl.min(tl.where(biased == best[:, None], n[None, :], 256), axis=1)
        hit = n[None, :] == idx[:, None]
        score = tl.sum(tl.where(hit, scores, 0), axis=1)
        denominator += score
        biased = tl.where(hit, -float("inf"), biased)
        ids = tl.where(slots == j, idx[:, None], ids)
        selected = tl.where(slots == j, score[:, None], selected)
    out = m[:, None] * 8 + slots
    tl.store(IDS + out, ids, rmask)
    tl.store(SCORES + out, selected * (SCALE / (denominator + 1e-15))[:, None], rmask)


@triton.jit
def _pool_row(
    S,
    NORM,
    Y,
    Q,
    QS,
    row,
    M: tl.constexpr,
    SK: tl.constexpr,
    EPS: tl.constexpr,
    QUANT: tl.constexpr,
):
    """``_joint_epilogue``'s normalization of ``row``. The summed row is loaded as the ``[SK, 4096]`` tile the reference
    reduces, every split but the first masked to -0.0 (an exact additive identity, -0.0 included), so the compiler gives
    the row the reference's layout and the norm's sum of squares the reference's order."""
    s = tl.arange(0, SK)
    dn = tl.arange(0, 4096)
    partial = tl.load(
        S + s[:, None] * M * 4608 + row * 4608 + dn[None, :],
        mask=s[:, None] == 0,
        other=-0.0,
        cache_modifier=".cv",
    )
    value = tl.sum(partial, axis=0).to(tl.bfloat16).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(value * value, axis=0) / 4096 + EPS)
    result = value * rstd * tl.load(NORM + dn).to(tl.float32)
    tl.store(Y + row * 4096 + dn, result)
    if QUANT:
        q, qs = _mxfp4_quant_op(
            result.to(tl.bfloat16).to(tl.float32)[None, :], 4096, 1, 32
        )
        tl.store(Q + row * 2048 + tl.arange(0, 2048), tl.reshape(q, (2048,)))
        tl.store(QS + row * 128 + tl.arange(0, 128), tl.reshape(qs, (128,)))


@triton.jit
def _joint_fused_kernel(
    X,
    W,
    P,
    S,
    CNT,
    BIAS,
    NORM,
    SCORES,
    IDS,
    Y,
    Q,
    QS,
    M: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    MULT: tl.constexpr,
    SCALE: tl.constexpr,
    EPS: tl.constexpr,
    QUANT: tl.constexpr,
    TLX: tl.constexpr,
    NB: tl.constexpr,
    A_BASES: tl.constexpr,
    B_BASES: tl.constexpr,
):
    N: tl.constexpr = 4608
    K: tl.constexpr = 8192
    D: tl.constexpr = 64
    TILES: tl.constexpr = N // D
    POOL_TILES: tl.constexpr = 4096 // D
    ROUTE_ROWS: tl.constexpr = 4
    ROUTERS: tl.constexpr = (M + ROUTE_ROWS - 1) // ROUTE_ROWS
    # CNT: [0, TILES) tile tickets, then routed tiles, pooled tiles, pooled rows done, routers done.
    ROUTED: tl.constexpr = TILES
    POOLED: tl.constexpr = TILES + 1
    POOL_DONE: tl.constexpr = TILES + 2
    ROUTE_DONE: tl.constexpr = TILES + 3
    pn, pk = tl.program_id(0), tl.program_id(1)
    m = tl.arange(0, BM)
    n = pn * D + tl.arange(0, D)
    if TLX:
        acc = tlx_splitk_partial(
            X,
            W,
            m,
            n,
            pk * (K // SK),
            M,
            K,
            BM,
            D,
            BK,
            K // SK // BK,
            NB,
            A_BASES,
            B_BASES,
            ".cg",
        )
    else:
        acc = triton_splitk_partial(
            X, W, m, n, pk * (K // SK), M, K, BM, D, BK, K // SK // BK, ".cg"
        )
    rmask = m < M
    tl.store(
        P + pk * M * N + m[:, None] * N + n[None, :],
        acc,
        rmask[:, None],
        cache_modifier=".wt",
    )
    wait_stores(pk)
    tl.debug_barrier()
    ticket = tl.atomic_add(CNT + pn, 1, sem="relaxed", scope="gpu")
    if ticket == SK - 1:
        sk = tl.arange(0, SK)
        part = tl.load(
            P + sk[:, None, None] * M * N + m[None, :, None] * N + n[None, None, :],
            rmask[None, :, None],
            other=0,
            cache_modifier=".cv",
        )
        if pn < POOL_TILES:
            total = _pairs01(part, BM, D)
        else:
            total = _pairs04(part, BM, D)
        tl.store(
            S + m[:, None] * N + n[None, :], total, rmask[:, None], cache_modifier=".wt"
        )
        tl.store(CNT + pn, 0)
        wait_stores(pk)
        tl.debug_barrier()
        if pn >= POOL_TILES:
            routed = tl.atomic_add(CNT + ROUTED, 1, sem="relaxed", scope="gpu")
            if routed >= TILES - POOL_TILES - ROUTERS:
                # Scalar volatile loads: stock ConvertToBufferOps rewrites only tensor loads (and so erases tensor
                # spin-waits, triton-lang/triton-ext#201), so both waits survive on any Triton, uTLX or not.
                while (
                    tl.load(CNT + ROUTED, cache_modifier=".cv", volatile=True)
                    < TILES - POOL_TILES
                ):
                    pass
                _route_rows(
                    S,
                    BIAS,
                    SCORES,
                    IDS,
                    (routed - (TILES - POOL_TILES - ROUTERS)) * ROUTE_ROWS,
                    M,
                    ROUTE_ROWS,
                    MULT,
                    SCALE,
                )
                if (
                    tl.atomic_add(CNT + ROUTE_DONE, 1, sem="relaxed", scope="gpu")
                    == ROUTERS - 1
                ):
                    tl.store(CNT + ROUTED, 0)
                    tl.store(CNT + ROUTE_DONE, 0)
        else:
            pooled = tl.atomic_add(CNT + POOLED, 1, sem="relaxed", scope="gpu")
            if pooled >= POOL_TILES - M:
                while (
                    tl.load(CNT + POOLED, cache_modifier=".cv", volatile=True)
                    < POOL_TILES
                ):
                    pass
                _pool_row(
                    S, NORM, Y, Q, QS, pooled - (POOL_TILES - M), M, SK, EPS, QUANT
                )
                if (
                    tl.atomic_add(CNT + POOL_DONE, 1, sem="relaxed", scope="gpu")
                    == M - 1
                ):
                    tl.store(CNT + POOLED, 0)
                    tl.store(CNT + POOL_DONE, 0)


def joint_router_pooler_topk_fused(
    x,
    packed,
    bias,
    norm,
    multiplier,
    scale,
    eps,
    quant_out=None,
    *,
    use_tlx=None,
    workspace=None,
):
    """``router_pooler_topk.joint_router_pooler_topk`` (same arguments and results) for 1-16 rows in one launch.
    ``use_tlx`` (default ``use_tlx_loop()``) picks the main loop; ``workspace`` (FP32 partials ``[8, M, 4608]``, sums
    ``[M, 4608]``) is a test hook."""
    m, k = x.shape
    assert 0 < m <= MAX_ROWS and k == K and packed.shape == (N, K)
    assert (
        x.dtype == packed.dtype == torch.bfloat16
        and x.is_contiguous()
        and packed.is_contiguous()
    )
    use_tlx = use_tlx_loop() if use_tlx is None else use_tlx
    bm, bk, warps, stages = TLX_LAUNCH if use_tlx else TRITON_LAUNCH
    dev = x.device
    partials, sums = workspace or (
        torch.empty((SK, m, N), device=dev, dtype=torch.float32),
        torch.empty((m, N), device=dev, dtype=torch.float32),
    )
    scores = torch.empty((m, 8), device=dev, dtype=torch.float32)
    ids = torch.empty((m, 8), device=dev, dtype=torch.int32)
    expert_input = torch.empty((m, 4096), device=dev, dtype=torch.bfloat16)
    q, qs = quant_out or (expert_input, expert_input)
    a_bases, b_bases = lds_bases(bm, D, bk) if use_tlx else ((), ())
    _joint_fused_kernel[(TILES, SK)](
        x,
        packed,
        partials,
        sums,
        tile_counters(dev, TILES + 4),
        bias,
        norm,
        scores,
        ids,
        expert_input,
        q,
        qs,
        m,
        bm,
        bk,
        SK,
        multiplier,
        scale,
        eps,
        quant_out is not None,
        use_tlx,
        stages,
        a_bases,
        b_bases,
        num_warps=warps,
        num_stages=1 if use_tlx else stages,
        matrix_instr_nonkdim=16,
    )
    return scores, ids, expert_input


def joint_router_pooler_topk_fused_tlx(*args, **kwargs):
    """``joint_router_pooler_topk_fused`` on the TLX split-K main loop (needs uTLX or fbtriton)."""
    return joint_router_pooler_topk_fused(*args, use_tlx=True, **kwargs)
