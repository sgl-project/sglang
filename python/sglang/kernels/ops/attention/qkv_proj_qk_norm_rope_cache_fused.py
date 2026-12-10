"""``qkv_proj_qk_norm_rope_cache`` in one launch (gfx950): the QKV + gate split-K projection fused with the
QK-norm / RoPE / FP8-cache epilogue, bitwise equal to ``_dense_partial`` + ``_qkv_epilogue``.

Every program computes one split-K partial of a ``BM x 64`` tile (64 columns = one head of Q, K, V or the gate) with
the main loop ``SGLANG_USE_TLX_SPLITK_LOOP`` selects, stores it, and takes the tile's ticket (``splitk_tile``); the last
of the tile's ``SK`` programs sums the partials in ``_qkv_epilogue``'s order and runs that head's epilogue. No program
waits for another.

Bitwise equality with the two-launch path rests on reproducing its FP32 summation orders on gfx950, which depend on
``_qkv_epilogue``'s one-wave layouts rather than on anything this kernel does; the helpers below state each order
explicitly as chains of size-2 reductions (exactly one add each), so they do not depend on this kernel's layouts.
"""

import torch
import triton
import triton.language as tl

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

D = 64
SK = 8  # = _qkv_epilogue's split count, whose summation order _sum_partials reproduces
# max rows -> (BM, BK, warps, stages): ``stages`` is num_stages for the Triton loop and the LDS buffer count for
# the TLX loop. Measured on MI355X at N 2304 (TP8), graph replay, weights not cached; every entry is bitwise equal.
TRITON_LAUNCH = ((16, (16, 64, 4, 4)), (32, (32, 128, 8, 2)))
TLX_LAUNCH = ((16, (16, 128, 4, 3)), (32, (32, 128, 4, 3)))


@triton.jit
def _sum_partials(part, BM: tl.constexpr, D: tl.constexpr):
    """Sum of ``part [8, BM, D]`` over the splits in ``_qkv_epilogue``'s order. Its ``[8, 64]`` one-wave layout holds
    splits s and s + 4 in one thread, then shuffles across lane rows with xor 2 and xor 1:
    ``((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7))``."""
    a = tl.sum(tl.reshape(part, (2, 4 * BM * D)), axis=0)
    b = tl.sum(tl.reshape(a, (2, 2 * BM * D)), axis=0)
    c = tl.sum(tl.reshape(b, (2, BM * D)), axis=0)
    return tl.reshape(c, (BM, D))


@triton.jit
def _sum_squares_rows(f, BM: tl.constexpr, D: tl.constexpr):
    """``tl.sum(f * f)`` of each row of ``f [BM, 64]`` in the order of ``_qkv_epilogue``'s norm: 16 lanes of 4
    consecutive elements, each lane ``(e0 + e2) + (e1 + e3)``, then lanes xor 8, 4, 2, 1. ``f`` is BF16-rounded, so the
    squares are exact and FMA contraction cannot change them."""
    tl.static_assert(D == 64)
    x = f * f
    x = tl.sum(tl.reshape(x, (BM, 16, 2, 2)), axis=2)
    x = tl.sum(x, axis=2)
    x = tl.sum(tl.reshape(x, (BM, 2, 8)), axis=1)
    x = tl.sum(tl.reshape(x, (BM, 2, 4)), axis=1)
    x = tl.sum(tl.reshape(x, (BM, 2, 2)), axis=1)
    return tl.sum(x, axis=1)


@triton.jit
def _norm_rope_rows(
    x,
    rows,
    rmask,
    COS,
    POS,
    eps,
    scale,
    BM: tl.constexpr,
    D: tl.constexpr,
    ROPE: tl.constexpr,
    Q_SCALE: tl.constexpr,
    COS_STRIDE: tl.constexpr,
):
    """``qk_norm_rope_cache._norm_rope`` on ``BM`` rows (row ``i`` at position ``POS[rows[i]]``)."""
    d = tl.arange(0, D)
    f = x.to(tl.float32)
    inv = tl.rsqrt(_sum_squares_rows(f, BM, D) / D + eps)
    value = (f * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    if Q_SCALE:
        value = (value * scale).to(tl.bfloat16).to(tl.float32)
    if ROPE:
        pos = tl.load(POS + rows, mask=rmask, other=0)
        base = COS + pos[:, None] * COS_STRIDE + d[None, :] // 2
        cosine = tl.load(base).to(tl.bfloat16).to(tl.float32)
        sine = tl.load(base + D // 2).to(tl.bfloat16).to(tl.float32)
        other = tl.reshape(tl.flip(tl.reshape(value, (BM, D // 2, 2)), 2), (BM, D))
        rotated = tl.where(d[None, :] % 2 == 0, -other, other)
        first = (value * cosine).to(tl.bfloat16).to(tl.float32)
        second = (rotated * sine).to(tl.bfloat16).to(tl.float32)
        value = first + second
    return value.to(tl.bfloat16)


@triton.jit
def _cache_rows(
    VAL,
    C,
    SCALE_PTR,
    LOC,
    MAP,
    rows,
    rmask,
    kh,
    HK: tl.constexpr,
    D: tl.constexpr,
    HAS_MAP: tl.constexpr,
):
    """``VAL / SCALE`` (FP8) into the paged cache rows ``LOC[rows]`` (through ``MAP``); slot < 0 is skipped."""
    d = tl.arange(0, D)
    slot = tl.load(LOC + rows, mask=rmask, other=-1).to(tl.int64)
    if HAS_MAP:
        slot = tl.where(
            slot >= 0, tl.load(MAP + slot, mask=slot >= 0, other=-1).to(tl.int64), -1
        )
    tl.store(
        C + slot[:, None] * HK * D + kh * D + d[None, :],
        VAL.to(tl.float32) / tl.load(SCALE_PTR),
        mask=(slot >= 0)[:, None],
    )


@triton.jit
def _qkv_fused_kernel(
    X,
    W,
    P,
    CNT,
    POS,
    COS,
    LOC,
    MAP,
    KC,
    VC,
    QO,
    KO,
    VO,
    GO,
    KS,
    VS,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
    ROPE: tl.constexpr,
    HAS_MAP: tl.constexpr,
    COS_STRIDE: tl.constexpr,
    TLX: tl.constexpr,
    NB: tl.constexpr,
    A_BASES: tl.constexpr,
    B_BASES: tl.constexpr,
):
    pn, pm, pk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = pm * BM + tl.arange(0, BM)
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
    tile = pm * (N // D) + pn
    ticket = tl.atomic_add(CNT + tile, 1, sem="relaxed", scope="gpu")
    if ticket == SK - 1:
        d = tl.arange(0, D)
        s = tl.arange(0, SK)
        part = tl.load(
            P + s[:, None, None] * M * N + m[None, :, None] * N + n[None, None, :],
            rmask[None, :, None],
            other=0,
            cache_modifier=".cv",
        )
        value = _sum_partials(part, BM, D).to(tl.bfloat16)
        if pn < HQ:
            q = _norm_rope_rows(
                value, m, rmask, COS, POS, EPS, SCALE, BM, D, ROPE, True, COS_STRIDE
            )
            tl.store(QO + m[:, None] * HQ * D + pn * D + d[None, :], q, rmask[:, None])
        elif pn < HQ + HK:
            kh = pn - HQ
            k = _norm_rope_rows(
                value, m, rmask, COS, POS, EPS, 1.0, BM, D, ROPE, False, COS_STRIDE
            )
            tl.store(KO + m[:, None] * HK * D + kh * D + d[None, :], k, rmask[:, None])
            _cache_rows(k, KC, KS, LOC, MAP, m, rmask, kh, HK, D, HAS_MAP)
        elif pn < HQ + 2 * HK:
            kh = pn - HQ - HK
            tl.store(
                VO + m[:, None] * HK * D + kh * D + d[None, :], value, rmask[:, None]
            )
            _cache_rows(value, VC, VS, LOC, MAP, m, rmask, kh, HK, D, HAS_MAP)
        else:
            tl.store(
                GO + m[:, None] * HQ * D + (pn - HQ - 2 * HK) * D + d[None, :],
                value,
                rmask[:, None],
            )
        tl.store(CNT + tile, 0)


def qkv_proj_qk_norm_rope_cache_fused(
    x,
    weight,
    positions,
    cos_sin,
    cache_k,
    cache_v,
    locations,
    mapping,
    eps,
    q_scale,
    k_scale,
    v_scale,
    *,
    num_heads,
    num_kv_heads,
    use_tlx=None,
    partials=None,
):
    """``qk_norm_rope_cache.qkv_proj_qk_norm_rope_cache`` (same arguments and results) in one launch. ``use_tlx``
    (default ``use_tlx_loop()``) picks the main loop; ``partials`` (FP32 ``[8, M, N]``) is a test hook."""
    m, k = x.shape
    hq, hk = num_heads, num_kv_heads
    n = (2 * hq + 2 * hk) * D
    assert 0 < m <= 32 and k == 8192 and weight.shape == (n, k)
    assert (
        x.dtype == weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
    )
    use_tlx = use_tlx_loop() if use_tlx is None else use_tlx
    bm, bk, warps, stages = next(
        cfg for rows, cfg in (TLX_LAUNCH if use_tlx else TRITON_LAUNCH) if m <= rows
    )
    grid_m = triton.cdiv(m, bm)
    dev = x.device
    if partials is None:
        partials = torch.empty((SK, m, n), device=dev, dtype=torch.float32)
    qo = torch.empty((m, hq * D), device=dev, dtype=torch.bfloat16)
    ko = torch.empty((m, hk * D), device=dev, dtype=torch.bfloat16)
    vo = torch.empty_like(ko)
    go = torch.empty_like(qo)
    a_bases, b_bases = lds_bases(bm, D, bk) if use_tlx else ((), ())
    _qkv_fused_kernel[(n // D, grid_m, SK)](
        x,
        weight,
        partials,
        tile_counters(dev, grid_m * (n // D)),
        positions,
        cos_sin,
        locations,
        mapping,
        cache_k,
        cache_v,
        qo,
        ko,
        vo,
        go,
        k_scale,
        v_scale,
        m,
        n,
        k,
        bm,
        bk,
        SK,
        hq,
        hk,
        D,
        float(eps),
        float(q_scale),
        cos_sin is not None,
        mapping is not None,
        cos_sin.stride(0) if cos_sin is not None else D,
        use_tlx,
        stages,
        a_bases,
        b_bases,
        num_warps=warps,
        num_stages=1 if use_tlx else stages,
        matrix_instr_nonkdim=16,
    )
    return qo, ko, vo, go


def qkv_proj_qk_norm_rope_cache_fused_tlx(*args, **kwargs):
    """``qkv_proj_qk_norm_rope_cache_fused`` on the TLX split-K main loop (needs uTLX or fbtriton)."""
    return qkv_proj_qk_norm_rope_cache_fused(*args, use_tlx=True, **kwargs)
