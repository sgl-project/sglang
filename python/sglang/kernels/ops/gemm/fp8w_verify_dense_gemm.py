"""FP8 target-verify GEMMs of the Muse Spark TP4 attention and MoE dense projections at graph-padded verify rows
40-96 on gfx950 (SGLANG_ROCM_MUSE_VERIFY_DENSE_FP8, default off), at the rows where each measured fastest on MI355X:

    qkv    [M, 8192] x [4608, 8192]  rows 40-64: the boundary kernel's per-row FP8 rows x the row-major FP8 weight
                                     copy (small_m_fp8_weight): 216 programs each take an equal run of the 72 x 32
                                     (N tile of 64, K step of 256) units (BM 64; 8 warps, 3 stages), then a second
                                     launch sums each tile's partials in program order and applies the row and channel
                                     scales (no flags or atomics between programs). 216 = 3 x 72, so at this shape the
                                     runs align to tiles: a 3-way K split of 10 / 11 / 11 steps per N tile.
    o      [M, 2048] x [8192, 2048]  rows 40-56, 80, 96: quantize_rows_fp8 + a one-launch Triton FP8 GEMM on the
                                     row-major FP8 copy (40-56 rows: BN 32, BK 512; 80 / 96 rows: BN 64, BK 256 over 2
                                     M tiles of 64; 8 warps, 3 stages, scales applied in the epilogue).
    unpool [M, 4096] x [8192, 4096]  rows 40-96: quantize_rows_fp8 + aiter's FlyDSL preshuffle GEMM on the
                                     unpooler's preshuffled FP8 copy with launches tuned for these rows: 32x64x512 at
                                     40-56, 48x64x512 at 64-96; async copy, 3 waves per EU, XCD swizzle 1, scheduler
                                     off.

Every other (projection, rows) keeps its kernel. O and the unpooler move from BF16 to FP8 at their rows (the error of
the FP8 GEMMs they already run at prefill widths); QKV stays FP8 with a different K summation order. Verify numerics
therefore depend on the padded batch size. The caller keeps the unpooler's preshuffled FP8 copy (rocm_muse_spark/
model.py, _prepare_verify_dense_unpool).
"""

import functools
import logging

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.gemm.fp8_prefill_gemm import quantize_rows_fp8

logger = logging.getLogger(__name__)

F8 = torch.float8_e4m3fn

# [N, K] of the TP4 per-rank weights.
QKV_SHAPE = (4608, 8192)
O_SHAPE = (8192, 2048)
UNPOOL_SHAPE = (8192, 4096)
# Graph-padded target-verify rows (requests x 8 draft tokens) each projection is routed at.
QKV_ROWS = (40, 48, 56, 64)
O_ROWS = (40, 48, 56, 80, 96)
UNPOOL_ROWS = (40, 48, 56, 64, 80, 96)

# Launches tuned on MI355X in a HIP graph of 12 layers over 6 cold weight sets (weights read from HBM), at each of
# these rows, against the route each replaces.
# qkv: (BN, BK, programs, warps, stages)
QKV_STREAMK = (64, 256, 216, 8, 3)
# o: rows -> (BN, BK, warps, stages)
O_TRITON = {
    **{m: (32, 512, 8, 3) for m in (40, 48, 56)},
    **{m: (64, 256, 8, 3) for m in (80, 96)},
}
# unpool: rows -> aiter FlyDSL kernelName (aiter.ops.gemm_op_a8w8._parse_flydsl_kernel_name)
_FLYDSL = "flydsl_bpreshuflle_{}_F8_F8_B16_1x3x1x2_off"
UNPOOL_FLYDSL = {
    **{m: _FLYDSL.format("32x64x512") for m in (40, 48, 56)},
    **{m: _FLYDSL.format("48x64x512") for m in (64, 80, 96)},
}
_ROUTES = {
    "qkv": (QKV_SHAPE, QKV_ROWS),
    "o": (O_SHAPE, O_ROWS),
    "unpool": (UNPOOL_SHAPE, UNPOOL_ROWS),
}


@triton.jit
def _fp8_rowmajor_scaled(
    X,
    XS,
    W,
    WS,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    m = pm * BM + tl.arange(0, BM)
    kk = tl.arange(0, BK)
    n = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    bp = W + n[None, :].to(tl.int64) * K + kk[:, None]
    ap = X + m[:, None].to(tl.int64) * K + kk[None, :]
    for _ in range(K // BK):
        a = tl.load(ap, mask=m[:, None] < M, other=0.0)
        b = tl.load(bp, cache_modifier=".cg")
        acc = tl.dot(a, b, acc)
        ap += BK
        bp += BK
    xs = tl.load(XS + m, mask=m < M, other=0.0)
    ws = tl.load(WS + n)
    y = acc * xs[:, None] * ws[None, :]
    tl.store(
        Y + m[:, None].to(tl.int64) * N + n[None, :],
        y.to(Y.dtype.element_ty),
        mask=m[:, None] < M,
    )


def fp8_scaled_gemm(xq, xs, wq, ws, cfg):
    """y [M, N] bf16 = (xq * xs[:, None]) @ (wq * ws[:, None]).T in one launch for M <= 128; cfg = (BN, BK, warps,
    stages). BM 64; rows past one BM run more M tiles on grid axis 1."""
    m, k = xq.shape
    n = wq.shape[0]
    bn, bk, warps, stages = cfg
    assert m <= 128 and n % bn == 0 and k % bk == 0, (m, n, k, bn, bk)
    assert xq.is_contiguous() and wq.is_contiguous()
    assert xs.numel() == m and ws.numel() == n
    bm = 64
    y = torch.empty((m, n), device=xq.device, dtype=torch.bfloat16)
    _fp8_rowmajor_scaled[(n // bn, triton.cdiv(m, bm))](
        xq,
        xs,
        wq,
        ws,
        y,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        num_warps=warps,
        num_stages=stages,
        matrix_instr_nonkdim=16,
    )
    return y


@triton.jit
def _fp8_streamk_partial(
    X,
    W,
    B,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    P: tl.constexpr,
):
    # Program p owns the work units [s, e) of the (N tile, K tile) sequence, at most 2 N tiles (asserted on the
    # host): it writes the partial sum of its first tile to slot 0 and of the next one, if any, to slot 1.
    p = tl.program_id(0)
    KT: tl.constexpr = K // BK
    U: tl.constexpr = (N // BN) * KT
    s = (p * U) // P
    e = ((p + 1) * U) // P
    t0 = s // KT
    e0 = tl.minimum(e, (t0 + 1) * KT)
    m = tl.arange(0, BM)
    kk = tl.arange(0, BK)
    nl = tl.arange(0, BN)
    n = t0 * BN + nl
    k0 = s - t0 * KT
    bp = W + n[None, :].to(tl.int64) * K + (k0 * BK + kk)[:, None]
    ap = X + m[:, None] * K + (k0 * BK + kk)[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(s, e0):
        a = tl.load(ap, mask=m[:, None] < M, other=0.0)
        b = tl.load(bp, cache_modifier=".cg")
        acc = tl.dot(a, b, acc)
        ap += BK
        bp += BK
    tl.store(
        B + ((p * 2) * M + m[:, None]) * BN + nl[None, :], acc, mask=m[:, None] < M
    )
    if e > e0:
        n = (t0 + 1) * BN + nl
        bp = W + n[None, :].to(tl.int64) * K + kk[:, None]
        ap = X + m[:, None] * K + kk[None, :]
        acc = tl.zeros((BM, BN), tl.float32)
        for _ in range(e0, e):
            a = tl.load(ap, mask=m[:, None] < M, other=0.0)
            b = tl.load(bp, cache_modifier=".cg")
            acc = tl.dot(a, b, acc)
            ap += BK
            bp += BK
        tl.store(
            B + ((p * 2 + 1) * M + m[:, None]) * BN + nl[None, :],
            acc,
            mask=m[:, None] < M,
        )


@triton.jit
def _streamk_sum_scaled(
    Bf,
    XS,
    WS,
    Y,
    M,
    N: tl.constexpr,
    BN: tl.constexpr,
    KT: tl.constexpr,
    P: tl.constexpr,
    MAXC: tl.constexpr,
    BL: tl.constexpr,
):
    U: tl.constexpr = (N // BN) * KT
    i = tl.program_id(0) * BL + tl.arange(0, BL)
    ok = i < M * N
    mm = i // N
    nn = i % N
    nl = nn % BN
    x0 = (nn // BN) * KT
    # The programs whose units cover this N tile, in program order: from the last one starting at or before its
    # first unit x0 (pf) to the last one starting at or before its last unit x0 + KT - 1 (pl).
    pf = ((x0 + 1) * P + U - 1) // U - 1
    pl = ((x0 + KT) * P + U - 1) // U - 1
    y = tl.zeros((BL,), tl.float32)
    for j in tl.static_range(MAXC):
        pp = pf + j
        # pf started inside the previous tile when its first unit is before x0: this tile is its slot 1.
        slot = tl.where((j == 0) & ((pp * U) // P < x0), 1, 0)
        y += tl.load(
            Bf + ((pp * 2 + slot) * M + mm) * BN + nl, mask=ok & (pp <= pl), other=0.0
        )
    y = y * tl.load(XS + mm, mask=ok, other=0.0) * tl.load(WS + nn, mask=ok, other=0.0)
    tl.store(Y + i, y.to(Y.dtype.element_ty), mask=ok)


def fp8_gemm_streamk(xq, xs, wq, ws, cfg=QKV_STREAMK):
    """y [M, N] bf16 = (xq * xs[:, None]) @ (wq * ws[:, None]).T for M <= 64 (one BM 64 tile).
    cfg = (BN, BK, programs, warps, stages). Partials go to a per-call FP32 buffer [programs, 2, M, BN]."""
    bn, bk, programs, warps, stages = cfg
    m, k = xq.shape
    n = wq.shape[0]
    kt = k // bk
    units = (n // bn) * kt
    # Each program spans at most 2 N tiles (units // programs < kt) and has at least one unit.
    assert m <= 64 and n % bn == 0 and k % bk == 0, (m, n, k, bn, bk)
    assert units // programs < kt and programs <= units, (units, programs, kt)
    assert xq.is_contiguous() and wq.is_contiguous()
    assert xs.numel() == m and ws.numel() == n
    buf = torch.empty((programs, 2, m, bn), device=xq.device, dtype=torch.float32)
    _fp8_streamk_partial[(programs,)](
        xq,
        wq,
        buf,
        m,
        n,
        k,
        64,
        bn,
        bk,
        programs,
        num_warps=warps,
        num_stages=stages,
        matrix_instr_nonkdim=16,
    )
    y = torch.empty((m, n), device=xq.device, dtype=torch.bfloat16)
    # Most programs one N tile's partials can come from.
    max_contrib = -(-kt * programs // units) + 1
    _streamk_sum_scaled[(triton.cdiv(m * n, 512),)](
        buf, xs, ws, y, m, n, bn, kt, programs, max_contrib, 512, num_warps=4
    )
    return y


def fp8_weight_ok(fp8_weight, shape) -> bool:
    if fp8_weight is None:
        return False
    wq, ws = fp8_weight[0], fp8_weight[1]
    return (
        tuple(wq.shape) == shape
        and wq.dtype == F8
        and wq.is_contiguous()
        and ws.numel() == shape[0]
        and ws.dtype == torch.float32
        and ws.is_contiguous()
    )


def qkv_applies(x_fp8, fp8_weight, m: int) -> bool:
    """Whether ``verify_qkv`` serves this call: ``m`` verify rows in QKV_ROWS, the activation's per-row FP8 copy and
    scales, and the QKV weight's row-major FP8 copy."""
    if m not in QKV_ROWS or x_fp8 is None or not fp8_weight_ok(fp8_weight, QKV_SHAPE):
        return False
    xq, xs = x_fp8[0], x_fp8[1]
    return (
        xq.dim() == 2
        and tuple(xq.shape) == (m, QKV_SHAPE[1])
        and xq.dtype == F8
        and xq.is_contiguous()
        and xs.numel() == m
        and xs.dtype == torch.float32
        and xs.is_contiguous()
    )


def _bf16_rows_ok(x, k: int, rows) -> bool:
    return (
        x.dim() == 2
        and x.shape[0] in rows
        and x.shape[1] == k
        and x.dtype == torch.bfloat16
    )


def o_applies(x, fp8_weight) -> bool:
    """Whether ``verify_o`` serves this call: BF16 rows in O_ROWS and the O weight's row-major FP8 copy."""
    return _bf16_rows_ok(x, O_SHAPE[1], O_ROWS) and fp8_weight_ok(fp8_weight, O_SHAPE)


def unpool_applies(x, preshuffle_weight) -> bool:
    """Whether ``verify_unpool`` serves this call: BF16 rows in UNPOOL_ROWS, the unpooler's preshuffled FP8 copy, and
    an aiter whose FlyDSL preshuffle GEMM accepts the tuned kernel names (else the caller keeps its route)."""
    if not _bf16_rows_ok(x, UNPOOL_SHAPE[1], UNPOOL_ROWS) or preshuffle_weight is None:
        return False
    wsh, ws = preshuffle_weight
    return (
        tuple(wsh.shape) == UNPOOL_SHAPE
        and wsh.dtype == F8
        and wsh.is_contiguous()
        and ws.numel() == UNPOOL_SHAPE[0]
        and ws.dtype == torch.float32
        and ws.is_contiguous()
        and flydsl_available()
    )


def verify_qkv(x_fp8, fp8_weight):
    return fp8_gemm_streamk(x_fp8[0], x_fp8[1], fp8_weight[0], fp8_weight[1])


def verify_o(x, fp8_weight):
    xq, xs = quantize_rows_fp8(x)
    return fp8_scaled_gemm(xq, xs, fp8_weight[0], fp8_weight[1], O_TRITON[x.shape[0]])


def flydsl_available() -> bool:
    """Whether this aiter runs the unpooler's FlyDSL launches (else the unpooler keeps its route)."""
    return _flydsl_bpreshuffle() is not None


@functools.cache
def _flydsl_bpreshuffle():
    """aiter's FlyDSL preshuffle GEMM, or None when this aiter lacks it or cannot parse every UNPOOL_FLYDSL name
    (the scheduler token needs an aiter whose _parse_flydsl_kernel_name reads it). An older aiter whose parser
    rejects or raises on a name leaves the unpooler on its route with a warning instead of failing the load."""
    try:
        from aiter.ops.gemm_op_a8w8 import (
            _parse_flydsl_kernel_name,
            gemm_a8w8_bpreshuffle_flydsl,
        )

        unparsed = [
            n for n in UNPOOL_FLYDSL.values() if _parse_flydsl_kernel_name(n) is None
        ]
    except Exception as e:
        unparsed, reason = None, f"{type(e).__name__}: {e}"
    else:
        reason = f"it cannot parse {sorted(set(unparsed))}"
    if unparsed is None or unparsed:
        logger.warning(
            "SGLANG_ROCM_MUSE_VERIFY_DENSE_FP8: the unpooler keeps its route (needs aiter's FlyDSL preshuffle GEMM "
            "with the tuned launch names; %s)",
            reason,
        )
        return None
    return gemm_a8w8_bpreshuffle_flydsl


def verify_unpool(x, preshuffle_weight):
    m = x.shape[0]
    xq, xs = quantize_rows_fp8(x)
    wsh, ws = preshuffle_weight
    y = torch.empty((m, wsh.shape[0]), dtype=torch.bfloat16, device=x.device)
    _flydsl_bpreshuffle()(
        xq, wsh, xs.view(-1, 1), ws.view(-1, 1), y, {"kernelName": UNPOOL_FLYDSL[m]}
    )
    return y


@torch.no_grad()
def warm(device) -> None:
    """Compile every (projection, rows) launch before CUDA graph capture, on zero operands of the served shapes and
    dtypes (Triton and FlyDSL specialize on shapes, dtypes and alignment, not on values)."""
    for proj, ((n, k), rows) in _ROUTES.items():
        if proj == "unpool" and not flydsl_available():
            continue
        wq = torch.zeros((n, k), device=device, dtype=F8)
        ws = torch.ones((n,), device=device, dtype=torch.float32)
        if proj == "unpool":
            from aiter.ops.shuffle import shuffle_weight

            # The layout of the preshuffled copy (_prepare_verify_dense_unpool in rocm_muse_spark/model.py).
            wq = shuffle_weight(wq, layout=(16, 16))
        for m in rows:
            x = torch.zeros((m, k), device=device, dtype=torch.bfloat16)
            if proj == "qkv":
                ones = torch.ones((m,), device=device, dtype=torch.float32)
                verify_qkv((x.to(F8), ones), (wq, ws))
            elif proj == "o":
                verify_o(x, (wq, ws))
            else:
                verify_unpool(x, (wq, ws))
        del wq, ws
    torch.cuda.synchronize(device)
