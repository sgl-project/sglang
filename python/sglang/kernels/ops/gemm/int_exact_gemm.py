"""Exact int8 GEMM of the int_exact recipe (quantization="int_exact").

out = ((acc.f32 * sa[m]) * sw[n]) (+ bias[n]), rounded once to the output dtype, where acc
is the exact int32 product of int8 rows a8 [M, K] (row scales sa) and K-contiguous int8
weights w8 [N, K] (channel scales sw). Integer sums do not depend on tiling or on how K is
split, so the result is the same bits for any batch, tile configuration or device.

Coverage: ROCm (CUDA not yet verified). The self-cleaning atomic split-K (decode, M <= 16) uses an AMD
instruction to order its atomics and runs on ROCm only; elsewhere decode takes the
two-launch split-K, which gives the same bits.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

# Sums of int8 x int8 products stay in int32 for up to this many terms: 127 * 127 * n < 2^31.
INT32_SAFE_TERMS = (2**31 - 1) // (127 * 127)

# Split-K limits; the caller sizes its workspaces with them.
SPLIT_K_MAX_M = 64
SPLIT_K_MAX_SPLITS = 8
# The atomic split-K pays four atomics per element: a gain up to 16 rows (measured on
# MI350X, Qwen3-8B decode: +3% at batch 1, -14% at batch 64).
ATOMIC_SPLIT_K_MAX_M = 16


def split_k_workspace_numel(n: int) -> int:
    """int32 elements of the two-launch split-K workspace for outputs up to n wide."""
    return SPLIT_K_MAX_SPLITS * SPLIT_K_MAX_M * n


def atomic_split_k_workspace_shape(n: int) -> tuple:
    """Shape of the zeroed int32 workspace (sums, counts) of the atomic split-K."""
    return (2, SPLIT_K_MAX_M * n)


@triton.jit
def _after(v):
    """1, produced only once v has arrived, so an atomic that uses it is issued after the
    atomic that returned v (AMD only). Release / acquire would also order them but flush
    the L2 per program."""
    return tl.inline_asm_elementwise(
        "v_mov_b32 $0, 1", "=v,v", [v], dtype=tl.int32, is_pure=True, pack=1
    )


@triton.jit
def _sk_last(WSP, CNTP, part, mask, nsplit):
    """Add this split's part, then count it (after the add returned). The split counting
    last reads the sum, returns it with its mask, and takes it back out of WS and CNT so
    both are zero for the next call. Integer adds: the sum is exact in any order."""
    old = tl.atomic_add(WSP, part, mask=mask, sem="relaxed")
    cnt = tl.atomic_add(CNTP, _after(old.to(tl.int32)), mask=mask, sem="relaxed")
    mask = mask & (cnt == nsplit - 1)
    tot = tl.atomic_add(WSP, tl.zeros_like(part), mask=mask, sem="relaxed")
    tl.atomic_add(WSP, -tot, mask=mask, sem="relaxed")
    tl.atomic_add(
        CNTP, tl.full(cnt.shape, 0, tl.int32) - nsplit, mask=mask, sem="relaxed"
    )
    return tot, mask


# M unspecialized: a new row count must not compile a new variant mid-serving. KCH stays
# specialized: its divisibility lets the K-tile loads vectorize.
@triton.jit(do_not_specialize=["M"])
def _int_exact_gemm_kernel(
    A,
    B,
    C,
    SA,
    SB,
    WS,
    M,
    N,
    K,
    KCH,
    sam,
    sbn,
    scm,
    STORE_PART: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN_K: tl.constexpr,
    BIAS=None,
    HAS_B: tl.constexpr = False,
    CNT=None,
    ATOMIC: tl.constexpr = False,
):
    """One (M tile, N tile, K split). STORE_PART: the split's int32 partial goes to
    WS[split, m, n] for _int_exact_gemm_sum. ATOMIC: the splits add into WS[m, n] and the
    last one applies the epilogue (_sk_last). Otherwise the epilogue directly."""
    pm, pn, ps = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)
    rn = (pn * BN + tl.arange(0, BN)).to(tl.int64)
    rk = tl.arange(0, BK)
    acc = tl.zeros([BM, BN], tl.int32)
    lo = ps * KCH
    hi = tl.minimum(K, lo + KCH)
    for k0 in range(lo, hi, BK):
        kk = k0 + rk
        if EVEN_K:
            a = tl.load(
                A + rm[:, None] * sam + kk[None, :], mask=rm[:, None] < M, other=0
            )
            b = tl.load(
                B + rn[:, None] * sbn + kk[None, :], mask=rn[:, None] < N, other=0
            )
        else:
            a = tl.load(
                A + rm[:, None] * sam + kk[None, :],
                mask=(rm[:, None] < M) & (kk[None, :] < hi),
                other=0,
            )
            b = tl.load(
                B + rn[:, None] * sbn + kk[None, :],
                mask=(rn[:, None] < N) & (kk[None, :] < hi),
                other=0,
            )
        acc += tl.dot(a, tl.trans(b), out_dtype=tl.int32)
    cmask = (rm[:, None] < M) & (rn[None, :] < N)
    off = rm[:, None] * N + rn[None, :]
    if ATOMIC:
        acc, cmask = _sk_last(WS + off, CNT + off, acc, cmask, tl.num_programs(2))
    if STORE_PART:
        tl.store(WS + ps * M * N + off, acc, mask=cmask)
    else:
        sa = tl.load(SA + rm, mask=rm < M, other=1.0)
        sb = tl.load(SB + rn, mask=rn < N, other=1.0)
        out = (acc.to(tl.float32) * sa[:, None]) * sb[None, :]
        if HAS_B:  # a linear layer's bias, added in fp32 after the dequantization
            out = (
                out + tl.load(BIAS + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
            )
        tl.store(
            C + rm[:, None] * scm + rn[None, :], out.to(C.dtype.element_ty), mask=cmask
        )


@triton.jit
def _int_exact_gemm_sum(
    WS,
    C,
    SA,
    SB,
    M,
    N,
    scm,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
    BIAS=None,
    HAS_B: tl.constexpr = False,
):
    """Sum the splits' int32 partials (a separate launch: no atomics, no ordering) and
    apply the same epilogue as _int_exact_gemm_kernel."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    msk = i < M * N
    m, n = i // N, i % N
    acc = tl.zeros([BLOCK], tl.int32)
    for s in tl.static_range(SPLIT):
        acc += tl.load(WS + s * M * N + i, mask=msk, other=0)
    out = (acc.to(tl.float32) * tl.load(SA + m, mask=msk, other=1.0)) * tl.load(
        SB + n, mask=msk, other=1.0
    )
    if HAS_B:
        out = out + tl.load(BIAS + n, mask=msk, other=0.0).to(tl.float32)
    tl.store(C + m * scm + n, out.to(C.dtype.element_ty), mask=msk)


def _config(M: int, N: int, K: int) -> tuple:
    """(BM, BN, BK, warps, stages, split), measured with cold weights under CUDA graphs on
    MI350X (Qwen3-8B and phi-4 shapes): narrow N tiles and enough K splits for ~1,024
    programs at decode sizes, 128 x 128 tiles for prefill."""
    if M <= 16:
        BM, BN, target = 16, (16 if N <= 8192 else 32), 1024
        BK, nw, ns = (512, 2, 1) if N >= 65536 else (256, 2 if N >= 16384 else 4, 2)
    elif M <= 64:
        BM, target = (32 if M <= 32 else 64), 512
        BN = 128 if N >= 65536 else (64 if N >= 16384 or K >= 8192 else 32)
        BK, nw, ns = 256, 4, (1 if N >= 65536 else 2)
    elif M <= 256:
        return (64, 64, 256, 4, 2, 1) if N < 16384 else (128, 128, 128, 4, 2, 1)
    else:
        return 128, 128, (256 if K >= 8192 and M <= 1024 else 128), 4, 2, 1
    split = 1
    while (
        split < SPLIT_K_MAX_SPLITS
        and triton.cdiv(N, BN) * split < target
        and K // (2 * split) >= BK
    ):
        split *= 2
    return BM, BN, BK, nw, ns, split


def int_exact_gemm(
    a8: torch.Tensor,
    sa: torch.Tensor,
    w8: torch.Tensor,
    sw: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    bias: Optional[torch.Tensor] = None,
    split_workspace: Optional[torch.Tensor] = None,
    atomic_workspace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """a8 [M, K] int8 (sa [M] fp32) times w8 [N, K] int8 (sw [N] fp32) -> [M, N] out_dtype.

    split_workspace (int32, split_k_workspace_numel(N) or more) enables the two-launch
    split-K for small M; atomic_workspace (zeroed int32, atomic_split_k_workspace_shape(N)
    or wider, left zero) enables the one-launch split-K on ROCm. Both are optional and
    none changes a bit of the result."""
    M, K = a8.shape
    N = w8.shape[0]
    assert K <= INT32_SAFE_TERMS, f"int_exact: K = {K} could overflow the int32 sums"
    BM, BN, BK, nw, ns, split = _config(M, N, K)
    atomic = (
        torch.version.hip is not None
        and atomic_workspace is not None
        and M <= ATOMIC_SPLIT_K_MAX_M
        and atomic_workspace.shape[1] >= M * N
    )
    if (
        split > 1
        and not atomic
        and (
            M > SPLIT_K_MAX_M
            or split_workspace is None
            or split_workspace.numel() < split * M * N
        )
    ):
        split = 1
    kch = triton.cdiv(triton.cdiv(K, split), BK) * BK
    split = triton.cdiv(K, kch)
    atomic = atomic and split > 1
    c = torch.empty(M, N, dtype=out_dtype, device=a8.device)
    if M == 0:
        return c
    ws = atomic_workspace[0] if atomic else (split_workspace if split > 1 else c)
    b = bias if bias is not None else sw
    _int_exact_gemm_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN), split)](
        a8,
        w8,
        c,
        sa,
        sw,
        ws,
        M,
        N,
        K,
        kch,
        a8.stride(0),
        w8.stride(0),
        c.stride(0),
        STORE_PART=split > 1 and not atomic,
        BM=BM,
        BN=BN,
        BK=BK,
        EVEN_K=K % BK == 0 and kch % BK == 0,
        BIAS=b,
        HAS_B=bias is not None,
        CNT=atomic_workspace[1] if atomic else ws,
        ATOMIC=atomic,
        enable_fp_fusion=False,
        num_warps=nw,
        num_stages=ns,
    )
    if split > 1 and not atomic:
        _int_exact_gemm_sum[(triton.cdiv(M * N, 1024),)](
            ws,
            c,
            sa,
            sw,
            M,
            N,
            c.stride(0),
            SPLIT=split,
            BLOCK=1024,
            BIAS=b,
            HAS_B=bias is not None,
            enable_fp_fusion=False,
        )
    return c
