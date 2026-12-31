"""Decode-width GEMV against W8 weights (int8, UE8M0 block-32 scales).

Dense trunk weights are kept in BF16 for prefill, plus a packed int8 copy with
one power-of-two UE8M0 scale per 32 K elements that the bandwidth-bound decode
GEMV reads instead. Weight bytes per token drop by 2/1.03125, and dequant is a
single int8->float32 convert plus a per-group scale multiply on the reduced
tile. int8/q per-32 has ~0.8% relative weight error vs ~2.7% for e4m3 at the
same storage size, and unlike a native fp8 load it does not rely on fp8
conversion instructions (Triton on gfx1151 lowers those 2-3x slower).
"""

import torch
import triton
import triton.language as tl

_MX_BLOCK = 32
_INT8_MAX = 127.0


@triton.jit
def _decode_ue8m0(scale_b):
    """UE8M0 scale byte -> float32 (the byte is the biased fp32 exponent)."""
    return (scale_b.to(tl.int32) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _fp8w_block32_gemv_kernel(
    X,
    W,
    S,
    Y,
    M,
    N,
    K,
    stride_xm,
    stride_ym,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BN + tl.arange(0, BN)
    rmask = rows < N
    rows64 = rows.to(tl.int64)
    cols = tl.arange(0, BK)
    gcols = tl.arange(0, BK // 32)
    mrows = tl.arange(0, BM)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    num_groups = K // 32
    for k0 in tl.range(0, K, BK):
        k = k0 + cols
        kmask = k < K
        w = tl.load(
            W + rows64[:, None] * K + k[None, :],
            mask=rmask[:, None] & kmask[None, :],
            other=0,
        ).to(tl.float32)
        g = k0 // 32 + gcols
        s = _decode_ue8m0(
            tl.load(
                S + rows64[:, None] * num_groups + g[None, :],
                mask=rmask[:, None] & (g[None, :] < num_groups),
                other=127,
            )
        )
        for i in tl.static_range(BM):
            xi = tl.load(
                X + i * stride_xm + k,
                mask=(i < M) & kmask,
                other=0.0,
            ).to(tl.float32)
            prod = tl.reshape(w * xi[None, :], (BN, BK // 32, 32))
            part = tl.sum(tl.sum(prod, axis=2) * s, axis=1)
            acc += tl.where(mrows[:, None] == i, part[None, :], 0.0)
    out = acc.to(Y.dtype.element_ty)
    omask = (mrows[:, None] < M) & rmask[None, :]
    tl.store(
        Y + mrows[:, None].to(tl.int64) * stride_ym + rows64[None, :],
        out,
        mask=omask,
    )


@triton.jit
def _bf16_gemv_fp32_kernel(
    X,
    W,
    Y,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_ym,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BN + tl.arange(0, BN)
    rmask = rows < N
    rows64 = rows.to(tl.int64)
    cols = tl.arange(0, BK)
    mrows = tl.arange(0, BM)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, K, BK):
        k = k0 + cols
        kmask = k < K
        w = tl.load(
            W + rows64[:, None] * stride_wn + k[None, :],
            mask=rmask[:, None] & kmask[None, :],
            other=0.0,
        ).to(tl.float32)
        for i in tl.static_range(BM):
            xi = tl.load(
                X + i * stride_xm + k,
                mask=(i < M) & kmask,
                other=0.0,
            ).to(tl.float32)
            part = tl.sum(w * xi[None, :], axis=1)
            acc += tl.where(mrows[:, None] == i, part[None, :], 0.0)
    omask = (mrows[:, None] < M) & rmask[None, :]
    tl.store(
        Y + mrows[:, None].to(tl.int64) * stride_ym + rows64[None, :],
        acc,
        mask=omask,
    )


def bf16_gemv_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x [M, K] bf16 @ weight [N, K] bf16 -> [M, N] fp32 for tiny decode rows
    (MoE router gate), avoiding a hipBLASLt launch that starves under the
    decode memory load."""
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m, k = x2.shape
    n = weight.shape[0]
    y = torch.empty((m, n), dtype=torch.float32, device=x.device)
    if m == 0 or m > 8:
        raise ValueError(f"bf16_gemv_fp32 supports 1 <= M <= 8, got {m}")
    bm = 1 if m == 1 else triton.next_power_of_2(m)
    bn, bk = 16, 512
    _bf16_gemv_fp32_kernel[(triton.cdiv(n, bn),)](
        x2,
        weight,
        y,
        m,
        n,
        k,
        x2.stride(0),
        weight.stride(0),
        y.stride(0),
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=4,
        num_stages=2,
    )
    return y.view(*x.shape[:-1], n)


def quantize_fp8w_block32(weight: torch.Tensor):
    """BF16 [N, K] -> (uint8 e4m3 [N, K], uint8 UE8M0 [N, K // 32]).

    Per 32-element group: scale = 2 ** ceil(log2(amax / 448)), q = round(w / scale).
    Computed in row chunks so a 262144-row lm_head does not materialize a full
    float32 copy.
    """
    if weight.dim() != 2 or weight.shape[1] % _MX_BLOCK:
        raise ValueError(
            f"fp8w needs [N, K] with K % 32 == 0, got {tuple(weight.shape)}"
        )
    n, k = weight.shape
    w = weight.detach().contiguous()
    q = torch.empty((n, k), dtype=torch.int8, device=w.device)
    scale_u8 = torch.empty((n, k // _MX_BLOCK), dtype=torch.uint8, device=w.device)
    chunk = max(1, (8 * 1024 * 1024) // k)
    for r0 in range(0, n, chunk):
        r1 = min(r0 + chunk, n)
        wf = w[r0:r1].to(torch.float32).reshape(r1 - r0, k // _MX_BLOCK, _MX_BLOCK)
        amax = wf.abs().amax(dim=-1)
        ratio = (amax / _INT8_MAX).clamp_min(2.0**-126)
        bits = ratio.view(torch.int32)
        exp = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
        exp = exp.clamp(-126, 127)
        scale_u8[r0:r1] = (exp + 127).to(torch.uint8)
        scale = (exp + 127).to(torch.int32).__lshift__(23).view(torch.float32)
        qf = torch.round(wf / scale.unsqueeze(-1)).clamp(-_INT8_MAX, _INT8_MAX)
        q[r0:r1] = qf.to(torch.int8).reshape(r1 - r0, k)
    return q, scale_u8


def _tile_config(n: int):
    """Tuned on gfx1151: wide rows (GDP in_proj, lm_head) and small-N projections
    (which otherwise underfill 40 CUs) want 16x1024 w4; mid rows 32x512 w4."""
    if n >= 8192 or n <= 1024:
        return 16, 1024, 4
    return 32, 512, 4


def fp8w_block32_gemv(
    x: torch.Tensor,
    w_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    out: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
):
    """x [M, K] bf16 @ w_i8 [N, K] (int8 + UE8M0 g32) -> [M, N] bf16/fp32."""
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m, k = x2.shape
    n = w_u8.shape[0]
    out_dtype = dtype if dtype is not None else x.dtype
    if out is None:
        y = torch.empty((m, n), dtype=out_dtype, device=x.device)
    else:
        y = out
    if m == 0 or m > 8:
        raise ValueError(f"fp8w_block32_gemv supports 1 <= M <= 8, got {m}")
    bm = 1 if m == 1 else triton.next_power_of_2(m)
    bn, bk, num_warps = _tile_config(n)
    _fp8w_block32_gemv_kernel[(triton.cdiv(n, bn),)](
        x2,
        w_u8,
        scale_u8,
        y,
        m,
        n,
        k,
        x2.stride(0),
        y.stride(0),
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=num_warps,
        num_stages=2,
    )
    if out is not None:
        return out
    return y.view(*x.shape[:-1], n)
