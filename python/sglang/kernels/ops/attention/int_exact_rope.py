"""Exact RoPE and QK-norm + RoPE of the int_exact recipe (quantization="int_exact").

RoPE: (x1 * cos) - (x2 * sin) and (x2 * cos) + (x1 * sin) in fp32, rounded once, with a
cos / sin table [positions, rotary_dim] (cos | sin) that the caller builds on the CPU so it
is the same on every device; the unrotated tail of a head is copied. QK-norm + RoPE: the
exact RMSNorm of each head (as int_exact_rmsnorm) followed by that RoPE, in one pass.

Coverage: any float dtype; neox and adjacent pairs; rotary_dim a power of two >= 4; ROCm
(HIP_ONLY). Layouts the kernel does not take return None (int_exact_rope); the caller then
uses int_exact_rope_torch, which is the same definition in torch ops.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import div_rn, rsqrt_portable, tree_sum


@triton.jit
def _int_exact_rope_kernel(
    QX,
    KX,
    QY,
    KY,
    TAB,
    POS,
    stride_q,
    stride_k,
    NQ,
    NH,
    HS: tl.constexpr,
    RD: tl.constexpr,
    PP: tl.constexpr,
    NEOX: tl.constexpr,
):
    """One (token, head) row of q or k: heads [0, NQ) are q, [NQ, NH) are k."""
    i = tl.program_id(0).to(tl.int64)
    tok, hd = i // NH, i % NH
    # q or k chosen by masks rather than a branch over pointers, which fails to compile for
    # some stride specializations.
    isq = hd < NQ
    hh = tl.where(isq, hd, hd - NQ)
    so = tl.where(isq, tok * stride_q + hh * HS, tok * stride_k + hh * HS)
    do = tl.where(isq, tok * (NQ * HS) + hh * HS, tok * ((NH - NQ) * HS) + hh * HS)
    isk = hd >= NQ
    HALF: tl.constexpr = RD // 2
    c = tl.arange(0, HALF)
    if NEOX:
        i1, i2 = c, HALF + c
    else:
        i1, i2 = 2 * c, 2 * c + 1
    # tl.where, not a sum, picks the loaded value: a sum would turn -0 into +0.
    x1 = tl.where(
        isq,
        tl.load(QX + so + i1, mask=isq & (c >= 0), other=0.0),
        tl.load(KX + so + i1, mask=isk & (c >= 0), other=0.0),
    ).to(tl.float32)
    x2 = tl.where(
        isq,
        tl.load(QX + so + i2, mask=isq & (c >= 0), other=0.0),
        tl.load(KX + so + i2, mask=isk & (c >= 0), other=0.0),
    ).to(tl.float32)
    pos = tl.load(POS + tok).to(tl.int64)
    cos = tl.load(TAB + pos * RD + c)
    sin = tl.load(TAB + pos * RD + HALF + c)
    y1 = ((x1 * cos) - (x2 * sin)).to(QY.dtype.element_ty)
    y2 = ((x2 * cos) + (x1 * sin)).to(QY.dtype.element_ty)
    tl.store(QY + do + i1, y1, mask=isq & (c >= 0))
    tl.store(KY + do + i1, y1, mask=isk & (c >= 0))
    tl.store(QY + do + i2, y2, mask=isq & (c >= 0))
    tl.store(KY + do + i2, y2, mask=isk & (c >= 0))
    if PP > 0:
        p = RD + tl.arange(0, PP)
        m = p < HS
        t = tl.where(
            isq,
            tl.load(QX + so + p, mask=m & isq, other=0.0),
            tl.load(KX + so + p, mask=m & isk, other=0.0),
        )
        tl.store(QY + do + p, t, mask=m & isq)
        tl.store(KY + do + p, t, mask=m & isk)


def _rows(x: torch.Tensor, head_size: int) -> Optional[Tuple[int, int]]:
    """(row stride, heads) of x when every token's heads are one contiguous run of
    head_size-wide rows, else None."""
    if x.dim() == 2 and x.stride(1) == 1 and x.shape[1] % head_size == 0:
        return x.stride(0), x.shape[1] // head_size
    if (
        x.dim() == 3
        and x.stride(2) == 1
        and x.stride(1) == head_size
        and x.shape[2] == head_size
    ):
        return x.stride(0), x.shape[1]
    return None


def int_exact_rope(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin: torch.Tensor,
    *,
    head_size: int,
    rotary_dim: int,
    is_neox_style: bool,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Exact RoPE of q and k in one launch: new contiguous tensors of their shapes, or None
    when the layout is not one the kernel takes. positions [tokens]; cos_sin fp32."""
    n, hs, rd = positions.shape[0], head_size, rotary_dim
    rq, rk = _rows(query, hs), _rows(key, hs)
    if (
        rq is None
        or rk is None
        or query.shape[0] != n
        or key.shape[0] != n
        or query.dtype != key.dtype
        or rd < 4
        or rd & (rd - 1)
        or rd > hs
    ):
        return None
    qy = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    ky = torch.empty(key.shape, dtype=key.dtype, device=key.device)
    if n:
        _int_exact_rope_kernel[(n * (rq[1] + rk[1]),)](
            query,
            key,
            qy,
            ky,
            cos_sin,
            positions,
            rq[0],
            rk[0],
            rq[1],
            rq[1] + rk[1],
            HS=hs,
            RD=rd,
            PP=triton.next_power_of_2(hs - rd) if hs > rd else 0,
            NEOX=is_neox_style,
            enable_fp_fusion=False,
        )
    return qy, ky


def int_exact_rope_torch(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin: torch.Tensor,
    *,
    head_size: int,
    rotary_dim: int,
    is_neox_style: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The exact RoPE as elementwise torch ops: the definition int_exact_rope equals."""
    n = positions.shape[0]
    cos, sin = cos_sin.index_select(0, positions).chunk(2, dim=-1)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    h = rotary_dim // 2

    def rot(x):
        shp, dt = x.shape, x.dtype
        x = x.view(n, -1, head_size)
        xr, xp = x[..., :rotary_dim].to(torch.float32), x[..., rotary_dim:]
        if is_neox_style:
            x1, x2 = xr[..., :h], xr[..., h:]
            o = torch.cat(((x1 * cos) - (x2 * sin), (x2 * cos) + (x1 * sin)), dim=-1)
        else:
            x1, x2 = xr[..., 0::2], xr[..., 1::2]
            o = torch.stack(
                ((x1 * cos) - (x2 * sin), (x2 * cos) + (x1 * sin)), dim=-1
            ).flatten(-2)
        return torch.cat((o.to(dt), xp), dim=-1).reshape(shp)

    return rot(query), rot(key)


@triton.jit
def _int_exact_qk_norm_rope_kernel(
    X, W, TAB, POS, Y, stride_x, NH, eps, D: tl.constexpr, LOG2H: tl.constexpr
):
    """Exact RMSNorm of one (token, head) row, then the exact neox RoPE (rotary_dim = D):
    the same operations in the same order as the two ops apart. The tree's first level
    pairs element j with j + D / 2, which is x1 * x1 + x2 * x2 here."""
    i = tl.program_id(0).to(tl.int64)
    tok, hd = i // NH, i % NH
    HALF: tl.constexpr = D // 2
    c = tl.arange(0, HALF)
    base = X + tok * stride_x + hd * D
    x1 = tl.load(base + c).to(tl.float32)
    x2 = tl.load(base + HALF + c).to(tl.float32)
    ss = tree_sum(x1 * x1 + x2 * x2, HALF, LOG2H)
    r = rsqrt_portable(div_rn(ss, tl.zeros_like(ss) + D) + eps)
    y1 = (
        ((x1 * r) * tl.load(W + c).to(tl.float32)).to(Y.dtype.element_ty).to(tl.float32)
    )
    y2 = (
        ((x2 * r) * tl.load(W + HALF + c).to(tl.float32))
        .to(Y.dtype.element_ty)
        .to(tl.float32)
    )
    pos = tl.load(POS + tok).to(tl.int64)
    cos = tl.load(TAB + pos * D + c)
    sin = tl.load(TAB + pos * D + HALF + c)
    tl.store(Y + i * D + c, ((y1 * cos) - (y2 * sin)).to(Y.dtype.element_ty))
    tl.store(Y + i * D + HALF + c, ((y2 * cos) + (y1 * sin)).to(Y.dtype.element_ty))


def int_exact_qk_norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    """x [tokens, heads * head_dim] (rows may be strided) -> a new contiguous tensor of the
    same shape. head_dim a power of two >= 4; neox RoPE over the whole head."""
    T = x.shape[0]
    nh = x.shape[1] // head_dim
    y = torch.empty(T, nh * head_dim, dtype=x.dtype, device=x.device)
    if T:
        # One wavefront per head: the same bits as 4 warps and faster from 64 rows.
        _int_exact_qk_norm_rope_kernel[(T * nh,)](
            x,
            weight,
            cos_sin,
            positions,
            y,
            x.stride(0),
            nh,
            eps,
            D=head_dim,
            LOG2H=(head_dim // 2).bit_length() - 1,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return y
