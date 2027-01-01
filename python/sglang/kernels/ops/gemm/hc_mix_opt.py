"""HC norm + low-rank mix (+ the previous combine) for up to 384 rows, without atomics.

On gfx1250 a kernel inside a CUDA graph costs about 1.3 us to launch plus about 1 us per
dependent round trip to memory, and an acq_rel atomic ticket shared by a few hundred
programs costs tens of us. ``hc_mix_twopass`` pays for a ticket per tile and for three
dependent round trips in its split-K tail. Here no kernel uses atomics, and every kernel
issues all of its loads before it computes anything: the compiler waits on a load at its
first use, and a dot stages its operands through LDS behind a barrier, so loads written
next to their use (or in a K loop) become a chain of round trips.

The down and up kernels are Gluon kernels for gfx1250 (``hc_mix_gluon.py``: Tensor Data Mover
copies, the cold weights last); the reduce kernel is Triton.

* down: grid (N block [+ one inject block], K split, row block). A split covers part of
  one branch, so the per-branch sum of squares of the raw residual is complete per split
  group and the RMSNorm folds in: the GEMM runs on ``h * (1 + w)`` and the reduction scales
  each split by its branch's ``rsqrt(mean(h^2) + eps)``. With a pending combine, the
  program first forms ``h + 2 sigmoid(g / HC) * y`` (the previous stage's write-back,
  BF16-rounded); N block i stores K chunk i of it.
* reduce (only above ``_CFG["UP_REDUCE_MAX_ROWS"]`` rows): sums the split partials once
  into ``t = SiLU(down / HC)`` (BF16), the per-branch rstd and the inject logits.
* up: grid (HS / column block, row block): the up projection with the sigmoid gate and the
  branch mean on the normed residual. For few rows it reduces the down partials itself
  (the launch boundary is the grid-wide sync) and its program 0 finishes the inject logits.

Numerics follow ``hc_mix_twopass`` with ``norm_weight``: ``h * (1 + w)`` is rounded to
BF16 before the GEMM instead of ``h * rstd * (1 + w)``.
"""

from __future__ import annotations

import importlib
from functools import lru_cache

import torch
import triton
import triton.language as tl

# Up to here the split-K down kernel beats the old path (47 vs 60 us per stage at 350 rows);
# from 512 rows on the old path's BLAS GEMMs win. ``hc_mix_opt_prefill``
# takes over earlier for the operands it accepts.
MAX_ROWS = 384


def _split_pow2(n: int) -> tuple[int, int]:
    """n = a + b with a the largest power of two <= n; b must be 0 or a power of two."""
    a = 1 << (n.bit_length() - 1)
    b = n - a
    if b & (b - 1):
        raise ValueError(f"{n} is not a sum of two powers of two")
    return a, b


@triton.jit
def _hcx_scales(
    sq,
    HS: tl.constexpr,
    HC: tl.constexpr,
    S: tl.constexpr,
    S_P2: tl.constexpr,
    SPB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    eps,
):
    """From the per-split sums of squares [S_P2, BLOCK_M]: the branch's rstd per split and
    row [S_P2, BLOCK_M], and per row and branch [BLOCK_M, HC]."""
    offs_s = tl.arange(0, S_P2)
    mask_s = offs_s < S
    s_branch = offs_s // SPB
    offs_c = tl.arange(0, HC)
    scale = tl.zeros((S_P2, BLOCK_M), dtype=tl.float32)
    rstd_c = tl.zeros((BLOCK_M, HC), dtype=tl.float32)
    for b in tl.static_range(HC):
        in_b = (s_branch == b) & mask_s
        rstd = tl.rsqrt(tl.sum(tl.where(in_b[:, None], sq, 0.0), axis=0) / HS + eps)
        scale = tl.where(in_b[:, None], rstd[None, :], scale)
        rstd_c = tl.where(offs_c[None, :] == b, rstd[:, None], rstd_c)
    return scale, rstd_c


@triton.jit
def _hcx_load_sq(ss_ptr, rows, mask_m, part_rows, S: tl.constexpr, S_P2: tl.constexpr):
    offs_s = tl.arange(0, S_P2)
    return tl.load(
        ss_ptr + offs_s[:, None] * part_rows + rows[None, :],
        mask=(offs_s < S)[:, None] & mask_m[None, :],
        other=0.0,
    )


@triton.jit
def _hcx_load_part(
    part_ptr,
    rows64,
    mask_m,
    part_rows,
    col0,
    S: tl.constexpr,
    S_P2: tl.constexpr,
    NP: tl.constexpr,
    WIDTH: tl.constexpr,
):
    """part[s, m, col0:col0 + WIDTH] for all splits, [S_P2, BLOCK_M, WIDTH]."""
    offs_s = tl.arange(0, S_P2)
    c = col0 + tl.arange(0, WIDTH)
    return tl.load(
        part_ptr
        + (offs_s[:, None, None] * part_rows + rows64[None, :, None]) * NP
        + c[None, None, :],
        mask=(offs_s < S)[:, None, None] & mask_m[None, :, None],
        other=0.0,
    )


@triton.jit
def _hcx_t(p, scale, inv_hc):
    """SiLU(sum_s scale[s, m] * p[s, m, :] / HC), FP32."""
    a = tl.sum(p * scale[:, :, None], axis=0) * inv_hc
    return a * tl.sigmoid(a)


@triton.jit(do_not_specialize=["num_rows"])
def _hcx_reduce_kernel(
    part_ptr,
    ss_ptr,
    t_ptr,
    rstd_ptr,
    g_ptr,
    num_rows,
    part_rows,
    inv_hc,
    eps,
    HS: tl.constexpr,
    HC: tl.constexpr,
    R: tl.constexpr,
    NI: tl.constexpr,
    S: tl.constexpr,
    S_P2: tl.constexpr,
    SPB: tl.constexpr,
    NP: tl.constexpr,
    G_COL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """grid (row block, R / BLOCK_R + 1): t chunks; the last column of programs writes the
    per-branch rstd and the inject logits."""
    mb = tl.program_id(0)
    rc = tl.program_id(1)
    rows = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rows < num_rows
    rows64 = rows.to(tl.int64)
    offs_c = tl.arange(0, HC)
    sq = _hcx_load_sq(ss_ptr, rows, mask_m, part_rows, S, S_P2)
    if rc * BLOCK_R < R:
        p = _hcx_load_part(
            part_ptr, rows64, mask_m, part_rows, rc * BLOCK_R, S, S_P2, NP, BLOCK_R
        )
        scale, rstd_c = _hcx_scales(sq, HS, HC, S, S_P2, SPB, BLOCK_M, eps)
        t = _hcx_t(p, scale, inv_hc)
        r = rc * BLOCK_R + tl.arange(0, BLOCK_R)
        tl.store(
            t_ptr + rows64[:, None] * R + r[None, :],
            t.to(t_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
    else:
        if NI > 0:
            pg = _hcx_load_part(
                part_ptr, rows64, mask_m, part_rows, G_COL, S, S_P2, NP, HC
            )
        scale, rstd_c = _hcx_scales(sq, HS, HC, S, S_P2, SPB, BLOCK_M, eps)
        tl.store(
            rstd_ptr + rows[:, None] * HC + offs_c[None, :],
            rstd_c,
            mask=mask_m[:, None],
        )
        if NI > 0:
            g = tl.sum(pg * scale[:, :, None], axis=0)
            tl.store(
                g_ptr + rows[:, None] * HC + offs_c[None, :], g, mask=mask_m[:, None]
            )


# Tuned on MI455 (gfx1250) at K=10240, R=320, HS=2560 with cold weights.
_CFG = dict(
    RC=64,
    BK=256,
    # Down tiles: (from this many rows on, splits per branch, N block, row block). A program
    # loads N block x K split of weights and row block x K split of activations, and every N
    # block loads the activations again: a wide, shallow tile reads the least. The up kernel
    # can only reduce a power of two of splits (UP_REDUCE_MAX_ROWS), hence 2 splits per
    # branch for few rows. Above 96 rows, 16-row tiles are more programs than the GPU holds
    # at once (three per WGP).
    DOWN_TILES=((1, 2, 16, 16), (4, 2, 32, 16), (9, 5, 64, 16), (97, 5, 64, 32)),
    DOWN_WARPS=4,
    # Up to here the up kernel reduces the down partials itself; above, the reduce kernel does.
    UP_REDUCE_MAX_ROWS=8,
    # 8 x 64 blocks: 2.4-2.8 us vs 3.0-3.2 at 16 x 64.
    RED_BLOCK_M=8,
    RED_BLOCK_R=64,
    RED_WARPS=4,
    # Row blocks of the up kernel: (from this many rows on, rows). Larger blocks are fewer
    # programs re-reading w_up; above 96 rows a grid of 32-row blocks (two programs per WGP)
    # no longer fits on the GPU at once.
    UP_BLOCK_M=((1, 16), (49, 32), (97, 64)),
    # Column blocks likewise: with three row blocks, wider ones win.
    UP_BLOCK_J=((1, 16), (33, 32), (49, 16), (65, 32), (97, 16)),
    UP_WARPS=4,
)


def _split_ok(hs: int, spb: int, bk: int) -> bool:
    if hs % (spb * bk):
        return False
    try:
        _split_pow2(hs // spb // bk)
    except ValueError:
        return False
    return True


def _down_tile(rows: int, hs: int, c: dict) -> tuple[int, int, int] | None:
    """The last of ``DOWN_TILES`` for this many rows whose splits fit the hidden size."""
    fit = [
        tile
        for lo, *tile in c["DOWN_TILES"]
        if lo <= rows and _split_ok(hs, tile[0], c["BK"])
    ]
    return tuple(fit[-1]) if fit else None


def _shape_ok(hs: int, r: int, c: dict) -> bool:
    try:
        _split_pow2(r)
    except ValueError:
        return False
    return (
        _down_tile(1, hs, c) is not None
        and all(hs % block_j == 0 for _, block_j in c["UP_BLOCK_J"])
        and r % c["RED_BLOCK_R"] == 0
        and r % c["RC"] == 0
    )


def _up_tile(rows: int, hc: int, r: int, c: dict) -> tuple[int, int]:
    """(row block, column block) of the up kernel."""
    block_m = [block_m for lo, block_m in c["UP_BLOCK_M"] if lo <= rows][-1]
    block_j = [block_j for lo, block_j in c["UP_BLOCK_J"] if lo <= rows][-1]
    # Wide tiles of the weights fit the LDS up to rank 512 with four streams.
    return block_m, block_j if hc * r <= 2048 else 16


def _holds_combine(rows: int, hs: int, r: int, ni: int, c: dict) -> bool:
    """Whether the down kernel can write a deferred combine: N block i stores chunk i of
    the combined residual, so there must be a block for every chunk."""
    spb, block_n, _ = _down_tile(rows, hs, c)
    return triton.cdiv(r, block_n) + (1 if ni else 0) >= hs // spb // c["BK"]


@lru_cache(maxsize=1)
def gfx1250_gluon_available() -> bool:
    """Whether this Triton has the Gluon backend the gfx1250 kernels are written for."""
    try:
        importlib.import_module("triton.experimental.gluon.language.amd.cdna5")
    except ImportError:
        return False
    return True


def hc_mix_opt_supported(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    norm_weight: torch.Tensor,
    hc: int,
    hs: int,
    inject_weight: torch.Tensor | None = None,
    pending: bool = False,
) -> bool:
    """``pending``: the call is to apply a deferred combine as well."""
    k = hc * hs
    r = w_down.shape[0]
    return (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.ndim == 2
        and 1 <= x.shape[0] <= MAX_ROWS
        and x.shape[1] == k
        and x.stride(-1) == 1
        and w_down.dtype == w_up.dtype == norm_weight.dtype == x.dtype
        and w_down.shape == (r, k)
        and w_up.shape == (k, r)
        and norm_weight.shape == (k,)
        and w_down.is_contiguous()
        and w_up.is_contiguous()
        and norm_weight.is_contiguous()
        and hc & (hc - 1) == 0
        and _shape_ok(hs, r, _CFG)
        and (
            not pending
            or _holds_combine(x.shape[0], hs, r, inject_weight is not None, _CFG)
        )
        and (
            inject_weight is None
            or (
                inject_weight.shape == (hc, k)
                and inject_weight.dtype == x.dtype
                and inject_weight.is_contiguous()
                and hc <= min(block_n for _, _, block_n, _ in _CFG["DOWN_TILES"])
            )
        )
        and gfx1250_gluon_available()
    )


def hc_mix_opt(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    norm_weight: torch.Tensor,
    hc: int,
    hs: int,
    eps: float,
    inject_weight: torch.Tensor | None = None,
    pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    cfg: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Per-branch Gemma RMSNorm + HC mix of the residual x [M, HC * HS] -> (mixed [M, HS],
    inject logits ``normed @ inject_weight.T`` [M, HC] FP32, or None without
    ``inject_weight``).

    ``pending = (h, y, g)`` applies the previous stage's combine first: the residual is
    ``h + 2 sigmoid(g / HC) * y`` per branch (h [M, HC * HS], y [M, HS], g [M, HC] FP32),
    rounded to x's dtype and written into x, which is only written here.
    """
    c = _CFG if cfg is None else {**_CFG, **cfg}
    m, k = x.shape
    r = w_down.shape[0]
    ni = hc if inject_weight is not None else 0
    spb, block_n, down_bm = _down_tile(m, hs, c)
    s = hc * spb
    s_p2 = triton.next_power_of_2(s)
    nb_down = triton.cdiv(r, block_n)
    nb = nb_down + (1 if ni else 0)
    np_ = nb * block_n
    g_col = nb_down * block_n
    dev = x.device
    part = torch.empty((s, m, np_), dtype=torch.float32, device=dev)
    ss = torch.empty((s, m), dtype=torch.float32, device=dev)
    out = torch.empty((m, hs), dtype=x.dtype, device=dev)
    g = torch.empty((m, hc), dtype=torch.float32, device=dev) if ni else None
    if pending is not None:
        h, y, gp = pending
        assert h.shape == x.shape and y.shape == (m, hs) and gp.shape == (m, hc)
        assert h.stride(-1) == 1 and y.stride(-1) == 1 and gp.is_contiguous()
    else:
        h, y, gp = x, x, part
    down_grid = (nb, s, triton.cdiv(m, down_bm))
    from sglang.kernels.ops.gemm.hc_mix_gluon import launch_down, launch_up

    assert pending is None or _holds_combine(m, hs, r, ni, c)
    launch_down(
        down_grid,
        h,
        y,
        gp,
        x,
        w_down,
        inject_weight if ni else w_down,
        norm_weight,
        part,
        ss,
        m,
        1.0 / hc,
        k=k,
        hs=hs,
        hc=hc,
        r=r,
        ni=ni,
        nb_down=nb_down,
        np_=np_,
        spb=spb,
        pending=pending is not None,
        block_m=down_bm,
        block_n=block_n,
        bk=c["BK"],
        num_warps=c["DOWN_WARPS"],
    )
    reduce_in_up = m <= c["UP_REDUCE_MAX_ROWS"]
    if reduce_in_up:
        t = rstd = part
    else:
        t = torch.empty((m, r), dtype=x.dtype, device=dev)
        rstd = torch.empty((m, hc), dtype=torch.float32, device=dev)
        red_bm, red_br = c["RED_BLOCK_M"], c["RED_BLOCK_R"]
        _hcx_reduce_kernel[(triton.cdiv(m, red_bm), r // red_br + 1)](
            part,
            ss,
            t,
            rstd,
            g if ni else part,
            m,
            m,
            1.0 / hc,
            eps,
            HS=hs,
            HC=hc,
            R=r,
            NI=ni,
            S=s,
            S_P2=s_p2,
            SPB=spb,
            NP=np_,
            G_COL=g_col,
            BLOCK_M=red_bm,
            BLOCK_R=red_br,
            num_warps=c["RED_WARPS"],
        )
    up_bm, up_bj = _up_tile(m, hc, r, c)
    up_grid = (hs // up_bj, triton.cdiv(m, up_bm))
    launch_up(
        up_grid,
        part,
        ss,
        t,
        rstd,
        w_up,
        x,
        norm_weight,
        out,
        g if ni else part,
        m,
        1.0 / hc,
        eps,
        hs=hs,
        hc=hc,
        r=r,
        ni=ni,
        s=s,
        spb=spb,
        np_=np_,
        g_col=g_col,
        reduce=reduce_in_up,
        block_m=up_bm,
        block_j=up_bj,
        rc=c["RC"],
        num_warps=c["UP_WARPS"],
    )
    return out, g
