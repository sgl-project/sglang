"""HC low-rank mix for decode-size batches in two launches, without grid barriers.

The persistent kernel in ``hc_mix`` spends most of its time in device-scope grid
barriers on gfx1250 (~25 us per call at 4 rows, K=10240, R=320). Here:

* down: grid (row block, N block [+ one inject block], SPLIT). Each program writes the
  FP32 split-K partial of its tile, then takes an atomic ticket for its
  (row block, N block). The last program to arrive (nobody waits) sums the partials in
  split order, so the result does not depend on scheduling, writes SiLU(down / HC) as
  BF16 and resets its ticket, so a captured CUDA graph replays from a clean state.
* up: grid (row block, HS / BLOCK_J): the up projection with the sigmoid gate and the
  branch mean in its epilogue.

With ``norm_weight`` (``hc_per_branch_norm``) the per-branch Gemma RMSNorm folds in:
the down kernel multiplies the raw residual by ``(1 + w)``, also sums its squares, and
the reduction scales each split by its branch's ``rsqrt(mean(h^2) + eps)`` (a split
never straddles two branches); the up kernel rebuilds the normed gate operand. With
``inject_weight`` as well, the combine's inject projection rides along as one more
N block, so the combine is elementwise (``hc_apply_inject``). Numerics differ from
norm -> mix -> combine only in rounding points: ``h * (1 + w)`` is rounded to BF16
before the GEMM instead of ``h * rstd * (1 + w)``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Largest row count served; the kernels tile rows by BLOCK_M.
MAX_ROWS = 64


def _inject_tile(rows: int) -> tuple[int, int]:
    """(rows, columns) a program of the combine, which serves prefill row counts too: a
    row a program is the fastest for few rows and far too many programs for many."""
    return (1, 1024) if rows <= 256 else (16, 256)


# The row count varies per call; specializing it (== 1) only adds compiles.
@triton.jit(do_not_specialize=["num_rows"])
def _hc_down_kernel(
    x_ptr,
    w_down_ptr,
    w_inject_ptr,
    norm_w_ptr,
    part_ptr,
    ss_ptr,
    t_ptr,
    g_ptr,
    rstd_ptr,
    counters_ptr,
    num_rows,
    stride_x,
    inv_hc,
    eps,
    K: tl.constexpr,
    HS: tl.constexpr,
    HC: tl.constexpr,
    R: tl.constexpr,
    NI: tl.constexpr,
    NB_DOWN: tl.constexpr,
    NB: tl.constexpr,
    SPLIT: tl.constexpr,
    SPLIT_P2: tl.constexpr,
    NORM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TAIL_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    nb = tl.program_id(1)
    sp = tl.program_id(2)
    KS: tl.constexpr = K // SPLIT
    offs_m = tl.arange(0, BLOCK_M)
    rows = pid_m * BLOCK_M + offs_m
    mask_m = rows < num_rows
    offs_n = tl.arange(0, BLOCK_N)
    if nb < NB_DOWN:
        n = nb * BLOCK_N + offs_n
        mask_n = n < R
        w_rows = w_down_ptr + n.to(tl.int64) * K
    else:
        n = offs_n
        mask_n = n < NI
        w_rows = w_inject_ptr + n.to(tl.int64) * K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    ss = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in tl.static_range(0, KS, BLOCK_K):
        k = sp * KS + k0 + tl.arange(0, BLOCK_K)
        xt = tl.load(
            x_ptr + rows[:, None].to(tl.int64) * stride_x + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        if NORM:
            xf = xt.to(tl.float32)
            ss += tl.sum(xf * xf, axis=1)
            nw = tl.load(norm_w_ptr + k).to(tl.float32)
            xt = (xf * (1.0 + nw)[None, :]).to(x_ptr.dtype.element_ty)
        w = tl.load(w_rows[:, None] + k[None, :], mask=mask_n[:, None], other=0.0)
        acc = tl.dot(xt, tl.trans(w), acc)

    tile = (pid_m * NB + nb) * SPLIT
    tl.store(
        part_ptr
        + (tile + sp) * (BLOCK_M * BLOCK_N)
        + offs_m[:, None] * BLOCK_N
        + offs_n[None, :],
        acc,
        mask=mask_m[:, None],
    )
    if NORM:
        tl.store(ss_ptr + (tile + sp) * BLOCK_M + offs_m, ss, mask=mask_m)
    # Every thread's partial is stored before the release below publishes it.
    tl.debug_barrier()
    counter = counters_ptr + pid_m * NB + nb
    ticket = tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu")
    if ticket == SPLIT - 1:
        # All partials in one load, so the tail pays one memory latency. Only the
        # first TAIL_M rows of the tile can be live: a full tile would cost
        # registers and code that a cold instruction cache pays for.
        offs_t = tl.arange(0, TAIL_M)
        rows_t = pid_m * BLOCK_M + offs_t
        mask_t = rows_t < num_rows
        offs_s = tl.arange(0, SPLIT_P2)
        mask_s = offs_s < SPLIT
        p = tl.load(
            part_ptr
            + (tile + offs_s)[:, None, None] * (BLOCK_M * BLOCK_N)
            + offs_t[None, :, None] * BLOCK_N
            + offs_n[None, None, :],
            mask=mask_s[:, None, None] & mask_t[None, :, None],
            other=0.0,
            volatile=True,
        )
        if NORM:
            sq = tl.load(
                ss_ptr + (tile + offs_s)[:, None] * BLOCK_M + offs_t[None, :],
                mask=mask_s[:, None] & mask_t[None, :],
                other=0.0,
                volatile=True,
            )
            branch = offs_s // (SPLIT // HC)
            scale = tl.zeros((SPLIT_P2, TAIL_M), dtype=tl.float32)
            for b in tl.static_range(HC):
                in_b = (branch == b)[:, None]
                rstd = tl.rsqrt(tl.sum(tl.where(in_b, sq, 0.0), axis=0) / HS + eps)
                scale = tl.where(in_b, rstd[None, :], scale)
                if nb == 0:
                    tl.store(rstd_ptr + rows_t * HC + b, rstd, mask=mask_t)
            p = p * scale[:, :, None]
        total = tl.sum(p, axis=0)
        if nb < NB_DOWN:
            a = total * inv_hc
            tl.store(
                t_ptr + rows_t[:, None] * R + n[None, :],
                (a * tl.sigmoid(a)).to(t_ptr.dtype.element_ty),
                mask=mask_t[:, None] & mask_n[None, :],
            )
        else:
            tl.store(
                g_ptr + rows_t[:, None] * NI + n[None, :],
                total,
                mask=mask_t[:, None] & mask_n[None, :],
            )
        tl.atomic_xchg(counter, 0, sem="relaxed", scope="gpu")


@triton.jit(do_not_specialize=["num_rows"])
def _hc_up_kernel(
    t_ptr,
    w_up_ptr,
    x_ptr,
    norm_w_ptr,
    rstd_ptr,
    out_ptr,
    num_rows,
    stride_x,
    stride_out,
    inv_hc,
    HS: tl.constexpr,
    HC: tl.constexpr,
    R: tl.constexpr,
    NORM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """out[m, j] = mean_c sigmoid(t[m] . w_up[c * HS + j]) * normed[m, c * HS + j]"""
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rows < num_rows
    j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_c = tl.arange(0, HC)
    # All HC branches' up rows in one tile and one dot: [HC * BLOCK_J, BLOCK_R].
    gj = tl.reshape(offs_c[:, None] * HS + j[None, :], (HC * BLOCK_J,))
    r = tl.arange(0, BLOCK_R)
    mask_r = r < R
    w = tl.load(
        w_up_ptr + gj[:, None].to(tl.int64) * R + r[None, :],
        mask=mask_r[None, :],
        other=0.0,
    )
    a = tl.load(
        t_ptr + rows[:, None] * R + r[None, :],
        mask=mask_m[:, None] & mask_r[None, :],
        other=0.0,
    )
    xx = tl.load(
        x_ptr
        + rows[:, None, None].to(tl.int64) * stride_x
        + offs_c[None, :, None] * HS
        + j[None, None, :],
        mask=mask_m[:, None, None],
        other=0.0,
    ).to(tl.float32)
    if NORM:
        rstd = tl.load(
            rstd_ptr + rows[:, None] * HC + offs_c[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        nw = tl.load(norm_w_ptr + offs_c[:, None] * HS + j[None, :]).to(tl.float32)
        xx = xx * rstd[:, :, None] * (1.0 + nw)[None, :, :]
        xx = xx.to(x_ptr.dtype.element_ty).to(tl.float32)
    logits = tl.reshape(tl.dot(a, tl.trans(w)), (BLOCK_M, HC, BLOCK_J))
    out = tl.sum(tl.sigmoid(logits) * xx, axis=1) * inv_hc
    tl.store(
        out_ptr + rows[:, None] * stride_out + j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )


@triton.jit(do_not_specialize=["num_rows"])
def _hc_inject_kernel(
    h_ptr,
    y_ptr,
    g_ptr,
    out_ptr,
    num_rows,
    stride_h,
    stride_y,
    stride_out,
    inv_hc,
    HS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """out[m, c * HS + j] = h[m, c * HS + j] + 2 sigmoid(g[m, c] / HC) * y[m, j]"""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    c = tl.program_id(1)
    offs = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask_m = rows < num_rows
    mask = mask_m[:, None] & (offs < HS)[None, :]
    rows = rows.to(tl.int64)
    g = tl.load(g_ptr + rows * HC + c, mask=mask_m, other=0.0)
    gate = 2.0 * tl.sigmoid(g * inv_hc)[:, None]
    rows = rows[:, None]
    cols = offs[None, :]
    h = tl.load(h_ptr + rows * stride_h + c * HS + cols, mask=mask).to(tl.float32)
    y = tl.load(y_ptr + rows * stride_y + cols, mask=mask).to(tl.float32)
    tl.store(
        out_ptr + rows * stride_out + c * HS + cols,
        (h + gate * y).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


_counters_cache: dict = {}
# Captured CUDA graphs keep the address of the buffer they were captured with, so a
# buffer outgrown later must stay allocated.
_retired_counters: list = []


def _get_counters(device: torch.device, n: int) -> torch.Tensor:
    buf = _counters_cache.get(device)
    if buf is None or buf.numel() < n:
        if buf is not None:
            _retired_counters.append(buf)
        buf = torch.zeros(max(n, 256), dtype=torch.int32, device=device)
        _counters_cache[device] = buf
    return buf


# Tuned on MI455 (gfx1250) at K=10240, R=320 with cold weights.
_CFG = dict(
    BLOCK_M=16,
    BLOCK_N=32,
    SPLIT_COLS=512,
    BLOCK_K=512,
    DOWN_WARPS=4,
    BLOCK_J=16,
    UP_WARPS=4,
)


def _split(k: int, hs: int, cols: int) -> int:
    split = max(k // cols, 1)
    while split > 1 and (k % split or hs % (k // split)):
        split -= 1
    return split


def hc_mix_twopass_supported(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    norm_weight: torch.Tensor | None = None,
    inject_weight: torch.Tensor | None = None,
) -> bool:
    k = hc * hs
    r = w_down.shape[0]
    split = _split(k, hs, _CFG["SPLIT_COLS"])
    ks = k // split
    if not (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.ndim == 2
        and 1 <= x.shape[0] <= MAX_ROWS
        and x.shape[1] == k
        and x.stride(-1) == 1
        and w_down.dtype == w_up.dtype == x.dtype
        and w_down.shape == (r, k)
        and w_up.shape == (k, r)
        and w_down.is_contiguous()
        and w_up.is_contiguous()
        and hc & (hc - 1) == 0
        and ks % min(_CFG["BLOCK_K"], ks) == 0
        and hs % _CFG["BLOCK_J"] == 0
        and r <= 1024
    ):
        return False
    if norm_weight is not None:
        if norm_weight.shape != (k,) or split % hc:
            return False
    if inject_weight is not None:
        if (
            norm_weight is None
            or inject_weight.shape != (hc, k)
            or inject_weight.dtype != x.dtype
            or not inject_weight.is_contiguous()
            or hc > _CFG["BLOCK_N"]
        ):
            return False
    return True


def hc_mix_twopass(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    inject_weight: torch.Tensor | None = None,
    cfg: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The HC mix of x [M, HC * HS] -> (mixed [M, HS], inject logits [M, HC] FP32 or None).

    Without ``norm_weight``, x is the normed residual. With it, x is the raw residual
    and the per-branch Gemma RMSNorm (weight [HC * HS], group size HS) is applied
    inside; ``inject_weight`` [HC, HC * HS] then also returns the combine's inject
    logits ``normed @ inject_weight.T`` for ``hc_apply_inject``.
    """
    c = _CFG if cfg is None else {**_CFG, **cfg}
    m, k = x.shape
    r = w_down.shape[0]
    norm = norm_weight is not None
    ni = hc if inject_weight is not None else 0
    split = _split(k, hs, c["SPLIT_COLS"])
    ks = k // split
    block_m, block_n, block_j = c["BLOCK_M"], c["BLOCK_N"], c["BLOCK_J"]
    mb = triton.cdiv(m, block_m)
    nb_down = triton.cdiv(r, block_n)
    nb = nb_down + (1 if ni else 0)
    dev = x.device
    f32 = torch.float32
    part = torch.empty((mb * nb * split, block_m, block_n), dtype=f32, device=dev)
    t = torch.empty((m, r), dtype=x.dtype, device=dev)
    out = torch.empty((m, hs), dtype=x.dtype, device=dev)
    if norm:
        ss = torch.empty((mb * nb * split, block_m), dtype=f32, device=dev)
        rstd = torch.empty((m, hc), dtype=f32, device=dev)
    else:
        ss = rstd = part
    g = torch.empty((m, ni), dtype=f32, device=dev) if ni else None
    counters = _get_counters(dev, mb * nb)
    _hc_down_kernel[(mb, nb, split)](
        x,
        w_down,
        inject_weight if ni else w_down,
        norm_weight if norm else w_down,
        part,
        ss,
        t,
        g if ni else part,
        rstd,
        counters,
        m,
        x.stride(0),
        1.0 / hc,
        eps,
        K=k,
        HS=hs,
        HC=hc,
        R=r,
        NI=ni,
        NB_DOWN=nb_down,
        NB=nb,
        SPLIT=split,
        SPLIT_P2=triton.next_power_of_2(split),
        NORM=norm,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=min(c["BLOCK_K"], ks),
        TAIL_M=min(block_m, triton.next_power_of_2(m)),
        num_warps=c["DOWN_WARPS"],
    )
    _hc_up_kernel[(mb, hs // block_j)](
        t,
        w_up,
        x,
        norm_weight if norm else x,
        rstd,
        out,
        m,
        x.stride(0),
        out.stride(0),
        1.0 / hc,
        HS=hs,
        HC=hc,
        R=r,
        NORM=norm,
        BLOCK_M=block_m,
        BLOCK_J=block_j,
        BLOCK_R=triton.next_power_of_2(r),
        num_warps=c["UP_WARPS"],
    )
    return out, g


def hc_apply_inject(
    h: torch.Tensor, y: torch.Tensor, g: torch.Tensor, hc: int
) -> torch.Tensor:
    """The combine given the inject logits g [M, HC] from ``hc_mix_twopass``:
    ``h + 2 sigmoid(g / HC) * y`` per branch, in FP32, rounded to h's dtype."""
    m, k = h.shape
    hs = k // hc
    out = torch.empty_like(h)
    if m == 0:
        return out
    y = y.contiguous() if y.stride(-1) != 1 else y
    block_m, block = _inject_tile(m)
    _hc_inject_kernel[(triton.cdiv(m, block_m), hc, triton.cdiv(hs, block))](
        h,
        y,
        g,
        out,
        m,
        h.stride(0),
        y.stride(0),
        out.stride(0),
        1.0 / hc,
        HS=hs,
        HC=hc,
        BLOCK_M=block_m,
        BLOCK=block,
        num_warps=4,
    )
    return out
