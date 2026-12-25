"""Ascend router tail for DASH.

Each program selects the top-M blocks of ROWS query rows by a bounded number of
argmax passes and solves 1.5-entmax over those M values in registers. This
replaces the torch topk + sort + cumsum chain, whose per-op launch cost, not
its arithmetic, dominates a decode step on the vector cores.

The M passes are serial and a row is only BLOCK lanes wide, so one row per
program leaves the vector cores under-filled: rows are tiled ROWS to a program,
which is the same work at 1/ROWS of the waves.

Coverage: the decode scan only (no windowed or relative score columns), a row
width no larger than the packed top-M buffer, and one block score per column.
Anything else keeps the torch path.
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _dash_route_tail_npu_kernel(
    sc_ptr,
    img_ptr,
    oi_ptr,
    ob_ptr,
    n_rows,
    stride_sc,
    stride_img,
    stride_oi,
    stride_ob,
    W,
    idx_scale,
    floor,
    inv_sigma,
    K,
    score_neg,
    entmax_neg,
    HAS_IMG: tl.constexpr,
    M: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    offs = tl.arange(0, BLOCK)
    live = row < n_rows
    in_w = (offs[None, :] < W) & live[:, None]
    s = tl.load(
        sc_ptr + row[:, None] * stride_sc + offs[None, :], mask=in_w, other=score_neg
    )
    cand = s > (score_neg * 0.5)
    if HAS_IMG:
        iv = tl.load(
            img_ptr + row[:, None] * stride_img + offs[None, :], mask=in_w, other=0
        ).to(tl.int1)
        cand_img = cand & iv
        # Per-row fallback: an image mask that leaves nothing falls back to the
        # unmasked candidates, matching the torch route.
        any_img = tl.sum(cand_img.to(tl.int32), axis=1) > 0
        cand = tl.where(any_img[:, None], cand_img, cand)
    x = tl.where(cand, s, entmax_neg)

    # Top-M by repeated argmax; M is 16, so the scans stay vector-sized and the
    # selection needs no sort.
    mo = tl.arange(0, M)
    xv = tl.full((ROWS, M), entmax_neg, tl.float32)
    xi = tl.full((ROWS, M), -1, tl.int32)
    # Candidacy is tracked separately: a real score clamped to the same value
    # as the sentinel must still count as a candidate.
    candv = tl.zeros((ROWS, M), tl.int32)
    for k in tl.static_range(M):
        m = tl.max(x, axis=1)
        idx = tl.min(tl.where(x == m[:, None], offs[None, :], BLOCK), axis=1)
        is_cand = tl.min(
            tl.where(offs[None, :] == idx[:, None], cand.to(tl.int32), 1), axis=1
        )
        sel = mo[None, :] == k
        xv = tl.where(sel, m[:, None], xv)
        xi = tl.where(sel, idx[:, None], xi)
        candv = tl.where(sel, is_cand[:, None], candv)
        x = tl.where(offs[None, :] == idx[:, None], entmax_neg, x)
        # Clear the chosen column so an exhausted row's repeated argmax over
        # sentinel ties (column 0) cannot keep it as a duplicate candidate.
        cand = cand & (offs[None, :] != idx[:, None])

    xs = xv * idx_scale
    y = (xs - tl.max(xs, axis=1)[:, None]) * 0.5
    rho = (mo + 1).to(tl.float32)[None, :]
    cs = tl.cumsum(y, axis=1)
    cs2 = tl.cumsum(y * y, axis=1)
    mean = cs / rho
    ss = cs2 - cs * mean
    delta = tl.maximum((1.0 - ss) / rho, 0.0)
    tau = mean - tl.sqrt(delta)
    support = tl.maximum(tl.sum((tau <= y).to(tl.int32), axis=1), 1)
    tau_star = tl.max(
        tl.where(mo[None, :] == (support - 1)[:, None], tau, -1e30), axis=1
    )
    prior = tl.maximum(y - tau_star[:, None], 0.0)
    prior = prior * prior

    logp = tl.log(tl.maximum(prior, floor))
    keep = (candv > 0) & (mo[None, :] < K)
    cnt = tl.maximum(tl.sum(keep.to(tl.int32), axis=1), 1)
    mu = tl.sum(tl.where(keep, logp, 0.0), axis=1) / cnt
    bias = tl.where(keep, (logp - mu[:, None]) * inv_sigma, 0.0)
    store_mask = live[:, None]
    tl.store(
        oi_ptr + row[:, None] * stride_oi + mo[None, :],
        tl.where(keep, xi, -1),
        mask=store_mask,
    )
    tl.store(ob_ptr + row[:, None] * stride_ob + mo[None, :], bias, mask=store_mask)


def launch_entmax_npu(
    *,
    rows: int,
    scores,
    img,
    has_img: bool,
    out_idx,
    out_bias,
    W: int,
    idx_scale: float,
    prior_floor: float,
    sigma: float,
    budget: int,
    M: int,
    block_w: int,
) -> bool:
    """Launch the fused router tail; False when the shape needs the torch path."""
    n = min(int(block_w), int(scores.shape[1]))
    if n > W or n > scores.shape[1]:
        return False
    if scores.stride(-1) != 1 or out_idx.stride(-1) != 1 or out_bias.stride(-1) != 1:
        return False
    if has_img and (img is None or img.shape[1] < n or img.stride(-1) != 1):
        return False
    # The kernel writes the full M columns; a narrower row falls back to the
    # torch path so both paths emit the same -1 padding.
    if max(1, min(M, n)) != M:
        return False

    # Wide row counts fill the cores with a deeper tile; narrow ones (decode)
    # are latency-bound and prefer fewer rows per program. The tile is also
    # capped by column count: bishengir rejects the wide specialisation with a
    # UB overflow (rows=8, block=4096 needs 5.7 MB of the 1.5 MB UB).
    blk = triton.next_power_of_2(n)
    rows_cap = 16 if rows >= 512 else 8
    rows_per_program = max(1, min((8192 if blk <= 1024 else 4096) // blk, rows_cap))
    _dash_route_tail_npu_kernel[(triton.cdiv(rows, rows_per_program),)](
        scores,
        img if has_img else scores,
        out_idx,
        out_bias,
        rows,
        scores.stride(0),
        img.stride(0) if has_img else 0,
        out_idx.stride(0),
        out_bias.stride(0),
        int(W),
        float(idx_scale),
        float(prior_floor),
        1.0 / float(sigma),
        max(1, min(int(budget), M, n)),
        -1.0e9,
        -1.0e4,
        HAS_IMG=bool(has_img),
        M=int(M),
        BLOCK=blk,
        ROWS=rows_per_program,
    )
    return True
