"""Ascend router tail for DASH decode.

One program per query row selects the top-M blocks by a bounded number of
argmax passes and solves 1.5-entmax over those M values in registers. This
replaces the torch topk + sort + cumsum chain, whose per-op launch cost, not
its arithmetic, dominates a decode step on the vector cores.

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
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    in_w = offs < W
    s = tl.load(sc_ptr + row * stride_sc + offs, mask=in_w, other=score_neg)
    cand = s > (score_neg * 0.5)
    if HAS_IMG:
        iv = tl.load(img_ptr + row * stride_img + offs, mask=in_w, other=0).to(tl.int1)
        cand_img = cand & iv
        # Per-row fallback: an image mask that leaves nothing falls back to the
        # unmasked candidates, matching the torch route.
        any_img = tl.sum(cand_img.to(tl.int32), axis=0) > 0
        cand = tl.where(any_img, cand_img, cand)
    x = tl.where(cand, s, entmax_neg)

    # Top-M by repeated argmax; M is 16, so the scans stay vector-sized and the
    # selection needs no sort.
    mo = tl.arange(0, M)
    xv = tl.full((M,), entmax_neg, tl.float32)
    xi = tl.full((M,), -1, tl.int32)
    # Candidacy is tracked separately: a real score clamped to the same value
    # as the sentinel must still count as a candidate.
    candv = tl.zeros((M,), tl.int32)
    for k in tl.static_range(M):
        m = tl.max(x, axis=0)
        idx = tl.min(tl.where(x == m, offs, BLOCK))
        is_cand = tl.min(tl.where(offs == idx, cand.to(tl.int32), 1))
        xv = tl.where(mo == k, m, xv)
        xi = tl.where(mo == k, idx, xi)
        candv = tl.where(mo == k, is_cand, candv)
        x = tl.where(offs == idx, entmax_neg, x)

    xs = xv * idx_scale
    y = (xs - tl.max(xs, axis=0)) * 0.5
    rho = (mo + 1).to(tl.float32)
    cs = tl.cumsum(y, axis=0)
    cs2 = tl.cumsum(y * y, axis=0)
    mean = cs / rho
    ss = cs2 - cs * mean
    delta = tl.maximum((1.0 - ss) / rho, 0.0)
    tau = mean - tl.sqrt(delta)
    support = tl.maximum(tl.sum((tau <= y).to(tl.int32), axis=0), 1)
    tau_star = tl.max(tl.where(mo == (support - 1), tau, -1e30), axis=0)
    prior = tl.maximum(y - tau_star, 0.0)
    prior = prior * prior

    logp = tl.log(tl.maximum(prior, floor))
    keep = (candv > 0) & (mo < K)
    cnt = tl.maximum(tl.sum(keep.to(tl.int32), axis=0), 1)
    mu = tl.sum(tl.where(keep, logp, 0.0), axis=0) / cnt
    bias = tl.where(keep, (logp - mu) * inv_sigma, 0.0)
    tl.store(oi_ptr + row * stride_oi + mo, tl.where(keep, xi, -1))
    tl.store(ob_ptr + row * stride_ob + mo, bias)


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
    # The kernel writes the full M columns; a narrower row must keep the torch
    # path's zero-filled padding.
    if max(1, min(M, n)) != M:
        return False

    _dash_route_tail_npu_kernel[(rows,)](
        scores,
        img if has_img else scores,
        out_idx,
        out_bias,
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
        BLOCK=triton.next_power_of_2(n),
    )
    return True
