"""Convert HiDraft page selections into sparse-attention topk_indices in one launch.

Used by native sparse-attention drafters (e.g. Qwen4-Exp QSA MTP, DeepSeek DSA
MTP) that accept explicit key-position indices rather than replacing the draft
attention kernel.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.hidraft.attn import PageSelection


@triton.jit
def _build_sparse_indices_kernel(
    LP,
    T2B,
    RPI,
    FAR_N,
    FAR_TOK,
    FAR_PAGE,
    FAR_SIZE,
    FAR_START,
    OUT,
    N,
    s_far,
    s_out,
    W: tl.constexpr,
    RECENT: tl.constexpr,
    WIDTH: tl.constexpr,
    NPICK: tl.constexpr,
    USE_FAR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    cm = cols < WIDTH
    if i >= N:
        tl.store(
            OUT + i * s_out + cols, tl.where(cols == 0, 0, -1).to(tl.int32), mask=cm
        )
        return
    q = tl.load(LP + i).to(tl.int64)
    r = tl.load(RPI + tl.load(T2B + i).to(tl.int64)).to(tl.int64)
    fn = 0
    if USE_FAR:
        fn = tl.load(FAR_N + r)
    if fn > 0:
        ft = tl.load(FAR_TOK + r).to(tl.int64)
        val = tl.full([BLOCK], -1, tl.int64)
        for k in tl.static_range(NPICK):
            pg = tl.load(FAR_PAGE + r * s_far + k).to(tl.int64)
            sz = tl.load(FAR_SIZE + r * s_far + k).to(tl.int64)
            st = tl.load(FAR_START + r * s_far + k).to(tl.int64)
            inside = (cols >= st) & (cols < st + sz) & (pg >= 0)
            val = tl.where(inside, pg * 64 + (cols - st), val)
        rn = tl.minimum(q + 1, RECENT)
        rec = (cols >= ft) & (cols < ft + rn)
        val = tl.where(rec, q - rn + 1 + (cols - ft), val)
        val = tl.where(cols < ft + rn, val, -1)
    else:
        cnt = tl.minimum(q + 1, W)
        val = tl.where(cols < cnt, q - cnt + 1 + cols, -1)
    tl.store(OUT + i * s_out + cols, val.to(tl.int32), mask=cm)


def build_sparse_indices(
    lp: torch.Tensor,
    t2b: torch.Tensor,
    rpi: torch.Tensor,
    rows: int,
    *,
    width: int,
    window: int,
    recent: int,
    sel: Optional[PageSelection] = None,
) -> torch.Tensor:
    """Build ``[rows, width]`` int32 valid-prefix key indices (``-1`` padded)."""
    n = int(t2b.numel())
    out = torch.empty((rows, width), dtype=torch.int32, device=lp.device)
    if rows == 0:
        return out
    use_far = sel is not None
    if use_far:
        _, far_n, far_tok, far_page, far_size, far_start, _ = sel
        assert far_page.stride(1) == far_size.stride(1) == far_start.stride(1) == 1
        assert far_page.stride(0) == far_size.stride(0) == far_start.stride(0)
        s_far, npick = far_page.stride(0), far_page.shape[1]
    else:
        far_n = far_tok = far_page = far_size = far_start = lp
        s_far, npick = 0, 1
    _build_sparse_indices_kernel[(rows,)](
        lp,
        t2b,
        rpi,
        far_n,
        far_tok,
        far_page,
        far_size,
        far_start,
        out,
        n,
        s_far,
        out.stride(0),
        W=window,
        RECENT=recent,
        WIDTH=width,
        NPICK=npick,
        USE_FAR=use_far,
        BLOCK=triton.next_power_of_2(width),
        num_warps=4,
    )
    return out
