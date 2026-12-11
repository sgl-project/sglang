"""Grouped target-verify scorer for FP8 index keys (GB300 TEP decode): one request's 4 verify rows
x index heads 0-3 in a single 128x16x128 dot per 128-key tile (grid requests x C), PDL-launched after
the index prologue fold. Lengths, page table and the first tile's keys are read before
griddepcontrol.wait; keys at compressed index >= len(row 0) - 2 (the only slots the fold can write
this step) are re-read after it. The epilogue matches the grouped scorer: relu, 8-head tree sum with
zero pads == (h0+h1)+(h2+h3), / scale. `early` releases the dependent top-k at program start (TEP),
else after the last store (attention-DP decode)."""
import torch
import triton
import triton.language as tl

_C, _PDL = 256, True
_W, _H, _D, _PAGE, _BN = 4, 4, 128, 16, 128


@triton.jit
def _verify_score_rows4_kernel(Q, K, PT, LEN, OUT, scale, q_sr, q_sh, k_sp, k_st, pt_sr, o_sr, max_pages,
                         min_scored_len, C: tl.constexpr, BN: tl.constexpr, PAGE: tl.constexpr,
                         D: tl.constexpr, PDL: tl.constexpr, EARLY: tl.constexpr = True):
    if PDL and EARLY:
        tl.extra.cuda.gdc_launch_dependents()
    g = tl.program_id(0)
    cta = tl.program_id(1)
    base = g * 4
    last = base + 3
    glen = tl.load(LEN + last)
    if glen <= min_scored_len:
        return
    if cta * BN >= glen:
        return
    l0 = tl.load(LEN + base)
    fresh_from = l0 - 2
    d = tl.arange(0, D)
    cols = cta * BN + tl.arange(0, BN)
    valid = cols < glen
    pidx = tl.load(PT + last * pt_sr + tl.minimum(cols // PAGE, max_pages - 1), mask=valid, other=0).to(tl.int64)
    kptr = K + pidx[:, None] * k_sp + (cols % PAGE)[:, None] * k_st + d[None, :]
    keys = tl.load(kptr, mask=valid[:, None], other=0.0)
    if PDL:
        tl.extra.cuda.gdc_wait()
    if cta * BN + BN > fresh_from:
        keys = tl.load(kptr, mask=valid[:, None], other=0.0)
    n = tl.arange(0, 16)
    qv = tl.load(Q + (base + n // 4)[None, :] * q_sr + (n % 4)[None, :] * q_sh + d[:, None])
    lens = tl.load(LEN + base + tl.arange(0, 4))
    tile = cta
    while tile * BN < glen:
        if tile != cta:
            cols = tile * BN + tl.arange(0, BN)
            valid = cols < glen
            pidx = tl.load(PT + last * pt_sr + tl.minimum(cols // PAGE, max_pages - 1), mask=valid, other=0).to(tl.int64)
            keys = tl.load(K + pidx[:, None] * k_sp + (cols % PAGE)[:, None] * k_st + d[None, :],
                           mask=valid[:, None], other=0.0)
        s = tl.dot(keys, qv, out_dtype=tl.float32)
        s = tl.maximum(s, 0.0)
        s = tl.sum(tl.reshape(s, (BN, 4, 2, 2)), axis=3)
        s = tl.sum(s, axis=2)
        r = tl.arange(0, 4)
        tl.store(OUT + (base + r)[None, :] * o_sr + cols[:, None], s / scale,
                 mask=cols[:, None] < lens[None, :])
        tile += C
    if PDL and not EARLY:
        tl.extra.cuda.gdc_launch_dependents()


def applies(q: torch.Tensor, k_cache: torch.Tensor, rows_per_group: int, page_size: int, query_heads: int) -> bool:
    return (
        rows_per_group == _W
        and q.shape[0] % _W == 0
        and q.shape[0] // _W <= 16
        and q.dtype == torch.float8_e4m3fn
        and k_cache.dtype == torch.float8_e4m3fn
        and page_size == _PAGE
        and query_heads == _H
        and q.dim() == 3
        and q.shape[1] >= _H
        and q.shape[2] == _D
        and q.stride(2) == 1
        and k_cache.is_contiguous()
    )


def score(q, k_cache, page_table, context_lens, logits, scale, min_scored_len, pdl=None, early=True):
    rows = q.shape[0]
    pt = page_table.to(torch.int32)
    pt = pt if pt.stride(1) == 1 else pt.contiguous()
    cl = context_lens.to(torch.int32).contiguous()
    _verify_score_rows4_kernel[(rows // _W, _C)](
        q, k_cache, pt, cl, logits, float(scale), q.stride(0), q.stride(1), k_cache.stride(0),
        k_cache.stride(1), pt.stride(0), logits.stride(0), pt.shape[1], int(min_scored_len),
        C=_C, BN=_BN, PAGE=_PAGE, D=_D, PDL=_PDL if pdl is None else pdl, EARLY=early,
        num_warps=4, num_stages=1, launch_pdl=_PDL if pdl is None else pdl,
    )
    return logits
