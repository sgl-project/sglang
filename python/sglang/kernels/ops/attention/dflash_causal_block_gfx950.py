"""Split-KV attention for a causal DFlash draft block on gfx950: 8 query rows x 8, 4 or 2 heads per KV head, 1 or
2 KV heads per rank, head_dim 128 (Qwen4-35B-A3B's DFlash2 draft, 16Q/2KV, at TP1 to TP8).

Each request's block attends to its FP8 or BF16 prefix cache (paged through ``kv_indptr`` / ``kv_indices``, left
window ``window_left``) and to the block rows up to its own (BF16 K/V). Q.K and P.V run in BF16, over the upcast
K/V when the cache is FP8. The prefix is split across workgroups; FP32 partials are merged by a second kernel. A
request uses as many of the launched splits as its window has key tiles: with one tile, the first split writes
the output itself and nothing is merged. Every request must have exactly 8 query rows.

``dflash_block_splitkv`` is the kernel of the non-causal FP8-cache draft block (gfx95 and gfx1250). This one is
separate so that path keeps its code; it is launched and tuned for gfx950 only.
"""

import torch
import triton
import triton.language as tl


def launch_gfx950(batch_size, kv_heads, group, fp8):
    """(splits, block_m, block_n) on gfx950: ``kv_heads`` KV heads per rank, ``group`` Q heads per KV head, over an
    FP8 (``fp8``) or BF16 prefix cache.

    The launch follows the batch, since it cannot follow the prefix length under CUDA graphs. Up to eight 16-row
    query tiles spread the window over 32 splits. As the batch fills the GPU the split count falls to 2, which
    also cuts the FP32 partials the merge reads, and past sixteen 16-row tiles each KV stream (a request's KV head)
    takes one tile with its whole block (8 tokens x ``group`` heads), so its KV is read once. Key tiles are 64 wide
    over a BF16 cache and 128 wide below 32 splits over an FP8 cache, whose tile is half the bytes; a wide tile
    leaves a window shorter than splits x 128 keys with fewer splits to use. The thresholds, and the two key-tile
    exceptions at 4 and 2 heads, are measured per shape at 1 to 64 requests with a full 2047-token window: 8 heads
    per KV head at 2 KV heads (a 16Q/2KV draft at TP1) and at 1 (TP2), and 4 or 2 heads (TP4, TP8).
    """
    streams = batch_size * kv_heads
    tiles = streams * group // 2
    if group == 8:
        to_16, to_8, to_4 = 12, 32, 64
    elif group == 4:
        to_16, to_8, to_4 = 16, 64 if fp8 else 48, 128
    else:
        to_16, to_8, to_4 = 32 if fp8 else 16, 48, 128
    if tiles <= 8:
        splits = 32
    elif streams <= to_16:
        splits = 16
    elif streams <= to_8:
        splits = 8
    else:
        splits = 4 if streams <= to_4 else 2
    if fp8:
        wide_keys = splits <= 16 and (group == 8 or splits != 8)
    else:
        wide_keys = group == 2 and splits == 4
    return splits, 16 if tiles <= 16 else 8 * group, 128 if wide_keys else 64


@triton.jit
def _splits_used(prefix, SPLITS: tl.constexpr, WINDOW: tl.constexpr, BN: tl.constexpr):
    # One split per key tile of the window of the block's first row, up to the launched SPLITS.
    first = 0
    if WINDOW > 0:
        first = tl.maximum(0, prefix - WINDOW) // BN
    return tl.minimum(SPLITS, tl.maximum(1, tl.cdiv(prefix, BN) - first))


@triton.jit
def _partials(
    Q,
    KE,
    VE,
    KB,
    VB,
    CUK,
    INDICES,
    PART,
    MAXIMUM,
    DENOM,
    OUT,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    KES: tl.constexpr,
    VES: tl.constexpr,
    KBS: tl.constexpr,
    VBS: tl.constexpr,
    KEH: tl.constexpr,
    VEH: tl.constexpr,
    KBH: tl.constexpr,
    VBH: tl.constexpr,
    KVH: tl.constexpr,
    G: tl.constexpr,
    KS,
    VS,
    SCALE: tl.constexpr,
    SPLITS: tl.constexpr,
    WINDOW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    qb, seq = tl.program_id(0), tl.program_id(1)
    kvh, split = tl.program_id(2) // SPLITS, tl.program_id(2) % SPLITS
    kstart = tl.load(CUK + seq)
    prefix = tl.load(CUK + seq + 1) - kstart
    used = _splits_used(prefix, SPLITS, WINDOW, BN)
    if split < used:
        r = tl.arange(0, BM)
        d = tl.arange(0, 128)
        col = tl.arange(0, BN)
        qr = qb * (BM // G) + r // G
        qh = kvh * G + r % G
        qrow = seq * 8 + qr
        q = tl.load(Q + qrow[:, None] * QS0 + qh[:, None] * QS1 + d[None, :])
        # Keep only tiles that can intersect any row's inclusive window.
        first = 0
        if WINDOW > 0:
            first = tl.maximum(0, prefix + qb * (BM // G) - WINDOW) // BN
        stop = tl.cdiv(prefix, BN)
        per = tl.cdiv(tl.maximum(stop - first, 0), used)
        begin = first + split * per
        end = tl.minimum(stop, begin + per)
        maximum = tl.full((BM,), float("-inf"), tl.float32)
        denom = tl.zeros((BM,), tl.float32)
        accum = tl.zeros((BM, 128), tl.float32)
        for block in range(begin, end):
            pos = block * BN + col
            valid = pos < prefix
            # INDICES is the int32 view of the int64 kv_indices: a slot is below 2**31, so its low word is the
            # slot. A 4-byte index tile is 13-15 % faster than an 8-byte one at 64 requests over a BF16 cache.
            loc = tl.load(INDICES + (kstart + pos) * 2, valid, other=0).to(tl.int64)
            k = tl.load(
                KB + loc[None, :] * KBS + kvh * KBH + d[:, None],
                valid[None, :],
                other=0.0,
            )
            v = tl.load(
                VB + loc[:, None] * VBS + kvh * VBH + d[None, :],
                valid[:, None],
                other=0.0,
            )
            score = tl.dot(q, k.to(tl.bfloat16)) * (SCALE * 1.4426950408889634) * KS
            if WINDOW > 0:
                allowed = valid[None, :] & (
                    prefix + qr[:, None] <= pos[None, :] + WINDOW
                )
                score = tl.where(allowed, score, float("-inf"))
            else:
                score = tl.where(valid[None, :], score, float("-inf"))
            new_max = tl.maximum(maximum, tl.max(score, 1))
            # A tile can be fully masked for a row: carry its -inf, use 0 only inside the exponentials.
            shift = tl.where(new_max > float("-inf"), new_max, 0.0)
            probability = tl.exp2(score - shift[:, None])
            alpha = tl.exp2(maximum - shift)
            denom = denom * alpha + tl.sum(probability, 1)
            product = tl.dot(probability.to(tl.bfloat16), v.to(tl.bfloat16))
            accum = accum * alpha[:, None] + product * VS
            maximum = new_max
        if split == 0:
            # The block's own rows, each up to itself: every row has a finite maximum from here on.
            c = tl.arange(0, 16)
            k = tl.load(
                KE + (seq * 8 + c[None, :]) * KES + kvh * KEH + d[:, None],
                c[None, :] < 8,
                other=0.0,
            )
            v = tl.load(
                VE + (seq * 8 + c[:, None]) * VES + kvh * VEH + d[None, :],
                c[:, None] < 8,
                other=0.0,
            )
            score = tl.dot(q, k) * (SCALE * 1.4426950408889634)
            score = tl.where(c[None, :] <= qr[:, None], score, float("-inf"))
            new_max = tl.maximum(maximum, tl.max(score, 1))
            probability = tl.exp2(score - new_max[:, None])
            alpha = tl.exp2(maximum - new_max)
            denom = denom * alpha + tl.sum(probability, 1)
            accum = accum * alpha[:, None] + tl.dot(probability.to(v.dtype), v)
            maximum = new_max
        row = qrow * (G * KVH) + qh
        if used == 1:
            # The only split of this request: write the output, the merge kernel skips these rows.
            answer = accum / tl.maximum(denom, 1e-20)[:, None]
            tl.store(
                OUT + row[:, None] * 128 + d[None, :], answer.to(OUT.dtype.element_ty)
            )
        else:
            index = row * SPLITS + split
            tl.store(MAXIMUM + index, maximum)
            tl.store(DENOM + index, denom)
            tl.store(PART + index[:, None] * 128 + d[None, :], accum)


@triton.jit
def _reduce(
    PART,
    MAXIMUM,
    DENOM,
    OUT,
    CUK,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
    WINDOW: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0)
    seq = row // ROWS
    used = _splits_used(tl.load(CUK + seq + 1) - tl.load(CUK + seq), SPLITS, WINDOW, BN)
    if used > 1:
        s = tl.arange(0, SPLITS)
        d = tl.arange(0, 128)
        ix = row * SPLITS + s
        live = s < used
        maximum = tl.load(MAXIMUM + ix, live, other=0.0)
        denom = tl.load(DENOM + ix, live, other=0.0)
        overall = tl.max(tl.where(denom > 0, maximum, float("-inf")), 0)
        overall = tl.where(overall > float("-inf"), overall, 0.0)
        weight = tl.where(denom > 0, tl.exp2(maximum - overall), 0.0)
        total = tl.sum(denom * weight, 0)
        part = tl.load(PART + ix[:, None] * 128 + d[None, :], live[:, None], other=0.0)
        answer = tl.sum(part * weight[:, None], 0) / tl.maximum(total, 1e-20)
        tl.store(OUT + row * 128 + d, answer)


def dflash_causal_block_gfx950(
    q,
    ke,
    ve,
    kb,
    vb,
    cuq,
    cuk,
    ids,
    *,
    kscale=1.0,
    vscale=1.0,
    softmax_scale=128**-0.5,
    out=None,
    window_left=2048,
    splits=None,
    block_m=None,
    block_n=None,
):
    """``splits`` / ``block_m`` / ``block_n`` default to ``launch_gfx950`` for this batch and shape."""
    kvh = ke.shape[1]
    group = q.shape[1] // kvh if kvh in (1, 2) else 0
    batch_size = cuq.numel() - 1
    if splits is None:
        splits, block_m, block_n = launch_gfx950(
            batch_size, kvh, group, kb.dtype == torch.float8_e4m3fn
        )
    if not (
        q.dtype == ke.dtype == ve.dtype == torch.bfloat16
        and group in (2, 4, 8)
        and q.shape[1:] == (group * kvh, 128)
        and ke.shape == ve.shape == (q.shape[0], kvh, 128)
        and kb.dtype == vb.dtype
        and kb.dtype in (torch.float8_e4m3fn, torch.bfloat16)
        and kb.ndim == vb.ndim == 3
        and kb.shape[1:] == vb.shape[1:] == (kvh, 128)
        and q.shape[0] == batch_size * 8
        and cuk.numel() == cuq.numel()
        and splits in (2, 4, 8, 16, 32)
        and block_m in (16, 32, 64)
        and block_m <= 8 * group
        and block_n in (64, 128)
        and all(t.stride(-1) == 1 for t in (q, ke, ve, kb, vb))
        and ids.dtype == torch.int64
        and ids.is_contiguous()
    ):
        raise ValueError(
            "Causal DFlash split-KV requires flat 8Q/2-8 heads per KV head/1-2 KV/HD128 BF16 tensors with an FP8 or "
            "BF16 cache and int64 kv_indices"
        )
    rows = q.shape[0] * q.shape[1]
    part = torch.empty((rows, splits, 128), device=q.device, dtype=torch.float32)
    maximum = torch.empty((rows, splits), device=q.device, dtype=torch.float32)
    denom = torch.empty_like(maximum)
    if out is None:
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    if out.shape != q.shape or out.dtype != q.dtype or not out.is_contiguous():
        raise ValueError("Output must be contiguous BF16 with the query shape")
    _partials[(8 * group // block_m, batch_size, kvh * splits)](
        q,
        ke,
        ve,
        kb,
        vb,
        cuk,
        ids.view(torch.int32),
        part,
        maximum,
        denom,
        out,
        q.stride(0),
        q.stride(1),
        ke.stride(0),
        ve.stride(0),
        kb.stride(0),
        vb.stride(0),
        ke.stride(1),
        ve.stride(1),
        kb.stride(1),
        vb.stride(1),
        kvh,
        group,
        kscale,
        vscale,
        softmax_scale,
        splits,
        window_left,
        block_m,
        block_n,
        num_warps=4,
        # Two stages: a key tile's loads overlap the dots of the tile before it.
        num_stages=2,
        matrix_instr_nonkdim=16,
    )
    # One wave merges up to 16 splits of a row; at 32 it is slower than four.
    _reduce[(rows,)](
        part,
        maximum,
        denom,
        out,
        cuk,
        8 * group * kvh,
        splits,
        window_left,
        block_n,
        num_warps=4 if splits == 32 else 1,
    )
    return out
