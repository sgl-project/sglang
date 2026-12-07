"""Split-KV attention for a DFlash draft block: 8 query rows x 8, 4 or 2 heads per KV head, 1 or 2 KV heads per
rank, head_dim 128 (a 64Q/8KV draft at TP8 / TP4, a 16Q/2KV draft at TP1 to TP8).

Each request's block attends to its FP8 or BF16 prefix cache (paged through ``kv_indptr`` / ``kv_indices``, left
window ``window_left``) and to the block's own BF16 K/V, all of it or, with ``causal``, the rows up to its own. The
prefix is split across workgroups; FP32 partials are merged by a second kernel. A request uses as many of the
launched splits as its window has key tiles: with one tile, the first split writes the output itself and nothing
is merged. An FP8 prefix keeps Q.K on FP8 arithmetic, or with ``qk_bf16`` on BF16 over the upcast K; with
``pv_bf16`` the prefix P.V runs on BF16 probabilities (more precise than the FP8 P.V of the generic Triton extend
kernel). Every request must have exactly 8 query rows.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _splits_used(prefix, SPLITS: tl.constexpr, WINDOW: tl.constexpr, BN: tl.constexpr):
    # One split per key tile of the window of the block's first row, up to the launched SPLITS.
    first = 0
    if WINDOW > 0:
        first = tl.maximum(0, prefix - WINDOW) // BN
    return tl.minimum(SPLITS, tl.maximum(1, tl.cdiv(prefix, BN) - first))


# CAUSAL is a runtime argument, so causal and non-causal blocks share one build. As a constexpr, the non-causal
# FP8 build of the 64-row tile took 265 VGPRs on gfx950 (one wave per SIMD) against 232 for the causal one, and
# ran 29 % / 33 % slower at 32 / 64 requests.
@triton.jit(do_not_specialize=["CAUSAL"])
def _partials(
    Q,
    KE,
    VE,
    KB,
    VB,
    CUQ,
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
    PV_BF16: tl.constexpr,
    QK_BF16: tl.constexpr,
    WINDOW: tl.constexpr,
    CAUSAL,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    qb, seq = tl.program_id(0), tl.program_id(1)
    kvh, split = tl.program_id(2) // SPLITS, tl.program_id(2) % SPLITS
    kstart = tl.load(CUK + seq)
    prefix = tl.load(CUK + seq + 1) - kstart
    used = _splits_used(prefix, SPLITS, WINDOW, BN)
    if split < used:
        qstart = tl.load(CUQ + seq)
        qlen = tl.load(CUQ + seq + 1) - qstart
        r = tl.arange(0, BM)
        d = tl.arange(0, 128)
        col = tl.arange(0, BN)
        qr = qb * (BM // G) + r // G
        qh = kvh * G + r % G
        valid_q = qr < qlen
        qrow = qstart + qr
        q = tl.load(
            Q + qrow[:, None] * QS0 + qh[:, None] * QS1 + d[None, :],
            valid_q[:, None],
            other=0.0,
        )
        # Keep only tiles that can intersect any row's inclusive 2048-token window.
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
            loc = tl.load(INDICES + kstart + pos, valid, other=0).to(tl.int64)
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
            if QK_BF16:
                score = tl.dot(q, k.to(tl.bfloat16))
            else:
                score = tl.dot(q.to(k.dtype), k)
            score = score * (SCALE * 1.4426950408889634) * KS
            allowed = valid_q[:, None] & valid[None, :]
            if WINDOW > 0:
                allowed &= prefix + qr[:, None] <= pos[None, :] + WINDOW
            score = tl.where(allowed, score, float("-inf"))
            new_max = tl.maximum(maximum, tl.max(score, 1))
            new_max = tl.where(new_max > float("-inf"), new_max, 0.0)
            probability = tl.exp2(score - new_max[:, None])
            alpha = tl.exp2(maximum - new_max)
            denom = denom * alpha + tl.sum(probability, 1)
            if PV_BF16:
                product = tl.dot(probability.to(tl.bfloat16), v.to(tl.bfloat16))
            else:
                product = tl.dot(probability.to(v.dtype), v)
            accum = accum * alpha[:, None] + product * VS
            maximum = new_max
        if split == 0:
            c = tl.arange(0, 32)
            k = tl.load(
                KE + (qstart + c[None, :]) * KES + kvh * KEH + d[:, None],
                c[None, :] < qlen,
                other=0.0,
            )
            v = tl.load(
                VE + (qstart + c[:, None]) * VES + kvh * VEH + d[None, :],
                c[:, None] < qlen,
                other=0.0,
            )
            score = tl.dot(q, k) * (SCALE * 1.4426950408889634)
            allowed = valid_q[:, None] & (c[None, :] < qlen)
            allowed &= (c[None, :] <= qr[:, None]) | (CAUSAL == 0)
            score = tl.where(allowed, score, float("-inf"))
            new_max = tl.maximum(maximum, tl.max(score, 1))
            new_max = tl.where(new_max > float("-inf"), new_max, 0.0)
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
                OUT + row[:, None] * 128 + d[None, :],
                answer.to(OUT.dtype.element_ty),
                valid_q[:, None],
            )
        else:
            index = row * SPLITS + split
            tl.store(MAXIMUM + index, maximum, valid_q)
            tl.store(DENOM + index, denom, valid_q)
            tl.store(PART + index[:, None] * 128 + d[None, :], accum, valid_q[:, None])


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


def dflash_block_splitkv(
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
    splits=16,
    pv_bf16=False,
    qk_bf16=False,
    out=None,
    window_left=2048,
    block_m=16,
    block_n=128,
    causal=False,
):
    kvh = ke.shape[1]
    group = q.shape[1] // kvh if kvh in (1, 2) else 0
    if not (
        q.dtype == ke.dtype == ve.dtype == torch.bfloat16
        and group in (2, 4, 8)
        and q.shape[1:] == (group * kvh, 128)
        and ke.shape == ve.shape == (q.shape[0], kvh, 128)
        and kb.dtype == vb.dtype
        and kb.dtype in (torch.float8_e4m3fn, torch.bfloat16)
        and kb.ndim == vb.ndim == 3
        and kb.shape[1:] == vb.shape[1:] == (kvh, 128)
        and q.shape[0] == (cuq.numel() - 1) * 8
        and cuk.numel() == cuq.numel()
        and splits in (4, 8, 16, 32)
        and block_m in (16, 32, 64)
        and block_m <= 8 * group
        and block_n in (64, 128)
        and all(t.stride(-1) == 1 for t in (q, ke, ve, kb, vb))
    ):
        raise ValueError(
            "DFlash split-KV requires flat 8Q/2-8 heads per KV head/1-2 KV/HD128 BF16 tensors with an FP8 or BF16 cache"
        )
    rows = q.shape[0] * q.shape[1]
    part = torch.empty((rows, splits, 128), device=q.device, dtype=torch.float32)
    maximum = torch.empty((rows, splits), device=q.device, dtype=torch.float32)
    denom = torch.empty_like(maximum)
    if out is None:
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    if out.shape != q.shape or out.dtype != q.dtype or not out.is_contiguous():
        raise ValueError("Output must be contiguous BF16 with the query shape")
    _partials[(8 * group // block_m, cuq.numel() - 1, kvh * splits)](
        q,
        ke,
        ve,
        kb,
        vb,
        cuq,
        cuk,
        ids,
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
        pv_bf16,
        # Same build either way over a BF16 cache.
        bool(qk_bf16) and kb.dtype != torch.bfloat16,
        window_left,
        int(causal),
        block_m,
        block_n,
        num_warps=4,
        num_stages=1,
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
