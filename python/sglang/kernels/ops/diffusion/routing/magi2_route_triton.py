# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 multi-head MoE routing: the gate GEMM fused with sigmoid top-k
selection (expert bias steers selection only), L1-normalized weights, and the
per-expert histogram the grouped expert GEMMs sort by."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

if torch.version.hip is not None:
    from triton.language.extra.hip import libdevice
else:
    from triton.language.extra.cuda import libdevice

from sglang.kernels.ops.diffusion.common.platform import (
    is_cuda_cap,
    is_cuda_sm,
    is_hip,
)


def _alloc(size, alignment, stream):
    return torch.empty(size, device="cuda", dtype=torch.int8)


_NUM_SMS = None


def _init_sms(dev):
    global _NUM_SMS
    triton.set_allocator(_alloc)
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(dev).multi_processor_count


def magi2_split_bf16x3(w):
    """fp32 [..] -> bf16 [3, ..] with w == hi + mid + lo to fp32 precision."""
    w = w.float()
    hi = w.bfloat16()
    r = w - hi.float()
    mid = r.bfloat16()
    lo = (r - mid.float()).bfloat16()
    return torch.stack([hi, mid, lo]).contiguous()


# --------------------------------------------------------------------------- #
# Fused router: the bf16 tokens [T, H, D] against the fp32 gate [H*E, D] split
# into three bf16 terms, so the dot runs on tensor cores at fp32 precision (no
# TF32), then sigmoid, +bias for selection, top-k, gather, L1 norm and scale on
# the tile in registers, so logits never reach memory.
# --------------------------------------------------------------------------- #
@triton.jit
def _route_tokens_kernel(
    tok_ptr,
    gate_ptr,
    bias_ptr,
    ids_ptr,
    w_ptr,
    cnt_ptr,
    rank_ptr,
    tokens,
    heads,
    route_scale,
    norm_eps,
    D: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GSTRIDE: tl.constexpr,
    RANK: tl.constexpr = False,
):
    head = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    tmask = t < tokens
    e = tl.arange(0, E)
    dd = tl.arange(0, BD)
    acc = tl.zeros([BT, E], dtype=tl.float32)
    for d0 in tl.static_range(0, D, BD):
        x = tl.load(
            tok_ptr + (t[:, None] * heads + head) * D + d0 + dd[None, :],
            mask=tmask[:, None],
            other=0.0,
        )
        # fp32 gate as three bf16 terms (8 + 8 + 8 mantissa bits): bf16 tokens are
        # exact, each product is exact in the fp32 accumulator. Accumulate smallest
        # residual first (lo -> mid -> hi) so small terms are not lost to rounding.
        off = (head * E + e[None, :]) * D + d0 + dd[:, None]
        acc = tl.dot(x, tl.load(gate_ptr + 2 * GSTRIDE + off), acc)
        acc = tl.dot(x, tl.load(gate_ptr + GSTRIDE + off), acc)
        acc = tl.dot(x, tl.load(gate_ptr + off), acc)
    score = tl.sigmoid(acc)
    bias = tl.load(bias_ptr + head * E + e)
    biased = score + bias[None, :]
    kk = tl.arange(0, BLOCK_K)
    sel_ids = tl.zeros([BT, BLOCK_K], dtype=tl.int32)
    sel_w = tl.zeros([BT, BLOCK_K], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        best = tl.max(biased, axis=1)
        idx = tl.min(tl.where(biased == best[:, None], e[None, :], E), axis=1)
        hit = e[None, :] == idx[:, None]
        wk = tl.sum(tl.where(hit, score, 0.0), axis=1)
        sel_ids = tl.where(kk[None, :] == k, idx[:, None], sel_ids)
        sel_w = tl.where(kk[None, :] == k, wk[:, None], sel_w)
        biased = tl.where(hit, float("-inf"), biased)
        if RANK:
            # Histogram for the MoE sort: the slot takes a distinct position in its expert.
            rank = tl.atomic_add(cnt_ptr + head * E + idx, 1, mask=tmask, sem="relaxed")
            tl.store(rank_ptr + (t * heads + head) * TOP_K + k, rank, mask=tmask)
    row = t * heads + head
    if NORM:
        total = tl.sum(tl.abs(sel_w), axis=1)
        sel_w = sel_w / tl.maximum(total, norm_eps)[:, None]
    sel_w = sel_w * route_scale
    m = tmask[:, None] & (kk[None, :] < TOP_K)
    tl.store(
        ids_ptr + row[:, None] * TOP_K + kk[None, :],
        (sel_ids + (head * E).to(tl.int32)).to(ids_ptr.dtype.element_ty),
        mask=m,
    )
    tl.store(w_ptr + row[:, None] * TOP_K + kk[None, :], sel_w, mask=m)


@triton.jit
def _route_tokens_sm10x_tma_kernel(
    tok_ptr,
    gate_ptr,
    bias_ptr,
    ids_ptr,
    w_ptr,
    T,
    H,
    route_scale,
    norm_eps,
    D: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    SMS: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    NK: tl.constexpr = D // BD
    xd = tl.make_tensor_descriptor(
        tok_ptr + head * D, shape=[T, D], strides=[H * D, 1], block_shape=[BT, BD]
    )
    gd = tl.make_tensor_descriptor(
        gate_ptr, shape=[3 * H * E, D], strides=[D, 1], block_shape=[E, BD]
    )
    e_idx = tl.arange(0, E)
    bias = tl.load(bias_ptr + head * E + e_idx)
    kk = tl.arange(0, TOP_K)
    n_tiles = tl.cdiv(T, BT)
    for tile in tl.range(
        tl.program_id(0).to(tl.int64),
        n_tiles,
        SMS,
        flatten=True,
        warp_specialize=True,
    ):
        t0 = tile * BT
        t = t0 + tl.arange(0, BT)
        tmask = t < T
        acc = tl.zeros([BT, E], dtype=tl.float32)
        for k in range(3 * NK):
            # Smallest residuals first so they are not lost to FP32 rounding.
            i = 2 - k // NK
            k0 = (k % NK) * BD
            x = xd.load([t0.to(tl.int32), k0])
            g = gd.load([((i * H + head) * E).to(tl.int32), k0])
            acc = tl.dot(x, g.T, acc)
        score = tl.sigmoid(acc)
        biased0 = score + bias[None, :]
        biased = tl.where(biased0 == biased0, biased0, float("-inf"))
        bits = biased.to(tl.uint32, bitcast=True)
        sign_mask = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(
            tl.uint32
        )
        ord_u32 = bits ^ sign_mask
        # Invert expert index in low bits so the lowest expert id wins FP32 ties.
        key = (ord_u32.to(tl.uint64) << 16) | ((E - 1 - e_idx)[None, :].to(tl.uint64))
        top_k = tl.topk(key, TOP_K, dim=1)
        sel_ids = E - 1 - (top_k & 0xFFFF).to(tl.int32)
        sel_w = tl.gather(score, sel_ids, axis=1)
        if NORM:
            total = tl.sum(tl.abs(sel_w), axis=1)
            sel_w = sel_w / tl.maximum(total, norm_eps)[:, None]
        sel_w = sel_w * route_scale
        row = t * H + head
        tl.store(
            ids_ptr + row[:, None] * TOP_K + kk[None, :],
            (sel_ids + (head * E).to(tl.int32)).to(ids_ptr.dtype.element_ty),
            mask=tmask[:, None],
        )
        tl.store(w_ptr + row[:, None] * TOP_K + kk[None, :], sel_w, mask=tmask[:, None])


def magi2_route_tokens(
    tokens,
    gate3,
    expert_bias,
    top_k,
    route_scale,
    route_norm,
    norm_eps,
    ids_dtype=torch.int64,
    with_ranks=False,
):
    """``tokens`` [T, H, D] bf16; ``gate3`` = ``magi2_split_bf16x3(gate)`` of the fp32
    [H * E, D] gate. Returns token-major [T * H, k], or None when unsupported.

    On AMD gfx950 (CDNA4), eligible BF16 top-8 routes dispatch to the native HIP
    MFMA kernel and zero-sort LDS histogram; all other GPU configs use Triton.

    ``with_ranks`` also returns int32 ``ranks`` [T * H, k] and ``counts`` [H * E]:
    the per-expert histogram, and for each slot a distinct position below its
    expert's count (atomic order, so not deterministic; the output of
    ``magi2_moe_bf16_ranked`` does not depend on it)."""
    if not (
        tokens.is_cuda
        and tokens.ndim == 3
        and tokens.dtype == torch.bfloat16
        and gate3 is not None
        and gate3.ndim == 3
        and gate3.shape[0] == 3
        and gate3.dtype == torch.bfloat16
        and expert_bias is not None
        and ids_dtype in (torch.int32, torch.int64)
    ):
        return None
    num_tokens, heads, dim = tokens.shape
    if heads <= 0 or dim <= 0 or dim % 64 != 0:
        return None
    if gate3.shape[1] % heads != 0 or gate3.shape[2] != dim:
        return None
    experts = gate3.shape[1] // heads
    if experts < 16 or (experts & (experts - 1)) or not (1 <= top_k <= experts):
        return None
    if expert_bias.numel() != heads * experts:
        return None
    tokens = tokens.contiguous()
    ids = torch.empty(
        (num_tokens * heads, top_k), dtype=ids_dtype, device=tokens.device
    )
    weights = torch.empty(
        (num_tokens * heads, top_k), dtype=torch.float32, device=tokens.device
    )
    if with_ranks:
        counts = torch.zeros(
            (heads * experts,), dtype=torch.int32, device=tokens.device
        )
        ranks = torch.empty(
            (num_tokens * heads, top_k), dtype=torch.int32, device=tokens.device
        )
    else:
        counts = ranks = ids
    if num_tokens == 0:
        if with_ranks:
            return ids, weights, ranks, counts
        return ids, weights
    hip = is_hip()
    norm_flag = route_norm and top_k > 1
    from sglang.kernels.ops.diffusion.routing.magi2_route_gfx950_jit import (
        can_use_magi2_route_gfx950,
        device_context,
        try_magi2_route_gfx950,
    )

    with device_context(tokens.device):
        if hip:
            gate3 = gate3.contiguous()
            expert_bias = expert_bias.float().contiguous()
            if can_use_magi2_route_gfx950(tokens, gate3, expert_bias, top_k):
                ids_i32 = (
                    ids
                    if ids_dtype == torch.int32
                    else torch.empty(
                        (num_tokens * heads, top_k),
                        dtype=torch.int32,
                        device=tokens.device,
                    )
                )
                if try_magi2_route_gfx950(
                    tokens,
                    gate3,
                    expert_bias,
                    ids_i32,
                    weights,
                    top_k,
                    route_scale,
                    norm_flag,
                    norm_eps,
                    token_major=True,
                ):
                    if with_ranks:
                        _launch_token_expert_ranks_hip(
                            ids_i32, ranks, counts, heads, num_tokens, top_k, experts
                        )
                    if ids_dtype != torch.int32:
                        ids.copy_(ids_i32)
                    if with_ranks:
                        return ids, weights, ranks, counts
                    return ids, weights

        if (
            not hip
            and not with_ranks
            and (is_cuda_cap(10, 0, tokens.device) or is_cuda_cap(10, 3, tokens.device))
            and (heads, dim, experts, top_k) == (4, 512, 256, 8)
            and 0 < tokens.numel() < 2**31
        ):
            _init_sms(tokens.device)
            gate3_c = gate3.contiguous()
            bias_c = expert_bias.float().contiguous()
            bt = 64
            n_tiles = triton.cdiv(num_tokens, bt)
            sms_per_head = min(max(1, _NUM_SMS // heads), n_tiles)
            _route_tokens_sm10x_tma_kernel[(sms_per_head, heads)](
                tokens,
                gate3_c,
                bias_c,
                ids,
                weights,
                num_tokens,
                heads,
                route_scale,
                norm_eps,
                D=dim,
                E=experts,
                TOP_K=top_k,
                NORM=norm_flag,
                BT=bt,
                BD=64,
                SMS=sms_per_head,
                num_warps=8,
                num_stages=4,
            )
            return ids, weights

        if hip:
            BT = 64 if experts <= 256 else 32
            launch_kw = {
                "num_warps": 4,
                "num_stages": 1,
                "matrix_instr_nonkdim": 16,
            }
        else:
            BT = 64
            launch_kw = {"num_warps": 8}

        _route_tokens_kernel[(heads, triton.cdiv(num_tokens, BT))](
            tokens,
            gate3,
            expert_bias,
            ids,
            weights,
            counts,
            ranks,
            num_tokens,
            heads,
            route_scale,
            norm_eps,
            D=dim,
            E=experts,
            TOP_K=top_k,
            NORM=norm_flag,
            BT=BT,
            BD=64,
            BLOCK_K=triton.next_power_of_2(top_k),
            GSTRIDE=gate3[0].numel(),
            RANK=with_ranks and not hip,
            **launch_kw,
        )
        if with_ranks and hip:
            _launch_token_expert_ranks_hip(
                ids, ranks, counts, heads, num_tokens, top_k, experts
            )
    if with_ranks:
        return ids, weights, ranks, counts
    return ids, weights


@triton.jit
def _sm103_router_logits_kernel(
    X,
    G,
    Y,
    T,
    H: tl.constexpr,
    E: tl.constexpr,
    D: tl.constexpr,
    TERMS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Group consecutive CTAs by head for gate locality. The x matrix stays
    # BF16 and head-interleaved. Reuse the FP32 accumulator for all terms.
    pid = tl.program_id(0)
    h = tl.program_id(1)
    m = pid // (E // BN) * BM + tl.arange(0, BM)
    n = pid % (E // BN) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for k in range(TERMS * (D // BK)):
        # Smallest residuals first so they can accumulate near zero.
        i = TERMS - 1 - k // (D // BK)
        j = (k % (D // BK)) * BK + tl.arange(0, BK)
        x = tl.load(
            X + (m[:, None] * H + h) * D + j[None, :], mask=m[:, None] < T, other=0
        )
        g = tl.load(G + ((i * H + h) * E + n[:, None]) * D + j[None, :])
        acc = tl.dot(x, tl.trans(g), acc)
    tl.store(Y + (h * T + m[:, None]) * E + n[None, :], acc, mask=m[:, None] < T)


@triton.jit
def _sm10x_router_logits_tma_kernel(
    X,
    G,
    Y,
    T,
    H: tl.constexpr,
    E: tl.constexpr,
    D: tl.constexpr,
    SMS: tl.constexpr,
    TERMS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Persistent warp-specialized TMA BF16x3 router logits for Blackwell SM10x.

    Bit-identical to ``_sm103_router_logits_kernel`` (same tile dimensions and
    smallest-term-first accumulation order) while overlapping TMA loads with MMAs.
    """
    MT = tl.cdiv(T, BM)
    NT: tl.constexpr = E // BN
    h = tl.program_id(1)
    xd = tl.make_tensor_descriptor(
        X + h * D, shape=[T, D], strides=[H * D, 1], block_shape=[BM, BK]
    )
    gd = tl.make_tensor_descriptor(
        G, shape=[TERMS * H * E, D], strides=[D, 1], block_shape=[BN, BK]
    )
    yd = tl.make_tensor_descriptor(
        Y + h * T * E, shape=[T, E], strides=[E, 1], block_shape=[BM, BN]
    )
    tiles = MT * NT
    for tile in tl.range(
        tl.program_id(0), tiles, SMS, flatten=True, warp_specialize=True
    ):
        pm = tile // NT
        pn = tile % NT
        acc = tl.zeros((BM, BN), tl.float32)
        for k in range(TERMS * (D // BK)):
            # Smallest residuals first so they can accumulate near zero.
            i = TERMS - 1 - k // (D // BK)
            k0 = k % (D // BK)
            x = xd.load([pm * BM, k0 * BK])
            g = gd.load([(i * H + h) * E + pn * BN, k0 * BK])
            acc = tl.dot(x, g.T, acc)
        yd.store([pm * BM, pn * BN], acc)


def magi2_sm103_router_logits(
    tokens: torch.Tensor, gate3: torch.Tensor
) -> torch.Tensor:
    """Base-only BF16 tokens and cached gate terms. Return head-major FP32 logits."""
    t, h, d = tokens.shape
    e = 256
    assert tokens.is_contiguous() and tokens.dtype == torch.bfloat16
    assert gate3.is_contiguous() and gate3.dtype == torch.bfloat16
    assert gate3.shape == (3, h * e, d) and d == 512
    assert 0 < tokens.numel() < 2**31
    logits = torch.empty((h, t, e), dtype=torch.float32, device=tokens.device)
    tiles_per_head = triton.cdiv(t, 128) * (e // 128)
    if is_cuda_sm(10, tokens.device):
        _init_sms(tokens.device)
        sms_per_head = min(max(1, _NUM_SMS // h), tiles_per_head)
        _sm10x_router_logits_tma_kernel[(sms_per_head, h)](
            tokens,
            gate3,
            logits,
            t,
            h,
            e,
            d,
            SMS=sms_per_head,
            TERMS=3,
            BM=128,
            BN=128,
            BK=64,
            num_warps=4,
            num_stages=4,
        )
        return logits
    grid = (tiles_per_head, h)
    _sm103_router_logits_kernel[grid](
        tokens,
        gate3,
        logits,
        t,
        h,
        e,
        d,
        TERMS=3,
        BM=128,
        BN=128,
        BK=64,
        num_warps=4,
        num_stages=3,
    )
    return logits


@triton.jit
def _route_post_exact_kernel(
    logits_ptr,
    bias_ptr,
    ids_ptr,
    w_ptr,
    tie_cnt_ptr,
    tie_rows_ptr,
    tie_scores_ptr,
    tie_biased_ptr,
    T,
    route_scale,
    norm_eps,
    MAX_TIES: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Exact CUDA post-bmm routing: sigmoid, +bias, top-8, vec4_b L1 norm,
    and ascending expert ID sort.

    Any row with an exact FP32 tie in its top-k (including the k-th boundary)
    is copied into fixed-size GPU tie buffers so a zero-sync GPU patch can
    overwrite just those rows with ``torch.topk`` for guaranteed 0-ULP parity.
    """
    # Long videos can exceed the CUDA grid.y limit of 65,535 token tiles.
    h = tl.program_id(1).to(tl.int64)
    t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    tm = t < T
    e = tl.arange(0, E)
    x = tl.load(
        logits_ptr + (h * T + t[:, None]) * E + e[None, :],
        mask=tm[:, None],
        other=0.0,
    )
    one = tl.full((BLOCK_T, E), 1.0, tl.float32)
    score = tl.div_rn(one, one + libdevice.exp(-x))
    bias = tl.load(bias_ptr + h * E + e)
    biased0 = score + bias[None, :]
    biased = tl.where(biased0 == biased0, biased0, float("-inf"))
    avail = tl.full((BLOCK_T, E), True, dtype=tl.int1)

    kk = tl.arange(0, TOP_K)
    sel_ids = tl.zeros((BLOCK_T, TOP_K), dtype=tl.int32)
    sel_w = tl.zeros((BLOCK_T, TOP_K), dtype=tl.float32)
    has_tie = tl.sum((biased0 != biased0).to(tl.int32), axis=1) > 0
    for k in tl.static_range(TOP_K):
        cur = tl.where(avail, biased, float("-inf"))
        best = tl.max(cur, axis=1)
        eq = avail & (cur == best[:, None])
        has_tie = has_tie | (tl.sum(eq.to(tl.int32), axis=1) != 1)
        idx = tl.min(tl.where(eq, e[None, :], E), axis=1)
        hit = e[None, :] == idx[:, None]
        wk = tl.sum(tl.where(hit, score, 0.0), axis=1)
        sel_ids = tl.where(kk[None, :] == k, idx[:, None], sel_ids)
        sel_w = tl.where(kk[None, :] == k, wk[:, None], sel_w)
        avail = avail & (~hit)

    tie_mask = tm & has_tie
    slot = tl.atomic_add(
        tie_cnt_ptr + tl.zeros((BLOCK_T,), dtype=tl.int32),
        1,
        mask=tie_mask,
        sem="relaxed",
    )
    in_buf = tie_mask & (slot < MAX_TIES)
    tl.store(tie_rows_ptr + slot, (h * T + t).to(tl.int64), mask=in_buf)
    buf_off = slot.to(tl.int64)[:, None] * E + e[None, :]
    tl.store(tie_scores_ptr + buf_off, score, mask=in_buf[:, None])
    tl.store(tie_biased_ptr + buf_off, biased0, mask=in_buf[:, None])

    if NORM:
        # Match PyTorch CUDA F.normalize(p=1) reduction order on 8 contiguous elements:
        # ((w0 + w4) + (w2 + w6)) + ((w1 + w5) + (w3 + w7))
        w_abs = tl.abs(sel_w)
        ev, od = tl.split(tl.reshape(w_abs, (BLOCK_T, 4, 2)))
        e02, e46 = tl.split(tl.reshape(ev, (BLOCK_T, 2, 2)))
        o13, o57 = tl.split(tl.reshape(od, (BLOCK_T, 2, 2)))
        w0, w4 = tl.split(e02)
        w2, w6 = tl.split(e46)
        w1, w5 = tl.split(o13)
        w3, w7 = tl.split(o57)
        total = ((w0 + w4) + (w2 + w6)) + ((w1 + w5) + (w3 + w7))
        sel_w = tl.div_rn(sel_w, tl.maximum(total, norm_eps)[:, None])
    sel_w = sel_w * route_scale

    # Sort the 8 selected (expert_id, weight) pairs by ascending expert_id so the
    # downstream combine kernel preserves the exact per-expert summation order.
    rem_ids = sel_ids
    out_base = (h * T + t) * TOP_K
    for k in tl.static_range(TOP_K):
        mn = tl.min(rem_ids, axis=1)
        hit = rem_ids == mn[:, None]
        wk = tl.sum(tl.where(hit, sel_w, 0.0), axis=1)
        tl.store(ids_ptr + out_base + k, mn, mask=tm)
        tl.store(w_ptr + out_base + k, wk, mask=tm)
        rem_ids = tl.where(hit, E, rem_ids)


@triton.jit
def _patch_tie_rows_kernel(
    tie_cnt_ptr,
    tie_rows_ptr,
    sub_ids_ptr,
    sub_w_ptr,
    ids_ptr,
    w_ptr,
    MAX_TIES: tl.constexpr,
    TOP_K: tl.constexpr,
):
    """Overwrite the 0..MAX_TIES tied rows on GPU with zero host synchronization."""
    slot = tl.program_id(0)
    n = tl.minimum(tl.load(tie_cnt_ptr), MAX_TIES)
    if slot >= n:
        return
    row = tl.load(tie_rows_ptr + slot)
    kk = tl.arange(0, TOP_K)
    src = slot * TOP_K + kk
    dst = row * TOP_K + kk
    tl.store(ids_ptr + dst, tl.load(sub_ids_ptr + src))
    tl.store(w_ptr + dst, tl.load(sub_w_ptr + src))


@triton.jit
def _head_expert_ranks_kernel(
    ids_ptr,
    ranks_ptr,
    counts_ptr,
    n_per_head,
    ids_head_stride,
    E: tl.constexpr,
    BLOCK: tl.constexpr,
):
    h = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n_per_head
    off = h * n_per_head + i
    expert = tl.load(ids_ptr + h * ids_head_stride + i, mask=m, other=0)
    rank = tl.atomic_add(counts_ptr + h * E + expert, 1, mask=m, sem="relaxed")
    tl.store(ranks_ptr + off, rank, mask=m)


@triton.jit
def _route_post_exact_hip_kernel(
    logits_ptr,
    bias_ptr,
    ids_ptr,
    w_ptr,
    tie_cnt_ptr,
    tie_rows_ptr,
    T,
    route_scale,
    norm_eps,
    MAX_TIES: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Exact ROCm/HIP post-bmm routing with 0-ULP parity to PyTorch eager.

    Uses a 1D linearized grid (immune to 65,535 grid.y limits on 15s+ videos),
    native 32-bit intra-wavefront DPP reductions (8 lanes/row at BT=32, nw=4:
    zero LDS, zero s_barrier, zero ds_bpermute), 1-reduction exact tie
    detection (cur_best == prev_best plus one boundary check against the (k+1)-th
    max), L1-cached reload of only the top-k winning logits to keep register
    pressure minimal, ROCm pairwise F.normalize(p=1) reduction order, and a
    single tl.sort + vectorized store for ascending local expert IDs.
    """
    n_tiles = tl.cdiv(T, BLOCK_T)
    pid = tl.program_id(0).to(tl.int64)
    h = pid // n_tiles
    tile = pid % n_tiles
    t = tile * BLOCK_T + tl.arange(0, BLOCK_T)
    tm = t < T
    e = tl.arange(0, E)
    row_base = (h * T + t[:, None]) * E
    x = tl.load(logits_ptr + row_base + e[None, :], mask=tm[:, None], other=0.0)
    one = tl.full((BLOCK_T, E), 1.0, tl.float32)
    score = tl.div_rn(one, one + libdevice.exp(-x))
    bias = tl.load(bias_ptr + h * E + e)
    biased = score + bias[None, :]
    is_nan = biased != biased
    biased = tl.where(is_nan, float("-inf"), biased)

    kk = tl.arange(0, TOP_K)
    sel_ids = tl.zeros((BLOCK_T, TOP_K), dtype=tl.int32)
    has_tie = tl.sum(is_nan.to(tl.int32), axis=1) > 0
    prev_best = tl.zeros((BLOCK_T,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        best = tl.max(biased, axis=1)
        if k > 0:
            has_tie = has_tie | (best == prev_best)
        prev_best = best
        idx = tl.min(tl.where(biased == best[:, None], e[None, :], E), axis=1)
        sel_ids = tl.where(kk[None, :] == k, idx[:, None], sel_ids)
        biased = tl.where(e[None, :] == idx[:, None], float("-inf"), biased)
    # Boundary tie at the k-th slot iff the (k+1)-th largest equals the k-th.
    has_tie = has_tie | (tl.max(biased, axis=1) == prev_best)

    tie_mask = tm & has_tie
    slot = tl.atomic_add(
        tie_cnt_ptr + tl.zeros((BLOCK_T,), dtype=tl.int32),
        1,
        mask=tie_mask,
        sem="relaxed",
    )
    in_buf = tie_mask & (slot < MAX_TIES)
    tl.store(tie_rows_ptr + slot, (h * T + t).to(tl.int64), mask=in_buf)

    # Reload only the TOP_K winning logits from L1 cache so score stays dead
    # during the top-k loop, cutting VGPR pressure and eliminating k reductions.
    sel_ids_safe = tl.minimum(sel_ids, E - 1)
    sel_x = tl.load(logits_ptr + row_base + sel_ids_safe, mask=tm[:, None], other=0.0)
    one_k = tl.full((BLOCK_T, TOP_K), 1.0, tl.float32)
    sel_w = tl.div_rn(one_k, one_k + libdevice.exp(-sel_x))

    if NORM:
        # Match PyTorch ROCm F.normalize(p=1) pairwise reduction on 8 elements:
        # ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7))
        w_abs = tl.abs(sel_w)
        ev, od = tl.split(tl.reshape(w_abs, (BLOCK_T, 4, 2)))
        p0, p1 = tl.split(tl.reshape(ev + od, (BLOCK_T, 2, 2)))
        q0, q1 = tl.split(p0 + p1)
        total = q0 + q1
        sel_w = tl.div_rn(sel_w, tl.maximum(total, norm_eps)[:, None])
    sel_w = sel_w * route_scale

    # Sort the 8 distinct (expert_id, weight) pairs by ascending expert_id.
    pair = (sel_ids_safe.to(tl.uint64) << 32) | sel_w.to(tl.uint32, bitcast=True).to(
        tl.uint64
    )
    sp = tl.sort(pair, dim=1)
    out_ids = (sp >> 32).to(tl.int32)
    out_w = (sp & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    out_off = (h * T + t[:, None]) * TOP_K + kk[None, :]
    tl.store(ids_ptr + out_off, out_ids, mask=tm[:, None])
    tl.store(w_ptr + out_off, out_w, mask=tm[:, None])


@triton.jit
def _prep_tie_rows_hip_kernel(
    tie_cnt_ptr,
    tie_rows_ptr,
    logits_ptr,
    bias_ptr,
    tie_scores_ptr,
    tie_biased_ptr,
    T,
    MAX_TIES: tl.constexpr,
    E: tl.constexpr,
):
    """Populate score/biased rows only for actual tied rows; early-exits when 0."""
    slot = tl.program_id(0).to(tl.int64)
    n = tl.minimum(tl.load(tie_cnt_ptr), MAX_TIES)
    if slot >= n:
        return
    row = tl.load(tie_rows_ptr + slot)
    h = row // T
    e = tl.arange(0, E)
    x = tl.load(logits_ptr + row * E + e)
    one = tl.full((E,), 1.0, tl.float32)
    score = tl.div_rn(one, one + libdevice.exp(-x))
    bias = tl.load(bias_ptr + h * E + e)
    tl.store(tie_scores_ptr + slot * E + e, score)
    tl.store(tie_biased_ptr + slot * E + e, score + bias)


@triton.jit
def _patch_tie_rows_hip_kernel(
    tie_cnt_ptr,
    tie_rows_ptr,
    sub_ids_ptr,
    tie_scores_ptr,
    ids_ptr,
    w_ptr,
    route_scale,
    norm_eps,
    MAX_TIES: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM: tl.constexpr,
):
    """Fused zero-sync GPU patch for tied rows: gather, pairwise norm, scale, sort."""
    slot = tl.program_id(0).to(tl.int64)
    n = tl.minimum(tl.load(tie_cnt_ptr), MAX_TIES)
    if slot >= n:
        return
    row = tl.load(tie_rows_ptr + slot)
    kk = tl.arange(0, TOP_K)
    sel_ids = tl.load(sub_ids_ptr + slot * TOP_K + kk).to(tl.int32)
    sel_w = tl.load(tie_scores_ptr + slot * E + sel_ids)
    if NORM:
        w_abs = tl.abs(sel_w)
        ev, od = tl.split(tl.reshape(w_abs, (4, 2)))
        p0, p1 = tl.split(tl.reshape(ev + od, (2, 2)))
        q0, q1 = tl.split(p0 + p1)
        total = q0 + q1
        sel_w = tl.div_rn(sel_w, tl.maximum(total, norm_eps))
    sel_w = sel_w * route_scale
    pair = (sel_ids.to(tl.uint64) << 32) | sel_w.to(tl.uint32, bitcast=True).to(
        tl.uint64
    )
    sp = tl.sort(pair, dim=0)
    out_ids = (sp >> 32).to(tl.int32)
    out_w = (sp & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    tl.store(ids_ptr + row * TOP_K + kk, out_ids)
    tl.store(w_ptr + row * TOP_K + kk, out_w)


@triton.jit(do_not_specialize=["n_per_head"])
def _head_expert_ranks_hip_kernel(
    ids_ptr,
    ranks_ptr,
    counts_ptr,
    n_per_head,
    E: tl.constexpr,
    BLOCK: tl.constexpr,
    SHIFT: tl.constexpr,
):
    """Low-atomic per-head histogram & rank assignment on ROCm/HIP.

    Each CTA coalesces up to BLOCK slots via hardware-LDS tl.histogram so every
    active expert takes at most 1 global atomic per CTA instead of 1 per slot,
    then sorts (expert << SHIFT) | pos to assign exact intra-CTA offsets.
    """
    n_per_head_i64 = n_per_head.to(tl.int64)
    n_tiles = tl.cdiv(n_per_head_i64, BLOCK)
    pid = tl.program_id(0).to(tl.int64)
    h = pid // n_tiles
    tile = pid % n_tiles
    pos = tl.arange(0, BLOCK)
    i = tile * BLOCK + pos
    m = i < n_per_head_i64
    base_off = h * n_per_head_i64 + tile * BLOCK
    expert = tl.load(ids_ptr + base_off + pos, mask=m, other=0).to(tl.int32)
    in_range = m & (expert >= 0) & (expert < E)

    local_cnt = tl.histogram(expert, E, mask=in_range)
    e = tl.arange(0, E)
    # Masking zero bins can leave all counts at zero in both HIP kernels on Triton 3.8.
    cta_base = tl.atomic_add(counts_ptr + h * E + e, local_cnt, sem="relaxed")
    run_start = tl.cumsum(local_cnt, axis=0) - local_cnt
    delta = cta_base - run_start

    # Out-of-bounds or invalid slots sort strictly past valid bins and write 0.
    expert_sort = tl.where(in_range, expert, E)
    key = (expert_sort.to(tl.uint32) << SHIFT) | pos.to(tl.uint32)
    skey = tl.sort(key, dim=0)
    se = (skey >> SHIFT).to(tl.int32)
    spos = (skey & ((1 << SHIFT) - 1)).to(tl.int32)
    valid = se < E
    se_safe = tl.where(valid, se, 0)
    grank = tl.where(valid, tl.gather(delta, se_safe, axis=0) + pos, 0)
    in_bounds = (tile * BLOCK + spos.to(tl.int64)) < n_per_head_i64
    tl.store(ranks_ptr + base_off + spos, grank, mask=in_bounds)


@triton.jit(do_not_specialize=["num_tokens"])
def _token_expert_ranks_hip_kernel(
    ids_ptr,
    ranks_ptr,
    counts_ptr,
    num_tokens,
    H: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
    SHIFT: tl.constexpr,
):
    """Low-atomic token-major histogram & rank assignment on ROCm/HIP.

    Decouples expert histogramming from the router GEMM kernel using hardware-LDS
    tl.histogram (at most 1 global atomic per active expert per CTA) for any
    top_k and non-gfx950 HIP fallback paths.
    """
    n_per_head = num_tokens.to(tl.int64) * TOP_K
    n_tiles = tl.cdiv(n_per_head, BLOCK)
    pid = tl.program_id(0).to(tl.int64)
    h = pid // n_tiles
    tile = pid % n_tiles
    pos = tl.arange(0, BLOCK)
    i = tile * BLOCK + pos
    m = i < n_per_head
    tok = i // TOP_K
    k = i % TOP_K
    off = (tok * H + h) * TOP_K + k
    h_base_ty = (h * E).to(ids_ptr.dtype.element_ty)
    expert = tl.load(ids_ptr + off, mask=m, other=h_base_ty).to(tl.int32) - (h * E).to(
        tl.int32
    )
    in_range = m & (expert >= 0) & (expert < E)

    local_cnt = tl.histogram(expert, E, mask=in_range)
    e = tl.arange(0, E)
    cta_base = tl.atomic_add(counts_ptr + h * E + e, local_cnt, sem="relaxed")
    run_start = tl.cumsum(local_cnt, axis=0) - local_cnt
    delta = cta_base - run_start

    expert_sort = tl.where(in_range, expert, E)
    key = (expert_sort.to(tl.uint32) << SHIFT) | pos.to(tl.uint32)
    skey = tl.sort(key, dim=0)
    se = (skey >> SHIFT).to(tl.int32)
    spos = (skey & ((1 << SHIFT) - 1)).to(tl.int32)
    valid = se < E
    se_safe = tl.where(valid, se, 0)
    grank = tl.where(valid, tl.gather(delta, se_safe, axis=0) + pos, 0)
    si = tile * BLOCK + spos.to(tl.int64)
    in_bounds = si < n_per_head
    stok = si // TOP_K
    sk = si % TOP_K
    soff = (stok * H + h) * TOP_K + sk
    tl.store(ranks_ptr + soff, grank, mask=in_bounds)


def _hip_rank_block_params(n_per_head: int) -> tuple[int, int, int]:
    if n_per_head <= 512:
        return 512, 9, 4
    if n_per_head <= 1024:
        return 1024, 10, 4
    return 2048, 11, 4


def _launch_token_expert_ranks_hip(
    ids: torch.Tensor,
    ranks: torch.Tensor,
    counts: torch.Tensor,
    heads: int,
    num_tokens: int,
    top_k: int,
    experts: int,
) -> None:
    if top_k == 8:
        from sglang.kernels.ops.diffusion.routing.magi2_route_gfx950_jit import (
            try_magi2_expert_ranks_gfx950,
        )

        if try_magi2_expert_ranks_gfx950(
            ids, ranks, counts, heads, experts, token_major=True
        ):
            return
    n_per_head = num_tokens * top_k
    h_blk, h_shift, h_nw = _hip_rank_block_params(n_per_head)
    _token_expert_ranks_hip_kernel[(heads * triton.cdiv(n_per_head, h_blk),)](
        ids,
        ranks,
        counts,
        num_tokens,
        H=heads,
        E=experts,
        TOP_K=top_k,
        BLOCK=h_blk,
        SHIFT=h_shift,
        num_warps=h_nw,
    )


def _launch_head_expert_ranks_hip(
    ids: torch.Tensor,
    ranks: torch.Tensor,
    counts: torch.Tensor,
    heads: int,
    n_per_head: int,
    experts: int,
) -> None:
    if ids.ndim == 3 and ids.shape[2] == 8:
        from sglang.kernels.ops.diffusion.routing.magi2_route_gfx950_jit import (
            try_magi2_expert_ranks_gfx950,
        )

        if try_magi2_expert_ranks_gfx950(
            ids, ranks, counts, heads, experts, token_major=False
        ):
            return
    h_blk, h_shift, h_nw = _hip_rank_block_params(n_per_head)
    _head_expert_ranks_hip_kernel[(heads * triton.cdiv(n_per_head, h_blk),)](
        ids,
        ranks,
        counts,
        n_per_head,
        E=experts,
        BLOCK=h_blk,
        SHIFT=h_shift,
        num_warps=h_nw,
    )


@triton.jit(do_not_specialize=["T"])
def _route_base_bf16x3_hip_kernel(
    tok_ptr,
    gate3_ptr,
    bias_ptr,
    ids_ptr,
    w_ptr,
    T,
    route_scale,
    norm_eps,
    H: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    GSTRIDE: tl.constexpr,
):
    """Fused ROCm/HIP MAGI-2 Base router (BF16x3 24-bit FP32 gate GEMM + exact post).

    Reads token-major BF16 ``tokens [T, H, D]`` directly without casting or
    transposing to FP32, accumulates the exact 3-term BF16 decomposition of the
    FP32 gate smallest-first (lo -> mid -> hi) in FP32 with direct column-major
    loads (avoiding 24 LDS transposes/CTA on gfx950), keeps logits in registers
    (zero logits HBM roundtrip), and emits head-major ``ids``/``weights`` sorted
    ascending by local expert ID with exact ROCm pairwise L1 normalization.
    """
    T64 = T.to(tl.int64)
    n_tiles = tl.cdiv(T64, BT)
    pid = tl.program_id(0).to(tl.int64)
    h = pid // n_tiles
    tile = pid % n_tiles
    t0 = tile * BT
    dt = tl.arange(0, BT)
    tm = (t0 + dt) < T64
    e = tl.arange(0, E)
    dd = tl.arange(0, BD)

    tok_base = tok_ptr + (t0 * H + h) * D
    g_base = gate3_ptr + h * (E * D)
    acc = tl.zeros((BT, E), dtype=tl.float32)

    for d0 in tl.static_range(0, D, BD):
        x = tl.load(
            tok_base + dt[:, None] * (H * D) + (d0 + dd[None, :]),
            mask=tm[:, None],
            other=0.0,
        )
        off = e[None, :] * D + (d0 + dd[:, None])
        acc = tl.dot(x, tl.load(g_base + 2 * GSTRIDE + off), acc)
        acc = tl.dot(x, tl.load(g_base + GSTRIDE + off), acc)
        acc = tl.dot(x, tl.load(g_base + off), acc)

    one = tl.full((BT, E), 1.0, tl.float32)
    score = tl.div_rn(one, one + libdevice.exp(-acc))
    bias = tl.load(bias_ptr + h * E + e)
    biased = score + bias[None, :]

    kk = tl.arange(0, TOP_K)
    sel_ids = tl.zeros((BT, TOP_K), dtype=tl.int32)
    sel_w = tl.zeros((BT, TOP_K), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        best = tl.max(biased, axis=1)
        idx = tl.min(tl.where(biased == best[:, None], e[None, :], E), axis=1)
        hit = e[None, :] == idx[:, None]
        wk = tl.sum(tl.where(hit, score, 0.0), axis=1)
        sel_ids = tl.where(kk[None, :] == k, idx[:, None], sel_ids)
        sel_w = tl.where(kk[None, :] == k, wk[:, None], sel_w)
        biased = tl.where(hit, float("-inf"), biased)

    if NORM:
        # Match PyTorch ROCm F.normalize(p=1) pairwise reduction on 8 elements:
        # ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7))
        w_abs = tl.abs(sel_w)
        ev, od = tl.split(tl.reshape(w_abs, (BT, 4, 2)))
        p0, p1 = tl.split(tl.reshape(ev + od, (BT, 2, 2)))
        q0, q1 = tl.split(p0 + p1)
        total = q0 + q1
        sel_w = tl.div_rn(sel_w, tl.maximum(total, norm_eps)[:, None])
    sel_w = sel_w * route_scale

    sel_ids_safe = tl.minimum(sel_ids, E - 1)
    pair = (sel_ids_safe.to(tl.uint64) << 32) | sel_w.to(tl.uint32, bitcast=True).to(
        tl.uint64
    )
    sp = tl.sort(pair, dim=1)
    out_ids = (sp >> 32).to(tl.int32)
    out_w = (sp & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    out_off = (h * T64 + t0 + dt[:, None]) * TOP_K + kk[None, :]
    tl.store(ids_ptr + out_off, out_ids, mask=tm[:, None])
    tl.store(w_ptr + out_off, out_w, mask=tm[:, None])


def magi2_route_base_hip(
    tokens: torch.Tensor,
    gate3: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Zero-sync fused ROCm/HIP Base router: BF16x3 gate GEMM + exact post +
    LDS per-head histogram, returning head-major ``(ids, weights, ranks, counts)``
    with ascending local expert IDs."""
    if not (
        tokens.is_cuda
        and is_hip()
        and tokens.dtype == torch.bfloat16
        and tokens.ndim == 3
        and top_k == 8
    ):
        return None
    num_tokens, heads, dim = tokens.shape
    if gate3.ndim != 3 or gate3.shape[0] != 3 or gate3.dtype != torch.bfloat16:
        return None
    if gate3.shape[1] % heads != 0 or gate3.shape[2] != dim:
        return None
    experts = gate3.shape[1] // heads
    if dim % 64 != 0 or experts < 16 or experts > 256 or (experts & (experts - 1)):
        return None
    tokens = tokens.contiguous()
    gate3 = gate3.contiguous()
    expert_bias = expert_bias.float().contiguous()
    dev = tokens.device
    ids = torch.empty((heads, num_tokens, top_k), dtype=torch.int32, device=dev)
    weights = torch.empty((heads, num_tokens, top_k), dtype=torch.float32, device=dev)
    ranks = torch.empty((heads, num_tokens, top_k), dtype=torch.int32, device=dev)
    counts = torch.zeros((heads, experts), dtype=torch.int32, device=dev)
    if num_tokens == 0:
        return ids, weights, ranks, counts

    norm_flag = route_norm and top_k > 1
    from sglang.kernels.ops.diffusion.routing.magi2_route_gfx950_jit import (
        device_context,
        try_magi2_route_gfx950,
    )

    with device_context(dev):
        if not try_magi2_route_gfx950(
            tokens,
            gate3,
            expert_bias,
            ids,
            weights,
            top_k,
            route_scale,
            norm_flag,
            norm_eps,
            token_major=False,
        ):
            bt = 32
            _route_base_bf16x3_hip_kernel[(heads * triton.cdiv(num_tokens, bt),)](
                tokens,
                gate3,
                expert_bias,
                ids,
                weights,
                num_tokens,
                route_scale,
                norm_eps,
                H=heads,
                D=dim,
                E=experts,
                TOP_K=top_k,
                NORM=norm_flag,
                BT=bt,
                BD=64,
                GSTRIDE=gate3[0].numel(),
                num_warps=4,
                num_stages=2,
                matrix_instr_nonkdim=16,
                waves_per_eu=3,
                enable_fp_fusion=False,
            )
        _launch_head_expert_ranks_hip(
            ids, ranks, counts, heads, num_tokens * top_k, experts
        )
    return ids, weights, ranks, counts


def _magi2_route_post_exact_hip(
    logits: torch.Tensor,
    expert_bias: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    ranks: torch.Tensor,
    counts: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    heads, tokens, experts = logits.shape
    dev = logits.device
    max_ties = 128
    tie_cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
    tie_rows = torch.empty((max_ties,), dtype=torch.int64, device=dev)
    tie_scores = torch.zeros((max_ties, experts), dtype=torch.float32, device=dev)
    tie_biased = torch.zeros((max_ties, experts), dtype=torch.float32, device=dev)

    # Keep bt * E <= 8192 to avoid VGPR spilling; 8 rows/warp (8 lanes/row) keeps
    # all reductions inside pure-register DPP on gfx950.
    if experts <= 256:
        bt, nw = (8, 1) if tokens < 8192 else (32, 4)
    elif experts == 512:
        bt, nw = (4, 1) if tokens < 8192 else (16, 4)
    else:
        bt, nw = 8, 4

    norm_flag = route_norm and top_k > 1
    _route_post_exact_hip_kernel[(heads * triton.cdiv(tokens, bt),)](
        logits,
        expert_bias,
        ids,
        weights,
        tie_cnt,
        tie_rows,
        tokens,
        route_scale,
        norm_eps,
        MAX_TIES=max_ties,
        E=experts,
        TOP_K=top_k,
        NORM=norm_flag,
        BLOCK_T=bt,
        num_warps=nw,
        enable_fp_fusion=False,
    )
    # Zero-sync GPU patch for any rows with an exact FP32 tie in top-k.
    _prep_tie_rows_hip_kernel[(max_ties,)](
        tie_cnt,
        tie_rows,
        logits,
        expert_bias,
        tie_scores,
        tie_biased,
        tokens,
        MAX_TIES=max_ties,
        E=experts,
        num_warps=1,
        enable_fp_fusion=False,
    )
    sub_ids = torch.topk(tie_biased, k=top_k, dim=-1, sorted=True)[1].contiguous()
    _patch_tie_rows_hip_kernel[(max_ties,)](
        tie_cnt,
        tie_rows,
        sub_ids,
        tie_scores,
        ids,
        weights,
        route_scale,
        norm_eps,
        MAX_TIES=max_ties,
        E=experts,
        TOP_K=top_k,
        NORM=norm_flag,
        num_warps=1,
        enable_fp_fusion=False,
    )
    _launch_head_expert_ranks_hip(ids, ranks, counts, heads, tokens * top_k, experts)
    return ids, weights, ranks, counts


@triton.jit
def _head_expert_ranks_cta_kernel(
    ids_ptr,
    ranks_ptr,
    counts_ptr,
    n_per_head,
    ids_head_stride,
    E: tl.constexpr,
    BLOCK: tl.constexpr,
    SHIFT: tl.constexpr,
):
    """CTA-aggregated per-head expert ranking: one global atomic per active expert per CTA.

    Computes an exact 0-ULP bijection mapping each expert's slots to ``0..count-1``
    by histogramming and sorting ``(expert, local_idx)`` in registers.
    """
    h = tl.program_id(0).to(tl.int64)
    block_start = tl.program_id(1).to(tl.int64) * BLOCK
    idx = tl.arange(0, BLOCK)
    m = (block_start + idx) < n_per_head
    base = h * n_per_head + block_start
    expert = tl.load(ids_ptr + h * ids_head_stride + block_start + idx, mask=m, other=E)
    local_cnt = tl.histogram(expert, E, mask=m)
    e = tl.arange(0, E)
    exp_start = tl.cumsum(local_cnt, axis=0) - local_cnt
    cta_base = tl.atomic_add(
        counts_ptr + h * E + e, local_cnt, mask=local_cnt > 0, sem="relaxed"
    )
    delta = cta_base - exp_start
    s_key = tl.sort((expert << SHIFT) | idx)
    s_exp = s_key >> SHIFT
    s_idx = s_key & ((1 << SHIFT) - 1)
    s_valid = s_exp < E
    d_val = tl.gather(delta, tl.where(s_valid, s_exp, 0), axis=0)
    tl.store(ranks_ptr + base + s_idx, idx + d_val, mask=s_valid)


def magi2_route_post_exact(
    logits: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Zero-sync fused 0-ULP post-bmm router for CUDA and ROCm MAGI-2 Base (head-major).

    Takes exact FP32 ``logits`` ``[H, T, E]`` from ``torch.bmm`` and returns
    head-major ``(ids [H, T, k] int32, weights [H, T, k] fp32, ranks [H, T, k] int32,
    counts [H, E] int32)`` with each token's experts sorted ascending by local ID.
    """
    if not (
        logits.is_cuda
        and (torch.version.cuda is not None or torch.version.hip is not None)
        and logits.dtype == torch.float32
        and logits.ndim == 3
        and top_k == 8
    ):
        return None
    heads, tokens, experts = logits.shape
    if experts < 16 or (experts & (experts - 1)):
        return None
    logits = logits.contiguous()
    expert_bias = expert_bias.float().contiguous()
    if torch.version.hip is not None:
        dev = logits.device
        ids = torch.empty((heads, tokens, top_k), dtype=torch.int32, device=dev)
        weights = torch.empty_like(ids, dtype=torch.float32)
        ranks = torch.empty_like(ids)
        counts = ids.new_zeros((heads, experts))
        if not tokens:
            return ids, weights, ranks, counts
        from sglang.kernels.ops.diffusion.routing.magi2_route_gfx950_jit import (
            device_context,
        )

        with device_context(dev):
            return _magi2_route_post_exact_hip(
                logits,
                expert_bias,
                ids,
                weights,
                ranks,
                counts,
                top_k,
                route_scale,
                route_norm,
                norm_eps,
            )

    ids, weights = _route_post_exact_cuda(
        logits, expert_bias, top_k, route_scale, route_norm, norm_eps
    )
    return ids, weights, *_head_expert_ranks(ids, experts)


def _route_post_exact_cuda(
    logits: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads, tokens, experts = logits.shape
    dev = logits.device
    ids = torch.empty((heads, tokens, top_k), dtype=torch.int32, device=dev)
    weights = torch.empty_like(ids, dtype=torch.float32)
    if not tokens:
        return ids, weights

    max_ties = 64
    tie_cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
    tie_rows = torch.empty((max_ties,), dtype=torch.int64, device=dev)
    tie_scores = torch.zeros((max_ties, experts), dtype=torch.float32, device=dev)
    tie_biased = torch.zeros((max_ties, experts), dtype=torch.float32, device=dev)
    # One warp per CTA is faster for MAGI-2 Base routes on Blackwell
    # (1.43-1.55x on B200 from 4k tokens per head; >= 64k on B300).
    # Keep one warp per token in both configurations.
    single_warp = experts == 256 and (
        (is_cuda_cap(10, 0, dev) and heads * tokens >= 16384)
        or (is_cuda_cap(10, 3, dev) and heads == 4 and tokens >= 65536)
    )
    bt = 1 if single_warp else 4
    _route_post_exact_kernel[(triton.cdiv(tokens, bt), heads)](
        logits,
        expert_bias,
        ids,
        weights,
        tie_cnt,
        tie_rows,
        tie_scores,
        tie_biased,
        tokens,
        route_scale,
        norm_eps,
        MAX_TIES=max_ties,
        E=experts,
        TOP_K=top_k,
        NORM=route_norm and top_k > 1,
        BLOCK_T=bt,
        num_warps=bt,
        enable_fp_fusion=False,
    )
    # Zero-sync GPU patch for any rows with an exact FP32 tie in top-k.
    sub_ids = torch.topk(tie_biased, k=top_k, dim=-1, sorted=True)[1]
    sub_w = tie_scores.gather(-1, sub_ids)
    if route_norm and top_k > 1:
        sub_w = torch.nn.functional.normalize(sub_w, p=1, dim=-1, eps=norm_eps)
    sub_w = sub_w * route_scale
    sub_ids_s, order = sub_ids.int().sort(dim=-1)
    sub_w_s = sub_w.gather(-1, order).contiguous()
    _patch_tie_rows_kernel[(max_ties,)](
        tie_cnt,
        tie_rows,
        sub_ids_s.contiguous(),
        sub_w_s,
        ids,
        weights,
        MAX_TIES=max_ties,
        TOP_K=top_k,
        num_warps=1,
    )
    return ids, weights


def _head_expert_ranks(
    ids: torch.Tensor, experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    heads, tokens, top_k = ids.shape
    ranks = ids.new_empty(ids.shape)
    counts = ids.new_zeros((heads, experts))
    if not tokens:
        return ranks, counts
    n_per_head = tokens * top_k
    if experts <= 512:
        _head_expert_ranks_cta_kernel[(heads, triton.cdiv(n_per_head, 512))](
            ids,
            ranks,
            counts,
            n_per_head,
            ids.stride(0),
            E=experts,
            BLOCK=512,
            SHIFT=9,
            num_warps=2,
        )
    else:
        _head_expert_ranks_kernel[(heads, triton.cdiv(n_per_head, 256))](
            ids, ranks, counts, n_per_head, ids.stride(0), E=experts, BLOCK=256
        )
    return ranks, counts
