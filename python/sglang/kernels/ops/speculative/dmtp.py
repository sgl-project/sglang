"""DMTP request-state operations; independent of the attention backend."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _t1_sample_scatter(
    Logits,
    Candidates,
    Temperatures,
    Greedy,
    Uniforms,
    Rows,
    Residual,
    TokensOut,
    CandidatesOut,
    QOut,
    ResidualOut,
    LS: tl.constexpr,
    CS: tl.constexpr,
    RS: tl.constexpr,
    K: tl.constexpr,
    H: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
    SINGLE_ROW: tl.constexpr,
):
    batch = tl.program_id(0)
    row = tl.load(Rows + batch)
    lane = tl.arange(0, BK)
    logits = tl.load(Logits + batch * LS + lane, lane < K, float("-inf")).to(tl.float32)
    argmax = tl.argmax(logits, axis=0, tie_break_left=True)
    greedy = tl.load(Greedy + batch)
    if greedy:
        q = (lane == argmax).to(tl.float32)
        choice = argmax
    else:
        temperature = tl.load(Temperatures + batch)
        scaled = tl.div_rn(logits, temperature)
        exp = libdevice.exp(scaled - tl.max(scaled, axis=0))
        # PersistentSoftmax.cuh uses a descending XOR butterfly for <=32.
        total = exp
        for shift in tl.static_range(0, tl.constexpr(BK.bit_length() - 1)):
            offset = BK >> (shift + 1)
            total = total + tl.gather(total, lane ^ offset, axis=0)
        q = tl.div_rn(exp, total)
        cdf = q
        if SINGLE_ROW:
            total_q = tl.full((), 0.0, tl.float32)
            for slot in tl.static_range(K):
                total_q += tl.sum(tl.where(lane == slot, q, 0.0))
                cdf = tl.where(lane == slot, total_q, cdf)
        else:
            # ATen's multi-row cumsum is a Sklansky inclusive scan.
            for shift in tl.static_range(0, tl.constexpr(BK.bit_length() - 1)):
                offset = 1 << shift
                source = (lane // (offset * 2)) * (offset * 2) + offset - 1
                prev = tl.gather(cdf, source, axis=0)
                cdf = tl.where((lane & offset) != 0, cdf + prev, cdf)
        uniform = tl.load(Uniforms + batch)
        choice = tl.minimum(tl.sum(((cdf < uniform) & (lane < K)).to(tl.int32)), K - 1)
    candidate = tl.load(Candidates + batch * CS + lane, lane < K, 0)
    token = tl.load(Candidates + batch * CS + choice)
    tl.store(TokensOut + row, token)
    tl.store(CandidatesOut + row * K + lane, candidate, lane < K)
    tl.store(QOut + row * K + lane, q, lane < K)
    hidden = tl.arange(0, BH)
    residual = tl.load(Residual + batch * RS + hidden, hidden < H, 0)
    tl.store(ResidualOut + row * H + hidden, residual, hidden < H)


def dmtp_sample_scatter(
    logits,
    candidate_ids,
    temperatures,
    greedy_mask,
    uniforms,
    rows,
    residual,
    tokens_out,
    candidates_out,
    q_out,
    residual_out,
):
    """Sample DMTP's 16 candidates and scatter all four T1 fields.

    Matches eager fp32 PersistentSoftmax (including division and exp rounding)
    and cumsum. Other top-k contracts stay on the caller's native path.
    RNG stays with the caller, including draws for greedy rows.
    """
    bs, k = logits.shape
    assert k == 16
    assert logits.is_cuda and logits.dtype == torch.float32
    assert candidate_ids.stride(1) == logits.stride(1) == residual.stride(1) == 1
    assert all(
        x.is_contiguous() for x in (tokens_out, candidates_out, q_out, residual_out)
    )
    if bs:
        _t1_sample_scatter[(bs,)](
            logits,
            candidate_ids,
            temperatures,
            greedy_mask,
            uniforms,
            rows,
            residual,
            tokens_out,
            candidates_out,
            q_out,
            residual_out,
            logits.stride(0),
            candidate_ids.stride(0),
            residual.stride(0),
            k,
            residual.shape[1],
            triton.next_power_of_2(k),
            triton.next_power_of_2(residual.shape[1]),
            bs == 1,
            num_warps=4,
            enable_fp_fusion=False,
        )


@triton.jit
def _dmtp_fill_tokens(
    Rows,
    Tokens,
    Block,
    T1,
    STRIDE: tl.constexpr,
    DRAFT: tl.constexpr,
    CONSECUTIVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    row = tl.load(Rows + batch)
    t1 = tl.load(Tokens + row)
    tl.store(T1 + batch, t1)
    tl.store(Block + batch * STRIDE + 1, t1)
    if CONSECUTIVE:
        slot = tl.arange(0, BLOCK)
        mask = (slot >= 2) & (slot < DRAFT)
        token = tl.load(Block + batch * STRIDE + slot, mask, 0)
        tl.store(Block + batch * STRIDE + slot, token + slot - 1, mask)


def dmtp_fill_tokens(rows, tokens, block_ids, t1_out, draft_width, consecutive):
    """Fill T1 and mask offsets after join_mtp; preserve anchor and verify-only slot."""
    if rows.numel():
        _dmtp_fill_tokens[(rows.numel(),)](
            rows,
            tokens,
            block_ids,
            t1_out,
            block_ids.stride(0),
            draft_width,
            consecutive,
            triton.next_power_of_2(draft_width),
            num_warps=1,
        )


@triton.jit
def _dmtp_prepare_embeds(
    Rows,
    Residual,
    Candidates,
    Q,
    Embeds,
    CandidatesOut,
    QOut,
    Temperatures,
    TopKs,
    TemperaturesOut,
    GreedyOut,
    H: tl.constexpr,
    K: tl.constexpr,
    DRAFT: tl.constexpr,
    CS: tl.constexpr,
    QS: tl.constexpr,
    STAGE: tl.constexpr,
    HAS_PARAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    row = tl.load(Rows + batch)
    lane = tl.arange(0, BLOCK)
    r = tl.load(Residual + row * H + lane, lane < H, 0).to(tl.float32)
    ptr = Embeds + (batch * DRAFT + 1) * H + lane
    x = tl.load(ptr, lane < H, 0).to(tl.float32)
    tl.store(ptr, x + r, lane < H)
    candidates = tl.load(Candidates + row * K + lane, lane < K, 0)
    q = tl.load(Q + row * K + lane, lane < K, 0)
    tl.store(CandidatesOut + batch * CS + lane, candidates, lane < K)
    tl.store(QOut + batch * QS + lane, q, lane < K)
    if STAGE:
        if HAS_PARAMS:
            temperature = tl.maximum(
                tl.load(Temperatures + batch).to(tl.float32), 1.0e-5
            )
            greedy = tl.load(TopKs + batch) <= 1
        else:
            temperature = 1.0
            greedy = True
        tl.store(TemperaturesOut + batch, temperature)
        tl.store(GreedyOut + batch, greedy)


def dmtp_prepare_embeds(
    rows,
    residual,
    candidate_ids,
    q,
    input_embeds,
    candidates_out,
    q_out,
    draft_width,
    temperatures=None,
    top_ks=None,
    temperatures_out=None,
    greedy_out=None,
):
    """Gather request rows directly into stable sampler buffers and add T1 residual.

    Called after embedding lookup, before Graph #1; does not retain/alias PV
    scratch. Only slot 1 is changed. Supports both 8/9 and 9/9 layouts.
    """
    h, k = residual.shape[1], q.shape[1]
    if rows.numel():
        _dmtp_prepare_embeds[(rows.numel(),)](
            rows,
            residual,
            candidate_ids,
            q,
            input_embeds,
            candidates_out,
            q_out,
            temperatures,
            top_ks,
            temperatures_out,
            greedy_out,
            h,
            k,
            draft_width,
            candidates_out.stride(0),
            q_out.stride(0),
            temperatures_out is not None,
            temperatures is not None,
            triton.next_power_of_2(max(h, k)),
            num_warps=4,
            enable_fp_fusion=False,
        )
