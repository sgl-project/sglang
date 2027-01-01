"""DFLASH sampled verify on each row's top-k support, from the target's vocab shards.

With a top-k, only the top-k tokens of a verify row carry target mass. The dense
selector verify still all-gathers the fp32 logits of every row, softcaps them, runs
a radix top-k, scatters p and the selector's q into dense vocab-sized tensors and
scans the vocabulary in the chain sampler. Here instead:

1. ``pack_shard_topk``: each TP rank packs the top-``W`` (``W >= max top_k``) of
   its raw logits shard as int32 (value bits, global id) pairs, which the caller
   all-gathers rank-major;
2. ``merge_shard_topk``: softcap the ``world * W`` candidates as
   ``gathered_softcap_logits`` does, sort by (value desc, id asc) and keep the
   first ``max_top_k``;
3. with a top-p, ``keep_nucleus`` drops the support tokens outside the nucleus. The
   top-p counts the mass of the whole vocabulary, so each rank also sends the
   log-sum-exp of its shard (``shard_softcap_logsumexp``);
4. ``sparse_chain_speculative_sampling``: the accept rule and residual resample of
   ``chain_speculative_sampling_triton`` with p the softmax over the row's kept
   top-k and q looked up in the selector's candidates.

Off the support p = 0, so the support holds the whole residual. The final CDF is
walked in token-id order, the order the dense kernel scans the vocabulary, so both
pick the same token for the same coin up to fp32 summation order.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.sampling.topk import radix_topk


def shard_topk_width(max_top_k: int) -> int:
    """Per-shard top-k width. The 16 extra slots keep logits tied with the k-th one,
    common with bf16 logits; the merge keeps the lowest ids among ties, a valid
    exactly-k truncation whose tied ids may differ from torch.topk's."""
    return triton.next_power_of_2(max_top_k + 16)


@triton.jit
def _pack_shard_topk_kernel(
    vals_ptr,
    ids_ptr,
    out_ptr,
    vals_row_stride,
    ids_row_stride,
    col_offset,
    out_row_stride,
    W: tl.constexpr,
):
    # out[row] = [float bits of the W values | W global ids | log-sum-exp], int32.
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, W)
    v = tl.load(vals_ptr + row * vals_row_stride + offs)
    i = tl.load(ids_ptr + row * ids_row_stride + offs).to(tl.int32) + col_offset
    base = out_ptr + row * out_row_stride
    tl.store(base + offs, v.to(tl.int32, bitcast=True))
    tl.store(base + W + offs, i)


@triton.jit
def _merge_support_kernel(
    gathered_ptr,  # [world, rows, row_stride] int32, row_stride >= 2W
    sup_vals_ptr,  # [rows, K_BLOCK] fp32, softcapped, sorted desc
    sup_ids_ptr,  # [rows, K_BLOCK] int32
    num_rows,
    row_stride,
    softcap,
    W: tl.constexpr,
    WORLD: tl.constexpr,
    N_BLOCK: tl.constexpr,  # next_power_of_2(WORLD * W)
    K_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N_BLOCK)
    valid = offs < WORLD * W
    r = (offs // W).to(tl.int64)
    c = (offs % W).to(tl.int64)
    base = gathered_ptr + (r * num_rows + row) * row_stride
    bits = tl.load(base + c, mask=valid, other=0)
    ids = tl.load(base + W + c, mask=valid, other=0)
    x = bits.to(tl.float32, bitcast=True)
    # gathered_softcap_logits' formula, so kept values match the dense row bit for bit.
    x = x / softcap
    x = libdevice.tanh(x)
    x = x * softcap
    # Padding lanes sort last: -inf below every finite logit.
    x = tl.where(valid, x, float("-inf"))
    ids = tl.where(valid, ids, 0x7FFFFFFF)
    # Order-preserving signed int32 of the float, then (value desc, id asc) in one
    # int64 key: the low half holds 0x7FFFFFFF - id, which never touches the sign.
    xb = x.to(tl.int32, bitcast=True)
    ordered = tl.where(xb >= 0, xb, xb ^ 0x7FFFFFFF)
    key = (ordered.to(tl.int64) << 32) | (0x7FFFFFFF - ids).to(tl.int64)
    key = tl.sort(key, descending=True)
    out_ids = (0x7FFFFFFF - (key & 0xFFFFFFFF)).to(tl.int32)
    hi = (key >> 32).to(tl.int32)
    out_bits = tl.where(hi >= 0, hi, hi ^ 0x7FFFFFFF)
    out_vals = out_bits.to(tl.float32, bitcast=True)
    keep = offs < K_BLOCK
    tl.store(sup_vals_ptr + row * K_BLOCK + offs, out_vals, mask=keep)
    tl.store(sup_ids_ptr + row * K_BLOCK + offs, out_ids, mask=keep)


@triton.jit
def _shard_softcap_lse_kernel(
    x_ptr,  # [rows, valid] fp32 raw logits
    x_row_stride,
    temps_ptr,  # [rows // slots, 1] fp32
    temps_stride,
    out_ptr,  # fp32, one every out_stride
    out_stride,
    valid,
    softcap,
    slots,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    temperature = tl.load(temps_ptr + (row // slots) * temps_stride).to(tl.float32)
    offs = tl.arange(0, BLOCK)
    top = float("-inf")
    total = 0.0
    for start in range(0, valid, BLOCK):
        col = start + offs
        x = tl.load(x_ptr + row * x_row_stride + col, mask=col < valid, other=0.0)
        x = libdevice.tanh(x / softcap) * softcap / temperature
        x = tl.where(col < valid, x, float("-inf"))
        new_top = tl.maximum(top, tl.max(x, axis=0))
        total = total * tl.exp(top - new_top) + tl.sum(tl.exp(x - new_top), axis=0)
        top = new_top
    tl.store(out_ptr + row * out_stride, top + tl.log(total))


@triton.jit
def _keep_nucleus_kernel(
    sup_vals_ptr,  # [rows, K_BLOCK] fp32, sorted desc, updated in place
    lse_ptr,  # [world, rows] fp32, one every lse_row_stride
    lse_world_stride,
    lse_row_stride,
    temps_ptr,
    temps_stride,
    top_ks_ptr,
    top_ps_ptr,
    max_top_k,
    slots,
    WORLD: tl.constexpr,
    WORLD_BLOCK: tl.constexpr,
    K_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req = row // slots
    offs = tl.arange(0, K_BLOCK)
    temperature = tl.load(temps_ptr + req * temps_stride).to(tl.float32)
    top_p = tl.load(top_ps_ptr + req).to(tl.float32)
    top_k = tl.load(top_ks_ptr + req).to(tl.int32)
    kept = offs < tl.minimum(tl.maximum(top_k, 1), max_top_k)
    vals = tl.load(sup_vals_ptr + row * K_BLOCK + offs)
    z = tl.where(kept, vals / temperature, float("-inf"))
    top = tl.max(z, axis=0)
    e = tl.where(kept, tl.exp(z - top), 0.0)
    kept_sum = tl.sum(e, axis=0)
    w = tl.arange(0, WORLD_BLOCK).to(tl.int64)
    lse = tl.load(
        lse_ptr + w * lse_world_stride + row * lse_row_stride,
        mask=w < WORLD,
        other=float("-inf"),
    )
    # The probabilities and top_p, both times the sum over the vocabulary. The kept
    # tokens are part of it, so rounding must not make it smaller than their sum.
    whole = tl.maximum(tl.sum(tl.exp(lse - top), axis=0), kept_sum)
    before = tl.cumsum(e, axis=0) - e
    inside = kept & ((before < top_p * whole) | (offs == 0) | (top_p >= 1.0))
    # Tokens as likely as the last one inside stay, as in FlashInfer's top-p.
    last = tl.min(tl.where(inside, z, float("inf")), axis=0)
    tl.store(
        sup_vals_ptr + row * K_BLOCK + offs,
        tl.where(kept & (z >= last), vals, float("-inf")),
    )


@triton.jit
def _support_probs(
    sup_vals_ptr,
    row,
    offs,
    kept,
    temperature,
    K_BLOCK: tl.constexpr,
):
    # softmax over the kept top-k of (logit / temperature), the dense path's
    # masked F.softmax(topk_logits) restricted to the support.
    z = tl.load(sup_vals_ptr + row * K_BLOCK + offs)
    z = z / temperature
    z = tl.where(kept, z, float("-inf"))
    e = tl.where(kept, tl.exp(z - tl.max(z, axis=0)), 0.0)
    return e / tl.sum(e, axis=0)


@triton.jit
def _sparse_chain_accept_kernel(
    sup_vals_ptr,  # [bs * NUM_SLOTS, K_BLOCK] fp32
    sup_ids_ptr,  # [bs * NUM_SLOTS, K_BLOCK] int32
    temps_ptr,  # [bs, 1] fp32
    temps_stride,
    top_ks_ptr,  # [bs] int
    candidates_ptr,  # [bs, NUM_SLOTS] int64
    cand_stride,
    q_ids_ptr,  # [bs, NUM_SLOTS - 1, KS] int64 (selector candidate ids)
    q_ids_stride_b,
    q_ids_stride_s,
    q_vals_ptr,  # [bs, NUM_SLOTS - 1, KS] fp32 (selector q)
    q_vals_stride_b,
    q_vals_stride_s,
    uni_ptr,  # [bs, NUM_SLOTS - 1] fp32
    uni_stride,
    uni_final_ptr,  # [bs] fp32
    correct_len_ptr,  # [bs] int32
    bonus_ptr,  # [bs] int64
    max_top_k,
    vocab_size,
    NUM_SLOTS: tl.constexpr,
    K_BLOCK: tl.constexpr,
    KS: tl.constexpr,
    KS_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, K_BLOCK)
    ks = tl.arange(0, KS_BLOCK)
    ks_mask = ks < KS
    temperature = tl.load(temps_ptr + pid * temps_stride).to(tl.float32)
    top_k = tl.load(top_ks_ptr + pid).to(tl.int32)
    top_k = tl.minimum(tl.maximum(top_k, 1), vocab_size)
    top_k = tl.minimum(top_k, max_top_k)
    kept = offs < top_k

    num_correct = 0
    cur_row = 0
    step = 1
    go = 1
    while (step < NUM_SLOTS) and (go == 1):
        draft_token = tl.load(candidates_ptr + pid * cand_stride + step).to(tl.int32)
        row = pid * NUM_SLOTS + cur_row
        ids = tl.load(sup_ids_ptr + row * K_BLOCK + offs)
        probs = _support_probs(sup_vals_ptr, row, offs, kept, temperature, K_BLOCK)
        p = tl.sum(tl.where(kept & (ids == draft_token), probs, 0.0), axis=0)
        qi = tl.load(
            q_ids_ptr + pid * q_ids_stride_b + cur_row * q_ids_stride_s + ks,
            mask=ks_mask,
            other=-1,
        ).to(tl.int32)
        qv = tl.load(
            q_vals_ptr + pid * q_vals_stride_b + cur_row * q_vals_stride_s + ks,
            mask=ks_mask,
            other=0.0,
        ).to(tl.float32)
        q = tl.sum(tl.where(qi == draft_token, qv, 0.0), axis=0)
        coin = tl.load(uni_ptr + pid * uni_stride + (step - 1))
        q_is_prob = (q > 0.0) & (q <= 1.0)
        if q_is_prob & (coin * q < p):
            num_correct += 1
            cur_row = step
            step += 1
        else:
            go = 0

    tl.store(correct_len_ptr + pid, num_correct.to(tl.int32))

    row = pid * NUM_SLOTS + cur_row
    ids = tl.load(sup_ids_ptr + row * K_BLOCK + offs)
    p_val = _support_probs(sup_vals_ptr, row, offs, kept, temperature, K_BLOCK)
    if go == 1:
        # Every draft accepted: sample the bonus from p of the last row.
        val = p_val
    else:
        # q at each support id: the selector's candidate ids are distinct per
        # row, so the matching entry is the scattered dense q.
        qi = tl.load(
            q_ids_ptr + pid * q_ids_stride_b + cur_row * q_ids_stride_s + ks,
            mask=ks_mask,
            other=-1,
        ).to(tl.int32)
        qv = tl.load(
            q_vals_ptr + pid * q_vals_stride_b + cur_row * q_vals_stride_s + ks,
            mask=ks_mask,
            other=0.0,
        ).to(tl.float32)
        match = ids[:, None] == qi[None, :]
        q_sup = tl.sum(tl.where(match, qv[None, :], 0.0), axis=1)
        q_sup = tl.where((q_sup >= 0.0) & (q_sup <= 1.0), q_sup, 0.0)
        diff = p_val - q_sup
        val = tl.where(diff > 0.0, diff, 0.0)
    val = tl.where(kept, val, 0.0)
    norm_sum = tl.sum(val, axis=0)
    # A degenerate residual (q >= p on the whole support) falls back to p, where the
    # dense kernel emits token vocab_size - 1.
    if norm_sum <= 0.0:
        val = tl.where(kept, p_val, 0.0)
        norm_sum = tl.sum(val, axis=0)

    # CDF in token-id order, as the dense kernel scans the vocabulary:
    # sort (id << 32 | value bits); val >= 0, so its bits stay in the low half.
    sid = tl.where(kept, ids, 2147483647).to(tl.int64)
    keys = tl.sort((sid << 32) | val.to(tl.int32, bitcast=True).to(tl.int64))
    sorted_ids = (keys >> 32).to(tl.int32)
    sorted_val = (keys & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
    cdf = tl.cumsum(sorted_val, axis=0)
    target_u = tl.load(uni_final_ptr + pid) * norm_sum
    final_token = tl.min(tl.where(cdf > target_u, sorted_ids, 2147483647), axis=0)
    if final_token == 2147483647:
        # Rounding left target_u at the top of the CDF: the last token with mass.
        final_token = tl.max(tl.where(sorted_val > 0.0, sorted_ids, -1), axis=0)
    tl.store(bonus_ptr + pid, final_token.to(tl.int64))


def shard_softcap_logsumexp(
    logits_shard: torch.Tensor,
    *,
    softcap: float,
    temperatures: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Per row, the log-sum-exp of the shard's softcapped logits over the temperature,
    into the fp32 view ``out``. ``temperatures`` has one entry per request, whose rows
    are adjacent."""
    rows, width = logits_shard.shape
    temps = temperatures.reshape(-1, 1)
    _shard_softcap_lse_kernel[(rows,)](
        logits_shard,
        logits_shard.stride(0),
        temps,
        temps.stride(0),
        out,
        out.stride(0),
        width,
        softcap,
        rows // temps.shape[0],
        BLOCK=1024,
    )


def keep_nucleus(
    sup_vals: torch.Tensor,
    *,
    shard_lse: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    max_top_k: int,
) -> None:
    """Set the values of support tokens outside each row's top-p nucleus to -inf, in
    place. ``shard_lse``: fp32 ``[world, rows]`` of ``shard_softcap_logsumexp``."""
    rows, k_block = sup_vals.shape
    world = shard_lse.shape[0]
    temps = temperatures.reshape(-1, 1)
    _keep_nucleus_kernel[(rows,)](
        sup_vals,
        shard_lse,
        shard_lse.stride(0),
        shard_lse.stride(1),
        temps,
        temps.stride(0),
        top_ks.contiguous(),
        top_ps.contiguous(),
        max_top_k,
        rows // temps.shape[0],
        WORLD=world,
        WORLD_BLOCK=max(2, triton.next_power_of_2(world)),
        K_BLOCK=k_block,
    )


def pack_shard_topk(
    logits_shard: torch.Tensor, *, max_top_k: int, col_offset: int, extra: int = 0
) -> torch.Tensor:
    """``[rows, 2W + extra]`` int32 of the top ``shard_topk_width(max_top_k)`` raw
    logits of a contiguous fp32 vocab shard: their float bits, then their global ids.
    The caller fills the ``extra`` columns."""
    assert logits_shard.dtype == torch.float32 and logits_shard.is_contiguous()
    rows = logits_shard.shape[0]
    w = shard_topk_width(max_top_k)
    vals, ids = radix_topk(logits_shard, w, sorted=False)
    out = torch.empty(
        (rows, 2 * w + extra), dtype=torch.int32, device=logits_shard.device
    )
    _pack_shard_topk_kernel[(rows,)](
        vals,
        ids,
        out,
        vals.stride(0),
        ids.stride(0),
        col_offset,
        out.stride(0),
        W=w,
    )
    return out


def merge_shard_topk(
    gathered: torch.Tensor, *, world: int, softcap: float, max_top_k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-``max_top_k`` support of the full softcapped rows from the rank-major
    all-gather ``[world * rows, 2W + extra]`` of ``pack_shard_topk``.

    Returns ``(sup_vals [rows, K] fp32 sorted desc, sup_ids [rows, K] int32)``;
    columns ``>= max_top_k`` are padding.
    """
    rows = gathered.shape[0] // world
    w = shard_topk_width(max_top_k)
    k_block = max(16, triton.next_power_of_2(max_top_k))
    sup_vals = torch.empty((rows, k_block), dtype=torch.float32, device=gathered.device)
    sup_ids = torch.empty((rows, k_block), dtype=torch.int32, device=gathered.device)
    _merge_support_kernel[(rows,)](
        gathered,
        sup_vals,
        sup_ids,
        rows,
        gathered.shape[1],
        softcap,
        W=w,
        WORLD=world,
        N_BLOCK=triton.next_power_of_2(world * w),
        K_BLOCK=k_block,
    )
    return sup_vals, sup_ids


def sparse_chain_speculative_sampling(
    *,
    sup_vals: torch.Tensor,
    sup_ids: torch.Tensor,
    candidates: torch.Tensor,
    q_ids: torch.Tensor,
    q_vals: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    max_top_k: int,
    vocab_size: int,
    uniform_samples: torch.Tensor,
    uniform_samples_final: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chain rejection sample on the support: ``(correct_len int32 [bs], bonus int64 [bs])``."""
    bs, num_slots = candidates.shape
    k_block = sup_vals.shape[-1]
    ks = q_ids.shape[-1]
    assert sup_vals.is_contiguous() and sup_ids.is_contiguous()
    assert q_ids.stride(-1) == 1 and q_vals.stride(-1) == 1
    assert uniform_samples.stride(-1) == 1
    temps = temperatures.reshape(bs, -1)
    correct_len = torch.empty((bs,), dtype=torch.int32, device=candidates.device)
    bonus = torch.empty((bs,), dtype=torch.int64, device=candidates.device)
    _sparse_chain_accept_kernel[(bs,)](
        sup_vals,
        sup_ids,
        temps,
        temps.stride(0),
        top_ks,
        candidates,
        candidates.stride(0),
        q_ids,
        q_ids.stride(0),
        q_ids.stride(1),
        q_vals,
        q_vals.stride(0),
        q_vals.stride(1),
        uniform_samples,
        uniform_samples.stride(0),
        uniform_samples_final,
        correct_len,
        bonus,
        max_top_k,
        vocab_size,
        NUM_SLOTS=num_slots,
        K_BLOCK=k_block,
        KS=ks,
        KS_BLOCK=triton.next_power_of_2(ks),
    )
    return correct_len, bonus
