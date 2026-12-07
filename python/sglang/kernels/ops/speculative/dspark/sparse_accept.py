"""Zero-sync sparse accept for DSpark verify chains over bounded ``[R, K]`` support.

Consumes compact ``[bs * num_slots, k]`` target probabilities and token IDs
(``1 <= k <= 128``), avoiding dense ``[bs, num_slots, V]`` target and draft
probability allocations. Supports chain and Alg. 2 block verification
(arXiv:2403.10444), greedy or sampled drafts, and ragged cutoffs.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.dspark.softmax_stats import (
    SOFTMAX_STATS_MAX_SPLITS,
    combine_split_stats,
    row_softmax_temp_stats,
)

# Caps compact [R, K] support in registers (1 elem/lane across 4 warps).
SPARSE_ACCEPT_MAX_K = 128


@triton.jit
def _sample_cdf_sorted(ids, val, kept, norm_sum, coin_final):
    # Walk CDF in ascending token-id order to match dense vocabulary scans.
    sid = tl.where(kept, ids, 2147483647).to(tl.int64)
    val_bits = val.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    keys = tl.sort((sid << 32) | val_bits)
    s_ids = (keys >> 32).to(tl.int32)
    s_val = (keys & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
    tok = tl.min(
        tl.where(tl.cumsum(s_val, axis=0) > coin_final * norm_sum, s_ids, 2147483647),
        axis=0,
    )
    if tok == 2147483647:
        tok = tl.max(tl.where(s_val > 0.0, s_ids, -1), axis=0)
    if tok < 0:
        # Degenerate all-zero / NaN / -inf row: emit a valid non-negative token id.
        fb = tl.min(tl.where(kept, ids, 2147483647), axis=0)
        tok = tl.where(fb == 2147483647, 0, fb)
    return tok


@triton.jit
def _load_support(sup_probs_ptr, sup_ids_ptr, row, k_width, offs, valid):
    base = row * k_width + offs
    p = tl.load(sup_probs_ptr + base, mask=valid, other=0.0).to(tl.float32)
    ids = tl.load(sup_ids_ptr + base, mask=valid, other=-1).to(tl.int32)
    return p, ids


@triton.jit
def _draft_prob(
    draft_row_ptr,
    stats_ptr,
    row_d,
    tok_or_ids,
    mask,
    d_temp,
    draft_vocab,
    num_splits,
    BLOCK_S: tl.constexpr,
):
    in_range = mask & (tok_or_ids >= 0) & (tok_or_ids < draft_vocab)
    d_z = tl.load(
        draft_row_ptr + tok_or_ids,
        mask=in_range,
        other=float("-inf"),
    ).to(tl.float32)
    _, safe_max, sum_exp = combine_split_stats(stats_ptr, row_d, num_splits, BLOCK_S)
    denom = tl.where(sum_exp > 0.0, sum_exp, 1.0)
    # Match softmax_temp_stats_kernel's `div.full.f32` lowering; launch disables
    # FP fusion so ptxas cannot contract `FMUL` + `- safe_max` into `FFMA`.
    prob = tl.where(
        in_range & (d_z > float("-inf")),
        tl.exp(tl.minimum(d_z / d_temp - safe_max, 0.0)) / denom,
        0.0,
    )
    return tl.where((sum_exp > 0.0) & (prob >= 0.0), tl.minimum(prob, 1.0), 0.0)


@triton.jit(
    do_not_specialize=(
        "d_row_stride",
        "k_width",
        "draft_vocab",
        "num_slots",
        "num_splits",
    )
)
def _dspark_sparse_accept_kernel(
    sup_probs_ptr,
    sup_ids_ptr,
    draft_ptr,
    d_row_stride,
    stats_ptr,
    candidates_ptr,
    d_temps_ptr,
    uni_ptr,
    uni_final_ptr,
    pp_ptr,
    verify_lens_ptr,
    correct_len_ptr,
    bonus_ptr,
    cap_trim_ptr,
    k_width,
    draft_vocab,
    num_slots,
    num_splits,
    K_BLOCK: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HAS_DRAFT: tl.constexpr,
    HAS_CUTOFF: tl.constexpr,
    BLOCK_VERIFICATION: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    gamma = num_slots - 1
    offs = tl.arange(0, K_BLOCK)
    valid = offs < k_width
    d_temp = tl.load(d_temps_ptr + pid).to(tl.float32) if HAS_DRAFT else 1.0
    cand_base = candidates_ptr + pid * num_slots
    uni_base = uni_ptr + pid * gamma
    pp_base = pp_ptr + pid * gamma
    num_correct = tl.full((), 0, tl.int32)
    residual_scale = tl.full((), 1.0, tl.float32)
    prefix_prob = tl.full((), 1.0, tl.float32)
    go = tl.full((), 1, tl.int32)

    for slot in range(gamma):
        if BLOCK_VERIFICATION or (go == 1):
            tok = tl.load(cand_base + (slot + 1)).to(tl.int32)
            p_sup, ids = _load_support(
                sup_probs_ptr, sup_ids_ptr, pid * num_slots + slot, k_width, offs, valid
            )
            p = tl.sum(tl.where((ids >= 0) & (ids == tok), p_sup, 0.0), axis=0)
            if HAS_DRAFT:
                row_d = pid * gamma + slot
                q = _draft_prob(
                    draft_ptr + row_d * d_row_stride,
                    stats_ptr,
                    row_d,
                    tok,
                    True,
                    d_temp,
                    draft_vocab,
                    num_splits,
                    BLOCK_S,
                )
            else:
                q = tl.full((), 1.0, tl.float32)
            if BLOCK_VERIFICATION:
                # Algorithm 2: https://arxiv.org/abs/2403.10444
                prefix_prob = tl.where(
                    q > 0.0, tl.minimum(prefix_prob * p / q, 1.0), 0.0
                )
                tl.store(pp_base + slot, prefix_prob)
            elif (q > 0.0) & (tl.load(uni_base + slot) * q < p):
                num_correct += 1
            else:
                go = 0

    if BLOCK_VERIFICATION:
        # Scalar stores run on thread 0; synchronize warps before re-reading pp.
        tl.debug_barrier()
        for rev in range(gamma):
            step = gamma - rev
            if num_correct == 0:
                r_step = tl.load(pp_base + (step - 1))
                coin = tl.load(uni_base + (step - 1))
                # For normalized distributions h_i <= r_i; reject before scanning.
                if coin < r_step:
                    acc = r_step
                    if (step < gamma) & (r_step < 1.0):
                        p_n, ids_n = _load_support(
                            sup_probs_ptr,
                            sup_ids_ptr,
                            pid * num_slots + step,
                            k_width,
                            offs,
                            valid,
                        )
                        nxt = tl.load(cand_base + (step + 1)).to(tl.int32)
                        kept_n = ids_n >= 0
                        if HAS_DRAFT:
                            row_d = pid * gamma + step
                            q_n = _draft_prob(
                                draft_ptr + row_d * d_row_stride,
                                stats_ptr,
                                row_d,
                                ids_n,
                                kept_n,
                                d_temp,
                                draft_vocab,
                                num_splits,
                                BLOCK_S,
                            )
                        else:
                            q_n = tl.where(kept_n & (ids_n == nxt), 1.0, 0.0)
                        rm = tl.sum(
                            tl.where(kept_n, tl.maximum(r_step * p_n - q_n, 0.0), 0.0),
                            axis=0,
                        )
                        # Group (1 - r) first so small rm is not absorbed into 1.0.
                        acc = rm / (rm + (1.0 - r_step))
                    if coin < acc:
                        num_correct = tl.zeros((), tl.int32) + step
                        residual_scale = r_step

    capped = (
        tl.minimum(
            num_correct, tl.maximum(tl.load(verify_lens_ptr + pid).to(tl.int32) - 1, 0)
        )
        if HAS_CUTOFF
        else num_correct
    )
    if capped < num_correct:
        bonus_token = tl.load(cand_base + (capped + 1)).to(tl.int32)
    else:
        p_val, ids = _load_support(
            sup_probs_ptr,
            sup_ids_ptr,
            pid * num_slots + num_correct,
            k_width,
            offs,
            valid,
        )
        kept = ids >= 0
        if num_correct == gamma:
            val = p_val
        else:
            rej_tok = tl.load(cand_base + (num_correct + 1)).to(tl.int32)
            if HAS_DRAFT:
                row_d = pid * gamma + num_correct
                q_sup = _draft_prob(
                    draft_ptr + row_d * d_row_stride,
                    stats_ptr,
                    row_d,
                    ids,
                    kept,
                    d_temp,
                    draft_vocab,
                    num_splits,
                    BLOCK_S,
                )
            else:
                q_sup = tl.where(kept & (ids == rej_tok), 1.0, 0.0)
            val = tl.maximum(residual_scale * p_val - q_sup, 0.0)
        val = tl.where(kept, val, 0.0)
        norm_sum = tl.sum(val, axis=0)
        # Degenerate residual (q >= p on support) resamples p.
        if norm_sum <= 0.0:
            val = tl.where(kept, p_val, 0.0)
            norm_sum = tl.sum(val, axis=0)
        bonus_token = _sample_cdf_sorted(
            ids, val, kept, norm_sum, tl.load(uni_final_ptr + pid)
        )

    tl.store(correct_len_ptr + pid, capped.to(tl.int32))
    tl.store(bonus_ptr + pid, bonus_token.to(tl.int64))
    tl.store(cap_trim_ptr + pid, (num_correct - capped).to(tl.int32))


def dspark_sparse_accept(
    *,
    candidates: torch.Tensor,
    target_probs: torch.Tensor,
    target_ids: torch.Tensor,
    draft_logits: torch.Tensor | None,
    draft_temperatures: torch.Tensor | None = None,
    cutoff_verify_lens: torch.Tensor | None = None,
    block_verification: bool = False,
    uniform_samples: torch.Tensor | None = None,
    uniform_samples_final: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run zero-sync DSpark chain or block verification on compact ``[R, K]`` support.

    Non-negative ``target_ids`` within each row must be unique (as emitted by
    ``radix_topk``); negative entries are ignored as padding.
    """
    ints = (torch.int32, torch.int64)
    if not (
        candidates.ndim == 2
        and candidates.shape[1] >= 2
        and candidates.dtype in ints
        and candidates.is_cuda
    ):
        raise ValueError(f"invalid candidates {tuple(candidates.shape)}")
    bs, num_slots = candidates.shape
    gamma, dev = num_slots - 1, candidates.device
    if not (
        target_probs.ndim == 2
        and target_probs.shape[0] == bs * num_slots
        and 1 <= target_probs.shape[1] <= SPARSE_ACCEPT_MAX_K
        and target_probs.is_floating_point()
        and target_probs.device == dev
        and target_ids.shape == target_probs.shape
        and target_ids.dtype in ints
        and target_ids.device == dev
    ):
        raise ValueError(f"invalid target support {tuple(target_probs.shape)}")
    if draft_logits is not None and not (
        draft_logits.ndim == 3
        and draft_logits.shape[0] >= bs
        and draft_logits.shape[1] == gamma
        and draft_logits.shape[2] > 0
        and draft_logits.is_floating_point()
        and draft_logits.device == dev
        and draft_temperatures is not None
        and draft_temperatures.numel() >= bs
        and draft_temperatures.is_floating_point()
        and draft_temperatures.device == dev
    ):
        raise ValueError(f"invalid draft inputs {tuple(draft_logits.shape)}")
    if cutoff_verify_lens is not None and not (
        cutoff_verify_lens.numel() >= bs
        and cutoff_verify_lens.dtype in ints
        and cutoff_verify_lens.device == dev
    ):
        raise ValueError("invalid cutoff_verify_lens")
    for ten, shape in ((uniform_samples, (bs, gamma)), (uniform_samples_final, (bs,))):
        if ten is not None and not (
            ten.shape == shape and ten.is_floating_point() and ten.device == dev
        ):
            raise ValueError(f"invalid uniform samples {tuple(ten.shape)}")

    correct_lens = torch.empty(bs, dtype=torch.int32, device=dev)
    bonus_tokens = torch.empty(bs, dtype=torch.int64, device=dev)
    cap_trim_lens = torch.empty(bs, dtype=torch.int32, device=dev)
    if bs == 0:
        return correct_lens, bonus_tokens, cap_trim_lens

    u = (
        torch.rand((bs, gamma), dtype=torch.float32, device=dev)
        if uniform_samples is None
        else uniform_samples.to(torch.float32).contiguous()
    )
    u_final = (
        torch.rand((bs,), dtype=torch.float32, device=dev)
        if uniform_samples_final is None
        else uniform_samples_final.to(torch.float32).contiguous()
    )
    has_draft = draft_logits is not None
    if has_draft:
        draft_vocab = int(draft_logits.shape[-1])
        draft_2d = draft_logits[:bs].reshape(bs * gamma, draft_vocab)
        if draft_2d.stride(-1) != 1:
            draft_2d = draft_2d.contiguous()
        d_temps = draft_temperatures.reshape(-1)[:bs].to(torch.float32).contiguous()
        stats, num_splits = row_softmax_temp_stats(
            draft_2d, d_temps, rows_per_request=gamma
        )
        d_row_stride, block_s = draft_2d.stride(0), SOFTMAX_STATS_MAX_SPLITS
    else:
        draft_2d = stats = d_temps = u_final
        draft_vocab = d_row_stride = num_splits = 0
        block_s = 1

    has_cutoff = cutoff_verify_lens is not None
    verify_lens = (
        cutoff_verify_lens.reshape(-1)[:bs].to(torch.int32).contiguous()
        if has_cutoff
        else correct_lens
    )
    pp_buf = (
        torch.empty((bs, gamma), dtype=torch.float32, device=dev)
        if block_verification
        else u_final
    )
    # Pin K_BLOCK=SPARSE_ACCEPT_MAX_K so varying batch max_top_k never recompiles.
    _dspark_sparse_accept_kernel[(bs,)](
        target_probs.contiguous(),
        target_ids.contiguous(),
        draft_2d,
        d_row_stride,
        stats,
        candidates.contiguous(),
        d_temps,
        u,
        u_final,
        pp_buf,
        verify_lens,
        correct_lens,
        bonus_tokens,
        cap_trim_lens,
        int(target_probs.shape[1]),
        draft_vocab,
        num_slots,
        num_splits,
        K_BLOCK=SPARSE_ACCEPT_MAX_K,
        BLOCK_S=block_s,
        HAS_DRAFT=has_draft,
        HAS_CUTOFF=has_cutoff,
        BLOCK_VERIFICATION=block_verification,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return correct_lens, bonus_tokens, cap_trim_lens


__all__ = ["SPARSE_ACCEPT_MAX_K", "dspark_sparse_accept"]
