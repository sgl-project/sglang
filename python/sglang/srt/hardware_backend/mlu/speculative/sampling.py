"""Draft proposal sampling and target verification for MLU."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import torch

from sglang.srt.hardware_backend.mlu.batch_invariant_ops import (
    cumsum as batch_invariant_cumsum,
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.speculative.eagle_info import EagleVerifyInput


def sample_draft_proposal(
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    positions: torch.Tensor,
    *,
    fused: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return draft probabilities q, selected probabilities q(X), and token IDs X.

    The tensors have shapes [batch_size, vocab_size], [batch_size, 1], and
    [batch_size, 1]. Unfused all-greedy batches select the logits argmax.
    """
    from sglang.kernels.ops.sampling import softmax as sampling_softmax
    from sglang.srt.speculative.spec_utils import (
        sample_draft_proposal as stock_sample_draft_proposal,
    )

    facts = sampling_info.facts
    if not fused and facts.all_greedy:
        probs = sampling_softmax(logits, temperatures=sampling_info.temperatures)
        topk_index = logits.argmax(dim=-1, keepdim=True)
        return probs, probs.gather(1, topk_index), topk_index
    return stock_sample_draft_proposal(
        logits,
        sampling_info.temperatures,
        sampling_info.top_ks if fused or facts.any_greedy else None,
        sampling_seeds=sampling_info.sampling_seeds,
        positions=positions,
        fused=fused,
    )


def sample_verify(
    *,
    verify_input: EagleVerifyInput,
    batch: ScheduleBatch,
    next_token_logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    candidates: torch.Tensor,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
    num_correct_drafts: torch.Tensor,
) -> None:
    """Fill predict, accept_index and num_correct_drafts for an MLU sampling batch."""
    from sglang.kernels.ops.speculative.verify_sampling import (
        chain_speculative_sampling_triton,
        tree_speculative_sampling_target_only,
    )
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative.eagle_utils import _verify_coins

    use_rejection_sampling = get_spec().speculative_use_rejection_sampling
    deterministic = True
    if use_rejection_sampling:
        sampling_fn = chain_speculative_sampling_triton
        if get_spec().speculative_use_block_verification:
            sampling_fn = partial(sampling_fn, block_verification=True)
    elif verify_input.tree_topk == 1:
        sampling_fn = chain_speculative_sampling_target_only
        deterministic = sampling_info.facts.seeded
    else:
        sampling_fn = tree_speculative_sampling_target_only

    target_probs = prepare_verify_probs(
        next_token_logits, sampling_info, verify_input.draft_token_num
    )
    target_probs = target_probs.reshape(
        len(batch.seq_lens), verify_input.draft_token_num, -1
    )
    if not use_rejection_sampling and verify_input.tree_topk == 1:
        draft_probs = None
    else:
        draft_probs = (
            verify_input.draft_probs
            if use_rejection_sampling
            else torch.zeros_like(target_probs)
        )
    if use_rejection_sampling and (
        draft_probs is None or draft_probs.shape[-1] != target_probs.shape[-1]
    ):
        raise ValueError(
            "Rejection sampling requires a target-vocab draft proposal "
            "distribution; the current speculative algorithm/draft worker "
            "does not produce one (draft_probs missing or vocab-mismatched)."
        )

    coins, coins_for_final_sampling = _verify_coins(
        sampling_info=sampling_info,
        seq_lens=batch.seq_lens,
        draft_token_num=verify_input.draft_token_num,
        candidates=candidates,
        device=batch.device,
    )
    sampling_fn(
        predicts=predict,
        accept_index=accept_index,
        accept_token_num=num_correct_drafts,
        candidates=candidates,
        retrive_index=verify_input.retrieve_index,
        retrive_next_token=verify_input.retrieve_next_token,
        retrive_next_sibling=verify_input.retrieve_next_sibling,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=coins_for_final_sampling,
        target_probs=target_probs,
        draft_probs=draft_probs,
        threshold_single=get_spec().speculative_accept_threshold_single,
        threshold_acc=get_spec().speculative_accept_threshold_acc,
        deterministic=deterministic,
    )


def prepare_verify_probs(
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    draft_token_num: int,
) -> torch.Tensor:
    """Return filtered probabilities for [batch_size * draft_token_num, vocab_size] logits."""
    from sglang.srt.utils.async_probe import maybe_detect_nan

    if sampling_info.facts.seeded:
        from sglang.srt.hardware_backend.mlu.sampling.sampler import sampling_softmax
    else:
        from sglang.kernels.ops.sampling import softmax as sampling_softmax

    probs = sampling_softmax(
        logits,
        temperatures=sampling_info.temperatures,
        rows_per_request=draft_token_num,
    )
    maybe_detect_nan(probs, "v2 verify: target_probs after softmax")
    return filter_verify_probs(probs, sampling_info, draft_token_num, logits=logits)


def filter_verify_probs(
    probs: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    draft_token_num: int,
    *,
    logits: torch.Tensor,
) -> torch.Tensor:
    """Apply the requested top-k, top-p and min-p cutoffs to MLU verify rows."""
    facts = sampling_info.facts
    if not (
        facts.need_top_k or facts.need_top_p or (facts.seeded and facts.need_min_p)
    ):
        if facts.need_min_p:
            from sglang.srt.layers.sampling_renorm import min_p_renorm_prob

            probs = min_p_renorm_prob(
                probs, sampling_info.min_ps.repeat_interleave(draft_token_num, dim=0)
            )
        return probs

    from sglang.kernels.ops.sampling import argmax as sampling_argmax
    from sglang.srt.hardware_backend.mlu.sampling.renorm import (
        greedy_row_probs,
        top_k_top_p_renorm_prob,
    )
    from sglang.srt.utils.async_probe import maybe_detect_nan

    min_ps = (
        sampling_info.min_ps.repeat_interleave(draft_token_num, dim=0)
        if facts.need_min_p
        else None
    )
    top_ks = (
        sampling_info.top_ks.repeat_interleave(draft_token_num, dim=0)
        if facts.need_top_k
        else None
    )
    top_ps = (
        sampling_info.top_ps.repeat_interleave(draft_token_num, dim=0)
        if facts.need_top_p
        else None
    )
    if facts.any_greedy:
        greedy_token_ids = sampling_argmax(logits)
        probs = greedy_row_probs(probs, top_ks, greedy_token_ids)

    # Compare all cutoffs on the original probabilities. Renormalizing
    # between filters can move a token across an FP32 boundary.
    probs = top_k_top_p_renorm_prob(
        probs,
        top_ks,
        top_ps,
        max_top_k=facts.max_top_k,
        min_p=min_ps,
        deterministic=facts.seeded,
    )
    maybe_detect_nan(probs, "verify: target_probs after joint renorm")
    return probs


def chain_speculative_sampling_target_only(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor | None,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
    deterministic: bool = True,
) -> None:
    """Verify a topk=1 EAGLE chain in place when rejection sampling is disabled.

    Each candidate row contains the root followed by at least one draft token.
    Slot i + 1 is the only child of slot i. ``retrive_index`` maps each slot
    to its position in ``predicts``.

    The shared interface supplies ``retrive_next_token``, ``retrive_next_sibling``
    and ``draft_probs``. This linear-chain implementation ignores all three.
    """
    batch_size, num_slots = candidates.shape
    batch_indices = torch.arange(batch_size, device=candidates.device)
    num_drafts = num_slots - 1
    candidate_tokens = candidates[:, 1:].to(torch.long)
    target_probs_at_draft = (
        target_probs[:, :-1]
        .gather(dim=-1, index=candidate_tokens.unsqueeze(-1))
        .squeeze(-1)
    )
    # Match CUDA target-only verification: masked tokens must never be
    # accepted, even with a zero coin or a relaxed threshold_single=0.
    accept_probs = target_probs_at_draft
    if threshold_acc != 1.0:
        accept_probs = target_probs_at_draft / max(float(threshold_acc), 1e-9)
    correct = (target_probs_at_draft > 0) & (
        (uniform_samples[:, :num_drafts] < accept_probs)
        | (target_probs_at_draft >= float(threshold_single))
    )
    # All positions after the first rejection are rejected as well.
    correct = correct.cummin(dim=-1).values
    num_correct_drafts = correct.sum(dim=-1, dtype=torch.long)

    accept_index.copy_(retrive_index)
    accept_token_num.copy_(num_correct_drafts)
    accept_index[:, 1:].masked_fill_(~correct, -1)
    # Predicts starts at zero and chain indices are unique. Fixed-shape
    # writes avoid the device synchronization required by boolean indexing.
    predict_indices = retrive_index[:, :-1].reshape(-1).long()
    predict_values = torch.where(correct, candidate_tokens, 0)
    predicts.scatter_(0, predict_indices, predict_values.to(predicts.dtype).reshape(-1))

    residual = target_probs[batch_indices, num_correct_drafts].to(torch.float32)
    # A rejected candidate loses all its target mass. A fully accepted
    # chain samples the bonus from the unmodified last row.
    next_draft = num_correct_drafts.clamp_max(num_drafts - 1).unsqueeze(1)
    token = candidate_tokens.gather(1, next_draft)
    rejected = (num_correct_drafts < num_drafts).unsqueeze(1)
    residual.scatter_(1, token, residual.gather(1, token).masked_fill(rejected, 0))

    if deterministic and batch_size > 1:
        # MLU's FP32 sum and cumsum change rounding with batch shape. Match
        # the single-request reductions so a seeded draw stays in its CDF bucket.
        rows = residual.split(1)
        residual_sum = torch.cat([row.sum(dim=-1) for row in rows])
        cdf = batch_invariant_cumsum(residual)
    else:
        residual_sum = residual.sum(dim=-1)
        cdf = residual.cumsum(dim=-1)
    draw = (
        uniform_samples_for_final_sampling.to(torch.float32) * residual_sum
    ).unsqueeze(1)
    vocab_size = residual.shape[1]
    token_ids = torch.arange(vocab_size, device=residual.device, dtype=torch.int32)
    # All CDF hits share the highest priority so argmax picks the first one.
    # Otherwise the largest positive token ID wins. Masked IDs rank below
    # every positive token and choose the final vocabulary ID on an empty row.
    priority = torch.where(cdf > draw, vocab_size, token_ids)
    priority = torch.where(residual > 0, priority, token_ids - vocab_size)
    sampled_ids = priority.argmax(dim=1)
    bonus_indices = retrive_index.gather(1, num_correct_drafts.unsqueeze(1))
    predicts.scatter_(0, bonus_indices.flatten().long(), sampled_ids.to(predicts.dtype))
