"""Probability filtering and seeded sampling on MLU."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.sampling import argmax as sampler_argmax
from sglang.kernels.ops.sampling import softmax as sampler_softmax
from sglang.srt.hardware_backend.mlu.batch_invariant_ops import (
    log_softmax as batch_invariant_log_softmax,
)
from sglang.srt.hardware_backend.mlu.batch_invariant_ops import (
    softmax as batch_invariant_softmax,
)
from sglang.srt.hardware_backend.mlu.sampling.gumbel import multinomial_with_seed
from sglang.srt.hardware_backend.mlu.sampling.renorm import (
    greedy_row_probs,
    sorted_probs_cutoff,
    top_k_top_p_weights,
)

if TYPE_CHECKING:
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo


def prepare_sampling(
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    *,
    enable_deterministic: bool,
    return_logprob: bool,
    logprobs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Prepare probabilities, greedy token IDs and optional logprobs for sampling.

    Overwrite [batch_size, vocab_size] logits with probabilities and return that
    tensor, optional [batch_size] greedy token IDs, and optional logprobs of the
    same shape as logits. Preserve supplied logprobs; compute missing ones with
    log_softmax when deterministic sampling requests them.
    """
    # Preserve the original logits argmax before temperature scaling and softmax.
    greedy_token_ids = None
    if sampling_info.facts.any_greedy:
        greedy_token_ids = sampler_argmax(logits)

    if enable_deterministic:
        logits.div_(sampling_info.temperatures)
        if return_logprob and logprobs is None:
            logprobs = batch_invariant_log_softmax(logits)

    if sampling_info.sampling_seeds is not None or enable_deterministic:
        sampling_softmax(
            logits,
            None if enable_deterministic else sampling_info.temperatures,
            out=logits,
        )
    else:
        sampler_softmax(logits, sampling_info.temperatures, out=logits)
    return logits, greedy_token_ids, logprobs


def sampling_softmax(
    logits: torch.Tensor,
    temperatures: torch.Tensor | None = None,
    *,
    rows_per_request: int = 1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply per-request temperatures and compute batch-invariant probabilities.

    Logits have shape [batch_size * rows_per_request, vocab_size]. Temperatures
    have shape [batch_size] or [batch_size, 1], with each value applying to that
    request's consecutive rows. Return a tensor with the same shape as logits;
    out, when provided, receives the result and may be logits itself.
    """
    if temperatures is not None:
        logits = (
            logits.unflatten(0, (-1, rows_per_request)) / temperatures.reshape(-1, 1, 1)
        ).flatten(0, 1)
    return batch_invariant_softmax(logits, out=out)


def sample_filtered_batch(
    probs: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    positions: torch.Tensor,
    *,
    return_filtered_probs: bool,
    greedy_token_ids: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample all rows using the batch's sampling parameters.

    With return_filtered_probs=False, return int32 token IDs of shape
    [batch_size]. Otherwise, return (token_ids, sorted_weights,
    sorted_token_ids, selected_weight) for sampling mask construction.
    The sorted tensors have shape [batch_size, vocab_size]; selected_weight
    has shape [batch_size]. Weights are unnormalized, and sorted_token_ids
    maps sorted columns back to vocabulary token IDs.
    """
    facts = sampling_info.facts
    top_ks = sampling_info.top_ks if facts.need_top_k else None
    top_ps = sampling_info.top_ps if facts.need_top_p else None
    min_ps = sampling_info.min_ps if facts.need_min_p else None
    sampling_seeds = sampling_info.sampling_seeds
    if facts.any_greedy:
        if greedy_token_ids is None:
            greedy_token_ids = sampler_argmax(probs)
        probs = greedy_row_probs(probs, sampling_info.top_ks, greedy_token_ids)

    # Keep ties beyond max_top_k. Seeded draws must use token ID order
    # independently of which other requests in the batch need filtering.
    bounded_top_k = facts.max_top_k is not None and facts.max_top_k < probs.shape[-1]
    min_p_only = facts.need_min_p and not facts.need_top_k and not facts.need_top_p
    if not return_filtered_probs and (
        sampling_seeds is not None or bounded_top_k or min_p_only
    ):
        from sglang.srt.layers.sampler import sampling_from_probs_torch

        weights = top_k_top_p_weights(
            probs=probs,
            top_k=top_ks,
            top_p=top_ps,
            max_top_k=facts.max_top_k,
            min_p=min_ps,
        )
        return sampling_from_probs_torch(
            probs=weights, sampling_seeds=sampling_seeds, positions=positions
        )

    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
    pivot = sorted_probs_cutoff(probs_sort, top_ks, top_ps, min_ps)
    if pivot is not None:
        probs_sort.masked_fill_(probs_sort < pivot, 0)
    if sampling_seeds is not None:
        # Mask capture needs sorted weights; draw in token ID order as above.
        weights = torch.empty_like(probs).scatter_(1, probs_idx, probs_sort)
        sampled_token_ids = multinomial_with_seed(
            logprobs=weights.float().log(), seed=sampling_seeds, positions=positions
        )
        selected_weight = weights.gather(1, sampled_token_ids).view(-1)
        batch_next_token_ids = sampled_token_ids.view(-1).int()
        probs_idx = probs_idx.int()
    else:
        sampled_index = torch.multinomial(probs_sort, num_samples=1)
        if return_filtered_probs:
            probs_idx = probs_idx.int()
            selected_weight = probs_sort.gather(1, sampled_index).view(-1)
        batch_next_token_ids = probs_idx.gather(1, sampled_index).view(-1).int()

    if return_filtered_probs:
        return batch_next_token_ids, probs_sort, probs_idx, selected_weight
    return batch_next_token_ids
