"""Probability filtering and seeded sampling on MLU."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.sampling import argmax as sampler_argmax
from sglang.srt.hardware_backend.mlu.batch_invariant_ops import (
    log_softmax as batch_invariant_log_softmax,
)
from sglang.srt.hardware_backend.mlu.batch_invariant_ops import (
    softmax as batch_invariant_softmax,
)
from sglang.srt.hardware_backend.mlu.sampling.gumbel import multinomial_with_seed
from sglang.srt.hardware_backend.mlu.sampling.renorm import (
    greedy_row_probs,
    top_k_top_p_pivot,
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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Prepare probabilities and optional logprobs for seeded MLU sampling.

    Greedy rows use the original logits argmax. Returned logprobs describe
    the distribution before greedy selection and probability filtering.
    """
    # Preserve the original logits argmax before temperature scaling and softmax.
    greedy_token_ids = None
    if sampling_info.facts.any_greedy:
        greedy_token_ids = sampler_argmax(logits)

    if enable_deterministic:
        logits.div_(sampling_info.temperatures)
        if return_logprob and logprobs is None:
            logprobs = batch_invariant_log_softmax(logits)

    probs = sampling_softmax(
        logits,
        None if enable_deterministic else sampling_info.temperatures,
        out=logits,
    )
    if return_logprob and logprobs is None:
        logprobs = torch.log(probs)
    if greedy_token_ids is not None:
        probs = greedy_row_probs(probs, sampling_info.top_ks, greedy_token_ids)
    return probs, logprobs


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


def sample_seeded_batch(
    probs: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    positions: torch.Tensor,
    *,
    return_filtered_probs: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample filtered probabilities using per-request seeds and token IDs.

    With return_filtered_probs=False, return int32 token IDs of shape
    [batch_size]. Otherwise, return (token_ids, sorted_weights,
    sorted_token_ids, selected_weight) for sampling mask construction.
    Sorted weights and token IDs span the largest top-k in the batch, or the
    full vocabulary if any request has no top-k limit.
    """
    from sglang.srt.layers.sampler import (
        sampling_from_probs_torch,
        top_k_top_p_min_p_filter_sorted_probs_torch,
    )

    facts = sampling_info.facts
    # Min-p alone needs only the row maximum unless the mask needs sorted weights.
    if not return_filtered_probs and not (facts.need_top_k or facts.need_top_p):
        weights = top_k_top_p_weights(probs, None, None, min_p=sampling_info.min_ps)
        return sampling_from_probs_torch(
            weights, sampling_info.sampling_seeds, positions
        )

    max_top_k = facts.max_top_k
    if max_top_k is not None and max_top_k < probs.shape[1]:
        probs_sort, probs_idx = probs.topk(max_top_k, dim=-1, sorted=True)
    else:
        probs_sort, probs_idx = probs.sort(dim=-1, descending=True)

    top_ks = sampling_info.top_ks
    if facts.need_top_p:
        # Keep the prefix scan independent of the batch size and its largest k.
        top_ks = top_k_top_p_pivot(
            probs_sort, top_ks, sampling_info.top_ps, return_rank=True
        )
    top_k_top_p_min_p_filter_sorted_probs_torch(
        probs_sort,
        top_ks,
        top_ps=None,
        min_ps=sampling_info.min_ps,
        need_min_p_sampling=facts.need_min_p,
    )
    logprobs = probs_sort.log() if return_filtered_probs else probs_sort.log_()
    sampled_token_ids = multinomial_with_seed(
        logprobs, sampling_info.sampling_seeds, positions, token_ids=probs_idx
    )
    if not return_filtered_probs:
        return sampled_token_ids.view(-1).int()
    selected_weight = probs.gather(1, sampled_token_ids).view(-1)
    return (
        sampled_token_ids.view(-1).int(),
        probs_sort,
        probs_idx.int(),
        selected_weight,
    )
