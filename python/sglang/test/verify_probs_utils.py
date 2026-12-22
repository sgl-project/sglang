"""Shared helpers for base and extra test modules."""

import torch

from sglang.srt.layers.sampler import top_k_top_p_min_p_filter_sorted_probs_torch


def _random_logits(device, rows, vocab, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    return 4.0 * torch.randn((rows, vocab), generator=g, device=device)


def _sampler_min_p(probs, min_ps):
    """The sampler's min-p over already truncated probabilities, renormalized."""
    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
    top_k_top_p_min_p_filter_sorted_probs_torch(
        probs_sort,
        top_ks=torch.full_like(min_ps, probs.shape[-1], dtype=torch.int64),
        # Above 1: top-p cuts nothing, even where the cumulative sum rounds past 1.
        top_ps=torch.full_like(min_ps, 2.0),
        min_ps=min_ps,
        need_min_p_sampling=True,
    )
    filtered = torch.zeros_like(probs).scatter_(1, probs_idx, probs_sort)
    return filtered / filtered.sum(dim=-1, keepdim=True)
