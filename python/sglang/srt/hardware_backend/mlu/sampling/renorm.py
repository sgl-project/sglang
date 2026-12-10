"""Torch probability filtering and renormalization for sampling and speculative verification."""

import torch

from sglang.srt.hardware_backend.mlu.batch_invariant_ops import (
    cumsum as batch_invariant_cumsum,
)
from sglang.srt.hardware_backend.mlu.batch_invariant_ops import (
    row_sums as batch_invariant_row_sums,
)


def greedy_row_probs(
    probs: torch.Tensor, top_ks: torch.Tensor, greedy_token_ids: torch.Tensor
) -> torch.Tensor:
    """Assign probability one to the supplied token ID on rows where top_k is 1.

    Other rows keep their original probabilities. Passing the argmax from the
    original logits preserves the greedy choice when softmax introduces a tie.
    """
    greedy = top_ks.reshape(-1, 1) == 1
    indices = greedy_token_ids.reshape(-1, 1).long()
    values = torch.where(greedy, 1.0, probs.gather(1, indices))
    return probs.masked_fill(greedy, 0).scatter_(1, indices, values)


def _as_per_row_tensor(
    value: torch.Tensor | float | int, probs: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Return a [batch_size, 1] tensor on probs.device with the requested dtype.

    A scalar or single-element tensor supplies the same value for every row of
    probs. Any other tensor must contain one element per row.
    """
    batch_size = probs.shape[0]
    if isinstance(value, (int, float)):
        # Create scalar thresholds on device to avoid a host copy during graph capture.
        return torch.full((batch_size, 1), value, dtype=dtype, device=probs.device)
    values = torch.as_tensor(value, dtype=dtype, device=probs.device).reshape(-1, 1)
    if values.shape[0] not in (1, batch_size):
        raise ValueError(
            f"Expected a scalar or one threshold per row, got {values.numel()}"
        )
    return values.expand(batch_size, 1)


def top_k_cutoff_from_sorted_probs(
    sorted_desc: torch.Tensor, top_k: torch.Tensor | int
) -> torch.Tensor:
    """Return the k-th largest probability in each descending row, as [batch_size, 1]."""
    k = _as_per_row_tensor(top_k, sorted_desc, torch.int64)
    # Rows with top-k disabled use TOP_K_ALL. Clamp it to the last rank so
    # the cutoff is the row minimum and every token passes the top-k filter.
    cutoff_index = k.clamp(1, sorted_desc.shape[1]) - 1
    return sorted_desc.gather(1, cutoff_index)


def top_k_top_p_pivot(
    sorted_desc: torch.Tensor,
    top_k: torch.Tensor | int | None = None,
    top_p: torch.Tensor | float | None = None,
    *,
    max_top_k: int | None = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """Return a [batch_size, 1] cutoff for probabilities sorted in descending order.

    Both cutoffs use the original distribution. A token passes both filters
    when its probability is at least the larger cutoff, including ties.
    """
    width = sorted_desc.shape[1]
    if top_k is not None and max_top_k is not None and 0 < max_top_k < width:
        # Descending prefix sums over the first max_top_k ranks are exact for
        # any row with top_k <= max_top_k, so omit the tail before scanning.
        sorted_desc = sorted_desc[:, :max_top_k].contiguous()
        width = max_top_k
    if top_k is None and top_p is None:
        return sorted_desc[:, -1:]
    k_index = None
    if top_k is not None:
        k_index = (
            _as_per_row_tensor(top_k, sorted_desc, torch.int64).clamp(1, width) - 1
        )
    if top_p is None:
        return sorted_desc.gather(1, k_index)
    p = _as_per_row_tensor(top_p, sorted_desc, torch.float32)
    if deterministic:
        cdf = batch_invariant_cumsum(sorted_desc)
    else:
        cdf = sorted_desc.cumsum(dim=1, dtype=torch.float32)
    # Keep every rank j whose preceding mass cdf[j - 1] <= p (matching PyTorch's
    # (probs_sum - probs_sort) > top_p mask): the last kept rank is the first
    # position where cdf[j] > p.
    p_index = torch.searchsorted(cdf, p.contiguous(), right=True).clamp_max_(width - 1)
    index = p_index if k_index is None else torch.minimum(k_index, p_index)
    return sorted_desc.gather(1, index)


def top_k_top_p_weights(
    probs: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
    *,
    max_top_k: int | None = None,
    min_p: torch.Tensor | None = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """Return filtered weights in token ID order, including ties outside top-k.

    Surviving tokens keep their original probabilities. When given, min_p
    sets an additional cutoff equal to min_p times the row's largest probability.
    For per-row top-k thresholds, ``max_top_k``, if supplied, must be at least
    the largest threshold in the batch.
    """
    if top_k is None and top_p is None:
        if min_p is None:
            return probs
        cutoff = probs.amax(dim=1, keepdim=True) * min_p.reshape(-1, 1)
        return probs.masked_fill(probs < cutoff, 0)

    if isinstance(top_k, int):
        max_top_k = max(1, top_k)
    if isinstance(top_p, (int, float)) and not 0 < top_p <= 1:
        raise ValueError("top_p values must be in (0, 1]")

    if top_k is not None and max_top_k is not None and 0 < max_top_k < probs.shape[1]:
        sorted_desc = probs.topk(max_top_k, dim=1).values
    else:
        sorted_desc = probs.sort(dim=1, descending=True).values
    pivot = top_k_top_p_pivot(
        sorted_desc,
        top_k,
        top_p,
        max_top_k=max_top_k,
        deterministic=deterministic,
    )
    max_prob = sorted_desc[:, :1]
    if min_p is not None:
        pivot = torch.maximum(pivot, max_prob * min_p.reshape(-1, 1))
    return probs.masked_fill(probs < pivot, 0)


def top_k_top_p_renorm_prob(
    probs: torch.Tensor,
    top_k: torch.Tensor | int | None = None,
    top_p: torch.Tensor | float | None = None,
    *,
    max_top_k: int | None = None,
    min_p: torch.Tensor | None = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """Filter [batch_size, vocab_size] probabilities and renormalize in FP32.

    Apply the requested top-k, top-p and min-p cutoffs to the original rows.
    Rows with zero surviving mass stay zero. Deterministic mode keeps the
    top-p scan and normalization sum independent of batch size.
    """
    if probs.ndim != 2:
        raise ValueError(f"probs must be 2D, got shape={tuple(probs.shape)}")
    probs = probs.float()
    if probs.numel() == 0:
        return probs
    filtered_probs = top_k_top_p_weights(
        probs,
        top_k,
        top_p,
        max_top_k=max_top_k,
        min_p=min_p,
        deterministic=deterministic,
    )
    mass = (
        batch_invariant_row_sums(filtered_probs)
        if deterministic
        else filtered_probs.sum(1, keepdim=True)
    )
    return filtered_probs.div_(mass.clamp_min_(1e-20))


def top_k_renorm_prob(
    probs: torch.Tensor, top_k: torch.Tensor | int, *, deterministic: bool = False
) -> torch.Tensor:
    """Keep tokens at or above each row's k-th largest probability and renormalize."""
    return top_k_top_p_renorm_prob(probs, top_k=top_k, deterministic=deterministic)


def top_p_renorm_prob(
    probs: torch.Tensor, top_p: torch.Tensor | float, *, deterministic: bool = False
) -> torch.Tensor:
    """Renormalize each row, keeping all tokens at or above its top-p cutoff."""
    return top_k_top_p_renorm_prob(probs, top_p=top_p, deterministic=deterministic)
