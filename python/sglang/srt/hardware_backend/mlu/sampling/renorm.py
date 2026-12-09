"""Torch probability filtering and renormalization for sampling and speculative verification."""

import torch

from sglang.srt.hardware_backend.mlu.batch_invariant_ops import (
    cumsum as batch_invariant_cumsum,
)
from sglang.srt.hardware_backend.mlu.batch_invariant_ops import (
    row_sums as batch_invariant_row_sums,
)
from sglang.srt.utils.device import is_device_stream_capturing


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
    sorted_asc: torch.Tensor,
    top_k: torch.Tensor | int | None = None,
    top_p: torch.Tensor | float | None = None,
    *,
    max_top_k: int | None = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """Return a [batch_size, 1] cutoff for probabilities sorted in ascending order.

    Both cutoffs use the original distribution. A token passes both filters
    when its probability is at least the larger cutoff, including ties.
    """
    vocab_size = sorted_asc.shape[1]
    pivot = sorted_asc[:, :1]
    if top_k is not None:
        k = _as_per_row_tensor(top_k, sorted_asc, torch.int64).clamp(1, vocab_size)
        pivot = sorted_asc.gather(1, vocab_size - k)
    if top_p is not None:
        p = _as_per_row_tensor(top_p, sorted_asc, torch.float32)
        if deterministic:
            cdf = batch_invariant_cumsum(sorted_asc)
        else:
            cdf = sorted_asc.cumsum(dim=1, dtype=torch.float32)
        if top_k is not None and max_top_k is not None and 0 < max_top_k < vocab_size:
            # A lower top-p cutoff cannot change the joint pivot. Slice after
            # cumsum so boundary probabilities have the full-vocabulary FP32 sum.
            cdf = cdf[:, -max_top_k:].contiguous()
            sorted_asc = sorted_asc[:, -max_top_k:]
        index = torch.searchsorted(cdf, 1 - p).clamp_max_(cdf.shape[1] - 1)
        p_pivot = sorted_asc.gather(1, index)
        pivot = p_pivot if top_k is None else torch.maximum(pivot, p_pivot)
    return pivot


def _try_bounded_top_k_top_p_pivot(
    probs: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    slack: float,
    *,
    deterministic: bool,
) -> torch.Tensor | None:
    """Find each row's top-k/top-p cutoff using its leading probabilities and tail mass.

    Return None to request a full-batch sort if rounding leaves every row's
    cutoff ambiguous, or any row's cutoff ambiguous in deterministic mode.
    """
    # The omitted entries come before the top-k values in the ascending CDF.
    # The total mass of that tail is enough unless FP32 rounding at the cutoff
    # can change which probability is selected.
    asc = topk_probs.flip([1])
    tail_mass = probs.scatter(1, topk_indices, 0).sum(
        dim=1, keepdim=True, dtype=torch.float32
    )
    cdf = (
        torch.cat((tail_mass, asc), dim=1)
        .cumsum(dim=1, dtype=torch.float32)[:, 1:]
        .contiguous()
    )
    target = 1 - top_ps
    bounds = torch.cat((target * (1 - slack), target * (1 + slack)), dim=1)
    ranks = torch.searchsorted(cdf, bounds).clamp_max_(topk_probs.shape[1] - 1)
    ranks = torch.maximum(ranks, topk_probs.shape[1] - top_ks)
    pivots = asc.gather(1, ranks)
    needs_sort = pivots[:, 0] != pivots[:, 1]
    rows = needs_sort.nonzero(as_tuple=True)[0]
    if rows.numel() == 0:
        return pivots[:, :1]
    if deterministic or rows.numel() == probs.shape[0]:
        return None

    # Only sort ambiguous rows, but scan them in their original batch slots:
    # the MLU FP32 scan changes rounding with batch shape. Zero rows are
    # already sorted and their pivots are discarded.
    sorted_rows = probs.index_select(0, rows).sort(dim=1).values
    sorted_batch = torch.zeros_like(probs).index_copy_(0, rows, sorted_rows)
    exact = top_k_top_p_pivot(
        sorted_batch, top_ks, top_ps, max_top_k=topk_probs.shape[1]
    )
    return torch.where(needs_sort[:, None], exact, pivots[:, :1])


def _try_bounded_pivot_and_row_max(
    probs: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
    *,
    max_top_k: int | None,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return each row's cutoff and maximum probability using its top-k candidates.

    Include the top-p cutoff when requested. Return None to use a full sort.
    """
    batch_size, vocab_size = probs.shape
    if top_k is None or max_top_k is None or max_top_k >= vocab_size:
        return None

    if top_p is not None:
        # Each non-negative prefix has at most V+K rounded additions. Allow
        # for both summation orders when bracketing its FP32 cutoff.
        slack = 2 * (vocab_size + max_top_k) * torch.finfo(torch.float32).eps
        # For a single row the extra launch and sync cost outweighs the saved
        # sort on MLU590. Captured graphs must handle new inputs at replay.
        if (
            batch_size <= 1
            or slack >= 0.5
            or torch.compiler.is_compiling()
            or is_device_stream_capturing(probs.device)
        ):
            return None

    topk_probs, topk_indices = probs.topk(max_top_k, dim=1)
    if top_p is None:
        pivot = top_k_cutoff_from_sorted_probs(topk_probs, top_k)
    else:
        top_ks = _as_per_row_tensor(top_k, probs, torch.int64).clamp(1, max_top_k)
        top_ps = _as_per_row_tensor(top_p, probs, torch.float32)
        pivot = _try_bounded_top_k_top_p_pivot(
            probs,
            topk_probs,
            topk_indices,
            top_ks,
            top_ps,
            slack,
            deterministic=deterministic,
        )
        if pivot is None:
            return None
    return pivot, topk_probs[:, :1]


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
    if top_k is None and top_p is None and min_p is not None:
        cutoff = probs.amax(dim=1, keepdim=True) * min_p.reshape(-1, 1)
        return probs.masked_fill(probs < cutoff, 0)

    if isinstance(top_k, int):
        max_top_k = max(1, top_k)
    if isinstance(top_p, (int, float)) and not 0 < top_p <= 1:
        raise ValueError("top_p values must be in (0, 1]")

    bounded = _try_bounded_pivot_and_row_max(
        probs, top_k, top_p, max_top_k=max_top_k, deterministic=deterministic
    )
    if bounded is None:
        asc = probs.sort(dim=1).values
        pivot = top_k_top_p_pivot(
            asc, top_k, top_p, max_top_k=max_top_k, deterministic=deterministic
        )
        max_prob = asc[:, -1:]
    else:
        pivot, max_prob = bounded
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
