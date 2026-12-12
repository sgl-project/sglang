"""Probability filtering and renormalization for sampling and speculative verification."""

import torch
import triton
import triton.language as tl

from sglang.srt.hardware_backend.mlu.batch_invariant_ops import (
    row_sums as batch_invariant_row_sums,
)
from sglang.srt.utils.triton_utils import CachedKernel


def greedy_row_probs(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    greedy_token_ids: torch.Tensor,
    *,
    rows_per_request: int = 1,
) -> torch.Tensor:
    """Assign probability one to the supplied token ID on rows where top_k is 1.

    Other rows keep their original probabilities. Passing the argmax from the
    original logits preserves the greedy choice when softmax introduces a tie.
    """
    greedy = top_ks.reshape(-1, 1) == 1
    if rows_per_request > 1:
        greedy = greedy.repeat_interleave(rows_per_request, dim=0)
    indices = greedy_token_ids.reshape(-1, 1).long()
    values = torch.where(greedy, 1.0, probs.gather(1, indices))
    return probs.masked_fill(greedy, 0).scatter_(1, indices, values)


def _as_per_request_tensor(
    value: torch.Tensor | float | int,
    probs: torch.Tensor,
    dtype: torch.dtype,
    rows_per_request: int = 1,
) -> torch.Tensor:
    """Return a [batch_size, 1] tensor on probs.device with the requested dtype.

    Each request has rows_per_request consecutive probability rows. A scalar
    or single-element tensor supplies the same threshold for every request.
    """
    batch_size = probs.shape[0] // rows_per_request
    if isinstance(value, (int, float)):
        # Create scalar thresholds on device to avoid a host copy during graph capture.
        return torch.full((batch_size, 1), value, dtype=dtype, device=probs.device)
    values = torch.as_tensor(value, dtype=dtype, device=probs.device)
    if values.numel() == batch_size:
        return values.reshape(-1, 1)
    if values.numel() != 1:
        raise ValueError(
            f"Expected a scalar or one threshold per request, got {values.numel()}"
        )
    return values.reshape(1, 1).expand(batch_size, 1)


def top_k_cutoff_from_sorted_probs(
    sorted_desc: torch.Tensor,
    top_k: torch.Tensor | int,
    *,
    rows_per_request: int = 1,
) -> torch.Tensor:
    """Return each row's k-th largest probability as [num_rows, 1].

    Each request shares its top-k across rows_per_request consecutive rows.
    """
    k = _as_per_request_tensor(top_k, sorted_desc, torch.int64, rows_per_request)
    # Rows with top-k disabled use TOP_K_ALL. Clamp it to the last rank so
    # the cutoff is the row minimum and every token passes the top-k filter.
    cutoff_index = k.clamp(1, sorted_desc.shape[1]) - 1
    if rows_per_request > 1:
        cutoff_index = cutoff_index.repeat_interleave(rows_per_request, dim=0)
    return sorted_desc.gather(1, cutoff_index)


@triton.jit
def _top_k_top_p_pivot_kernel(
    sorted_probs_ptr,
    top_k_ptr,
    top_p_ptr,
    pivot_ptr,
    top_k_stride,
    top_p_stride,
    width,
    rows_per_request,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    req_idx = row_idx // rows_per_request
    row = sorted_probs_ptr + row_idx.to(tl.int64) * width
    if top_k_ptr is not None:
        k = tl.load(top_k_ptr + req_idx * top_k_stride).to(tl.int32)
        k = tl.minimum(tl.maximum(k, 1), width)
    else:
        k = width
    p = tl.load(top_p_ptr + req_idx * top_p_stride).to(tl.float32)

    # Base the scan width on this request's k so other requests cannot
    # change FP32 rounding at the top-p boundary. Skip the scan for p = 1.
    index = k - 1
    if (index > 0) & (p < 1.0) & (k <= 128):
        ranks = tl.arange(0, 128)
        probs = tl.load(row + ranks, mask=ranks < k, other=0.0).to(tl.float32)
        cdf = tl.cumsum(probs, axis=0)
        index = tl.minimum(index, tl.min(tl.where(cdf > p, ranks, k), axis=0))
    elif (k > 128) & (p < 1.0):
        # Subtract whole blocks from p to keep small tail masses significant.
        # Only the block containing the cutoff needs a prefix scan.
        start = 0
        remaining = p
        while start < index:
            ranks = start + tl.arange(0, BLOCK_SIZE)
            probs = tl.load(row + ranks, mask=ranks < k, other=0.0).to(tl.float32)
            block_mass = tl.sum(probs, axis=0)
            if block_mass > remaining:
                cdf = tl.cumsum(probs, axis=0)
                hit = tl.min(tl.where(cdf > remaining, ranks, k), axis=0)
                index = tl.minimum(index, tl.minimum(hit, start + BLOCK_SIZE - 1))
            remaining -= block_mass
            start += BLOCK_SIZE
    tl.store(pivot_ptr + row_idx, tl.load(row + index))


def _pivot_cache_key(args, kwargs):
    # Triton specializes nonnegative sizes and strides by value 1, alignment,
    # and whether the argument requires i64 instead of i32.
    probs, top_k, top_p, pivot, *layout = args
    return (
        probs.device,
        probs.dtype,
        probs.data_ptr() % 16 == 0,
        None if top_k is None else (top_k.dtype, top_k.data_ptr() % 16 == 0),
        top_p.dtype,
        top_p.data_ptr() % 16 == 0,
        pivot.data_ptr() % 16 == 0,
        *((v == 1, v % 16 == 0, v >= 2**31) for v in layout),
        kwargs["BLOCK_SIZE"],
    )


_cached_pivot_kernel = CachedKernel(_top_k_top_p_pivot_kernel, key_fn=_pivot_cache_key)


def top_k_top_p_pivot(
    sorted_desc: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float,
    *,
    rows_per_request: int = 1,
) -> torch.Tensor:
    """Return one cutoff per descending row, including ties at the cutoff.

    Each request shares its thresholds across rows_per_request consecutive
    rows. Both cutoffs use the original probabilities.
    """
    sorted_desc = sorted_desc.contiguous()
    num_rows, width = sorted_desc.shape
    k = None
    if top_k is not None:
        k = _as_per_request_tensor(top_k, sorted_desc, torch.int32, rows_per_request)
    p = _as_per_request_tensor(top_p, sorted_desc, torch.float32, rows_per_request)
    pivot = sorted_desc.new_empty((num_rows, 1))
    _cached_pivot_kernel[(num_rows,)](
        sorted_desc,
        k,
        p,
        pivot,
        k.stride(0) if k is not None else 0,
        p.stride(0),
        width,
        rows_per_request,
        BLOCK_SIZE=1024,
        num_warps=1,
        num_stages=2,
    )
    return pivot


def sorted_probs_cutoff(
    sorted_desc: torch.Tensor,
    top_k: torch.Tensor | int | None = None,
    top_p: torch.Tensor | float | None = None,
    min_p: torch.Tensor | None = None,
    *,
    rows_per_request: int = 1,
) -> torch.Tensor | None:
    """Return the joint [num_rows, 1] cutoff for descending-sorted rows, or None."""
    if top_p is not None:
        pivot = top_k_top_p_pivot(
            sorted_desc, top_k, top_p, rows_per_request=rows_per_request
        )
    elif top_k is not None:
        pivot = top_k_cutoff_from_sorted_probs(
            sorted_desc, top_k, rows_per_request=rows_per_request
        )
    else:
        pivot = None
    if min_p is not None:
        min_p_cutoff = sorted_desc[:, :1] * min_p.reshape(-1, 1)
        pivot = min_p_cutoff if pivot is None else torch.maximum(pivot, min_p_cutoff)
    return pivot


def top_k_top_p_weights(
    probs: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
    *,
    max_top_k: int | None = None,
    min_p: torch.Tensor | None = None,
    rows_per_request: int = 1,
) -> torch.Tensor:
    """Return filtered weights in token ID order, including ties outside top-k.

    Surviving tokens keep their original probabilities. When given, min_p
    sets an additional cutoff equal to min_p times the row's largest probability.
    For per-request top-k thresholds, ``max_top_k``, if supplied, must be at least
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
    pivot = sorted_probs_cutoff(
        sorted_desc, top_k, top_p, min_p, rows_per_request=rows_per_request
    )
    return probs.masked_fill(probs < pivot, 0)


def top_k_top_p_renorm_prob(
    probs: torch.Tensor,
    top_k: torch.Tensor | int | None = None,
    top_p: torch.Tensor | float | None = None,
    *,
    max_top_k: int | None = None,
    min_p: torch.Tensor | None = None,
    deterministic: bool = False,
    rows_per_request: int = 1,
) -> torch.Tensor:
    """Filter [num_rows, vocab_size] probabilities and renormalize in FP32.

    Top-k and top-p filtering share thresholds across rows_per_request
    consecutive rows. Min-p uses one value per row. Deterministic mode keeps
    the normalization sum independent of batch size. Zero-mass rows stay zero.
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
        rows_per_request=rows_per_request,
    )
    mass = (
        batch_invariant_row_sums(filtered_probs)
        if deterministic
        else filtered_probs.sum(1, keepdim=True)
    )
    denom = mass.clamp_min_(1e-20)
    if filtered_probs is probs:
        return filtered_probs.div(denom)
    return filtered_probs.div_(denom)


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
