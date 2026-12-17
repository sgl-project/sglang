"""Paged rescoring of DSV4.1's eight-token candidate blocks on Ascend arch22."""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch

A3_CANDIDATE_BLOCK_SIZE = 8
A3_INDEX_PAGE_SIZE = 64
_BLOCKS_PER_INDEX_PAGE = A3_INDEX_PAGE_SIZE // A3_CANDIDATE_BLOCK_SIZE
# LI V2 requires PA pages of at least 16 rows. Duplicate each key within its page.
_KEY_COPIES = 2
_PAGED_BLOCK_SIZE = A3_CANDIDATE_BLOCK_SIZE * _KEY_COPIES
_MIN_PREFIX_TOKENS = 32768
_MAX_EXTEND_TOKENS = 128
_MAX_REQUESTS = 3


class A3CandidatePagePlan(NamedTuple):
    num_key_pages: int
    logical_blocks: torch.Tensor
    physical_pages: torch.Tensor
    query_offsets: torch.Tensor
    used_key_rows: torch.Tensor
    launch_key_rows: torch.Tensor
    request_ids: torch.Tensor
    visible_kv_lengths: torch.Tensor


def is_short_a3_extend(
    prefix_lengths: Sequence[int] | None,
    extend_lengths: Sequence[int] | None,
    rows: int,
) -> bool:
    """Check host-side geometry for the measured long-prefix, short-tail range."""
    return bool(
        prefix_lengths
        and extend_lengths
        and 1 <= len(extend_lengths) <= _MAX_REQUESTS
        and len(prefix_lengths) == len(extend_lengths)
        and min(prefix_lengths) >= _MIN_PREFIX_TOKENS
        and all(0 < n <= _MAX_EXTEND_TOKENS for n in extend_lengths)
        and sum(extend_lengths) == rows
    )


def build_a3_candidate_page_plan(
    candidate_blocks: torch.Tensor,
    query_offsets: torch.Tensor | None,
    final_kv_lengths: torch.Tensor,
    block_table: torch.Tensor,
    num_key_pages: int,
    *,
    cached: A3CandidatePagePlan | None = None,
) -> A3CandidatePagePlan | None:
    """Reuse a plan only within one candidate publication and K-pool capacity."""
    requests = final_kv_lengths.numel()
    if (
        not requests
        or final_kv_lengths.ndim != 1
        or query_offsets is None
        or query_offsets.shape != (requests + 1,)
        or block_table.ndim != 2
        or block_table.shape[0] != requests
        or not block_table.shape[1]
    ):
        return None
    if cached is not None and cached.num_key_pages == num_key_pages:
        return cached

    rows, _, width = candidate_blocks.shape
    one_query_offsets = torch.arange(
        rows + 1, dtype=torch.int32, device=candidate_blocks.device
    )
    query_rows = one_query_offsets[:-1]
    request = (query_rows[:, None] >= query_offsets[None, 1:]).sum(dim=1)
    owner = request.clamp(max=requests - 1)
    # The last query of each request sees its final KV length.
    base = final_kv_lengths - query_offsets[1:]
    visible = base.index_select(0, owner) + one_query_offsets[1:]
    visible = visible.masked_fill(request >= requests, 0).clamp_min(0)

    blocks = candidate_blocks.squeeze(1)
    block_capacity = block_table.shape[1] * _BLOCKS_PER_INDEX_PAGE
    safe_blocks = blocks.clamp(0, block_capacity - 1)
    start = safe_blocks * A3_CANDIDATE_BLOCK_SIZE
    # Splitting row selection from the per-query gather keeps both operations
    # on the vector cores. Joint advanced indexing falls back to AI CPU on arch22.
    logical_page = (safe_blocks // _BLOCKS_PER_INDEX_PAGE).long()
    page = block_table.index_select(0, owner).gather(1, logical_page)
    valid = (
        (blocks >= 0)
        & (blocks < block_capacity)
        & (start < visible[:, None])
        & (page >= 0)
        & (page < num_key_pages)
    )
    full = valid & (start + A3_CANDIDATE_BLOCK_SIZE <= visible[:, None])
    offsets = torch.cumsum(full, dim=1, dtype=torch.int32)
    num_full = offsets[:, -1]
    # LI V3 publishes unique block IDs and uses -1 for unused slots. The only
    # partial block is at the causal boundary. Place it after all full pages.
    destinations = torch.where(full, offsets - 1, num_full[:, None])
    destinations = destinations.masked_fill(~valid, width).long()
    physical = page * _BLOCKS_PER_INDEX_PAGE + safe_blocks % _BLOCKS_PER_INDEX_PAGE
    logical_blocks = candidate_blocks.new_zeros((rows, width + 1))
    physical_pages = torch.zeros_like(logical_blocks)
    logical_blocks.scatter_(1, destinations, safe_blocks)
    physical_pages.scatter_(1, destinations, physical)
    # Only the boundary block can be partial, and it may be absent.
    has_tail = (valid & ~full).any(dim=1)
    tail = (visible % A3_CANDIDATE_BLOCK_SIZE).masked_fill(~has_tail, 0)
    used_key_rows = num_full * _PAGED_BLOCK_SIZE + tail * _KEY_COPIES
    return A3CandidatePagePlan(
        num_key_pages,
        logical_blocks[:, :width].contiguous(),
        physical_pages[:, :width].contiguous(),
        one_query_offsets,
        used_key_rows,
        # Give a fully masked row a legal dummy page to read. It is removed
        # from the result by used_key_rows.
        used_key_rows.clamp_min(1),
        owner,
        visible,
    )


def _first_copy_mask(selected: torch.Tensor, capacity: int) -> torch.Tensor:
    """Keep the better-ranked copy of each key in score-sorted LI V2 output."""
    rows, count = selected.shape
    rank = torch.arange(count, device=selected.device, dtype=torch.int32).expand_as(
        selected
    )
    # Copies occupy adjacent even/odd key IDs, but may be far apart in rank
    # order. A missing twin ranks after every real result, including the last.
    # Reserve a pair for the invalid ID (capacity) so its XOR is also in range.
    rank_by_id = selected.new_full((rows, capacity + _KEY_COPIES), count)
    ids = selected.long()
    rank_by_id.scatter_(1, ids, rank)
    twin_rank = rank_by_id.gather(1, ids ^ 1)
    return (selected != capacity) & (rank < twin_rank)


def _as_paged_keys(k: torch.Tensor) -> torch.Tensor:
    """Expand the singleton KV head to place each key next to its copy."""
    return (
        k.expand(-1, -1, _KEY_COPIES, -1)
        .contiguous()
        .view(-1, _PAGED_BLOCK_SIZE, 1, k.shape[-1])
    )


def score_a3_candidate_pages(
    indexer: Callable,
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    plan: A3CandidatePagePlan,
    topk: int,
    *,
    return_scores: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Score the compacted pages and map Top-K back to logical token IDs."""
    # Let the packed K buffer go before allocating the rank table.
    selected, scores = indexer(
        q,
        _as_paged_keys(k),
        weights,
        _KEY_COPIES * topk,
        cu_seqlens_q=plan.query_offsets,
        seqused_k=plan.launch_key_rows,
        block_table=plan.physical_pages,
        layout_q="TND",
        layout_k="PA_BBND",
        return_value=1,
    )
    selected = selected.squeeze(1)
    valid = (selected >= 0) & (selected < plan.used_key_rows[:, None])
    # LI V2 does not guarantee output slot ordering. Sort scores before taking
    # the first K distinct keys. Ties can select a different valid Top-K set.
    scores, order = (
        scores.squeeze(1).masked_fill(~valid, -torch.inf).sort(dim=1, descending=True)
    )
    # Sort the invalid sentinel along with the IDs. Gathering the boolean
    # mask separately would dispatch to AI CPU on arch22.
    rows, width = plan.logical_blocks.shape
    capacity = width * _PAGED_BLOCK_SIZE
    selected = selected.masked_fill(~valid, capacity).gather(1, order)
    keep = _first_copy_mask(selected, capacity)
    destinations = torch.cumsum(keep, dim=1, dtype=torch.int32) - 1
    destinations = destinations.masked_fill(~keep | (destinations >= topk), topk).long()
    token = selected.masked_fill(~keep, 0) // _KEY_COPIES
    block = plan.logical_blocks.gather(1, (token // A3_CANDIDATE_BLOCK_SIZE).long())
    logical = block * A3_CANDIDATE_BLOCK_SIZE + token % A3_CANDIDATE_BLOCK_SIZE
    # All rejected slots scatter into the last column, which is discarded.
    result = selected.new_full((rows, topk + 1), -1)
    result.scatter_(1, destinations, logical)
    # Only eager extend needs scores to decide which rows to retry.
    if not return_scores:
        return result[:, :topk].contiguous(), None
    distinct_scores = scores.new_full((rows, topk + 1), -torch.inf)
    distinct_scores.scatter_(1, destinations, scores)
    return result[:, :topk], distinct_scores[:, :topk]


def score_a3_short_extend(
    paged_indexer: Callable,
    sparse_indexer: Callable,
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    candidate_blocks: torch.Tensor,
    plan: A3CandidatePagePlan,
    topk: int,
    sparse_kwargs: dict,
) -> torch.Tensor:
    """Rescore an eager short tail, using sparse rescoring for ambiguous rows."""
    # The extra distinct key exposes ties across the inclusion boundary.
    tokens, scores = score_a3_candidate_pages(
        paged_indexer, q, k, weights, plan, topk + 1, return_scores=True
    )
    ambiguous = (
        (tokens[:, -1] < 0)
        | (~scores.isfinite().all(dim=1))
        | (scores[:, :-1] <= scores[:, 1:]).any(dim=1)
    )
    # Dynamic row compaction can synchronize. The caller gates this to eager
    # extend, and only the ambiguous rows are gathered for a small fallback.
    rows = ambiguous.nonzero().flatten()
    count = rows.numel()
    if count > q.shape[0] // 4:
        # Above 25%, avoid gathering inputs for a separate native call.
        indices, _ = sparse_indexer(
            q, k, weights, topk, candidate_blocks, **sparse_kwargs
        )
        return indices.view(q.shape[0], topk)
    result = tokens[:, :topk].contiguous()
    if not count:
        return result

    owners = plan.request_ids.index_select(0, rows)
    # Each compacted query is a one-row request. Use its own visible KV
    # length so right-aligned masking still excludes future tokens.
    retry_kwargs = dict(
        sparse_kwargs,
        cu_seqlens_q=plan.query_offsets[: count + 1],
        seqused_k=plan.visible_kv_lengths.index_select(0, rows),
        block_table=sparse_kwargs["block_table"].index_select(0, owners),
    )
    indices, _ = sparse_indexer(
        q.index_select(0, rows),
        k,
        weights.index_select(0, rows),
        topk,
        candidate_blocks.index_select(0, rows),
        **retry_kwargs,
    )
    result.index_copy_(0, rows, indices.view(count, topk))
    return result
