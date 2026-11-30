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
    query_offsets: torch.Tensor,
    final_kv_lengths: torch.Tensor,
    block_table: torch.Tensor,
    num_key_pages: int,
) -> A3CandidatePagePlan:
    """Compact each query's candidates into virtual pages in duplicated key units."""
    rows, _, width = candidate_blocks.shape
    one_query_offsets = torch.arange(
        rows + 1, dtype=torch.int32, device=candidate_blocks.device
    )
    query_rows = one_query_offsets[:-1]
    request = (query_rows[:, None] >= query_offsets[None, 1:]).sum(dim=1)
    owner = request.clamp(max=final_kv_lengths.numel() - 1)
    # Right-aligned causality uses the individual query's visible prefix.
    visible = final_kv_lengths[owner] - query_offsets[owner + 1] + query_rows + 1
    visible = visible.masked_fill(request >= final_kv_lengths.numel(), 0).clamp_min(0)

    blocks = candidate_blocks.squeeze(1)
    block_capacity = block_table.shape[1] * _BLOCKS_PER_INDEX_PAGE
    safe_blocks = blocks.clamp(0, block_capacity - 1)
    start = safe_blocks * A3_CANDIDATE_BLOCK_SIZE
    # Read only the required page-table entries. Several query rows can belong
    # to one request, so copying the whole table row for each query is wasteful.
    logical_page = (safe_blocks // _BLOCKS_PER_INDEX_PAGE).long()
    page = block_table[owner[:, None], logical_page]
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
    physical_pages.scatter_(1, destinations, physical.masked_fill(~valid, 0))
    partial_rows = (
        (visible[:, None] - start).masked_fill(~(valid & ~full), 0).amax(dim=1)
    )
    used_key_rows = num_full * _PAGED_BLOCK_SIZE + partial_rows * _KEY_COPIES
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


def score_a3_candidate_pages(
    indexer: Callable,
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    plan: A3CandidatePagePlan,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score the compacted pages and return logical tokens with their scores."""
    virtual_keys = k.view(-1, A3_CANDIDATE_BLOCK_SIZE, *k.shape[2:]).repeat_interleave(
        _KEY_COPIES, dim=1
    )
    selected, scores = indexer(
        q,
        virtual_keys,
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
    # LI V2 does not guarantee output slot ordering. Sort before deduplication.
    scores = scores.squeeze(1).masked_fill(~valid, -torch.inf)
    order = scores.argsort(dim=1, descending=True)
    selected = selected.gather(1, order)
    valid = valid.gather(1, order)
    scores = scores.gather(1, order)

    rows, width = plan.logical_blocks.shape
    capacity = width * _PAGED_BLOCK_SIZE
    safe = selected.masked_fill(~valid, capacity).long()
    slot = torch.arange(
        1, selected.shape[1] + 1, device=q.device, dtype=torch.int32
    ).expand_as(selected)
    ranks = selected.new_zeros((rows, capacity + 1))
    ranks.scatter_(1, safe, slot.masked_fill(~valid, 0))
    # Adjacent even/odd positions correspond to the same key, even when ties
    # put their copies far apart in the selected slots.
    twin_rank = ranks.gather(1, (safe ^ 1).clamp_max(capacity))
    keep = valid & ((twin_rank == 0) | (slot < twin_rank))
    destinations = torch.cumsum(keep, dim=1, dtype=torch.int32) - 1
    destinations = destinations.masked_fill(~keep | (destinations >= topk), topk).long()
    token = selected.masked_fill(~valid, 0) // _KEY_COPIES
    block = plan.logical_blocks.gather(1, (token // A3_CANDIDATE_BLOCK_SIZE).long())
    logical = block * A3_CANDIDATE_BLOCK_SIZE + token % A3_CANDIDATE_BLOCK_SIZE
    # All rejected slots scatter into the last column, which is discarded.
    result = selected.new_full((rows, topk + 1), -1)
    result.scatter_(1, destinations, logical)
    result_scores = scores.new_full((rows, topk + 1), -torch.inf)
    result_scores.scatter_(1, destinations, scores)
    return result[:, :topk].contiguous(), result_scores[:, :topk].contiguous()


def score_a3_hot_extend(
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
        paged_indexer, q, k, weights, plan, topk + 1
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
    if count * 4 > q.shape[0]:
        # A single native call avoids compacting a large fraction of the batch.
        indices, _ = sparse_indexer(
            q, k, weights, topk, candidate_blocks, **sparse_kwargs
        )
        return indices.view(q.shape[0], topk)
    result = tokens[:, :topk].contiguous()
    if count:
        owners = plan.request_ids.index_select(0, rows)
        # Each compacted query is a one-row request. Use its own visible KV
        # length so right-aligned masking still excludes future tokens.
        indices, _ = sparse_indexer(
            q.index_select(0, rows),
            k,
            weights.index_select(0, rows),
            topk,
            candidate_blocks.index_select(0, rows),
            **{
                **sparse_kwargs,
                "cu_seqlens_q": torch.arange(
                    count + 1, device=q.device, dtype=torch.int32
                ),
                "seqused_k": plan.visible_kv_lengths.index_select(0, rows),
                "block_table": sparse_kwargs["block_table"].index_select(0, owners),
            },
        )
        result.index_copy_(0, rows, indices.view(count, topk))
    return result
