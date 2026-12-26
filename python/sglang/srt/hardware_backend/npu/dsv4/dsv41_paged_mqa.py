# SPDX-License-Identifier: Apache-2.0
# Adapted from randgun/sglang@7984c82f6b, npu/dsv4/dsv41_{dense,c1,c2}_mqa.py
# and dsv41_c1_candidates.py.
"""Paged V4.1 index scoring, imported only by Ascend 950 decode and verify."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from sgl_kernel_npu.operators.indexer import (
    candidate_block_max,
    indexer_topk,
    paged_mqa_logits,
    paged_mqa_logits_metadata,
    paged_sparse_mqa_logits,
    paged_sparse_mqa_logits_metadata,
    prepare_mqa_candidate_blocks,
    prepare_paged_mqa_rows,
    restore_mqa_indices,
)

from sglang.srt.model_executor.forward_context import get_forward_context


class _DensePlan(NamedTuple):
    lengths: torch.Tensor
    owners: torch.Tensor
    pages: torch.Tensor
    schedule: object


@dataclass
class _Candidates:
    blocks: torch.Tensor
    lengths: torch.Tensor
    block_size: int
    source: _DensePlan
    cache: torch.Tensor | None = None
    schedule: object = None


@dataclass
class _BatchPlans:
    scope: object
    final_lens: torch.Tensor
    dense: dict[int, _DensePlan]
    candidates: _Candidates | None = None


def _plans(metadata):
    # Warmup and capture can share the same metadata object, but each has a
    # fresh forward context. Never reuse a warmup allocation during capture.
    scope = get_forward_context()
    plans = getattr(metadata, "dsv41_mqa_plans", None)
    if plans is None or plans.scope is not scope:
        # The compressor's device buffers include the live verify width for
        # ragged batches and are refreshed in place for each graph replay.
        plans = _BatchPlans(scope, metadata.start_pos + metadata.seqused, {})
        metadata.dsv41_mqa_plans = plans
    return plans


def _sparse_topk(plans, q, scales, weights, packed_cache, page_size, k):
    candidates = plans.candidates
    if candidates is None or candidates.blocks.size(0) != weights.size(0):
        raise RuntimeError("C1 sparse scoring requires candidates from this forward")
    blocks, size = candidates.blocks, candidates.block_size
    # DeepGEMM reuses gathered keys through its schedule. A different K
    # source must gather again even when the selected blocks are identical.
    if candidates.cache is not packed_cache:
        dense = candidates.source
        candidates.schedule = paged_sparse_mqa_logits_metadata(
            dense.lengths,
            dense.pages,
            dense.owners,
            page_size,
            blocks,
            size,
        )
        candidates.cache = packed_cache
    logits = paged_sparse_mqa_logits(
        q, scales, weights, packed_cache, candidates.schedule
    )
    indices = indexer_topk(logits, candidates.lengths, k)
    return restore_mqa_indices(indices, blocks, size)


def paged_index_topk(metadata, layer, q, scales, weights, packed_cache, page_size, k):
    """Score index pages and return logical token IDs for sparse attention."""
    rows, heads, _ = q.shape
    if not rows:
        return q.new_empty((0, k), dtype=torch.int32)
    ratio = layer.compress_ratio
    plans = _plans(metadata)
    indexer = layer.indexer
    if indexer.uses_candidates:
        return _sparse_topk(plans, q, scales, weights, packed_cache, page_size, k)

    if ratio not in plans.dense:
        lengths, owners, pages = prepare_paged_mqa_rows(
            plans.final_lens,
            metadata.actual_seq_lengths_q_pa,
            getattr(metadata, f"c{ratio}_index_page_table"),
            rows,
            ratio,
        )
        schedule = paged_mqa_logits_metadata(lengths, pages, owners, heads)
        plans.dense[ratio] = _DensePlan(lengths, owners, pages, schedule)
    plan = plans.dense[ratio]
    logits = paged_mqa_logits(q, scales, weights, packed_cache, plan.schedule)
    lengths = plan.lengths.view(-1)
    indices = indexer_topk(logits, lengths, k)
    if indexer.is_candidate_source:
        size = indexer.candidate_block_size
        limit = indexer.candidate_topk_blocks
        scores, counts = candidate_block_max(logits, lengths, size)
        # indexer_topk emits the valid prefix in logical block order. Keep
        # these same page rows for consumers, without a second sort.
        selected = indexer_topk(scores, counts, limit)
        blocks, compact_lens = prepare_mqa_candidate_blocks(
            selected, counts.clamp_max_(limit), lengths, size
        )
        plans.candidates = _Candidates(blocks, compact_lens, size, plan)
    return indices
