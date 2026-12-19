# SPDX-License-Identifier: Apache-2.0
"""Eager sparse MQA index scoring and slot selection on gfx950."""

import functools

import torch

from sglang.kernels.ops.attention.dsa.transform_index import (
    transform_index_page_table_decode,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.mem_cache.sparse_mqa_kv_pool import INDEX_PAGE


@functools.cache
def _paged_logits():
    try:
        from aiter.ops.triton.attention.pa_mqa_logits import (
            deepgemm_fp8_paged_mqa_logits,
        )
    except ModuleNotFoundError as e:
        if e.name not in (
            "aiter.ops.triton.attention",
            "aiter.ops.triton.attention.pa_mqa_logits",
        ):
            raise
        from aiter.ops.triton.pa_mqa_logits import deepgemm_fp8_paged_mqa_logits
    return deepgemm_fp8_paged_mqa_logits


def topk_slots(
    index_q: torch.Tensor,
    weights: torch.Tensor,
    index_keys: torch.Tensor,
    page_table: torch.Tensor,
    requests: torch.Tensor,
    context_lens: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Map causal top-k positions to physical slots through 64-token pages."""
    num_rows = index_q.shape[0]
    slots = page_table.new_empty((num_rows, topk))
    if not num_rows:
        return slots
    score_width = page_table.shape[1] * INDEX_PAGE
    dense_cols = torch.arange(topk, dtype=torch.int32, device=index_q.device)
    if not score_width:
        return slots.fill_(-1)
    # ponytail: materialize scores for Torch top-k, up to 64 MiB per chunk
    # (plus its mask and copy). Use fused paged top-k if this limits throughput.
    chunk_rows = min(256, max(1, (64 << 20) // (4 * score_width)))
    for start in range(0, num_rows, chunk_rows):
        end = min(start + chunk_rows, num_rows)
        lens = context_lens[start:end]
        pages = page_table[requests[start:end]]
        dense = dense_cols.masked_fill(dense_cols >= lens[:, None], -1)
        if score_width <= topk:
            positions = dense
        else:
            sparse = lens > topk
            score_lens = lens.masked_fill(~sparse, 0)
            scores = torch.empty(
                (end - start, score_width), device=index_q.device, dtype=torch.float32
            )
            # AITER reads each 64-token page as [64 x 128 E4M3 | 64 FP32 scales].
            # No shuffle is applied at write time. The pinned kernel uses wide
            # offsets for logits, but does not write all columns beyond score_lens.
            _paged_logits()(
                index_q[start:end].unsqueeze(1),
                index_keys.view(index_keys.shape[0], INDEX_PAGE, 1, -1),
                weights[start:end],
                scores,
                score_lens,
                pages,
                score_width,
                Preshuffle=False,
                KVBlockSize=INDEX_PAGE,
            )
            selected = DSATopKBackend.TORCH.topk_func(scores, score_lens, topk)
            positions = torch.where(sparse[:, None], selected, dense)
        # Reuse DSA's row-wise gather on page IDs. Add the within-page offset
        # after the gather so the table need not expand to one entry per token.
        logical_pages = positions // INDEX_PAGE
        physical_pages = transform_index_page_table_decode(pages, logical_pages)
        slots[start:end] = torch.where(
            physical_pages >= 0,
            physical_pages * INDEX_PAGE + positions % INDEX_PAGE,
            -1,
        )
    return slots
