"""Paged, unquantized DeepSeek-V4 C4 index selection for Ascend 950."""

from __future__ import annotations

import torch

from sglang.srt.hardware_backend.npu.attention.dsv4_bf16 import (
    gather_paged,
    query_rows,
)

# Bound both the gathered keys [Q, K, D] and the per-head logits [Q, H, K].
# At H=64, D=128 each holds at most 32 MiB (BF16 keys / FP32 logits).
_QUERY_TILE = 64
_KEY_TILE = 2048


def bf16_c4_topk(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    page_table: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Return logical C4 indices per TND query, with -1 for unused columns.

    Q and cached K already include RoPE and Hadamard rotation. The caller
    has also applied the head and softmax scales to the projection weights.
    """
    if q.dtype != torch.bfloat16 or k_cache.dtype != torch.bfloat16:
        raise ValueError("DeepSeek-V4 BF16 indexer requires BF16 Q and cached K")
    tokens = q.shape[0]
    capacity = page_table.shape[1] * k_cache.shape[1]
    out = torch.full((tokens, topk), -1, dtype=torch.int32, device=q.device)
    if tokens == 0 or capacity == 0 or kv_lens.numel() == 0:
        return out

    # Page-table columns bound the work without reading lengths on the host.
    masked = torch.finfo(torch.float32).min
    for start in range(0, tokens, _QUERY_TILE):
        end = min(start + _QUERY_TILE, tokens)
        requests, visible = query_rows(cu_q, kv_lens, start, end)
        # A compressed token becomes causal at the last row of its group.
        completed = visible[:, None] // 4
        head_weights = weights[start:end].float().unsqueeze(-1)
        best_scores = best_indices = None
        for offset in range(0, capacity, _KEY_TILE):
            logical = torch.arange(
                offset, min(offset + _KEY_TILE, capacity), device=q.device
            )
            # A single long prefill shares its K tile across all Q rows.
            owners = requests[:1] if kv_lens.numel() == 1 else requests
            keys, valid = gather_paged(
                k_cache, page_table, owners, logical.expand(owners.numel(), -1)
            )
            if kv_lens.numel() == 1:
                keys = keys[0]
            logits = torch.matmul(q[start:end], keys.transpose(-2, -1))
            scores = logits.float().relu_().mul_(head_weights).sum(dim=1)
            scores.masked_fill_(~valid | (logical >= completed), masked)
            indices = logical.to(torch.int32).expand_as(scores)
            # Merge the running winners with this tile before discarding it.
            if best_scores is not None:
                scores = torch.cat((best_scores, scores), dim=1)
                indices = torch.cat((best_indices, indices), dim=1)
            best_scores, order = scores.topk(min(topk, scores.shape[1]), dim=1)
            best_indices = indices.gather(1, order)

        out[start:end, : best_indices.shape[1]] = best_indices.masked_fill(
            best_scores == masked, -1
        )
    return out
