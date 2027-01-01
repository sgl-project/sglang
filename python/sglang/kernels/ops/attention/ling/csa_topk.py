"""Exact block selection and page-table expansion for compressed Ling attention."""

import torch

from sglang.kernels.ops.attention.dsv4.topk import topk_transform_kpool_ragged_v2


def select_blocks_into(
    logits: torch.Tensor,
    counts: torch.Tensor,
    visible: torch.Tensor,
    out: torch.Tensor,
    ratio: int,
    table: torch.Tensor,
    rows: torch.Tensor | None = None,
) -> None:
    """Rank complete blocks by FP32 key then smaller ID, emit in logical ID order.

    Counts are the number of complete blocks (visible // ratio).
    Each output row holds K * ratio tokens plus room for a partial block.
    The table maps 64-token logical pages to physical pages. Prefill may
    share a table row across queries. Unused output slots receive -1.
    """
    # The vectorized scan requires each row to start on a float4 boundary.
    if logits.data_ptr() % 16 or logits.stride(1) != 1 or logits.stride(0) % 4:
        aligned = logits.new_empty((len(logits), max(4, (logits.size(1) + 3) & -4)))
        aligned[:, : logits.size(1)] = logits
        logits = aligned
    topk_transform_kpool_ragged_v2(
        logits,
        counts.contiguous(),
        out,
        ratio,
        token_seq_lens=visible.contiguous(),
        page_table=table,
        page_table_row_index=rows.contiguous() if rows is not None else None,
        page_size=64,
        deterministic=True,
        sort_pools=True,
    )
