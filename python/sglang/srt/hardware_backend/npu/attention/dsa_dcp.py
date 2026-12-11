"""NPU DSA adaptation for token-sharded decode context parallelism."""

from __future__ import annotations

from typing import TYPE_CHECKING

import sgl_kernel_npu  # noqa: F401  Registers torch.ops.npu sparse attention ops.
import torch
from sgl_kernel_npu.operators.attention import sparse_flash_attention

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def _normalize_sparse_stats_view(stat: torch.Tensor) -> torch.Tensor:
    if stat.dtype != torch.float32:
        stat = stat.float()
    # Both sparse_flash_attention and kv_quant_sparse_flash_attention return
    # [kv_heads, T, group] ([1, T, H] for MLA); legacy callers may pass [H, T, 1].
    # Permuting (1, 0, 2) and reshaping to [T, H, 1] matches the non-raw path and
    # stays zero-copy for both [1, T, H] and [H, T, 1].
    return stat.permute(1, 0, 2).reshape(stat.shape[1], -1, 1)


def forward_dcp_sparse_attention(
    *,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    topk_indices: torch.Tensor,
    actual_seq_lengths_query: torch.Tensor,
    forward_metadata,
    forward_batch: ForwardBatch,
    speculative_num_draft_tokens: int | None,
    scaling: float,
    fp8_attention: Callable | None = None,
    return_raw_lse_stats: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Compute one rank's sparse partial attention and LSE (or raw max/sum stats)."""

    is_target_verify = forward_batch.forward_mode.is_target_verify()
    if is_target_verify:
        block_tables = forward_metadata.dcp_spec_block_tables
        local_lens = forward_metadata.dcp_spec_seq_lens
    else:
        block_tables = forward_metadata.dcp_block_tables
        local_lens = forward_metadata.dcp_seq_lens

    assert block_tables is not None, (
        "NPU DSA+DCP sparse attention requires rank-local paged-KV metadata"
    )
    if is_target_verify:
        # DCP verify presents every speculative query as an independent
        # single-query sequence. Its KV frontier and page-table row therefore
        # stay expanded in request-major [bs * draft_token_num] order.
        num_query_rows = q_nope.shape[0]
        assert block_tables.shape[0] == num_query_rows, (
            "NPU DSA+DCP verify block-table rows must match query rows: "
            f"{block_tables.shape[0]} != {num_query_rows}"
        )
        assert local_lens.shape[0] == num_query_rows, (
            "NPU DSA+DCP verify KV-length rows must match query rows: "
            f"{local_lens.shape[0]} != {num_query_rows}"
        )
        actual_seq_lengths_query = torch.arange(
            1,
            num_query_rows + 1,
            device=q_nope.device,
            dtype=torch.int32,
        )
    else:
        actual_seq_lengths_query = actual_seq_lengths_query.to(
            device=q_nope.device, dtype=torch.int32
        )
    kwargs = dict(
        sparse_indices=topk_indices,
        scale_value=scaling,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=local_lens,
        block_table=block_tables,
    )
    if fp8_attention is None:
        attn_out, softmax_max, softmax_sum = sparse_flash_attention(
            query=q_nope,
            key=k_nope,
            value=k_nope,
            query_rope=q_rope,
            key_rope=k_rope,
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="PA_BSND",
            # Global top-k already enforces causal visibility. Local indices no
            # longer carry enough information for the kernel's causal sparse mode.
            sparse_mode=0,
            attention_mode=2,
            return_softmax_lse=True,
            **kwargs,
        )
    else:
        attn_out, softmax_max, softmax_sum = fp8_attention(
            query=q_nope,
            query_rope=q_rope,
            packed_kv=k_nope.view(torch.uint8),
            **kwargs,
        )
    if return_raw_lse_stats:
        return (
            attn_out,
            _normalize_sparse_stats_view(softmax_max),
            _normalize_sparse_stats_view(softmax_sum),
        )
    lse = softmax_max.float() + torch.log(softmax_sum.float())
    return attn_out, lse.permute(1, 0, 2).reshape(lse.shape[1], -1)
