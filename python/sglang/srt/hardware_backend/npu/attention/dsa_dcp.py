"""NPU DSA adaptation for token-sharded decode context parallelism."""

from __future__ import annotations

from typing import TYPE_CHECKING

import sgl_kernel_npu  # noqa: F401  Registers torch.ops.npu sparse attention ops.
import torch
import torch.nn.functional as F
from sgl_kernel_npu.operators.attention import sparse_flash_attention

from sglang.srt.hardware_backend.npu.attention.mla_cache import dequantize_dsa_int8_kv

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def _pad_bf16_query_heads(q_nope, q_rope):
    # BF16 SFA accepts 1–64 or 128 heads. Kimi K3.1 can present 96 under DCP.
    num_heads = q_nope.shape[1]
    if 64 < num_heads < 128:
        padding = (0, 0, 0, 128 - num_heads)
        return F.pad(q_nope, padding), F.pad(q_rope, padding)
    return q_nope, q_rope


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute one rank's sparse partial attention and natural-log LSE."""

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
    kwargs = dict(
        sparse_indices=topk_indices,
        scale_value=scaling,
        actual_seq_lengths_kv=local_lens,
        block_table=block_tables,
    )
    if k_nope.dtype == torch.int8:
        return _forward_dcp_int8_sparse_attention(
            q_nope=q_nope,
            q_rope=q_rope,
            packed_kv=k_nope,
            **kwargs,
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
    kwargs["actual_seq_lengths_query"] = actual_seq_lengths_query
    num_heads = q_nope.shape[1]
    if fp8_attention is None:
        q_nope, q_rope = _pad_bf16_query_heads(q_nope, q_rope)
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
    lse = softmax_max.float() + torch.log(softmax_sum.float())
    lse = lse.permute(1, 0, 2).reshape(lse.shape[1], -1)
    if attn_out.shape[1] != num_heads:
        attn_out = attn_out[:, :num_heads].contiguous()
        lse = lse[:, :num_heads].contiguous()
    return attn_out, lse


def _forward_dcp_int8_sparse_attention(
    *,
    q_nope,
    q_rope,
    packed_kv,
    sparse_indices,
    actual_seq_lengths_kv,
    block_table,
    scale_value,
):
    """Gather local INT8 top-k records, dequantize, then run BF16 attention."""
    count = q_nope.shape[0]
    if sparse_indices.numel() == 0:
        return torch.zeros_like(q_nope), torch.full(
            q_nope.shape[:2], -float("inf"), device=q_nope.device, dtype=torch.float32
        )
    # Decode and target verify have one rank-local metadata row per query.
    assert block_table.shape[0] == actual_seq_lengths_kv.shape[0] == count, (
        "INT8 DSA+DCP requires one KV metadata row per query"
    )
    indices = sparse_indices.reshape(count, -1).long()
    valid = (indices >= 0) & (indices < actual_seq_lengths_kv[:, None])
    safe_indices = torch.where(valid, indices, 0)
    page_size = packed_kv.shape[1]
    pages = block_table.long().gather(1, safe_indices // page_size)
    rows = torch.where(valid, pages * page_size + safe_indices % page_size, 0)
    selected = packed_kv.view(-1, packed_kv.shape[-1]).index_select(0, rows.flatten())
    key, rope = dequantize_dsa_int8_kv(
        selected, q_nope.shape[-1], q_rope.shape[-1], dtype=q_nope.dtype
    )
    if q_rope.shape[-1] == 0:
        q_rope = torch.zeros_like(q_nope[..., :64])
        rope = torch.zeros_like(key[..., :64])

    width = indices.shape[1]
    positions = torch.arange(width, device=indices.device, dtype=torch.int32)
    # DCP masking leaves holes; the sparse kernel stops at the first -1.
    selected_indices = torch.where(valid, positions, width).sort(dim=-1).values
    selected_indices = selected_indices.masked_fill(selected_indices == width, -1)
    empty = ~valid.any(dim=-1)
    # Keep shapes static, including empty ranks, without a device-to-host check.
    selected_indices[:, 0] = torch.where(empty, 0, selected_indices[:, 0])
    endpoints = torch.arange(1, count + 1, device=q_nope.device, dtype=torch.int32)
    num_heads = q_nope.shape[1]
    q_nope, q_rope = _pad_bf16_query_heads(q_nope, q_rope)
    out, maxima, sums = sparse_flash_attention(
        query=q_nope.contiguous(),
        key=key,
        value=key,
        query_rope=q_rope.contiguous(),
        key_rope=rope,
        sparse_indices=selected_indices.unsqueeze(1),
        scale_value=scale_value,
        actual_seq_lengths_query=endpoints,
        actual_seq_lengths_kv=endpoints * width,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="TND",
        sparse_mode=0,
        attention_mode=2,
        return_softmax_lse=True,
    )
    lse = (maxima.float() + sums.float().log()).permute(1, 0, 2).reshape(count, -1)
    if out.shape[1] != num_heads:
        out = out[:, :num_heads]
        lse = lse[:, :num_heads]
    return out.masked_fill(empty[:, None, None], 0), lse.masked_fill(
        empty[:, None], -float("inf")
    )
