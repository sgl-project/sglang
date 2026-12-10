"""FP8 KV prefill attention for colocated and mixed serving."""

from __future__ import annotations

from typing import NamedTuple

import torch

from sglang.srt.hardware_backend.npu.kv_capability import DSA_KV_QUANT_BLOCK_SIZE
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fp8_kv_manager import (
    copy_fp8_kv_rows,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_budget import (
    FP8_KV_ROW_BYTES,
)
from sglang.srt.layers.attention.dsa.dsa_token_shard import (
    dsa_token_shard_cumulative_query_lens,
    dsa_token_shard_key_lens,
    get_dsa_token_shard_plan,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils.common import ceil_div


class _FP8PrefillPlan(NamedTuple):
    total_pages: int
    source: torch.Tensor
    destination: torch.Tensor
    valid: torch.Tensor
    block_table: torch.Tensor


def _build_fp8_prefill_plan(manager, batch) -> _FP8PrefillPlan:
    page = manager.page_size
    batch_size = batch.batch_size
    requests = batch.req_pool_indices[:batch_size].long()
    lengths = batch.seq_lens[:batch_size]
    lengths_cpu = batch.seq_lens_cpu[:batch_size].tolist()
    page_counts = [ceil_div(length, page) for length in lengths_cpu]
    total_pages = sum(page_counts)
    device = requests.device
    counts = torch.tensor(page_counts, dtype=torch.int64, device=device)
    starts = counts.cumsum(0) - counts
    row_sizes = counts * page
    destinations = torch.arange(total_pages * page, dtype=torch.int64, device=device)
    offsets = torch.repeat_interleave(
        starts * page, row_sizes, output_size=total_pages * page
    )
    positions = destinations - offsets
    rows = torch.repeat_interleave(requests, row_sizes, output_size=total_pages * page)
    limits = torch.repeat_interleave(lengths, row_sizes, output_size=total_pages * page)
    pages = torch.arange(max(1, max(page_counts, default=0)), device=device)
    table = torch.where(pages[None, :] < counts[:, None], starts[:, None] + pages, 0)
    return _FP8PrefillPlan(
        total_pages,
        manager.host_source_indices(rows, positions),
        destinations,
        positions < limits,
        table.to(torch.int32),
    )


def forward_fp8_prefill_attention(backend, q, q_rope, layer, batch, topk_indices):
    manager = backend.sparse_kv_manager
    metadata = backend.forward_metadata
    reuse_plan = not backend.graph_mode and batch.forward_mode == ForwardMode.EXTEND
    plan = metadata.sparse_kv_fused_prefill_plan if reuse_plan else None
    if plan is None:
        plan = _build_fp8_prefill_plan(manager, batch)
        if reuse_plan:
            metadata.sparse_kv_fused_prefill_plan = plan

    packed = torch.zeros(
        (max(1, plan.total_pages), manager.page_size, 1, FP8_KV_ROW_BYTES),
        dtype=torch.int8,
        device=q.device,
    )
    if plan.total_pages:
        copy_fp8_kv_rows(
            manager.host_kv_buffer[layer.layer_id - manager.start_layer],
            packed,
            plan.source,
            plan.destination,
            plan.valid,
        )
    shard = get_dsa_token_shard_plan(batch)
    if shard is not None:
        # KV publication is batch-wide, but attention sees this rank's queries.
        ends = dsa_token_shard_cumulative_query_lens(batch, shard, q.device)
        visible_lengths = dsa_token_shard_key_lens(batch, shard, q.device)
    else:
        batch_size = batch.batch_size
        ends = metadata.actual_seq_lengths_q
        if ends is None:
            ends = batch.extend_seq_lens[:batch_size].cumsum(0)
        else:
            ends = ends[:batch_size]
        visible_lengths = batch.seq_lens[:batch_size].to(torch.int32)
    heads = layer.tp_q_head_num
    q = q.reshape(-1, heads, backend.kv_lora_rank)
    q_rope = q_rope.reshape(-1, heads, backend.qk_rope_head_dim)
    # Quantized SFA accepts powers of two through 128, plus 48 heads.
    kernel_heads = heads if heads == 48 else 1 << (heads - 1).bit_length()
    if heads != kernel_heads:
        padding = (0, 0, 0, kernel_heads - heads)
        q = torch.nn.functional.pad(q, padding)
        q_rope = torch.nn.functional.pad(q_rope, padding)
    output = backend._forward_fp8_sparse(
        q,
        q_rope,
        packed.view(torch.float8_e4m3fn),
        topk_indices.reshape(-1, 1, manager.sparse_topk),
        layer,
        ends,
        visible_lengths,
        block_table=plan.block_table,
        tile_size=DSA_KV_QUANT_BLOCK_SIZE,
    )
    return output[:, :heads].contiguous() if heads != kernel_heads else output
