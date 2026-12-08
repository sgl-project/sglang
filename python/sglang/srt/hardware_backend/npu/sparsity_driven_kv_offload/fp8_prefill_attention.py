"""FP8 KV prefill attention for colocated and mixed serving."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch_npu

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fp8_kv_manager import (
    _copy_fp8_kv_rows,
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
    page_counts = [(length + page - 1) // page for length in lengths_cpu]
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
        _copy_fp8_kv_rows(
            manager.host_kv_buffer[layer.layer_id - manager.start_layer],
            packed,
            plan.source,
            plan.destination,
            plan.valid,
        )
    heads = layer.tp_q_head_num
    query = torch.cat(
        (q.reshape(-1, heads, 512), q_rope.reshape(-1, heads, 64)), dim=-1
    )
    padded_heads = manager.budget.copy_sfa_query_heads
    if heads < padded_heads:
        query = torch.nn.functional.pad(query, (0, 0, 0, padded_heads - heads))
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
    cache = packed.view(torch.float8_e4m3fn)
    result = torch_npu.npu_kv_quant_sparse_flash_attention(
        query=query.contiguous(),
        key=cache,
        value=cache,
        sparse_indices=topk_indices.reshape(-1, 1, manager.sparse_topk),
        scale_value=layer.scaling,
        key_quant_mode=2,
        value_quant_mode=2,
        key_dequant_scale=None,
        value_dequant_scale=None,
        actual_seq_lengths_query=ends.to(device=q.device, dtype=torch.int32),
        actual_seq_lengths_kv=visible_lengths,
        block_table=plan.block_table,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=64,
    )
    out = result[0] if isinstance(result, tuple) else result
    return out[:, :heads].contiguous()
