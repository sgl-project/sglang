"""FP8 KV prefill attention for colocated and mixed serving."""

from __future__ import annotations

from typing import NamedTuple

import torch

from sglang.srt.hardware_backend.npu.kv_capability import DSA_KV_QUANT_BLOCK_SIZE
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fp8_kv_manager import (
    copy_fp8_kv_rows,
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


def _build_fp8_prefill_plan(batch, host_block_table, page_size) -> _FP8PrefillPlan:
    batch_size = batch.batch_size
    lengths = batch.seq_lens[:batch_size]
    lengths_cpu = batch.seq_lens_cpu[:batch_size].tolist()
    page_counts = [ceil_div(length, page_size) for length in lengths_cpu]
    total_pages = sum(page_counts)
    device = host_block_table.device
    counts = torch.tensor(page_counts, dtype=torch.int64, device=device)
    starts = counts.cumsum(0) - counts

    # Each packed page maps to one request and one logical page in its host table.
    request_rows = torch.repeat_interleave(
        torch.arange(batch_size, device=device), counts, output_size=total_pages
    )
    logical_pages = torch.arange(total_pages, device=device) - starts[request_rows]
    host_pages = host_block_table[request_rows, logical_pages].long()
    offsets = torch.arange(page_size, device=device)
    source = host_pages[:, None] * page_size + offsets
    remaining = lengths[request_rows] - logical_pages * page_size
    valid = offsets < remaining[:, None]
    destinations = torch.arange(
        total_pages * page_size, dtype=torch.int64, device=device
    )

    # Quantized SFA addresses the compact device buffer by its own page numbers.
    pages = torch.arange(max(1, max(page_counts, default=0)), device=device)
    table = torch.where(pages[None, :] < counts[:, None], starts[:, None] + pages, 0)
    return _FP8PrefillPlan(
        total_pages,
        source.flatten(),
        destinations,
        valid.flatten(),
        table.to(torch.int32),
    )


def _gather_fp8_prefill_kv(backend, batch, layer, device):
    manager = backend.sparse_kv_manager
    metadata = backend.forward_metadata
    reuse_plan = not backend.graph_mode and batch.forward_mode == ForwardMode.EXTEND
    plan = metadata.sparse_kv_fused_prefill_plan if reuse_plan else None
    new_plan = plan is None
    if new_plan:
        plan = _build_fp8_prefill_plan(batch, metadata.block_tables, manager.page_size)
        if reuse_plan:
            metadata.sparse_kv_fused_prefill_plan = plan

    host_kv = manager.host_kv_buffer[layer.layer_id - manager.start_layer]
    workspace = manager.prefill_packed if reuse_plan else None
    if workspace is not None and 0 < plan.total_pages <= workspace.shape[0]:
        packed = workspace[: plan.total_pages]
        # All layers overwrite the same valid rows. Clear page padding once per forward.
        if new_plan:
            packed.zero_()
    else:
        row_bytes = manager.budget.kv_bytes_per_token
        packed = host_kv.new_zeros(
            (max(1, plan.total_pages), manager.page_size, 1, row_bytes),
            device=device,
        )
    if plan.total_pages:
        copy_fp8_kv_rows(
            host_kv,
            packed,
            plan.source,
            plan.destination,
            plan.valid,
        )
    return packed, plan.block_table


def forward_fp8_prefill_attention(backend, q, q_rope, layer, batch, topk_indices):
    manager = backend.sparse_kv_manager
    metadata = backend.forward_metadata
    packed, block_table = _gather_fp8_prefill_kv(backend, batch, layer, q.device)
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
    return backend._forward_fp8_sparse(
        q.reshape(-1, heads, backend.kv_lora_rank),
        q_rope.reshape(-1, heads, backend.qk_rope_head_dim),
        packed.view(torch.float8_e4m3fn),
        topk_indices.reshape(-1, 1, manager.sparse_topk),
        layer,
        ends,
        visible_lengths,
        block_table=block_table,
        tile_size=DSA_KV_QUANT_BLOCK_SIZE,
    )
