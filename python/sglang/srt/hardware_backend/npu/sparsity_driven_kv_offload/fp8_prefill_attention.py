"""FP8 KV prefill attention for colocated and mixed serving."""

from __future__ import annotations

import torch

from sglang.srt.hardware_backend.npu.kv_capability import DSA_KV_QUANT_BLOCK_SIZE
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.prefill_kv_plan import (
    make_fp8_prefill_plan,
)
from sglang.srt.layers.attention.dsa.dsa_token_shard import (
    dsa_token_shard_cumulative_query_lens,
    dsa_token_shard_key_lens,
    get_dsa_token_shard_plan,
)
from sglang.srt.model_executor.forward_mode import ForwardMode


def forward_fp8_prefill_attention(backend, q, q_rope, layer, batch, topk_indices):
    manager = backend.sparse_kv_manager
    metadata = backend.forward_metadata
    cacheable = not backend.graph_mode and batch.forward_mode == ForwardMode.EXTEND
    plan = metadata.sparse_kv_fused_prefill_plan if cacheable else None
    first_use = plan is None
    if first_use:
        plan = make_fp8_prefill_plan(batch, metadata.block_tables, manager.page_size)
        if cacheable:
            metadata.sparse_kv_fused_prefill_plan = plan

    packed = manager.get_packed_prefill_kv(
        layer.layer_id, plan, cacheable=cacheable, first_use=first_use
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
    return backend._forward_fp8_sparse(
        q.reshape(-1, heads, backend.kv_lora_rank),
        q_rope.reshape(-1, heads, backend.qk_rope_head_dim),
        packed,
        topk_indices.reshape(-1, 1, manager.sparse_topk),
        layer,
        ends,
        visible_lengths,
        block_table=plan.block_table,
        tile_size=DSA_KV_QUANT_BLOCK_SIZE,
    )
