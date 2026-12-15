import torch


def plan_index_k_prefill_gather(
    local_block_table: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    page_size: int,
    dcp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the read list and request page table for the transient Index-K."""
    span = page_size * dcp_size
    cycles = (seq_lens_cpu + span - 1) // span
    cycle_ids = torch.arange(local_block_table.shape[1], device=seq_lens_cpu.device)
    device = local_block_table.device
    req_rows, req_cycles = (cycle_ids < cycles[:, None]).nonzero().to(device).unbind(1)
    pages = local_block_table[req_rows, req_cycles]

    first = cycles.cumsum(0) - cycles
    logical_pages = torch.arange(
        local_block_table.shape[1] * dcp_size, device=seq_lens_cpu.device
    )
    block_table = first[:, None] * dcp_size + logical_pages
    block_table.masked_fill_(logical_pages * page_size >= seq_lens_cpu[:, None], 0)
    return pages, block_table.to(device=device, dtype=torch.int32)


def gather_index_k_prefill(key, pages, group):
    # (page, token, 1, dim) -> (page, token, rank, dim). Flatten token
    # and rank in that order to restore the request's original token order.
    return group.all_gather(key.index_select(0, pages), dim=2).reshape(
        -1, *key.shape[1:]
    )


def score_sharded_index_k(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    group,
) -> torch.Tensor:
    if query.shape[0] == 0 or block_table.shape[1] == 0:
        return query.new_full((query.shape[0], topk), -1, dtype=torch.int32)

    from sgl_kernel_npu.operators.indexer import lightning_indexer_v2

    # Decode and Verify both supply one KV frontier per query. Treat each
    # query as a separate request so a page boundary cannot change causality.
    indices, scores = lightning_indexer_v2(
        query.contiguous(),
        key,
        weights.reshape(query.shape[:-1]).float().contiguous(),
        topk,
        cu_seqlens_q=torch.arange(
            query.shape[0] + 1, dtype=torch.int32, device=query.device
        ),
        seqused_k=seq_lens,
        block_table=block_table.contiguous(),
        layout_q="TND",
        layout_k="PA_BBND",
        return_value=1,
    )
    indices, scores = indices.squeeze(1), scores.squeeze(1)
    valid = (indices >= 0) & (indices < seq_lens[:, None])
    global_indices = (indices * group.world_size + group.rank_in_group).masked_fill_(
        ~valid, -1
    )
    # One HCCL gather preserves the FP32 score bits and int32 positions.
    scores = scores.masked_fill(~valid, -torch.inf)
    candidates = group.all_gather(
        torch.stack((scores.view(torch.int32), global_indices), dim=1), dim=-1
    )
    best = candidates[:, 0].view(torch.float32).topk(topk, dim=-1).indices
    return candidates[:, 1].gather(-1, best)
