import torch

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.utils.device import async_h2d_tensor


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
    offsets = (cycle_ids < cycles[:, None]).flatten().nonzero().flatten()

    first = cycles.cumsum(0) - cycles
    logical_pages = torch.arange(
        local_block_table.shape[1] * dcp_size, device=seq_lens_cpu.device
    )
    block_table = first[:, None] * dcp_size + logical_pages
    block_table.masked_fill_(logical_pages * page_size >= seq_lens_cpu[:, None], 0)
    # Transfer local read offsets and the temporary page table together.
    plan = async_h2d_tensor(torch.cat((offsets, block_table.flatten())).int(), device)
    offsets, table = plan.split((offsets.numel(), block_table.numel()))
    pages = local_block_table.flatten().index_select(0, offsets)
    return pages, table.view_as(block_table)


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
    options = dict(
        cu_seqlens_q=torch.arange(
            query.shape[0] + 1, dtype=torch.int32, device=query.device
        ),
        seqused_k=seq_lens,
        layout_q="TND",
        layout_k="PA_BBND",
    )
    if is_npu_arch35():
        from sgl_kernel_npu.operators.indexer import lightning_indexer_v2_metadata

        options["metadata"] = lightning_indexer_v2_metadata(
            query.shape[1],
            key.shape[2],
            query.shape[2],
            topk,
            batch_size=query.shape[0],
            **options,
        )
    indices, scores = lightning_indexer_v2(
        query.contiguous(),
        key,
        weights.reshape(query.shape[:-1]).float().contiguous(),
        topk,
        block_table=block_table.contiguous(),
        return_value=1,
        **options,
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
