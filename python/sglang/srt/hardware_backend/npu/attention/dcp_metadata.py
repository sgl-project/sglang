"""FIA metadata for Ascend decode context parallelism."""

from __future__ import annotations

import torch

from sglang.srt.layers.dcp.layout import get_dcp_chain_spec_lens, get_dcp_lens


def build_dcp_kv_lens_and_block_tables(
    kv_lens_cpu: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    *,
    page_size: int,
    dcp_size: int,
    dcp_rank: int,
    num_draft_tokens: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build rank-local paged KV metadata for Ascend DCP."""
    if num_draft_tokens is None:
        local_kv_lens = get_dcp_lens(
            kv_lens_cpu, dcp_size, dcp_rank, interleave_size=page_size
        ).int()
    else:
        local_kv_lens = get_dcp_chain_spec_lens(
            kv_lens_cpu, num_draft_tokens, dcp_size, dcp_rank, interleave_size=page_size
        )
    page_stride = page_size * dcp_size
    max_len = int(kv_lens_cpu.max().item()) if kv_lens_cpu.numel() else 0
    block_tables = (
        req_to_token[req_pool_indices, :max_len:page_stride] // page_stride
    ).to(torch.int32)
    if num_draft_tokens is not None:
        block_tables = block_tables.repeat_interleave(num_draft_tokens, dim=0)
    return local_kv_lens, block_tables


def build_gqa_dcp_extend_layout(
    lengths: list[int], page_size: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Map request-ordered KV rows into an ephemeral paged prefill buffer."""
    page_counts = [(length + page_size - 1) // page_size for length in lengths]
    table = torch.zeros((len(page_counts), max(page_counts)), dtype=torch.int32)
    offset = 0
    rows = []
    for request, (length, count) in enumerate(zip(lengths, page_counts)):
        table[request, :count] = torch.arange(offset, offset + count)
        rows.append(torch.arange(offset * page_size, offset * page_size + length))
        offset += count
    return table, torch.cat(rows), offset * page_size


def build_mla_dcp_mtp_mask(
    local_query_lens: torch.Tensor,
    query_len: int,
    mask_width: int,
) -> torch.Tensor:
    """Adapt common per-query DCP frontiers to FIA's fixed verify mask."""
    local_lens = local_query_lens.view(-1, query_len, 1)
    k_idx = torch.arange(mask_width, device=local_lens.device)
    return (k_idx >= local_lens).contiguous()
