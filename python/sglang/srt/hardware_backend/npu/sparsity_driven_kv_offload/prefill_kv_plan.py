"""Sparse-KV prefill mappings."""

from __future__ import annotations

import msgspec
import torch

from sglang.srt.utils.common import ceil_div


def prepare_prefill_gather_rows(
    req_ids_cpu: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Resolve compact gather shape without synchronizing a device stream.

    NPU Boolean indexing needs a device-to-host shape read. During overlap
    scheduling that read can wait on collectives whose next inputs have not
    been submitted yet. ForwardBatch already carries these values on CPU.
    """
    keep = torch.nonzero((seq_lens_cpu > 0) & (req_ids_cpu >= 0)).flatten()
    lengths = seq_lens_cpu[keep]
    return keep, int(lengths.sum())


class FusedPrefillPlan(msgspec.Struct):
    """Forward-local physical mapping and borrowed same-stream workspace."""

    total_tokens: int
    source: torch.Tensor
    destination: torch.Tensor
    valid: torch.Tensor
    current_mapping: object = None


def make_fused_prefill_plan(batch, manager, *, prepared=None, current_valid=None):
    from sgl_kernel_npu.sparsity_driven_kv_offload.row_metadata import prefill_plan

    _, total = (
        prepare_prefill_gather_rows(
            batch.req_pool_indices_cpu,
            batch.seq_lens_cpu,
        )
        if prepared is None
        else prepared
    )
    current_metadata = None
    max_current_width = 0
    if current_valid is not None:
        current_metadata, max_current_width = _pack_current_row_metadata(
            batch, current_valid
        )
    source, destination, valid, current_mapping = prefill_plan(
        batch.req_pool_indices,
        batch.seq_lens,
        manager.req_to_token_pool.req_to_token,
        total,
        int(batch.seq_lens_cpu.max()) if total else 0,
        manager.actual_request_rows,
        manager.logical_max_context_len,
        current_valid=(
            current_valid.reshape(-1) if current_metadata is not None else None
        ),
        current_metadata=current_metadata,
        max_current_width=max_current_width,
    )
    return FusedPrefillPlan(total, source, destination, valid, current_mapping)


def _pack_current_row_metadata(batch, current_valid):
    """Build native fused-plan metadata for compact or padded current rows."""
    n = batch.req_pool_indices_cpu.numel()
    counts = batch.extend_seq_lens_cpu
    prefixes = batch.extend_prefix_lens_cpu
    rows = current_valid.numel()
    if not rows:
        return None, 0
    if sum(counts) == rows:
        slots = counts
    else:
        slots = [rows // n] * n
    starts, offset = [], 0
    for width in slots:
        starts.append(offset)
        offset += width
    metadata = torch.tensor(
        starts + prefixes + counts + slots,
        device=batch.req_pool_indices.device,
        dtype=torch.long,
    )
    return metadata, max(slots, default=0)


class FP8PrefillPlan(msgspec.Struct, frozen=True):
    """Host row mapping and packed device page table for quantized SFA."""

    total_pages: int
    source: torch.Tensor
    destination: torch.Tensor
    valid: torch.Tensor
    block_table: torch.Tensor


def make_fp8_prefill_plan(batch, host_block_table, page_size) -> FP8PrefillPlan:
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
    return FP8PrefillPlan(
        total_pages,
        source.flatten(),
        destinations,
        valid.flatten(),
        table.to(torch.int32),
    )
