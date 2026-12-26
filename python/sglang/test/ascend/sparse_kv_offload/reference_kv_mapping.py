"""Independent row/mapping references for fused sparse KV device tests."""

from __future__ import annotations

import torch


def copy_rows_reference(
    sources,
    destinations,
    source_rows: torch.Tensor,
    destination_rows: torch.Tensor,
    valid: torch.Tensor,
):
    """Reference implementation for the byte-addressed ``copy_rows_metadata`` op."""
    safe_s = torch.where(valid, source_rows, 0).long()
    safe_d = torch.where(valid, destination_rows, 0).long()
    src, dst, lengths = [], [], []
    for source, destination in zip(sources, destinations):
        width = source.shape[-1] * source.element_size()
        src.append(safe_s * width + source.data_ptr())
        dst.append(safe_d * width + destination.data_ptr())
        lengths.append(valid.int() * width)
    return (
        torch.cat(src),
        torch.cat(dst),
        torch.cat(lengths),
        torch.full(
            (1,),
            len(sources) * valid.numel(),
            device=valid.device,
            dtype=torch.int32,
        ),
    )


def mapping_device_reference(
    plan,
    valid: torch.Tensor,
    dst: torch.Tensor,
    eligible: torch.Tensor,
):
    """Reference ``current_mapping`` tuple for a prefill gather plan."""
    device = plan.source.device
    mask = eligible & valid
    occupied = torch.zeros(plan.total_tokens, device=device, dtype=torch.int32)
    occupied.scatter_add_(0, dst, mask.int())
    return (
        torch.arange(valid.numel(), device=device),
        torch.where(mask, dst, 0),
        mask,
        occupied == 0,
    )


def prefill_host_plan_reference(
    req_ids,
    seq_lens,
    req_to_token: torch.Tensor,
):
    """Reference ``(source, destination, valid)`` for the host prefill plan."""
    selected = [
        (int(req), int(length))
        for req, length in zip(req_ids, seq_lens)
        if int(req) >= 0 and int(length) > 0
    ]
    total = sum(length for _, length in selected)
    if selected:
        source = torch.cat([req_to_token[req, :length] for req, length in selected]).to(
            torch.long
        )
    else:
        source = torch.empty(0, dtype=torch.long)
    return (
        source,
        torch.arange(total, dtype=torch.long),
        torch.ones(total, dtype=torch.bool),
    )
