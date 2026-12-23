"""BF16 DeepSeek-V4 attention over Ascend's paged single-latent KV pools.

The A5 mixed-quant MLA operator requires packed KV. Keep the reference path
on device using bounded query tiles, with no FP8/INT8 cache or metadata.
"""

from __future__ import annotations

import torch


def query_rows(
    cu_q: torch.Tensor, kv_lens: torch.Tensor, start: int, end: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map TND query rows to request IDs and causal KV lengths, including Q."""
    rows = torch.arange(start, end, device=cu_q.device)
    # cu_q may have repeated offsets (empty requests) and stop before the
    # last padded row. Use static shapes and keep the mapping on device.
    owners = (rows[:, None] >= cu_q[None, 1:]).sum(dim=1)
    owners = owners.clamp_max(kv_lens.numel() - 1)
    lengths = kv_lens.index_select(0, owners).long()
    stop = cu_q.index_select(0, owners + 1)
    return owners, torch.where(rows < stop, (lengths + rows + 1 - stop).clamp_min(0), 0)


def gather_paged(
    cache: torch.Tensor,
    page_table: torch.Tensor,
    req_ids: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather logical [query, key] positions from [page, slot, 1, D] KV."""
    pages, page_size, heads, dim = cache.shape
    if heads != 1 or cache.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 paged KV with one latent head")
    width = page_table.shape[1]
    if not width or not pages:
        return cache.new_zeros((*positions.shape, dim)), positions.new_zeros(
            positions.shape, dtype=torch.bool
        )
    columns = positions // page_size
    page = page_table[req_ids[:, None], columns.clamp(0, width - 1)].long()
    valid = (positions >= 0) & (columns < width) & (page >= 0) & (page < pages)
    slots = page * page_size + positions.remainder(page_size)
    slots = slots.masked_fill(~valid, 0).reshape(-1)
    kv = cache.view(-1, dim).index_select(0, slots).view(*positions.shape, dim)
    # An unused cache row can contain NaN. A zero probability alone cannot
    # protect the value contraction from NaN * 0.
    return kv.masked_fill_(~valid[..., None], 0), valid


def bf16_sparse_attention(
    q: torch.Tensor,
    swa: torch.Tensor,
    swa_table: torch.Tensor,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    scale: float,
    window: int,
    sinks: torch.Tensor | None,
    ratio: int = 0,
    compressed: torch.Tensor | None = None,
    compressed_table: torch.Tensor | None = None,
    topk: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend to SWA and causal compressed rows using one softmax per head.

    C4 uses per-query logical indices. C128 attends to every complete group.
    The learned sink contributes only to the denominator.
    """
    if q.dtype != torch.bfloat16 or ratio not in (0, 4, 128):
        raise ValueError("Expected BF16 queries and compression ratio 0, 4 or 128")
    tokens, heads, dim = q.shape
    if not tokens or not kv_lens.numel():
        return torch.zeros_like(q)
    if ratio and (compressed is None or compressed_table is None):
        raise ValueError(f"Missing C{ratio} BF16 cache or page table")
    if ratio == 4 and (topk is None or topk.shape[0] < tokens):
        raise ValueError("Missing C4 indices for BF16 query rows")
    extra = 0
    if ratio == 4:
        extra = topk.shape[-1]
    elif ratio == 128:
        extra = compressed_table.shape[1] * compressed.shape[1]
    # Limit each gathered KV tile to ~32 MiB. Never replicate a sequence
    # across heads or materialize a [prompt length, context length] mask.
    tile = max(1, min(128, (32 << 20) // ((window + extra) * dim * q.element_size())))
    offsets = torch.arange(window, device=q.device)
    if ratio == 128:
        history = torch.arange(extra, device=q.device)
    out = torch.empty_like(q)
    for start in range(0, tokens, tile):
        end = min(tokens, start + tile)
        requests, visible = query_rows(cu_q, kv_lens, start, end)
        positions = visible[:, None] - window + offsets
        kv, valid = gather_paged(swa, swa_table, requests, positions)
        if ratio:
            idx = (
                topk[start:end].reshape(end - start, -1).long()
                if ratio == 4
                else history.expand(end - start, -1)
            )
            idx = idx.masked_fill(idx >= visible[:, None] // ratio, -1)
            cmp, cmp_valid = gather_paged(compressed, compressed_table, requests, idx)
            kv = torch.cat((kv, cmp), dim=1)
            valid = torch.cat((valid, cmp_valid), dim=1)
        logits = torch.bmm(q[start:end], kv.transpose(1, 2)).float().mul_(scale)
        logits.masked_fill_(~valid[:, None, :], -torch.inf)
        if sinks is not None:
            sink = sinks.float().view(1, heads, 1).expand(end - start, -1, -1)
            logits = torch.cat((logits, sink), dim=-1)
        probs = torch.softmax(logits, dim=-1)[..., : kv.shape[1]]
        probs = probs.masked_fill(~valid[:, None, :], 0).to(q.dtype)
        out[start:end] = torch.bmm(probs, kv)
    return out


def write_rows(buf, loc, cache):
    """Scatter complete rows. Padding must preserve the live value in slot 0."""
    slots = loc.reshape(-1).long()
    dim = buf.shape[-1]
    if buf.dtype != torch.bfloat16 or cache.dtype != torch.bfloat16:
        raise TypeError("Expected BF16 cache and BF16 source rows")
    if cache.shape[-1] != dim or cache.numel() != slots.numel() * dim:
        raise ValueError(f"Expected one {dim}-wide row per slot")
    if not slots.numel():
        return
    rows = buf.view(-1, dim)
    values = cache.reshape(-1, dim)
    zero = slots == 0
    first_zero = zero.int().argmax().reshape(1)
    row_zero = torch.where(zero.any(), values.index_select(0, first_zero), rows[:1])
    values = torch.where((slots < 0)[:, None], row_zero, values)
    rows.index_copy_(0, slots.clamp_min(0), values)
