"""Ascend FlashMLA attention over the DeepSeek-V4.1 NPU KV pools."""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class FlashMLADecodeParams:
    positions: torch.Tensor
    cos_sin_cache: torch.Tensor
    n_wv_group: int
    enable_q_norm: bool
    rms_norm_eps: float


def require_flashmla() -> None:
    try:
        from flash_mla import (
            flash_mla_with_kvcache,
            fused_norm_rope_attn_rope_cast,
        )
        from flash_mla.flash_mla_interface import FlashMLASchedMeta
        from sgl_kernel_npu.operators.attention import fused_flash_mla_decode
    except ImportError as exc:
        raise ImportError(
            "SGLANG_NPU_DSV41_FUSED_FLASHMLA_DECODE requires Ascend FlashMLA "
            "with fused_norm_rope_attn_rope_cast and sgl-kernel-npu with "
            "fused_flash_mla_decode (sgl-kernel-npu#1266)."
        ) from exc
    if not callable(getattr(fused_norm_rope_attn_rope_cast, "decode", None)) or not all(
        callable(op)
        for op in (flash_mla_with_kvcache, FlashMLASchedMeta, fused_flash_mla_decode)
    ):
        raise RuntimeError("Ascend FlashMLA decode entry points are unavailable")


def physical_flashmla_indices(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    cu_q: torch.Tensor,
    *,
    num_queries: int,
    page_size: int,
    num_pages: int,
    decode: bool,
    live_rows: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve request-local sparse indices to flat physical KV slots.

    Preserve row order and holes in the valid prefix. FlashMLA uses -1 for
    invalid slots and requires the index width to be a multiple of 64.
    """
    width = indices.shape[-1]
    logical = indices.reshape(-1, width)[:num_queries].long()
    lengths = lengths.reshape(-1)[:num_queries].to(torch.int32)
    if logical.shape[0] < num_queries:
        logical = F.pad(logical, (0, 0, 0, num_queries - logical.shape[0]), value=-1)
    if lengths.numel() < num_queries:
        lengths = F.pad(lengths, (0, num_queries - lengths.numel()))
    lengths = lengths.clamp(0, width)
    padded_width = (width + 63) // 64 * 64
    num_requests, num_columns = page_table.shape
    if not num_requests or not num_columns:
        return (
            indices.new_full((num_queries, padded_width), -1, dtype=torch.int32),
            torch.zeros_like(lengths),
        )

    rows = torch.arange(num_queries, device=logical.device, dtype=cu_q.dtype)
    # Decode has one query per request. Extend/verify may have ragged rows.
    requests = (
        rows if decode else torch.searchsorted(cu_q[1:].contiguous(), rows, right=True)
    )
    valid_rows = (requests < num_requests) & (rows < cu_q[-1])
    if live_rows is not None:
        live = live_rows.reshape(-1)[:num_queries]
        if live.numel() < num_queries:
            live = F.pad(live, (0, num_queries - live.numel()), value=False)
        valid_rows = valid_rows & live
    columns = logical // page_size
    valid = (
        valid_rows[:, None]
        & (logical >= 0)
        & (columns < num_columns)
        & (torch.arange(width, device=logical.device)[None, :] < lengths[:, None])
    )
    # Gather only the requested entries rather than expanding the entire
    # request page table for every query row in a long prefill.
    offsets = requests.long().clamp_max(num_requests - 1)[
        :, None
    ] * num_columns + columns.clamp(0, num_columns - 1)
    blocks = (
        page_table.reshape(-1).index_select(0, offsets.reshape(-1)).view_as(logical)
    )
    # The allocator reserves page zero. Never send an out-of-range positive
    # index to FlashMLA, which does not bounds-check its sparse reads.
    valid = valid & (blocks > 0) & (blocks < num_pages)
    physical = blocks * page_size + logical.remainder(page_size)
    physical = torch.where(valid, physical, -1).to(torch.int32)
    lengths = torch.where(valid.any(dim=-1), lengths, 0)
    if padded_width != width:
        physical = F.pad(physical, (0, padded_width - width), value=-1)
    return physical, lengths


def flashmla_attention(
    q: torch.Tensor,
    *,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    softmax_scale: float,
    sinks: Optional[torch.Tensor],
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    fused: Optional[FlashMLADecodeParams] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    kwargs = dict(
        k_cache=k_cache,
        topk_length=topk_length,
        softmax_scale=softmax_scale,
        extra_k_cache=extra_k_cache,
        extra_topk_length=extra_topk_length,
    )
    if fused is not None:
        from sgl_kernel_npu.operators.attention import fused_flash_mla_decode

        live = topk_length != 0
        if extra_topk_length is not None:
            live = live | (extra_topk_length != 0)
        positions = fused.positions.reshape(-1).masked_fill(~live, 0)
        return fused_flash_mla_decode(
            q,
            indices=indices,
            extra_indices=extra_indices,
            positions=positions,
            cos_sin_cache=fused.cos_sin_cache,
            sinks=sinks,
            n_wv_group=fused.n_wv_group,
            enable_q_norm=fused.enable_q_norm,
            rms_norm_eps=fused.rms_norm_eps,
            **kwargs,
        )

    # Prefill and target verify share the packed pools. Their already-rotated
    # queries use the paged sparse API, one query per flattened token.
    from flash_mla import flash_mla_with_kvcache
    from flash_mla.flash_mla_interface import FlashMLASchedMeta

    if q.shape[0] == 0:
        return torch.empty_like(q)
    output, _ = flash_mla_with_kvcache(
        q=q.unsqueeze(1).contiguous(),
        block_table=None,
        cache_seqlens=None,
        indices=indices.unsqueeze(1),
        head_dim_v=512,
        tile_scheduler_metadata=FlashMLASchedMeta(),
        num_splits=None,
        causal=False,
        is_fp8_kvcache=True,
        attn_sink=sinks,
        extra_indices_in_kvcache=(
            None if extra_indices is None else extra_indices.unsqueeze(1)
        ),
        **kwargs,
    )
    dead = topk_length == 0
    if extra_topk_length is not None:
        dead = dead & (extra_topk_length == 0)
    return output[:, 0].masked_fill(dead[:, None, None], 0)


def flashmla_wo_a_scales(packed_scales: torch.Tensor) -> torch.Tensor:
    """Convert MN-major int16 pairs to the native MXFP8 matmul's byte pairs."""
    return packed_scales.contiguous().view(torch.uint8).view(*packed_scales.shape, 2)
