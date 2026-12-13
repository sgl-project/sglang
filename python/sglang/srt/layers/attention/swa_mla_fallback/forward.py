from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.attention.swa_mla_fallback.ops import (
    apply_swa_score_mask,
    gather_page64_kv_latent,
)
from sglang.srt.utils.device import is_npu

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention


def _forward_dense_kvlora_swa_npu(
    reshape_q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    layer: RadixAttention,
    kv_cache_dim: int,
    head_dim_v: int,
    window_size: int,
    page_size: int,
) -> torch.Tensor:
    """Static-shape PyTorch dense KV-LoRA SWA decode for Ascend NPU.

    Supports arbitrary ``page_size`` (e.g., 64 or 128) and arbitrary ``s_q``
    without host syncs so it remains ACLGraph-capturable.
    """
    bs, s_q, num_heads, qk_dim = reshape_q.shape
    if bs == 0:
        return reshape_q.new_empty((0, s_q, num_heads, head_dim_v))

    device = reshape_q.device
    k_cache_flat = k_cache.reshape(-1, kv_cache_dim)
    k_cache_num_tokens = k_cache_flat.shape[0]
    block_table_num_pages = block_table.shape[1]

    gather_len = ((window_size + s_q - 1 + 7) // 8) * 8
    cache_seqlens_i64 = cache_seqlens.to(torch.int64)
    gather_start = torch.clamp(cache_seqlens_i64 - gather_len, min=0)
    offs_t = torch.arange(gather_len, device=device, dtype=torch.int64)
    logical_token = gather_start.unsqueeze(1) + offs_t.unsqueeze(0)
    logical_valid = (logical_token >= 0) & (
        logical_token < cache_seqlens_i64.unsqueeze(1)
    )

    logical_page = torch.div(logical_token, page_size, rounding_mode="floor")
    intra_page = logical_token - logical_page * page_size
    page_table_valid = logical_valid & (logical_page < block_table_num_pages)

    if block_table_num_pages > 0:
        safe_page = logical_page.clamp(0, block_table_num_pages - 1)
        physical_page = torch.gather(block_table.to(torch.int64), 1, safe_page)
    else:
        physical_page = torch.full_like(logical_page, -1)

    physical_token = physical_page * page_size + intra_page
    physical_valid = (
        page_table_valid
        & (physical_page >= 0)
        & (physical_token >= 0)
        & (physical_token < k_cache_num_tokens)
    )
    safe_phys = physical_token.clamp(0, max(k_cache_num_tokens - 1, 0))
    kv_latent = k_cache_flat.index_select(0, safe_phys.reshape(-1)).view(
        bs, gather_len, kv_cache_dim
    )
    kv_latent = kv_latent.masked_fill(~physical_valid.unsqueeze(-1), 0)

    q_for_scores = reshape_q.reshape(bs, s_q * num_heads, qk_dim)
    scores = torch.bmm(q_for_scores, kv_latent.transpose(1, 2)).view(
        bs, s_q, num_heads, gather_len
    )
    scores = scores.float() * layer.scaling

    q_offs = torch.arange(s_q, device=device, dtype=torch.int64)
    q_pos = (cache_seqlens_i64.unsqueeze(1) - s_q + q_offs.unsqueeze(0)).unsqueeze(2)
    kv_pos = logical_token.unsqueeze(1)
    valid = (
        physical_valid.unsqueeze(1)
        & (kv_pos <= q_pos)
        & (kv_pos >= q_pos - window_size + 1)
        & (q_pos >= 0)
    )
    scores = scores.masked_fill(~valid.unsqueeze(2), -3.4028234663852886e38)

    probs = torch.softmax(scores, dim=-1)
    has_valid = valid.any(dim=-1, keepdim=True).unsqueeze(2)
    probs = (probs * has_valid).to(reshape_q.dtype)
    return torch.bmm(
        probs.reshape(bs, s_q * num_heads, gather_len),
        kv_latent[..., :head_dim_v],
    ).view(bs, s_q, num_heads, head_dim_v)


def forward_dense_kvlora_swa_torch_fallback(
    reshape_q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    layer: RadixAttention,
    kv_cache_dim: int,
    head_dim_v: int,
    window_size: int,
    page_size: int = 64,
) -> torch.Tensor:
    """Page-64 (CUDA) or general-page (NPU) SWA fallback for dense KV-LoRA decode."""
    if layer.tp_k_head_num != 1:
        raise RuntimeError(
            "SWA MLA torch fallback currently supports MLA with one "
            f"KV head, got tp_k_head_num={layer.tp_k_head_num}."
        )

    bs, s_q, num_heads, qk_dim = reshape_q.shape
    if qk_dim != kv_cache_dim:
        raise RuntimeError(
            f"SWA MLA torch fallback got q dim {qk_dim}, "
            f"expected kv_cache_dim {kv_cache_dim}."
        )
    if is_npu():
        return _forward_dense_kvlora_swa_npu(
            reshape_q=reshape_q,
            k_cache=k_cache,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            layer=layer,
            kv_cache_dim=kv_cache_dim,
            head_dim_v=head_dim_v,
            window_size=window_size,
            page_size=page_size,
        )
    if s_q not in (1, 4):
        raise RuntimeError(
            "SWA MLA torch fallback mask is specialized for s_q=1 "
            f"or s_q=4, got s_q={s_q}."
        )

    # Include the full union of causal windows and align it for BMM.
    kv_latent, kv_valid = gather_page64_kv_latent(
        k_cache,
        block_table,
        cache_seqlens,
        window_size,
        s_q,
        kv_cache_dim,
    )
    gather_len = kv_latent.shape[1]

    # Keep the output in [bs, s_q, num_heads, head_dim_v] order.
    q_for_scores = reshape_q.reshape(bs, s_q * num_heads, qk_dim)
    scores = torch.bmm(q_for_scores, kv_latent.transpose(1, 2)).view(
        bs, s_q, num_heads, gather_len
    )
    scores = scores.float()
    scores.mul_(layer.scaling)

    apply_swa_score_mask(
        scores.transpose(1, 2),
        cache_seqlens,
        kv_valid,
        num_heads,
        window_size,
        s_q,
    )

    probs = torch.softmax(scores, dim=-1).to(reshape_q.dtype)
    return torch.bmm(
        probs.reshape(bs, s_q * num_heads, gather_len),
        kv_latent[..., :head_dim_v],
    ).view(bs, s_q, num_heads, head_dim_v)
