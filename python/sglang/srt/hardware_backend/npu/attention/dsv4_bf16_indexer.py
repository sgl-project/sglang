"""Paged, unquantized DeepSeek-V4 C4 index selection for Ascend 950."""

from __future__ import annotations

import torch
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35


def lightning_metadata(
    num_heads_q: int,
    head_dim: int,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Build the A5 schedule required by LightningIndexerV2."""
    from sgl_kernel_npu.operators.indexer import lightning_indexer_v2_metadata

    cmp_ratio = 4
    kv_lens = kv_lens.to(device=cu_q.device, dtype=torch.int32)
    return lightning_indexer_v2_metadata(
        num_heads_q,
        1,
        head_dim,
        topk,
        cu_seqlens_q=cu_q.to(device=cu_q.device, dtype=torch.int32),
        seqused_k=kv_lens // cmp_ratio,
        cmp_residual_k=kv_lens.remainder(cmp_ratio),
        batch_size=kv_lens.numel(),
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=cmp_ratio,
    )


def bf16_c4_topk(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    page_table: torch.Tensor,
    topk: int,
    *,
    metadata: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return logical C4 indices per TND query, with -1 for unused columns.

    The index K and query are BF16. A5 uses the public LightningIndexerV2
    wrapper from ``sgl-kernel-npu``. ``metadata`` is accepted so graph capture
    can reuse a stable schedule prepared outside the captured region.
    """
    if q.dtype != torch.bfloat16 or k_cache.dtype != torch.bfloat16:
        raise ValueError("DeepSeek-V4 BF16 indexer requires BF16 Q and cached K")
    tokens = q.shape[0]
    out = torch.full((tokens, topk), -1, dtype=torch.int32, device=q.device)
    if (
        tokens == 0
        or k_cache.shape[0] == 0
        or page_table.shape[1] == 0
        or kv_lens.numel() == 0
    ):
        return out
    if not is_npu_arch35():
        raise RuntimeError("DeepSeek-V4 full BF16 indexer requires Ascend 950")

    cu_q = cu_q.to(device=q.device, dtype=torch.int32)
    kv_lens = kv_lens.to(device=cu_q.device, dtype=torch.int32)
    from sgl_kernel_npu.operators.indexer import lightning_indexer_v2

    options = dict(
        cu_seqlens_q=cu_q,
        seqused_k=kv_lens // 4,
        cmp_residual_k=kv_lens.remainder(4),
        block_table=page_table.to(device=q.device, dtype=torch.int32).contiguous(),
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=4,
        return_value=0,
    )
    if metadata is None:
        metadata = lightning_metadata(q.shape[1], q.shape[2], cu_q, kv_lens, topk)
    elif metadata.dtype != torch.int32 or metadata.device != q.device:
        raise ValueError("LightningIndexerV2 metadata must be int32 on q.device")
    options["metadata"] = metadata

    indices, _ = lightning_indexer_v2(
        q.contiguous(),
        k_cache,
        weights.reshape(q.shape[:-1]).float().contiguous(),
        topk,
        **options,
    )
    # TND returns [T, 1, topk]. Preserve the existing SGLang contract.
    return indices.squeeze(1).contiguous()
