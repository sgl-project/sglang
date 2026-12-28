"""BF16 DeepSeek-V4 attention over Ascend's paged single-latent KV pools."""

from __future__ import annotations

import torch


def _smla_attention(
    q: torch.Tensor,
    ori_kv: torch.Tensor,
    ori_block_table: torch.Tensor,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    metadata: torch.Tensor,
    *,
    scale: float,
    window: int,
    sinks: torch.Tensor | None,
    ratio: int,
    compressed: torch.Tensor | None,
    compressed_table: torch.Tensor | None,
    topk: torch.Tensor | None,
) -> torch.Tensor:
    """Run one A5 BF16 SparseFlashMla launch for SWA, CSA, or HCA."""
    tokens, heads, dim = q.shape
    if dim != 512 or not (1 <= heads <= 64 or heads == 128):
        raise ValueError(
            "A5 BF16 sparse flash MLA requires [T, 1..64 or 128, 512]"
        )
    if metadata is None:
        raise ValueError("A5 BF16 sparse flash MLA requires attention metadata")
    if ratio not in (0, 4, 128):
        raise ValueError(f"Unsupported BF16 compression ratio {ratio}")
    if ratio and (compressed is None or compressed_table is None):
        raise ValueError(f"Missing C{ratio} BF16 cache or page table")

    from sgl_kernel_npu.operators.attention import sparse_flash_mla

    cu_q = cu_q.to(device=q.device, dtype=torch.int32).contiguous()
    kv_lens = kv_lens.to(device=q.device, dtype=torch.int32).contiguous()
    if sinks is None:
        sinks = torch.zeros(heads, dtype=torch.float32, device=q.device)
    else:
        sinks = sinks.reshape(-1).to(device=q.device, dtype=torch.float32)
    kwargs = dict(
        ori_kv=ori_kv,
        ori_block_table=ori_block_table.to(dtype=torch.int32).contiguous(),
        cu_seqlens_q=cu_q,
        seqused_q=(cu_q[1:] - cu_q[:-1]).contiguous(),
        seqused_ori_kv=kv_lens,
        sinks=sinks,
        metadata=metadata,
        softmax_scale=scale,
        cmp_ratio=ratio or 1,
        ori_mask_mode=4,
        cmp_mask_mode=3 if ratio else 0,
        ori_win_left=window - 1,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        return_softmax_lse=False,
    )
    if ratio:
        kwargs.update(
            cmp_kv=compressed,
            cmp_block_table=compressed_table.to(dtype=torch.int32).contiguous(),
            seqused_cmp_kv=kv_lens // ratio,
            cmp_residual_kv=kv_lens.remainder(ratio),
        )
        if ratio == 4:
            if topk is None or topk.shape[0] < tokens:
                raise ValueError("Missing C4 indices for BF16 query rows")
            kwargs["cmp_sparse_indices"] = (
                topk[:tokens].reshape(tokens, 1, -1).to(torch.int32).contiguous()
            )
            kwargs["cmp_topk"] = topk.shape[-1]
        else:
            kwargs["cmp_topk"] = 0
    return sparse_flash_mla(q.contiguous(), **kwargs)[0]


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
    metadata: torch.Tensor,
    ratio: int = 0,
    compressed: torch.Tensor | None = None,
    compressed_table: torch.Tensor | None = None,
    topk: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend to SWA and causal compressed rows with one A5 BF16 SMLA call."""
    if q.dtype != torch.bfloat16 or ratio not in (0, 4, 128):
        raise ValueError("Expected BF16 queries and compression ratio 0, 4 or 128")
    if not q.shape[0] or not kv_lens.numel():
        return torch.zeros_like(q)
    if window <= 0:
        raise ValueError("Sliding-window size must be positive")
    return _smla_attention(
        q,
        swa,
        swa_table,
        cu_q,
        kv_lens,
        metadata,
        scale=scale,
        window=window,
        sinks=sinks,
        ratio=ratio,
        compressed=compressed,
        compressed_table=compressed_table,
        topk=topk,
    )


def write_rows(buf, loc, cache):
    """Scatter complete rows while skipping negative graph padding slots."""
    slots = loc.reshape(-1).long()
    dim = buf.shape[-1]
    if buf.dtype != torch.bfloat16 or cache.dtype != torch.bfloat16:
        raise TypeError("Expected BF16 cache and BF16 source rows")
    if cache.shape[-1] != dim or cache.numel() != slots.numel() * dim:
        raise ValueError(f"Expected one {dim}-wide row per slot")
    if not slots.numel():
        return
    from sgl_kernel_npu.operators.mem_cache import scatter_nd_update_

    rows = buf.view(-1, dim)
    values = cache.reshape(-1, dim)
    # The A5 AscendC implementation treats -1 as a skipped row. Keeping the
    # negative locations intact avoids writing padded graph rows into slot 0.
    scatter_nd_update_(
        rows,
        slots.reshape(-1, 1),
        values,
        impl="ascendc",
    )
