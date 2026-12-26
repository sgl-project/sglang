"""BF16 DeepSeek-V4 attention over Ascend's paged single-latent KV pools.

A5 uses the public sparse flash attention interface for the unquantized rows.
The sgl-kernel-npu sparse_flash_mla wrapper remains arch22-only.
The cache already contains the rotated 512-wide attention vector, so the
interface's separate 64-wide RoPE inputs are zero companions.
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


def _sfa_attention(
    q: torch.Tensor,
    cache: torch.Tensor,
    page_table: torch.Tensor,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    indices: torch.Tensor,
    key_rope: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run A5 BF16 SFA with the already-rope'd 512-wide latent rows.

    SGLang's full-BF16 pool stores the complete 512-wide attention row, so its
    RoPE contribution is already included in ``q`` and ``cache``. The public
    A5 SFA ABI keeps a separate 64-wide RoPE input. Zero-valued companion
    tensors select that ABI without adding a second logit term.
    """
    tokens, heads, dim = q.shape
    if dim != 512 or not 1 <= heads <= 64:
        raise ValueError("A5 BF16 sparse flash attention requires [T, 1..64, 512]")
    from sgl_kernel_npu.operators.attention import sparse_flash_attention

    query_rope = q.new_zeros((tokens, heads, 64))
    out, maximum, total = sparse_flash_attention(
        query=q.contiguous(),
        key=cache,
        value=cache,
        sparse_indices=indices,
        scale_value=scale,
        block_table=page_table.to(dtype=torch.int32).contiguous(),
        actual_seq_lengths_query=cu_q.to(dtype=torch.int32),
        actual_seq_lengths_kv=kv_lens.clamp_min(1).to(dtype=torch.int32),
        query_rope=query_rope,
        key_rope=key_rope,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=0,
        attention_mode=2,
        return_softmax_lse=True,
        impl="auto",
    )
    return out, maximum.squeeze(0), total.squeeze(0)


def _merge_attention_partitions(
    outputs: tuple[torch.Tensor, ...],
    maxima: tuple[torch.Tensor, ...],
    totals: tuple[torch.Tensor, ...],
    sinks: torch.Tensor | None,
) -> torch.Tensor:
    """Merge SFA partitions and the learned sink in FP32."""
    lses = tuple(m.float() + torch.log(t.float()) for m, t in zip(maxima, totals))
    maximum = lses[0]
    for lse in lses[1:]:
        maximum = torch.maximum(maximum, lse)
    if sinks is not None:
        maximum = torch.maximum(maximum, sinks.float().reshape(1, -1))
    finite = torch.isfinite(maximum)
    safe_maximum = torch.where(finite, maximum, torch.zeros_like(maximum))
    denominator = torch.zeros_like(safe_maximum)
    result = torch.zeros_like(outputs[0], dtype=torch.float32)
    for output, lse in zip(outputs, lses):
        weight = torch.exp(
            torch.where(torch.isfinite(lse), lse - safe_maximum, -torch.inf)
        )
        denominator = denominator + weight
        result = result + output.float() * weight.unsqueeze(-1)
    if sinks is not None:
        denominator = denominator + torch.exp(
            sinks.float().reshape(1, -1) - safe_maximum
        )
    result = result / denominator.clamp_min(
        torch.finfo(torch.float32).tiny
    ).unsqueeze(-1)
    return result.masked_fill(~finite.unsqueeze(-1), 0).to(outputs[0].dtype)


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
    swa_key_rope: torch.Tensor | None = None,
    compressed_key_rope: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend to SWA and causal compressed rows with A5 BF16 SFA.

    C4 uses per-query logical indices. C128 attends to every complete group.
    The learned sink contributes only to the denominator. The two SFA calls
    return partition statistics, which are merged in FP32 to preserve the
    original union-softmax behavior.
    """
    if q.dtype != torch.bfloat16 or ratio not in (0, 4, 128):
        raise ValueError("Expected BF16 queries and compression ratio 0, 4 or 128")
    tokens = q.shape[0]
    if not tokens or not kv_lens.numel():
        return torch.zeros_like(q)
    if ratio and (compressed is None or compressed_table is None):
        raise ValueError(f"Missing C{ratio} BF16 cache or page table")
    if ratio == 4 and (topk is None or topk.shape[0] < tokens):
        raise ValueError("Missing C4 indices for BF16 query rows")
    if window <= 0:
        raise ValueError("Sliding-window size must be positive")

    cu_q = cu_q.to(device=q.device, dtype=torch.int32)
    kv_lens = kv_lens.to(device=q.device, dtype=torch.int32)
    _, visible = query_rows(cu_q, kv_lens, 0, tokens)
    window_offsets = torch.arange(window, device=q.device, dtype=torch.int32)
    window_count = visible.clamp_max(window).to(torch.int32)
    window_indices = (
        visible.to(torch.int32)[:, None] - window_count[:, None] + window_offsets
    ).masked_fill(window_offsets >= window_count[:, None], -1)
    window_indices = window_indices.unsqueeze(1).contiguous()
    if swa_key_rope is None:
        swa_key_rope = swa.new_zeros((*swa.shape[:-1], 64))
    out_swa, max_swa, sum_swa = _sfa_attention(
        q,
        swa,
        swa_table,
        cu_q,
        kv_lens,
        window_indices,
        swa_key_rope,
        scale=scale,
    )
    if not ratio:
        if sinks is None:
            return out_swa
        return _merge_attention_partitions(
            (out_swa,), (max_swa,), (sum_swa,), sinks
        )

    if ratio == 4:
        cmp_indices = topk[:tokens].reshape(tokens, -1).to(torch.int32)
    else:
        capacity = compressed_table.shape[1] * compressed.shape[1]
        cmp_indices = torch.arange(
            capacity, device=q.device, dtype=torch.int32
        ).expand(tokens, -1)
    cmp_indices = cmp_indices.masked_fill(
        cmp_indices >= (visible[:, None] // ratio), -1
    ).unsqueeze(1).contiguous()
    if compressed_key_rope is None:
        compressed_key_rope = compressed.new_zeros((*compressed.shape[:-1], 64))
    out_cmp, max_cmp, sum_cmp = _sfa_attention(
        q,
        compressed,
        compressed_table,
        cu_q,
        (kv_lens // ratio).clamp_min(1),
        cmp_indices,
        compressed_key_rope,
        scale=scale,
    )
    return _merge_attention_partitions(
        (out_swa, out_cmp),
        (max_swa, max_cmp),
        (sum_swa, sum_cmp),
        sinks,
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
