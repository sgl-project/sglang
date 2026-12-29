"""FlashMLA attention for DeepSeek-V4.1 NPU (A5 / arch35).

The A5 attention body calls FlashMLA's quantized sparse kernels directly:

* decode / target-verify flatten every query row into the paged decode API,
  feeding the window pool (528 B FP8 + UE8M0) as ``k_cache`` and the
  compressed pool (288 B FP4 + E4M3) as ``extra_k_cache`` with already
  physicalized sparse indices and per-row real lengths;
* prefill gathers both sides into one BF16 buffer and calls the varlen
  sparse API (``flash_mla_sparse_fwd``).

The scheduler metadata follows DeepInfer's production contract: a default
``FlashMLASchedMeta`` (both fields None) per config key, so FlashMLA plans
its own tile schedule. ``flash_mla`` is a hard dependency of the decode and
prefill helpers; the fused KV writers call the public
``sgl_kernel_npu.operators.mem_cache`` operators. Imports stay lazy so other
paths never pay for them.
"""

from typing import Optional

import torch

# FlashMLA's supported per-CTA query-head counts.
_FLASHMLA_HEAD_CHOICES = (64, 128)


def _flash_mla():
    """(module, FlashMLASchedMeta) of the flash_mla wheel, imported lazily."""
    import flash_mla
    from flash_mla.flash_mla_interface import FlashMLASchedMeta

    return flash_mla, FlashMLASchedMeta


def flashmla_sched_meta() -> tuple:
    """A default-constructed FlashMLASchedMeta ((None, None)).

    DeepInfer's production runtime hands FlashMLA one of these per layer
    config key; the empty namedtuple makes the kernel plan its own schedule
    per call, which is both graph-safe (no addresses) and length-agnostic.
    """
    _, FlashMLASchedMeta = _flash_mla()
    return FlashMLASchedMeta()


def _pad_attention_heads(
    tensor: torch.Tensor, head_dim: int, attn_sink: Optional[torch.Tensor]
) -> tuple:
    """Pad heads to FlashMLA's supported sizes, retaining the original count."""
    num_heads = tensor.shape[head_dim]
    if num_heads in _FLASHMLA_HEAD_CHOICES:
        return tensor, attn_sink, num_heads
    if num_heads > _FLASHMLA_HEAD_CHOICES[-1]:
        raise ValueError(
            f"FlashMLA supports head counts up to {_FLASHMLA_HEAD_CHOICES[-1]}, "
            f"got {num_heads}"
        )
    padded_heads = next(
        choice for choice in _FLASHMLA_HEAD_CHOICES if choice > num_heads
    )
    pad_shape = list(tensor.shape)
    pad_shape[head_dim] = padded_heads - num_heads
    tensor = torch.cat((tensor, tensor.new_zeros(pad_shape)), dim=head_dim)
    if attn_sink is not None:
        attn_sink = torch.cat(
            (attn_sink, attn_sink.new_zeros(padded_heads - num_heads))
        )
    return tensor, attn_sink, num_heads


def dsv41_flashmla_decode(
    q: torch.Tensor,
    *,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor],
    softmax_scale: float,
    live_rows: Optional[torch.Tensor],
    head_dim_v: int = 512,
) -> torch.Tensor:
    """Decode-API attention over the quantized double pool.

    Args:
        q: [T, H, head_dim] bf16, already roped.
        k_cache: window pool [pages, page_size, 1, 528] uint8.
        indices: [T, 1, K] int32 physical window slots; -1 masks a column.
        topk_length: [T] int32 valid prefix per row, 0 skips the side.
        extra_*: the compressed pool (288 B rows) in the same shapes, or None.
        sinks: [H] fp32 attention sinks, or None.
        live_rows: [T] bool; dead rows read zeros (both-length-0 rows always
            read zeros regardless).

    Returns:
        [T, H, head_dim_v] bf16.
    """
    module, FlashMLASchedMeta = _flash_mla()
    q, sinks, num_heads = _pad_attention_heads(q, 1, sinks)
    output, _ = module.flash_mla_with_kvcache(
        q=q[:, None].contiguous(),
        k_cache=k_cache,
        block_table=None,
        cache_seqlens=None,
        indices=indices,
        topk_length=topk_length,
        head_dim_v=head_dim_v,
        softmax_scale=softmax_scale,
        tile_scheduler_metadata=FlashMLASchedMeta(),
        num_splits=None,
        causal=False,
        is_fp8_kvcache=True,
        enable_batch_invariant=False,
        attn_sink=sinks,
        extra_k_cache=extra_k_cache,
        extra_indices_in_kvcache=extra_indices,
        extra_topk_length=extra_topk_length,
    )
    out = output[:, 0]
    # A row with no live KV on either side has an undefined softmax; zero it
    # so padded / idle rows never leak NaNs into the projection. The mask
    # stays a device op (no host sync) so aclgraph can capture the call.
    dead = topk_length.reshape(-1) == 0
    if extra_topk_length is not None:
        dead = dead & (extra_topk_length.reshape(-1) == 0)
    if live_rows is not None:
        dead = dead | ~live_rows.reshape(-1)
    out = out.masked_fill(dead[:, None, None], 0)
    return out[:, :num_heads]


def dsv41_flashmla_sparse_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    kv_index: torch.Tensor,
    *,
    sinks: Optional[torch.Tensor],
    softmax_scale: float,
) -> torch.Tensor:
    """Varlen sparse prefill attention over a gathered BF16 KV buffer.

    Args:
        q: [total_q, H, head_dim] bf16, already roped.
        kv: [total_kv, 1, head_dim] bf16 gathered dequantized rows.
        kv_index: [total_q, W + K] int32 rows of ``kv``; -1 masks a column.
        sinks: [H] fp32 attention sinks, or None.

    Returns:
        [total_q, H, 512] bf16.
    """
    module, _ = _flash_mla()
    q, sinks, num_heads = _pad_attention_heads(q, 1, sinks)
    # The sparse kernel requires the index width padded to a multiple of 128.
    padding = (-kv_index.shape[1]) % 128
    if padding:
        kv_index = torch.nn.functional.pad(kv_index, (0, padding), value=-1)
    output, _, _ = module.flash_mla_sparse_fwd(
        q,
        kv,
        kv_index.unsqueeze(1).contiguous(),
        sm_scale=softmax_scale,
        attn_sink=sinks,
        topk_length=None,
    )
    return output[:, :num_heads]


def segments_from_sorted(selected: torch.Tensor, page_size: int) -> torch.Tensor:
    """Coalesce a sorted, unique, physical slot list into load segments.

    A segment cannot cross a page boundary, so runs break at page changes and
    at slot discontinuities. Each int32 row is [block, begin, end, dst] with
    dst addressing the compact destination list in ``selected`` order.
    """
    n = int(selected.numel())
    device = selected.device
    if n == 0:
        return torch.empty((0, 4), dtype=torch.int32, device=device)
    boundary = (selected[1:] != selected[:-1] + 1) | (
        selected[1:] // page_size != selected[:-1] // page_size
    )
    starts = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.nonzero(boundary, as_tuple=False).flatten() + 1,
        )
    )
    ends = torch.cat(
        (starts[1:], torch.full((1,), n, dtype=torch.int64, device=device))
    )
    source = selected[starts]
    offset = source % page_size
    return (
        torch.stack((source // page_size, offset, offset + ends - starts, starts), -1)
        .to(torch.int32)
        .contiguous()
    )


def dedup_slots(
    indices: torch.Tensor, sentinel: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deduplicate physical slots (with -1 holes) into a gather plan.

    Returns ``(unique_slots, remapped)`` where ``unique_slots`` is the sorted
    unique slot list and ``remapped`` mirrors ``indices`` with each valid
    entry replaced by its position in ``unique_slots`` (-1 holes kept).
    ``sentinel`` is any slot id above the pool's valid range.
    """
    flat = indices.reshape(-1).to(torch.int64)
    sentinel = int(sentinel)
    # A large boolean index (indices[valid]) lowers to aclnnNonzeroV2, which
    # faults on aicore at prefill batch sizes. Sort-dedup instead, and clamp
    # any out-of-range physical slot to the sentinel so a bad index cannot
    # fault the scatter.
    safe = torch.where(flat >= 0, flat, torch.full_like(flat, sentinel))
    safe = torch.where(safe < sentinel, safe, torch.full_like(safe, sentinel))
    uniq = torch.unique(safe)
    keep = uniq != sentinel
    unique_slots = uniq[keep].to(torch.int32)
    query = safe.clamp_max(sentinel - 1)
    remapped = torch.searchsorted(unique_slots.to(torch.int64), query).to(torch.int32)
    remapped = torch.where(safe == sentinel, torch.full_like(remapped, -1), remapped)
    return unique_slots, remapped.reshape(indices.shape)


# ---------------------------------------------------------------------------
# FlashMLA KV-cache contract and consolidated fused KV writers (A5 V4.1)
#
# The pool side quantizes once at write time: 528-byte MXFP8+UE8M0 rows for
# the window (SWA) pool and 288-byte FP4+E4M3 rows for the compressed pool.
# The FlashMLA attention kernels consume those bytes directly. All fused
# write helpers live in this boundary module so the memory pool only deals
# with pool state and slot resolution; the actual kernels are the public
# ``sgl_kernel_npu.operators.mem_cache`` operators.
# ---------------------------------------------------------------------------


def _cache_u8_4d(cache: torch.Tensor) -> torch.Tensor:
    """4-D uint8 ``(pages, block, 1, row_bytes)`` view over a pool/window buffer.

    Accepts the paged pool view ``(pages, block, 1, row_bytes)`` (typed or
    uint8), its ``(pages, block, row_bytes)`` slice, or a flat
    ``(rows, row_bytes)`` window-buffer view. A flat view is exposed as one
    virtual block with ``block_size == rows``; its unused block stride is
    rounded up to 32 bytes so the fused TileLang writer's stride checks pass
    for any row count.
    """
    cache_u8 = cache.view(torch.uint8)
    if cache_u8.ndim == 4:
        if cache_u8.shape[2] != 1:
            cache_u8 = cache_u8[:, :, :1, :]
        pages, block, _, row_bytes = cache_u8.shape
        if cache_u8.stride(3) != 1 or cache_u8.stride(1) != row_bytes:
            raise ValueError(
                "KV cache token rows must be contiguous, got "
                f"shape={tuple(cache_u8.shape)}, strides={tuple(cache_u8.stride())}"
            )
        block_stride = cache_u8.stride(0)
        if pages == 1 and block_stride % 32 != 0:
            block_stride = (block_stride + 31) // 32 * 32
        if block_stride != cache_u8.stride(0):
            return cache_u8.as_strided(
                (pages, block, 1, row_bytes),
                (block_stride, row_bytes, row_bytes, 1),
            )
        return cache_u8
    if cache_u8.ndim == 3:
        pages, block, row_bytes = cache_u8.shape
        if cache_u8.stride(2) != 1 or cache_u8.stride(1) != row_bytes:
            raise ValueError(
                "KV cache token rows must be contiguous, got "
                f"shape={tuple(cache_u8.shape)}, strides={tuple(cache_u8.stride())}"
            )
        block_stride = cache_u8.stride(0)
        if pages == 1 and block_stride % 32 != 0:
            block_stride = (block_stride + 31) // 32 * 32
        return cache_u8.as_strided(
            (pages, block, 1, row_bytes),
            (block_stride, row_bytes, row_bytes, 1),
        )
    if cache_u8.ndim == 2:
        rows, row_bytes = cache_u8.shape
        if cache_u8.stride(1) != 1 or cache_u8.stride(0) != row_bytes:
            raise ValueError(
                "flat KV cache rows must be contiguous, got "
                f"shape={tuple(cache_u8.shape)}, strides={tuple(cache_u8.stride())}"
            )
        block_stride = (rows * row_bytes + 31) // 32 * 32
        return cache_u8.as_strided(
            (1, rows, 1, row_bytes),
            (block_stride, row_bytes, row_bytes, 1),
        )
    raise ValueError(
        f"KV cache must be 2-D, 3-D, or 4-D, got shape={tuple(cache_u8.shape)}"
    )


def _slots_i32(slots: torch.Tensor) -> torch.Tensor:
    return slots.reshape(-1).to(torch.int32).contiguous()


def store_flashmla_kv(
    values: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor
) -> None:
    """Quantize bf16 rows [n, 512] into the 288-byte FP4+E4M3 pool rows.

    ``cache`` is the PA_ND pool buffer ``(pages, page_size, 1, 288)`` (typed or
    uint8) or a flat ``(rows, 288)`` window buffer; ``slots`` are flat token
    positions with -1 skipped.
    """
    from sgl_kernel_npu.operators.mem_cache import store_kv_cache

    store_kv_cache(
        values.to(torch.bfloat16).contiguous(),
        _cache_u8_4d(cache),
        _slots_i32(slots),
    )


def fused_compress_tail(
    values: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    positions: torch.Tensor,
    cossin: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
) -> torch.Tensor:
    """Norm + RoPE + FP4 quantize + c-pool store through the public fused op.

    ``cache`` is the compressed pool's paged buffer or flat window buffer;
    ``slots`` are int32 flat token positions with -1 skipped, matching
    ``store_flashmla_kv``. ``cossin`` is the rope helper's
    ``[max_pos, rope_dim]`` fp32 half-split table. Returns the post-norm
    pre-RoPE bf16 latent for the index step.
    """
    from sgl_kernel_npu.operators.mem_cache import (
        CastArgs,
        KVCacheOutArgs,
        NormArgs,
        RopeArgs,
        fused_norm_rope_cast_store_kvcache,
    )

    values = values.to(torch.bfloat16).contiguous()
    latent = torch.empty_like(values)
    head_dim = int(values.shape[-1])
    rotary_dim = int(cossin.shape[1])
    fused_norm_rope_cast_store_kvcache(
        values,
        NormArgs(weight=weight, eps=float(eps)),
        RopeArgs(
            positions=positions,
            cos_sin_cache=cossin,
            rotary_dim=rotary_dim,
            is_neox=False,
            offset=head_dim - rotary_dim,
            conjugate=False,
            round_coefficients=True,
        ),
        CastArgs(
            fmt="e2m1",
            num_per_channels=16,
            round_sf=False,
            sf_format="e4m3",
        ),
        KVCacheOutArgs(
            kv_cache=_cache_u8_4d(cache),
            slot_mapping=_slots_i32(slots),
            out=latent,
            out_stage="norm",
        ),
    )
    return latent


def swa_store_norm_rope(
    kv: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    positions: torch.Tensor,
    cossin: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
) -> None:
    """Norm + RoPE + 528-byte store for one SWA row per slot.

    ``cache`` is the pool's paged 528-byte buffer or a flat window-buffer view;
    ``slots`` are flat token slots with -1 skipped.
    """
    rows = int(kv.shape[0])
    if rows == 0:
        return
    from sgl_kernel_npu.operators.mem_cache import (
        CastArgs,
        KVCacheOutArgs,
        NormArgs,
        RopeArgs,
        fused_norm_rope_cast_store_kvcache,
    )

    kv = kv.to(torch.bfloat16).contiguous()
    head_dim = int(kv.shape[-1])
    rotary_dim = int(cossin.shape[1])
    fused_norm_rope_cast_store_kvcache(
        kv,
        NormArgs(weight=weight, eps=float(eps)),
        RopeArgs(
            positions=positions,
            cos_sin_cache=cossin,
            rotary_dim=rotary_dim,
            is_neox=False,
            offset=head_dim - rotary_dim,
            conjugate=False,
            round_coefficients=True,
        ),
        CastArgs(
            fmt="e4m3",
            num_per_channels=32,
            round_sf=True,
            sf_format="ue8m0",
            native_mx_ceil=True,
        ),
        KVCacheOutArgs(
            kv_cache=_cache_u8_4d(cache),
            slot_mapping=_slots_i32(slots),
            out_stage="transform",
        ),
    )


def swa_store_quantized(
    kv: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
) -> None:
    """Cast already norm+roped bf16 rows into 528-byte SWA pool rows."""
    rows = int(kv.shape[0])
    if rows == 0:
        return
    from sgl_kernel_npu.operators.mem_cache import (
        CastArgs,
        KVCacheOutArgs,
        fused_norm_rope_cast_store_kvcache,
    )

    kv = kv.to(torch.bfloat16).contiguous()
    fused_norm_rope_cast_store_kvcache(
        kv,
        cast_args=CastArgs(
            fmt="e4m3",
            num_per_channels=32,
            round_sf=True,
            sf_format="ue8m0",
            native_mx_ceil=True,
        ),
        out_args=KVCacheOutArgs(
            kv_cache=_cache_u8_4d(cache),
            slot_mapping=_slots_i32(slots),
            out_stage="transform",
        ),
    )
