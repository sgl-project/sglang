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
its own tile schedule. ``flash_mla`` / ``tilelang`` / ``tile_kernels`` are
hard dependencies of this module; imports stay lazy so other paths never
pay for them.
"""

from functools import lru_cache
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
    padded_heads = next(choice for choice in _FLASHMLA_HEAD_CHOICES if choice > num_heads)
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


def dsv41_flashmla_mega_decode(
    q: torch.Tensor,
    *,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor],
    softmax_scale: float,
    live_rows: Optional[torch.Tensor],
    head_dim_v: int = 512,
    n_wv_group: int = 8,
    enable_q_norm: bool = False,
    rms_norm_eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q-norm + Q-RoPE + decode attention + O-RoPE + per-32 FP8 cast.

    Returns ``(out_fp8, out_sf)`` where ``out_fp8`` is ``[T, G, H*512/G]`` E4M3
    and ``out_sf`` is ``[T, G, H*8/G]`` int16 (MN-major packed UE8M0 pairs),
    ready for ``v41f_wv_o_proj`` or NPU MXFP8 ``wo_a`` GEMM.
    """
    try:
        from sgl_kernel_npu.operators.attention import fused_flash_mla_decode
    except ImportError:
        fused_flash_mla_decode = None

    if fused_flash_mla_decode is not None:
        return fused_flash_mla_decode(
            q,
            k_cache,
            indices,
            topk_length,
            positions,
            cos_sin_cache,
            softmax_scale=softmax_scale,
            sinks=sinks,
            extra_k_cache=extra_k_cache,
            extra_indices=extra_indices,
            extra_topk_length=extra_topk_length,
            live_rows=live_rows,
            enable_q_norm=enable_q_norm,
            rms_norm_eps=rms_norm_eps,
            n_wv_group=n_wv_group,
        )

    from flash_mla import fused_norm_rope_attn_rope_cast as _mega

    t = int(q.shape[0])
    out_fp8, out_sf, lse = _mega.decode(
        enable_q_norm=enable_q_norm,
        rms_norm_eps=rms_norm_eps,
        token_positions=positions.reshape(t).to(torch.int32).contiguous(),
        is_rope_neox_style=False,
        rope_dim=64,
        cos_sin_cache=cos_sin_cache,
        n_wv_group=n_wv_group,
        num_per_channels=32,
        use_tma_aligned_col_major_sf=True,
        round_sf=True,
        use_packed_ue8m0=True,
        q=q,
        k_cache=k_cache,
        indices_in_kvcache=indices.reshape(t, -1).contiguous(),
        sm_scale=softmax_scale,
        d_v=head_dim_v,
        attn_sink=sinks,
        topk_length=topk_length.reshape(t).contiguous(),
        extra_k_cache=extra_k_cache,
        extra_indices_in_kvcache=(
            None if extra_indices is None else extra_indices.reshape(t, -1).contiguous()
        ),
        extra_topk_length=(
            None
            if extra_topk_length is None
            else extra_topk_length.reshape(t).contiguous()
        ),
    )
    dead = lse[:, 0] == torch.inf
    if live_rows is not None:
        dead = dead | ~live_rows.reshape(t)
    out_fp8.view(torch.int8).masked_fill_(dead[:, None, None], 0)
    out_sf.permute(1, 2, 0).masked_fill_(dead[None, None, :], 0)
    return out_fp8, out_sf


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
    ends = torch.cat((starts[1:], torch.full((1,), n, dtype=torch.int64, device=device)))
    source = selected[starts]
    offset = source % page_size
    return torch.stack(
        (source // page_size, offset, offset + ends - starts, starts), -1
    ).to(torch.int32).contiguous()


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
    remapped = torch.where(
        safe == sentinel, torch.full_like(remapped, -1), remapped
    )
    return unique_slots, remapped.reshape(indices.shape)

# ---------------------------------------------------------------------------
# FlashMLA KV-cache contract and consolidated fused KV writers (A5 V4.1)
#
# The pool side quantizes once at write time: 528-byte MXFP8+UE8M0 rows for
# the window (SWA) pool and 288-byte FP4+E4M3 rows for the compressed pool.
# The FlashMLA attention kernels consume those bytes directly. All fused
# write helpers live in this boundary module so the memory pool only deals
# with pool state and slot resolution.
# ---------------------------------------------------------------------------

def store_flashmla_kv(
    values: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor
) -> None:
    """Quantize bf16 rows [n, 512] into the 288-byte FP4+E4M3 pool rows.

    ``cache`` is the PA_ND pool buffer ``(pages, page_size, 1, 288)`` uint8;
    ``slots`` are flat token positions with -1 skipped. A 2D workspace is
    viewed as one virtual block so flattened slot addressing keeps working.
    """
    from sglang.srt.hardware_backend.npu.dsv4.flashmla_kv_ops.store_kv_cache import (
        store_kv_cache,
    )

    if cache.ndim == 2:
        cache = cache.view(1, cache.shape[0], 1, cache.shape[-1])
    store_kv_cache(values, cache, slots.to(torch.int32).contiguous())


@lru_cache(maxsize=None)
def _compress_tail_transform(
    head_dim: int,
    rotary_dim: int,
    eps: float,
    block_size: int,
    positions_dtype: str,
):
    from sglang.srt.hardware_backend.npu.dsv4.flashmla_kv_ops.asc.fused_transform import (
        fused_norm_rope_cast_store_kvcache_tl,
    )
    from sglang.srt.hardware_backend.npu.dsv4.flashmla_kv_ops.cache_common import (
        V41_FP4_FORMAT,
    )

    # The compressed pool's 288-byte FP4 row: e2m1 payload, one e4m3 scale per
    # group of 16.
    return fused_norm_rope_cast_store_kvcache_tl(
        1,
        head_dim,
        do_norm=True,
        norm_eps=eps,
        do_rope=True,
        rotary_dim=rotary_dim,
        rope_offset=head_dim - rotary_dim,
        positions_dtype=positions_dtype,
        is_neox=False,
        conjugate=False,
        cast_fmt="e2m1",
        num_per_channels=16,
        round_sf=False,
        sf_format="e4m3",
        return_bf16=True,
        bf16_stage="norm",
        return_quant=False,
        cache_layout=V41_FP4_FORMAT,
        block_size=block_size,
        round_rope_coefficients=True,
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
    """Norm + RoPE + FP4 quantize + c-pool store in one vendored kernel.

    ``cache`` is the compressed pool's ``(pages, block, 288)`` uint8 view with
    ``block`` = the pool's physical page rows; ``slots`` are int32 flat token
    positions with -1 skipped, matching ``store_flashmla_kv``. ``cossin`` is
    the rope helper's ``[max_pos, rope_dim]`` fp32 half-split table. Returns
    the post-norm pre-RoPE bf16 latent for the index step.
    """
    transform = _compress_tail_transform(
        values.shape[-1],
        cossin.shape[1],
        eps,
        cache.shape[1],
        "int32" if positions.dtype == torch.int32 else "int64",
    )
    latent = torch.empty_like(values)
    transform(
        x=values,
        weight=weight,
        positions=positions,
        cossin=cossin,
        sin=None,
        out_bf16=latent,
        out_quant=None,
        out_sf=None,
        kv_cache=cache,
        slot_mapping=slots.to(torch.int32).contiguous(),
    )
    return latent


@lru_cache(maxsize=None)
def _v41_swa_store_transform(
    head_dim: int,
    rotary_dim: int,
    eps: float,
    block_size: int,
    positions_dtype: str,
    do_norm: bool,
    do_rope: bool,
):
    """Fused 528-byte window-row writer (MXFP8 + UE8M0, interleaved row).

    ``do_norm`` / ``do_rope`` select whether RMSNorm and RoPE run inside the
    kernel (raw kv + weight + positions + cossin) or whether the input is
    already normalized and roped bf16 (cast + store only).
    """
    from sglang.srt.hardware_backend.npu.dsv4.flashmla_kv_ops.asc.fused_transform import (
        fused_norm_rope_cast_store_kvcache_tl,
    )
    from sglang.srt.hardware_backend.npu.dsv4.flashmla_kv_ops.cache_common import (
        V41_FORMAT,
    )

    return fused_norm_rope_cast_store_kvcache_tl(
        1,
        head_dim,
        do_norm=do_norm,
        norm_eps=eps,
        do_rope=do_rope,
        rotary_dim=rotary_dim,
        rope_offset=head_dim - rotary_dim,
        positions_dtype=positions_dtype,
        is_neox=False,
        conjugate=False,
        cast_fmt=V41_FORMAT.quantized_dtype,
        num_per_channels=V41_FORMAT.elements_per_sf,
        round_sf=True,
        sf_format=V41_FORMAT.sf_format,
        return_bf16=False,
        bf16_stage="transform",
        return_quant=False,
        cache_layout=V41_FORMAT,
        block_size=block_size,
        # The legacy NPU RoPE rounds its FP32 coefficients to BF16 first.
        round_rope_coefficients=True,
        native_mx_ceil=True,
    )


@lru_cache(maxsize=None)
def draft_commit_writer(
    eps: float, rope_dim: int, block_size: int, positions_dtype: str
):
    """Fused norm + RoPE + 528-byte cast + store writer for draft commit."""
    return _v41_swa_store_transform(
        512, rope_dim, eps, block_size, positions_dtype, True, True
    )


def _dummy_positions(rows: int, device: torch.device) -> torch.Tensor:
    # Only used when do_rope=False; the kernel never reads positions then.
    return torch.zeros(rows, dtype=torch.int32, device=device)


def _cache_u8_view(cache: torch.Tensor) -> torch.Tensor:
    """3-D uint8 ``(pages, block, row_bytes)`` view over a pool/window buffer.

    Accepts the paged pool view ``(pages, block, 1, row_bytes)``, its
    ``(pages, block, row_bytes)`` slice, or a flat ``(rows, row_bytes)``
    window-buffer view (treated as one row per block).
    """
    if cache.ndim == 4:
        return cache.view(torch.uint8)[:, :, 0, :]
    cache_u8 = cache.view(torch.uint8)
    if cache_u8.ndim == 2:
        return cache_u8.view(cache_u8.shape[0], 1, cache_u8.shape[1])
    return cache_u8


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

    ``cache`` is the pool's paged 528-byte view or a flat window-buffer view;
    ``slots`` are flat token slots with -1 skipped.
    """
    rows = int(kv.shape[0])
    if rows == 0:
        return
    cache_u8 = _cache_u8_view(cache)
    writer = _v41_swa_store_transform(
        int(kv.shape[-1]),
        cossin.shape[1],
        float(eps),
        int(cache_u8.shape[1]),
        "int32" if positions.dtype == torch.int32 else "int64",
        True,
        True,
    )
    writer(
        kv,
        weight,
        positions,
        cossin,
        None,
        None,
        None,
        None,
        cache_u8,
        slots.to(torch.int32).contiguous(),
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
    cache_u8 = _cache_u8_view(cache)
    writer = _v41_swa_store_transform(
        int(kv.shape[-1]),
        64,
        1.0,
        int(cache_u8.shape[1]),
        "int32",
        False,
        False,
    )
    writer(
        kv.to(torch.bfloat16).contiguous(),
        None,
        _dummy_positions(rows, kv.device),
        None,
        None,
        None,
        None,
        None,
        cache_u8,
        slots.to(torch.int32).contiguous(),
    )
