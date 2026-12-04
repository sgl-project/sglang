
import torch

from .platform import PLATFORM
from . import ops
from .cache_common import (
    KVCacheFormat,
    fp4_cache_kernel_kwargs,
    resolve_kv_cache_layout,
)


def _flatten_kv(kv: torch.Tensor, n: int, layout: KVCacheFormat) -> torch.Tensor:
    assert kv.dtype == torch.bfloat16 and kv.shape[0] == n
    assert kv.numel() == n * layout.num_elements
    kv = kv.view(n, layout.num_elements)
    assert kv.stride(1) == 1
    assert kv.stride(0) == layout.num_elements
    return kv


def store_kv_cache(
    kv: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    layout: KVCacheFormat | None = None,
    swa_cu_seqlens: torch.Tensor | None = None,
    swa_row_mapping: torch.Tensor | None = None,
) -> None:
    """Store BF16 tokens through one format-inferred paged-cache API.

    Args:
        kv: [kv_rows, ..., layout.num_elements], bf16. The first dimension is the
            token count; all remaining dimensions flatten to one cache token.
        kv_cache: [num_blocks, block_size, 1, bytes_per_token], uint8.
        slot_mapping: [n], int32; -1 denotes padding and is not stored.
        layout: Optional cache format. It is inferred from ``kv_cache`` when
            omitted.
        swa_cu_seqlens: Optional [num_seqs + 1] contiguous int32 query
            boundaries, starting at 0 and ending at n, in the same row order as
            slot_mapping. SWA callers guarantee slots before each request's last
            block_size rows are -1; only those tails are scheduled.
        swa_row_mapping: Optional [n] contiguous int32 tensor mapping each
            logical query row to its physical KV row in CP all-gather rank order
            (kv_rows may exceed n due to CP padding). Requires swa_cu_seqlens.
    """
    assert slot_mapping.ndim == 1 and slot_mapping.dtype == torch.int32
    assert slot_mapping.is_contiguous()
    layout = resolve_kv_cache_layout(kv_cache, layout)
    assert kv.device == kv_cache.device == slot_mapping.device

    n = slot_mapping.shape[0]
    if swa_row_mapping is not None:
        assert swa_cu_seqlens is not None
        assert swa_row_mapping.device == kv.device and swa_row_mapping.dtype == torch.int32
        assert swa_row_mapping.shape == (n,) and swa_row_mapping.is_contiguous()
        assert kv.shape[0] >= n
    kv = _flatten_kv(kv, kv.shape[0] if swa_row_mapping is not None else n, layout)
    if n == 0:
        return
    if swa_cu_seqlens is not None:
        assert swa_cu_seqlens.device == kv.device
        assert swa_cu_seqlens.dtype == torch.int32 and swa_cu_seqlens.ndim == 1
        assert swa_cu_seqlens.is_contiguous() and swa_cu_seqlens.numel() >= 2
    if PLATFORM.is_npu:
        cache = kv_cache[:, :, 0, :]
        # Index values use a page-wide section, not the raw 68/132B token pitch.
        value_pitch = cache.stride(1) if layout.token_interleaved else layout.quantized_bytes
        simt_store = (
            cache.data_ptr() % 4 == 0
            and cache.stride(0) % 4 == 0
            and value_pitch % 4 == 0
            and layout.quantized_bytes % 4 == 0
            and layout.sf_storage_elements % 4 == 0
        )
        scatter_word_bytes = 8 if simt_store and cache.data_ptr() % 8 == 0 and cache.stride(0) % 8 == 0 and value_pitch % 8 == 0 else 4
        store_kernel = ops.store_kv_cache_tl(
            layout,
            kv_cache.shape[1],
            simt_store=simt_store,
            scatter_word_bytes=scatter_word_bytes,
            swa_tail=swa_cu_seqlens is not None,
            swa_rank_order=swa_row_mapping is not None,
        )
        if swa_cu_seqlens is not None:
            store_kernel(kv, cache, slot_mapping, swa_cu_seqlens, swa_row_mapping if swa_row_mapping is not None else slot_mapping)
        else:
            store_kernel(kv, cache, slot_mapping)
        return

    block_size, cache = split_kv_cache(kv_cache, layout)

    cache_value = cache.quantized_data
    cache_sf = cache.sf_data

    kernel_kwargs = {}
    if layout.quantized_dtype == "e2m1":
        kernel_kwargs = fp4_cache_kernel_kwargs(cache)
    if swa_cu_seqlens is not None:
        if swa_row_mapping is not None:
            store_kernel = ops.store_kv_cache_tl(layout, block_size, swa_tail=True, swa_rank_order=True, **kernel_kwargs)
            store_kernel(kv, cache_value, cache_sf, slot_mapping, swa_cu_seqlens, swa_row_mapping)
            return
        store_kernel = ops.store_kv_cache_tl(layout, block_size, swa_tail=True, **kernel_kwargs)
        store_kernel(kv, cache_value, cache_sf, slot_mapping, swa_cu_seqlens)
        return
    store_kernel = ops.store_kv_cache_tl(layout, block_size, **kernel_kwargs)
    store_kernel(kv, cache_value, cache_sf, slot_mapping)
