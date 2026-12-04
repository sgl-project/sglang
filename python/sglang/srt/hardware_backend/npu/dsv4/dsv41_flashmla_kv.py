"""FlashMLA KV-cache byte contract and fused cache operations (NPU A5).

Thin adapter over the vendored DeepInfer Ascend kernels (``flashmla_kv_ops``):
the pool side quantizes once at write time (FP4 payload + E4M3 scales, one
byte per group of 16) and the FlashMLA attention kernels consume those bytes
directly. TileLang and TileKernels are required; imports stay lazy so A3 and
non-DSV4.1 paths never pay for them. Indexer storage remains owned by
SGLang's indexer API.
"""

import torch


def store_flashmla_kv(values: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor) -> None:
    """Quantize bf16 rows [n, 512] into the 288-byte FP4+E4M3 pool rows.

    ``cache`` is the PA_ND pool buffer ``(pages, page_size, 1, 288)`` uint8;
    ``slots`` are flat token positions with -1 skipped. A 2D workspace is
    viewed as one virtual block so flattened slot addressing keeps working.
    """
    from .flashmla_kv_ops.store_kv_cache import store_kv_cache

    if cache.ndim == 2:
        cache = cache.view(1, cache.shape[0], 1, cache.shape[-1])
    store_kv_cache(values, cache, slots.to(torch.int32).contiguous())
