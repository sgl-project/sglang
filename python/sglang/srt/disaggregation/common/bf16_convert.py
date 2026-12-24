"""Prefill-side fp8 -> bf16 dequantization for heterogeneous PD transfer.

An fp8 prefill serving a bf16 decode (``--disaggregation-kv-transfer-dtype
bfloat16``) copies the two fp8 entries a DSA model ships -- the MLA latent KV
and the DSA index-K -- into a compact bf16 buffer before RDMA. The decode then
registers its own bf16 pool and receives plain bf16 rows, so no decode-side
work is needed. This module owns the row widths and the per-layer materialize
step; the transfer manager owns the registered buffer and calls into it.
"""

from __future__ import annotations

import torch

from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
    dequantize_k_cache_paged_dsa,
)
from sglang.kernels.ops.kvcache.dsa_index_k_cache import dequant_index_k_paged_bf16

_BF16_ITEMSIZE = 2


def full_attention_pool(pool):
    """The sub-pool that owns the MLA latent and index-K buffers.

    A hybrid model (GLM-5.3-Flash: MLA/DSA plus KDA linear attention) hands the
    scheduler a ``HybridLinearKVPool`` wrapper whose full-attention child holds
    the tensors; a dense MLA/DSA model hands over that pool directly.
    """
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

    return pool.full_kv_pool if isinstance(pool, HybridLinearKVPool) else pool


def mla_bf16_row_width(kv_lora_rank: int, qk_rope_head_dim: int) -> int:
    """Elements in one dequantized MLA row. The packed fp8 row interleaves
    values/scales/rope; the bf16 row is just latent || rope."""
    return kv_lora_rank + qk_rope_head_dim


def index_k_bf16_row_bytes(index_head_dim: int) -> int:
    """Bytes of one dequantized index-K row: the fp8 layout is ``index_head_dim``
    values plus one fp32 scale, bf16 is values only."""
    return index_head_dim * _BF16_ITEMSIZE


def expand_pages_to_tokens(page_ids: torch.Tensor, page_size: int) -> torch.Tensor:
    """``[num_pages]`` page ids -> ``[num_pages * page_size]`` row slots in page
    order, so a compact dequant output is page-major like the transfer block
    addressing (``base + page * item_len``) expects."""
    offs = torch.arange(page_size, device=page_ids.device, dtype=page_ids.dtype)
    return (page_ids[:, None] * page_size + offs[None, :]).reshape(-1)


def convert_mla_layer(
    *,
    kv_buffer: torch.Tensor,
    page_ids: torch.Tensor,
    page_size: int,
    out: torch.Tensor,
    packed: bool = True,
) -> None:
    """Dequantize the pages named by ``page_ids`` from one fp8 MLA layer into
    ``out`` (``[num_pages * page_size, 1, row]`` bf16), pages in list order.

    ``kv_buffer`` is the pool's ``[rows, 1, dim]`` fp8 buffer. ``packed``
    selects the source layout: packed rows interleave per-block fp32 scales
    (``fp8_ds_mla``, ``dsa_kv_cache_store_fp8``) and dequantize through the
    shared paged kernel; raw rows were written at an identity scale, so the
    gather only has to cast them to bf16.
    """
    tokens = expand_pages_to_tokens(page_ids, page_size)
    if packed:
        dequantize_k_cache_paged_dsa(
            kv_buffer.view(torch.float8_e4m3fn), tokens, out=out
        )
        return
    out.copy_(
        kv_buffer.view(torch.float8_e4m3fn)
        .index_select(0, tokens)
        .to(torch.bfloat16)
    )


def convert_index_k_layer(
    *,
    index_buffer: torch.Tensor,
    page_ids: torch.Tensor,
    index_page_size: int,
    index_head_dim: int,
    out: torch.Tensor,
) -> None:
    """Dequantize the index-K pages named by ``page_ids`` into ``out``
    (``[num_pages * index_page_size, index_head_dim]`` bf16).

    An index page holds ``index_page_size = page_size // index_kpool`` slots,
    which is what the page ids address; ``index_kpool > 1`` (several tokens per
    slot) does not change the layout, only how many tokens a slot represents.
    """
    tokens = expand_pages_to_tokens(page_ids, index_page_size)
    dequant_index_k_paged_bf16(
        index_buffer,
        tokens,
        page_size=index_page_size,
        index_head_dim=index_head_dim,
        out=out,
    )
