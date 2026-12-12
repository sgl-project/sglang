"""A sparse-attention indexer's keys as a part of a composite unit: one blob per
page per layer (the page's key rows, then their scale rows), addressed by
physical page, read and written by the paged index kernels."""

import math
from typing import Tuple

import torch

from sglang.srt.mem_cache.kv.decl import INDEX_K_PART, INDEX_K_SCALE, IndexKeyGeometry
from sglang.srt.mem_cache.kv.layout.base import band_units
from sglang.srt.mem_cache.kv.layout.unit import UnitLayout, rows_view


def _page_blobs(arena, *, sub_pool: str, layout: UnitLayout, layer: int):
    """Layer ``layer``'s blob in every page of band ``sub_pool``, ``(pages,
    bytes)``: the page's key rows, then their scale rows, which the index
    kernels find right after the keys."""
    keys, scales = (
        layout.rows(part=INDEX_K_PART, family=family)
        for family in (INDEX_K_PART, INDEX_K_SCALE)
    )
    start, follows = (
        rows.layer_offsets[rows.layer_ids.index(layer)] for rows in (keys, scales)
    )
    key_bytes, scale_bytes = (
        rows.rows_per_page * math.prod(rows.row_shape) * rows.dtype.itemsize
        for rows in (keys, scales)
    )
    if follows != start + key_bytes:
        raise ValueError(
            f"sub-pool {sub_pool!r}: layer {layer}'s index-key scales start at "
            f"byte {follows} of the page, not right after its keys at "
            f"{start + key_bytes}"
        )
    pages = band_units(arena, name=sub_pool)
    page = rows_view(
        raw=arena.raw,
        layout=layout,
        rows=keys,
        layer=layer,
        pages=pages,
        dtype=torch.uint8,
    )
    return torch.as_strided(
        page, (pages, key_bytes + scale_bytes), (layout.page_bytes, 1)
    )


class IndexKeyView:
    """Per layer, the index-key blobs of a composite sub-pool, ``(pages,
    page_size * bytes_per_token)`` bytes whose pages lie a unit apart, read
    from the sub-pool's unit layout. Its per-layer methods take the layer's
    index among the part's layers."""

    index_kpool = 1
    index_kpool_compress = False
    tail_extra_slots = 0
    quant_block_size = IndexKeyGeometry.quant_block_size

    def __init__(
        self,
        *,
        arena,
        sub_pool: str,
        layout: UnitLayout,
        geometry: IndexKeyGeometry,
        model_layer_ids: Tuple[int, ...],
    ):
        self._sub_pool_name = sub_pool
        self.buffers = [
            _page_blobs(arena, sub_pool=sub_pool, layout=layout, layer=layer)
            for layer in model_layer_ids
        ]
        self.model_layer_ids = tuple(model_layer_ids)
        self.page_size = layout.page_size
        self.index_page_size = layout.page_size
        self.device = arena.device
        self.index_head_dim = geometry.index_head_dim
        self.use_fp4_indexer = geometry.use_fp4
        self.index_bytes_per_token = geometry.bytes_per_token
        self.index_key_bytes_per_token = geometry.key_bytes_per_token

    def get_index_k_with_scale_buffer(self, layer_id: int) -> torch.Tensor:
        return self.buffers[layer_id]

    def get_index_k_scale_buffer(
        self,
        layer_id: int,
        seq_len_tensor: torch.Tensor,
        page_indices: torch.Tensor,
        seq_len_sum: int,
        max_seq_len: int,
    ):
        from sglang.kernels.ops.kvcache.dsa_index_k_cache import GetKAndS

        return GetKAndS.execute(
            self,
            self.buffers[layer_id],
            seq_len_tensor=seq_len_tensor,
            page_indices=page_indices,
            seq_len_sum=seq_len_sum,
            max_seq_len=max_seq_len,
        )

    def set_index_k_scale_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        index_k_scale: torch.Tensor,
    ) -> None:
        from sglang.kernels.ops.kvcache.dsa_index_k_cache import SetKAndS

        SetKAndS.execute(
            pool=self,
            buf=self.buffers[layer_id],
            loc=loc,
            index_k=index_k,
            index_k_scale=index_k_scale,
        )
