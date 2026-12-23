"""A sparse-attention indexer's keys as a part of a composite unit: one blob per
page per layer (the page's keys, then their scales), addressed by physical page,
read and written by the paged index kernels."""

from typing import Optional, Sequence, Tuple

import torch

from sglang.srt.mem_cache.kv.decl import INDEX_K_PART, IndexKeyGeometry
from sglang.srt.mem_cache.kv.layout.composite import CompositeSubPoolSpec

DRAFT_INDEX_K_PART = "draft_index_k"


class IndexKeyView:
    """Per layer, the index-key blobs of one sub-pool, ``(pages, page_size *
    bytes_per_token)`` bytes indexed by physical page. Its per-layer methods take
    the layer's index among the view's layers."""

    index_kpool = 1
    index_kpool_compress = False
    tail_extra_slots = 0
    quant_block_size = IndexKeyGeometry.quant_block_size

    def __init__(
        self,
        *,
        buffers: Sequence[torch.Tensor],
        sub_pool_name: str,
        geometry: IndexKeyGeometry,
        page_size: int,
        model_layer_ids: Tuple[int, ...],
    ):
        assert len(buffers) == len(model_layer_ids)
        self._sub_pool_name = sub_pool_name
        self.buffers = list(buffers)
        self.model_layer_ids = tuple(model_layer_ids)
        self.page_size = page_size
        self.index_page_size = page_size
        self.device = self.buffers[0].device
        self.index_head_dim = geometry.index_head_dim
        self.use_fp4_indexer = geometry.use_fp4
        self.index_bytes_per_token = geometry.bytes_per_token
        self.index_key_bytes_per_token = geometry.key_bytes_per_token

    @classmethod
    def in_unit(
        cls,
        *,
        arena,
        spec: CompositeSubPoolSpec,
        geometry: IndexKeyGeometry,
        page_size: int,
        model_layer_ids: Tuple[int, ...],
        part_name: str = INDEX_K_PART,
        layer_index: Optional[Sequence[int]] = None,
    ) -> "IndexKeyView":
        """The index keys a composite sub-pool's units hold, pages a unit apart."""
        buffers = spec.part_views(arena, part_name)
        if layer_index is not None:
            buffers = [buffers[i] for i in layer_index]
        return cls(
            buffers=buffers,
            sub_pool_name=spec.name,
            geometry=geometry,
            page_size=page_size,
            model_layer_ids=model_layer_ids,
        )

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
