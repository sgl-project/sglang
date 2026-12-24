# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""KV pool carrying the index keys that SDSA's indexer scores.

Every full-attention layer keeps one index key per KV slot, so a key's cache row
is its KV slot and its lifecycle rides the KV allocator and radix tree. With a
KV page of 64 tokens the cache reads as FlashInfer SDSA's
``[pages, 64, index_head_dim]`` BF16 keys, or NVFP4's ``[pages, 64,
index_head_dim // 2]`` packed E2M1 keys plus ``[pages, 64, index_head_dim // 16]``
E4M3 block scales. HiCache offload carries the keys (and NVFP4 scales) as
INDEXER sidecars of the KV host pool, one 64-key page row per KV page. PD
transfer does not (create_sdsa_backend rejects it).
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import List, Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.device_pool_info import (
    DevicePoolInfo,
    IndexKeyBufferInfo,
    IndexKeyLayout,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.memory_pool import GB, HybridLinearKVPool, MambaPool

# FlashInfer's SDSA indexer reads keys in pages of 64.
SDSA_INDEX_PAGE = 64
# NVFP4 index keys: two E2M1 values per byte, an E4M3 scale per 16 values.
_NVFP4_VALUES_PER_BYTE, _NVFP4_BLOCK = 2, 16


def _index_key_columns(index_dtype: str, index_head_dim: int) -> tuple:
    """(key dtype, key columns, scale columns) of one index key."""
    if index_dtype == "nvfp4":
        return (
            torch.uint8,
            index_head_dim // _NVFP4_VALUES_PER_BYTE,
            index_head_dim // _NVFP4_BLOCK,
        )
    assert index_dtype == "bf16", index_dtype
    return torch.bfloat16, index_head_dim, 0


def index_key_pool_info(
    page_size: int,
    layer_ids: tuple[int, ...],
    index_k_buffers: List[torch.Tensor],
    pool_name: PoolName = PoolName.INDEXER,
) -> DevicePoolInfo:
    """Index keys (INDEXER) or their NVFP4 block scales (INDEXER_SCALE) as a
    sidecar of the KV pool. They ride its slots and page rows, one row per token
    (compress_ratio 1), as [slots, 1, dim] rows."""
    return DevicePoolInfo(
        pool_name=pool_name,
        indices_from_pool=PoolName.KV,
        layer_ids=layer_ids,
        draft_may_omit=True,
        buffer_info=IndexKeyBufferInfo(
            page_size=page_size,
            compress_ratio=1,
            key_layout=IndexKeyLayout.KEY_ROWS,
            buffers=tuple(b.unsqueeze(1) for b in index_k_buffers),
        ),
    )


class SdsaTokenToKVPool(HybridLinearKVPool):
    """Hybrid full/linear KV pool plus a per-slot SDSA index-key cache."""

    @staticmethod
    def sdsa_bytes_per_token(
        *, index_head_dim: int, index_dtype: str, num_layers: int
    ) -> int:
        key_dtype, key_cols, scale_cols = _index_key_columns(
            index_dtype, index_head_dim
        )
        # E4M3 scales are one byte each.
        return (key_cols * key_dtype.itemsize + scale_cols) * num_layers

    def __init__(
        self,
        *,
        size: int,
        dtype: torch.dtype,
        page_size: int,
        head_num: int,
        head_dim: int,
        full_attention_layer_ids: List[int],
        device: str,
        mamba_pool: MambaPool,
        sdsa_index_head_dim: int,
        sdsa_index_dtype: str = "bf16",
        enable_memory_saver: bool = False,
        enable_kv_cache_copy: bool = False,
        start_layer: Optional[int] = None,
        full_kv_pool_class: Optional[type] = None,
        quant_method=None,
        post_capture_active: bool = False,
    ):
        if page_size % SDSA_INDEX_PAGE != 0:
            raise ValueError(
                f"SDSA needs a KV page size that is a multiple of {SDSA_INDEX_PAGE} "
                f"(FlashInfer's SDSA key pages), got {page_size}."
            )
        # super().__init__ sizes mem_usage through the overridden
        # get_kv_size_bytes, so the index buffers need a placeholder first.
        self.sdsa_index_k_buffer_pool: list[torch.Tensor] = []
        self.sdsa_index_scale_buffer_pool: list[torch.Tensor] = []
        super().__init__(
            size=size,
            dtype=dtype,
            page_size=page_size,
            head_num=head_num,
            head_dim=head_dim,
            full_attention_layer_ids=full_attention_layer_ids,
            device=device,
            mamba_pool=mamba_pool,
            enable_memory_saver=enable_memory_saver,
            enable_kv_cache_copy=enable_kv_cache_copy,
            use_mla=False,
            start_layer=start_layer,
            full_kv_pool_class=full_kv_pool_class,
            quant_method=quant_method,
            post_capture_active=post_capture_active,
        )
        self.sdsa_index_head_dim = sdsa_index_head_dim
        self.sdsa_index_dtype = sdsa_index_dtype
        key_dtype, key_cols, scale_cols = _index_key_columns(
            sdsa_index_dtype, sdsa_index_head_dim
        )
        num_layers = len(full_attention_layer_ids)
        # Same slot space as the KV buffers (slot 0 is the padding slot).
        num_slots = size + page_size
        allocation_pool = self.full_kv_pool
        with (
            allocation_pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            (
                torch.cuda.use_mem_pool(allocation_pool.custom_mem_pool)
                if allocation_pool.enable_custom_mem_pool
                else nullcontext()
            ),
        ):
            self.sdsa_index_k_flat = torch.zeros(
                (num_layers, num_slots, key_cols), dtype=key_dtype, device=device
            )
            self.sdsa_index_scale_flat = (
                torch.zeros(
                    (num_layers, num_slots, scale_cols),
                    dtype=torch.float8_e4m3fn,
                    device=device,
                )
                if scale_cols
                else None
            )
        self.sdsa_index_k_buffer_pool = list(self.sdsa_index_k_flat.unbind(0))
        if self.sdsa_index_scale_flat is not None:
            self.sdsa_index_scale_buffer_pool = list(
                self.sdsa_index_scale_flat.unbind(0)
            )
        k_size, v_size = self.get_kv_size_bytes()
        self.mem_usage = (k_size + v_size) / GB

    def get_device_pool_infos(self) -> tuple[DevicePoolInfo, ...]:
        # Full KV is supplied by full_kv_pool.
        layer_ids = tuple(self.full_attention_layer_id_mapping)
        infos = (
            index_key_pool_info(
                self.page_size, layer_ids, self.sdsa_index_k_buffer_pool
            ),
        )
        if not self.sdsa_index_scale_buffer_pool:
            return infos
        # NVFP4 keys keep their E4M3 scales in a second buffer per layer.
        return infos + (
            index_key_pool_info(
                self.page_size,
                layer_ids,
                self.sdsa_index_scale_buffer_pool,
                PoolName.INDEXER_SCALE,
            ),
        )

    def get_index_k_buffer(self, layer_id: int) -> torch.Tensor:
        """Keys ``[num_slots, columns]``, indexed by KV slot."""
        self._wait_for_layer(layer_id)
        return self.sdsa_index_k_buffer_pool[self._transfer_full_attention_id(layer_id)]

    def get_index_k_scale_buffer(self, layer_id: int) -> Optional[torch.Tensor]:
        """NVFP4 keys' E4M3 block scales ``[num_slots, columns]``; None for BF16."""
        if not self.sdsa_index_scale_buffer_pool:
            return None
        self._wait_for_layer(layer_id)
        return self.sdsa_index_scale_buffer_pool[
            self._transfer_full_attention_id(layer_id)
        ]

    def set_index_k_buffer(
        self, layer_id: int, loc: torch.Tensor, index_k: torch.Tensor
    ) -> None:
        """Write BF16 index keys; NVFP4 keys are quantized and written by the
        SDSA backend together with their queries."""
        assert self.sdsa_index_dtype == "bf16", self.sdsa_index_dtype
        buffer = self.sdsa_index_k_buffer_pool[
            self._transfer_full_attention_id(layer_id)
        ]
        buffer[loc.long()] = index_k.to(buffer.dtype)

    def get_kv_size_bytes(self):
        k_size, v_size = super().get_kv_size_bytes()
        index_size = sum(
            t.numel() * t.element_size()
            for t in (
                *self.sdsa_index_k_buffer_pool,
                *self.sdsa_index_scale_buffer_pool,
            )
        )
        return k_size + index_size, v_size
