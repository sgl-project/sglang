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
"""Hybrid KV pool carrying Mistral 5's paged FP8 DSA index-key cache.

Every full-attention layer keeps one FP8 index key (``index_head_dim`` bytes)
plus one FP32 scale (4 bytes) per KV slot in DeepGEMM's 64-token paged layout:
``[64 x index_head_dim fp8 keys][64 x fp32 scales]``.

Storing ``index_k_packed`` in the KV pool (instead of backend-private memory)
registers it as a ``PoolName.INDEXER`` sidecar via ``get_device_pool_infos()``,
enabling HiCache L2 (Host DRAM), L3 storage (file / Mooncake), and Direct
External Linker backup/loadback alongside full-attention MQA K/V and GDP
recurrent state.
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

# DeepGEMM fp8_paged_mqa_logits reads packed keys + scales in 64-token pages.
MISTRAL5_DSA_INDEX_PAGE = 64


class Mistral5DsaTokenToKVPool(HybridLinearKVPool):
    """Hybrid full/GDP KV pool plus a paged FP8+FP32 DSA index-key sidecar."""

    @staticmethod
    def mistral5_dsa_bytes_per_token(*, index_head_dim: int, num_layers: int) -> int:
        return (index_head_dim + 4) * num_layers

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
        mistral5_index_head_dim: int,
        enable_memory_saver: bool = False,
        enable_kv_cache_copy: bool = False,
        start_layer: Optional[int] = None,
        full_kv_pool_class: Optional[type] = None,
        quant_method=None,
        post_capture_active: bool = False,
    ):
        if page_size <= 0 or page_size % MISTRAL5_DSA_INDEX_PAGE != 0:
            raise ValueError(
                f"Mistral 5 DSA requires --page-size to be a multiple of "
                f"{MISTRAL5_DSA_INDEX_PAGE} for paged DeepGEMM indexing; "
                f"got {page_size}."
            )
        if mistral5_index_head_dim != 128:
            raise ValueError(
                "Mistral 5 DSA paged FP8 index cache requires index_head_dim=128, "
                f"got {mistral5_index_head_dim}."
            )
        # super().__init__ sizes mem_usage through the overridden
        # get_kv_size_bytes, so placeholders must exist first.
        self.index_k_buffer_pool: tuple[torch.Tensor, ...] = ()
        self.kv_scales: Optional[torch.Tensor] = None
        self.kv_scales_page_pool: tuple[torch.Tensor, ...] = ()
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
        self.mistral5_index_head_dim = int(mistral5_index_head_dim)
        self._kernel_page_bytes = MISTRAL5_DSA_INDEX_PAGE * (
            self.mistral5_index_head_dim + 4
        )
        # Same slot space as MHATokenToKVPool (slot 0..page_size-1 is padding).
        num_slots = int(size) + int(page_size)
        num_kv_pages = -(-num_slots // page_size)
        page_bytes = page_size * (self.mistral5_index_head_dim + 4)
        allocation_pool = self.full_kv_pool
        with (
            allocation_pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            (
                torch.cuda.use_mem_pool(allocation_pool.custom_mem_pool)
                if allocation_pool.enable_custom_mem_pool
                else nullcontext()
            ),
        ):
            self.index_k_packed = torch.zeros(
                (len(full_attention_layer_ids), num_kv_pages, page_bytes),
                dtype=torch.uint8,
                device=device,
            )
            # Per-layer block-128 UE8M0 power-of-two FP32 scales [sk0, sk1, sv0, sv1]
            # shared by all attention backends bound to this pool (e.g. adaptive EAGLE).
            # Allocated page-aligned so each layer views cleanly as [num_kv_pages, page_size * 16]
            # uint8 for HiCache L2/L3, Direct External Linker, and PD RDMA transfers.
            self.kv_scales = (
                torch.zeros(
                    (len(full_attention_layer_ids), num_kv_pages * page_size, 4),
                    dtype=torch.float32,
                    device=device,
                )
                if dtype == torch.float8_e4m3fn
                else None
            )
        self.index_k_buffer_pool = tuple(self.index_k_packed.unbind(0))
        self.kv_scales_page_pool = (
            tuple(
                layer_scales.view(torch.uint8).view(num_kv_pages, page_size * 16)
                for layer_scales in self.kv_scales.unbind(0)
            )
            if self.kv_scales is not None
            else ()
        )
        k_size, v_size = self.get_kv_size_bytes()
        self.mem_usage = (k_size + v_size) / GB

    def get_device_pool_infos(self) -> tuple[DevicePoolInfo, ...]:
        infos: list[DevicePoolInfo] = []
        layer_ids = tuple(self.full_attention_layer_id_mapping)
        if self.index_k_buffer_pool:
            infos.append(
                DevicePoolInfo(
                    pool_name=PoolName.INDEXER,
                    indices_from_pool=PoolName.KV,
                    layer_ids=layer_ids,
                    buffer_info=IndexKeyBufferInfo(
                        page_size=self.page_size,
                        compress_ratio=1,
                        key_layout=IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES,
                        buffers=self.index_k_buffer_pool,
                    ),
                )
            )
        if self.kv_scales_page_pool:
            infos.append(
                DevicePoolInfo(
                    pool_name=PoolName.KV_SCALE,
                    indices_from_pool=PoolName.KV,
                    layer_ids=layer_ids,
                    buffer_info=IndexKeyBufferInfo(
                        page_size=self.page_size,
                        compress_ratio=1,
                        key_layout=IndexKeyLayout.PAGED_FP8_KV_SCALES,
                        buffers=self.kv_scales_page_pool,
                    ),
                )
            )
        return tuple(infos)

    def get_index_k_packed_buffer(self, layer_id: int) -> torch.Tensor:
        """Per-layer packed FP8+FP32 index-K buffer as ``[num_64_pages, 64 * 132]``."""
        self._wait_for_layer(layer_id)
        buf = self.index_k_buffer_pool[self._transfer_full_attention_id(layer_id)]
        return buf.view(-1, self._kernel_page_bytes)

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        super().move_kv_cache(tgt_loc, src_loc)
        if tgt_loc.numel() == 0:
            return
        tgt_flat = tgt_loc.view(-1).long()
        src_flat = src_loc.view(-1).long()
        if self.index_k_buffer_pool:
            tgt_page = tgt_flat // MISTRAL5_DSA_INDEX_PAGE
            tgt_off = tgt_flat % MISTRAL5_DSA_INDEX_PAGE
            src_page = src_flat // MISTRAL5_DSA_INDEX_PAGE
            src_off = src_flat % MISTRAL5_DSA_INDEX_PAGE
            key_bytes = MISTRAL5_DSA_INDEX_PAGE * self.mistral5_index_head_dim
            for buf in self.index_k_buffer_pool:
                view = buf.view(-1, self._kernel_page_bytes)
                n_pages = view.shape[0]
                keys = view[:, :key_bytes].view(
                    n_pages, MISTRAL5_DSA_INDEX_PAGE, self.mistral5_index_head_dim
                )
                scales = view[:, key_bytes:].view(n_pages, MISTRAL5_DSA_INDEX_PAGE, 4)
                keys[tgt_page, tgt_off] = keys[src_page, src_off]
                scales[tgt_page, tgt_off] = scales[src_page, src_off]
        if self.kv_scales is not None:
            self.kv_scales[:, tgt_flat] = self.kv_scales[:, src_flat]

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        kv_cpu, mamba_cpu = super().get_cpu_copy(
            indices, mamba_indices=mamba_indices, req_pool_index=req_pool_index
        )
        if len(indices) == 0 or (
            not self.index_k_buffer_pool and self.kv_scales is None
        ):
            return kv_cpu, mamba_cpu, None, None
        need_sync = any(buf.is_cuda for buf in self.index_k_buffer_pool) or (
            self.kv_scales is not None and self.kv_scales.is_cuda
        )
        if need_sync:
            torch.cuda.synchronize()
        index_cpu = None
        if self.index_k_buffer_pool:
            page_indices = (
                torch.as_tensor(indices[:: self.page_size], dtype=torch.long)
                // self.page_size
            )
            index_cpu = [
                buf[page_indices].to("cpu", non_blocking=True)
                for buf in self.index_k_buffer_pool
            ]
        scales_cpu = None
        if self.kv_scales is not None:
            slot_indices = torch.as_tensor(
                indices, dtype=torch.long, device=self.kv_scales.device
            )
            scales_cpu = self.kv_scales[:, slot_indices].to("cpu", non_blocking=True)
        if need_sync:
            torch.cuda.synchronize()
        return kv_cpu, mamba_cpu, index_cpu, scales_cpu

    def load_cpu_copy(
        self, cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        kv_cpu, mamba_cpu, index_cpu, scales_cpu = cache_cpu
        super().load_cpu_copy(
            (kv_cpu, mamba_cpu),
            indices,
            mamba_indices=mamba_indices,
            req_pool_index=req_pool_index,
        )
        if len(indices) == 0:
            return
        need_index = index_cpu is not None and bool(self.index_k_buffer_pool)
        need_scales = scales_cpu is not None and self.kv_scales is not None
        if not need_index and not need_scales:
            return
        need_sync = any(buf.is_cuda for buf in self.index_k_buffer_pool) or (
            self.kv_scales is not None and self.kv_scales.is_cuda
        )
        if need_sync:
            torch.cuda.synchronize()
        if need_index:
            page_indices = (
                torch.as_tensor(indices[:: self.page_size], dtype=torch.long)
                // self.page_size
            )
            for buf, cpu_buf in zip(self.index_k_buffer_pool, index_cpu, strict=True):
                buf[page_indices] = cpu_buf.to(buf.device, non_blocking=True)
        if need_scales:
            slot_indices = torch.as_tensor(
                indices, dtype=torch.long, device=self.kv_scales.device
            )
            self.kv_scales[:, slot_indices] = scales_cpu.to(
                self.kv_scales.device, non_blocking=True
            )
        if need_sync:
            torch.cuda.synchronize()

    def get_index_k_state_buf_infos(self):
        """Per-KV-page packed FP8+FP32 index-K transfer buffers (for PD disagg)."""
        return (
            [buf.data_ptr() for buf in self.index_k_buffer_pool],
            [buf.nbytes for buf in self.index_k_buffer_pool],
            [buf[0].nbytes for buf in self.index_k_buffer_pool],
        )

    def get_kv_scale_state_buf_infos(self):
        """Per-KV-page block-128 FP8 KV scale transfer buffers (for PD disagg)."""
        return (
            [buf.data_ptr() for buf in self.kv_scales_page_pool],
            [buf.nbytes for buf in self.kv_scales_page_pool],
            [buf[0].nbytes for buf in self.kv_scales_page_pool],
        )

    def get_index_k_state_layer_ids(self) -> list[int]:
        """Global layer IDs aligned with ``get_index_k_state_buf_infos()``."""
        return list(self.full_attention_layer_id_mapping.keys())

    def get_kv_size_bytes(self):
        k_size, v_size = super().get_kv_size_bytes()
        index_size = sum(t.nbytes for t in self.index_k_buffer_pool)
        scale_size = self.kv_scales.nbytes if self.kv_scales is not None else 0
        return k_size + index_size + scale_size, v_size
