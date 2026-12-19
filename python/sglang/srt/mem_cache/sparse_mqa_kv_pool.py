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
"""KV cache of Mistral 5's sparse MQA layers.

Each token slot holds one ``[K (256) | V (256)]`` row of the layer's single KV
head: BF16 ``[slots, 1, 512]``, or with an FP8 cache uint8 ``[slots, 1, 528]``
in the ``fp8_ds_mla`` layout (K and V in E4M3, then four FP32 power-of-two
scales, one per 128 values). These are the rows FlashMLA's SM100 sparse-MQA
kernels and their Triton fallback read; an MLA pool with a 512-wide latent and
no RoPE stores exactly them.

Beside them sit the FP8 keys of the layer's DSA indexer in the paged layout
shared by DeepGEMM and AITER without preshuffle. Each 64-slot page holds the
64 x 128 E4M3 key values, then their 64 FP32 power-of-two scales. The KV
allocator and radix tree manage the slots for both caches. PD transfer and
HiCache offload do not support this layout.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import List, Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.memory_pool import (
    GB,
    HybridLinearKVPool,
    MambaPool,
    MLATokenToKVPool,
)

SPARSE_MQA_HEAD_DIM = 256
FP8_ROW_BYTES = 2 * SPARSE_MQA_HEAD_DIM + 4 * (2 * SPARSE_MQA_HEAD_DIM // 128)
# The paged MQA scorers read the index keys in pages of 64.
INDEX_PAGE = 64
INDEX_HEAD_DIM = 128
# One E4M3 index key and its FP32 scale.
_FP8_INDEX_KEY_BYTES = INDEX_HEAD_DIM + 4


def is_fp8_kv(dtype: torch.dtype) -> bool:
    return dtype == torch.float8_e4m3fn


class SparseMqaTokenToKVPool(HybridLinearKVPool):
    """Hybrid linear-attention pool whose full-attention layers keep sparse MQA
    ``[K | V]`` rows and FP8 index keys."""

    @staticmethod
    def bytes_per_token(*, dtype: torch.dtype, num_layers: int) -> int:
        row_bytes = (
            FP8_ROW_BYTES
            if is_fp8_kv(dtype)
            else 2 * SPARSE_MQA_HEAD_DIM * dtype.itemsize
        )
        return (row_bytes + _FP8_INDEX_KEY_BYTES) * num_layers

    def __init__(
        self,
        *,
        size: int,
        dtype: torch.dtype,
        page_size: int,
        full_attention_layer_ids: List[int],
        device: str,
        mamba_pool: MambaPool,
        index_head_dim: int,
        enable_memory_saver: bool = False,
        start_layer: Optional[int] = None,
        post_capture_active: bool = False,
    ):
        if index_head_dim != INDEX_HEAD_DIM:
            raise ValueError(
                f"Sparse MQA index keys must be {INDEX_HEAD_DIM} wide, "
                f"got {index_head_dim}."
            )
        if page_size % INDEX_PAGE != 0:
            raise ValueError(
                f"Sparse MQA needs a KV page size that is a multiple of {INDEX_PAGE} "
                f"(the index-key page size), got {page_size}."
            )
        if dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError(
                f"Sparse MQA needs a bf16 or fp8_e4m3 KV cache, got {dtype}."
            )
        if torch.version.hip is not None and dtype != torch.bfloat16:
            raise NotImplementedError("Sparse MQA on ROCm requires BF16 attention KV.")
        self.is_fp8 = is_fp8_kv(dtype)
        rows = MLATokenToKVPool(
            size=size,
            page_size=page_size,
            dtype=dtype,
            kv_lora_rank=2 * SPARSE_MQA_HEAD_DIM,
            qk_rope_head_dim=0,
            layer_num=len(full_attention_layer_ids),
            device=device,
            enable_memory_saver=enable_memory_saver,
            # use_dsa with an override width is the MLA pool's fp8_ds_mla layout.
            use_dsa=self.is_fp8,
            override_kv_cache_dim=FP8_ROW_BYTES if self.is_fp8 else None,
            post_capture_active=post_capture_active,
        )
        # The kernels dequantize scale * e4m3 exactly into BF16 only for
        # power-of-two scales.
        rows.kv_scale_ue8m0 = True
        # super().__init__ sizes mem_usage through the overridden
        # get_kv_size_bytes, so the index buffers need a placeholder first.
        self.index_k_buffer_pool: list[torch.Tensor] = []
        super().__init__(
            size=size,
            dtype=dtype,
            page_size=page_size,
            head_num=1,
            head_dim=SPARSE_MQA_HEAD_DIM,
            full_attention_layer_ids=full_attention_layer_ids,
            device=device,
            mamba_pool=mamba_pool,
            enable_memory_saver=enable_memory_saver,
            use_mla=True,
            start_layer=start_layer,
            full_kv_pool=rows,
            post_capture_active=post_capture_active,
        )
        # Same slot space as the rows (slot 0 is the padding slot).
        num_pages = -(-(size + page_size) // INDEX_PAGE)
        with (
            rows.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            (
                torch.cuda.use_mem_pool(rows.custom_mem_pool)
                if rows.enable_custom_mem_pool
                else nullcontext()
            ),
        ):
            index_k = torch.zeros(
                (
                    len(full_attention_layer_ids),
                    num_pages,
                    INDEX_PAGE * _FP8_INDEX_KEY_BYTES,
                ),
                dtype=torch.uint8,
                device=device,
            )
        self.index_k_buffer_pool = list(index_k.unbind(0))
        self.mem_usage = self.get_kv_size_bytes() / GB

    def get_kv_rows(self, layer_id: int) -> torch.Tensor:
        """``[slots, 1, 512]`` bf16 or ``[slots, 1, 528]`` uint8, by KV slot."""
        self._wait_for_layer(layer_id)
        rows = self.full_kv_pool.get_key_buffer(
            self._transfer_full_attention_id(layer_id)
        )
        return rows.view(torch.uint8) if self.is_fp8 else rows

    def set_kv_rows(
        self, layer_id: int, loc: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> None:
        """Write ``[N, 256]`` K and V at their slots (quantized for an FP8 cache)."""
        kv = torch.cat(
            (
                k.view(-1, SPARSE_MQA_HEAD_DIM),
                v.view(-1, SPARSE_MQA_HEAD_DIM),
            ),
            dim=-1,
        ).unsqueeze(1)
        self.full_kv_pool.set_mla_kv_buffer(
            None,
            loc,
            kv,
            kv.new_empty((kv.shape[0], 1, 0)),
            layer_id_override=self._transfer_full_attention_id(layer_id),
        )

    def get_index_k_buffer(self, layer_id: int) -> torch.Tensor:
        """uint8 ``[slots / 64, 64 * 132]``: a row per 64-slot page."""
        self._wait_for_layer(layer_id)
        return self.index_k_buffer_pool[self._transfer_full_attention_id(layer_id)]

    def set_index_k_buffer(
        self, layer_id: int, loc: torch.Tensor, index_k: torch.Tensor
    ) -> None:
        _store_fp8_index_k(
            self.index_k_buffer_pool[self._transfer_full_attention_id(layer_id)],
            loc,
            index_k,
        )

    def get_kv_size_bytes(self):
        return super().get_kv_size_bytes() + sum(
            t.numel() * t.element_size() for t in self.index_k_buffer_pool
        )


def _store_fp8_index_k(
    buffer: torch.Tensor, loc: torch.Tensor, index_k: torch.Tensor
) -> None:
    """Quantize [N, 128] keys to E4M3 with power-of-two scales and write them,
    and their scales, at their slots of the paged FP8 layout."""
    from sglang.kernels.ops.quantization.act_quant_triton import act_quant

    if index_k.shape[0] == 0:
        return
    k_fp8, k_scale = act_quant(index_k.contiguous(), INDEX_HEAD_DIM, "ue8m0")
    loc = loc.long()
    page_base = (loc // INDEX_PAGE) * buffer.shape[1]
    slot = loc % INDEX_PAGE
    flat = buffer.view(-1)
    values = torch.arange(INDEX_HEAD_DIM, device=loc.device)
    flat[(page_base + slot * INDEX_HEAD_DIM).unsqueeze(1) + values] = k_fp8.view(
        torch.uint8
    )
    scale_bytes = torch.arange(4, device=loc.device)
    scale_base = page_base + INDEX_PAGE * INDEX_HEAD_DIM + slot * 4
    flat[scale_base.unsqueeze(1) + scale_bytes] = k_scale.reshape(-1, 1).view(
        torch.uint8
    )
