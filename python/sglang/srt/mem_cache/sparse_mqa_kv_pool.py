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
"""KV and DSA index-key pool for Mistral 5 sparse MQA layers.

Stores one ``[K (256) | V (256)]`` row per slot (BF16 ``[slots, 1, 512]`` or
528-byte ``fp8_ds_mla`` uint8) alongside 64-slot paged FP8 index keys and FP32
scales in the shared KV slot space. The DSA sub-pool exposes the index keys and
scales to HiCache and disaggregated transfer alongside KV.
"""

from __future__ import annotations

from typing import List, Optional

import torch

from sglang.kernels.ops.attention.dsa.sparse_mqa_indexer import (
    store_sparse_mqa_keys,
    store_sparse_mqa_kv,
)
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MambaPool

SPARSE_MQA_HEAD_DIM = 256
FP8_ROW_BYTES = 2 * SPARSE_MQA_HEAD_DIM + 4 * (2 * SPARSE_MQA_HEAD_DIM // 128)
# DeepGEMM's paged MQA logits read the index keys in pages of 64.
INDEX_PAGE = 64
INDEX_HEAD_DIM = 128
# One E4M3 index key and its FP32 scale.
_FP8_INDEX_KEY_BYTES = INDEX_HEAD_DIM + 4


def is_fp8_kv(dtype: torch.dtype) -> bool:
    return dtype == torch.float8_e4m3fn


class SparseMqaTokenToKVPool(HybridLinearKVPool):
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
        if page_size != INDEX_PAGE:
            raise ValueError(
                f"Sparse MQA needs a KV page size that is {INDEX_PAGE} "
                f"(DeepGEMM's index-key pages), got {page_size}."
            )
        if dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError(
                f"Sparse MQA needs a bf16 or fp8_e4m3 KV cache, got {dtype}."
            )
        self.is_fp8 = is_fp8_kv(dtype)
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
            use_dsa=True,
            kv_lora_rank=2 * SPARSE_MQA_HEAD_DIM,
            qk_rope_head_dim=0,
            index_head_dim=INDEX_HEAD_DIM,
            kv_cache_dim=FP8_ROW_BYTES if self.is_fp8 else 2 * SPARSE_MQA_HEAD_DIM,
            kv_scale_ue8m0=True,
            post_capture_active=post_capture_active,
        )

    def get_kv_rows(self, layer_id: int) -> torch.Tensor:
        self._wait_for_layer(layer_id)
        rows = self.full_kv_pool.get_key_buffer(
            self._transfer_full_attention_id(layer_id)
        )
        return rows.view(torch.uint8) if self.is_fp8 else rows

    def set_kv_rows(
        self, layer_id: int, loc: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> None:
        if self.is_fp8:
            store_sparse_mqa_kv(self.get_kv_rows(layer_id), loc, k, v)
            return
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

    def set_index_k_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        norm: torch.nn.LayerNorm,
    ) -> None:
        store_sparse_mqa_keys(
            self.get_index_k_with_scale_buffer(layer_id),
            loc,
            index_k,
            norm,
        )
