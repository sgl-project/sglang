# Copyright 2023-2025 SGLang Team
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
# ==============================================================================
from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.attention.rope import FusedSetKVBufferArg
from sglang.srt.layers.attention.kv_shard_hooks import get_kv_shard_pool
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.layout.paged_view import paged_kv_view
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_kv_layers,
    get_token_to_kv_pool,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_cuda, is_hip

_is_cuda = is_cuda()
_is_hip = is_hip()


def enable_fused_set_kv_buffer(
    forward_batch: ForwardBatch,
    *,
    cp_active: Optional[bool] = None,
    kv_sharded: Optional[bool] = None,
):
    """CUDA needs a bfloat16 NHD KV cache; HIP takes bf16/fp16/fp8, including SHUFFLE 5D pools."""
    # The fused RoPE writer cannot localize DCP slots or filter token owners.
    if get_parallel().dcp_enabled:
        return False
    pool = get_token_to_kv_pool()
    return (
        _is_cuda
        and pool.dtype == torch.bfloat16
        and not getattr(pool, "use_hnd", False)
        and getattr(pool, "kv_cache_layout", None) in (None, "nhd")
        and pool.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is None
        and not (
            get_kv_shard_pool(pool) is not None if kv_sharded is None else kv_sharded
        )
        and not (is_cp_active(forward_batch) if cp_active is None else cp_active)
        and getattr(forward_batch, "dcp_kv_mask", None) is None
    ) or (
        _is_hip
        and getattr(forward_batch, "dcp_kv_mask", None) is None
        and not _window_writes_translated(pool)
    )


def _window_writes_translated(pool) -> bool:
    """A unified pool's window layers write at ids only the pool derives; the fused
    store maps window slots through `full_to_swa_index_mapping`, which it lacks."""
    router = pool.layer_router
    window = router.sub_pool(IdSpaceKind.SLIDING_WINDOW)
    return window is not None and router.view(window.name).requires_physical_write_loc


def create_fused_set_kv_buffer_arg(
    value: torch.Tensor,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
):
    layer_id = layer.layer_id
    token_to_kv_pool = get_token_to_kv_pool()
    kv = get_kv_layers().read(layer_id)
    k_buffer, v_buffer = kv.key(), kv.value()

    if not _is_hip:
        assert layer.k_scale is None and layer.v_scale is None, "scale not supported"
        return FusedSetKVBufferArg(
            value=value,
            k_buffer=k_buffer.view(k_buffer.shape[0], -1),
            v_buffer=v_buffer.view(v_buffer.shape[0], -1),
            cache_loc=forward_batch.out_cache_loc,
        )
    else:
        page_size = token_to_kv_pool.page_size
        # A non-hybrid pool has no full->SWA remap; None writes at out_cache_loc.
        full_to_swa = (
            token_to_kv_pool.full_to_swa_index_mapping
            if token_to_kv_pool.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW)
            is not None
            else None
        )
        slot_mapping_swa = (
            full_to_swa.long()
            if layer.sliding_window_size > 0 and full_to_swa is not None
            else None
        )
        # SHUFFLE 5D pools go in raw (flash_layout=False); NHD pools need the paged view.
        if k_buffer.ndim == 5:
            key_cache = k_buffer
            value_cache = v_buffer
        else:
            key_cache = paged_kv_view(
                k_buffer, page_size, layer.tp_k_head_num, layer.qk_head_dim
            )
            value_cache = paged_kv_view(
                v_buffer, page_size, layer.tp_v_head_num, layer.v_head_dim
            )
        return {
            "v": value.view(-1, layer.tp_v_head_num, layer.v_head_dim),
            "k_scale": layer.k_scale,
            "v_scale": layer.v_scale,
            "key_cache": key_cache,
            "value_cache": value_cache,
            "slot_mapping": forward_batch.out_cache_loc,
            "swa_slot_mapping": slot_mapping_swa,
        }
