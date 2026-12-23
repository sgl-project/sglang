# SPDX-License-Identifier: Apache-2.0
"""Experimental TP4 layer sharding for MiniMax M3.1 Mooncake index objects."""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist

from sglang.srt.mem_cache.pool_host.minimax_m3_nvfp4 import (
    MiniMaxM3Nvfp4IndexKPoolHost,
)

logger = logging.getLogger(__name__)


class TP4IndexHost(MiniMaxM3Nvfp4IndexKPoolHost):
    """Retain full L2 rows. Store one contiguous quarter of each page in L3.

    The normal query and transfer MIN reductions see a real index object on
    every rank. They shorten the prefix if any shard is missing. Redistribute
    the packed rows only in the ordered layer-loading loop, never in prefetch
    workers (which may terminate or complete in different orders).
    """

    layers_per_rank = 15
    pages_per_chunk = 1024

    def enable_sharding(self, group):
        if (
            self.layer_num != 60
            or self.layout != "page_first"
            or self.page_size != 128
            or self.row_bytes != 9216
            or self.dtype != torch.uint8
            or len(self.device_rows) != 60
            or dist.get_world_size(group) != 4
        ):
            raise ValueError("Expected M3.1 TP4 packed 60-layer page-first index")
        self.shard_group = group
        self.shard_rank = dist.get_rank(group)
        self.sources = dist.get_process_group_ranks(group)
        self.m31_index_suffix = f"m31_nvfp4_layers_v1_tp4_r{self.shard_rank}"
        logger.info("MiniMax index storage enabled: %s", self.m31_index_suffix)

    def get_page_buffer_meta(self, indices):
        # Keep the full page stride between physical slots, including when
        # Mooncake requests a non-contiguous subset of previously probed pages.
        ptrs, _ = super().get_page_buffer_meta(indices)
        size = self.layers_per_rank * self.row_bytes
        offset = self.shard_rank * size
        return [ptr + offset for ptr in ptrs], [size] * len(ptrs)

    def load_to_device_per_layer_physical(
        self, device_pool, host_indices, device_indices, layer_id, io_backend, *, is_draft=False
    ):
        if is_draft or not 0 <= layer_id < self.layer_num:
            raise ValueError("Expected a target index layer")
        owner = layer_id // self.layers_per_rank
        if self.shard_rank == owner:
            super().load_to_device_per_layer_physical(
                device_pool, host_indices, device_indices, layer_id, io_backend
            )
        # Logical order is shared. Physical slots can differ on every rank.
        # The layer event is recorded by L2TransferEngine after this returns.
        rows = self.device_rows[layer_id]
        for pages in device_indices.split(self.pages_per_chunk):
            if not pages.numel():
                continue
            if self.shard_rank == owner:
                packed = rows.index_select(0, pages)
            else:
                packed = rows.new_empty((pages.numel(), self.row_bytes))
            dist.broadcast(packed, src=self.sources[owner], group=self.shard_group)
            if self.shard_rank != owner:
                rows.index_copy_(0, pages.long(), packed)


def make_index_group(params, pool, storage_backend):
    from sglang.srt.distributed.parallel_state import create_custom_parallel_group
    from sglang.srt.runtime_context import get_disagg, get_memory, get_parallel
    from sglang.srt.utils import is_hip

    memory = get_memory()
    parallel = get_parallel()
    group = params.attn_tp_cache_group or params.tp_cache_group
    if not (
        is_hip()
        and storage_backend == "mooncake"
        and get_disagg().disaggregation_mode == "prefill"
        and memory.hicache_host_memory_mode == "buffer_only"
        and memory.hicache_io_backend == "kernel"
        and memory.hicache_mem_layout == "page_first"
        and getattr(pool, "is_minimax_m3_nvfp4_index", False)
        and pool.head_num == 1
        and pool.head_dim == 128
        and params.pp_size == params.attn_cp_size == parallel.attn_dcp_size == 1
        and parallel.tp_size == 4
        and dist.is_initialized()
        and dist.get_world_size() == 4
        and group is not None
        and dist.get_process_group_ranks(group) == list(range(4))
    ):
        raise ValueError("Index shards need ROCm TP4 M3.1 prefill with buffer-only Mooncake")
    # Keep the transfer stream independent of the model's collectives.
    return create_custom_parallel_group(group_ranks=list(range(4)), backend="nccl")
