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
    pages_per_chunk = 256
    pipeline_layers = True
    wide_scatter = True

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
        self._packed_indices = torch.arange(
            self.pages_per_chunk * self.layers_per_rank,
            device=self.device_slab.device,
            dtype=torch.long,
        )
        # Initialize the dedicated communicator before serving a cache hit.
        sentinel = self._packed_indices[:1] + self.shard_rank
        verify = sentinel.new_empty(4)
        dist.all_gather_into_tensor(verify, sentinel, group=group)
        if verify.tolist() != list(range(4)):
            raise RuntimeError("MiniMax index rank order mismatch")
        self.m31_index_suffix = f"m31_nvfp4_layers_v1_tp4_r{self.shard_rank}"
        logger.info("MiniMax index storage enabled: %s", self.m31_index_suffix)

    def get_page_buffer_meta(self, indices):
        # Keep the full page stride between physical slots, including when
        # Mooncake requests a non-contiguous subset of previously probed pages.
        ptrs, _ = super().get_page_buffer_meta(indices)
        size = self.layers_per_rank * self.row_bytes
        offset = self.shard_rank * size
        return [ptr + offset for ptr in ptrs], [size] * len(ptrs)

    def _layers_per_wave(self, pages):
        # A full chunk holds 256 * 15 rows per rank. For large restores, spend
        # the same staging budget on more pages and fewer layers. Keep small
        # restores on a single collective. All ranks use the common page count.
        if not self.pipeline_layers or pages <= self.pages_per_chunk:
            return 15
        if pages <= 3 * self.pages_per_chunk:
            return 5
        if pages <= 10 * self.pages_per_chunk:
            return 3
        return 1

    def load_to_device_per_layer_physical(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft=False,
    ):
        if is_draft or not 0 <= layer_id < self.layer_num:
            raise ValueError("Expected a target index layer")
        if layer_id >= self.layers_per_rank or not device_indices.numel():
            return
        width = self._layers_per_wave(device_indices.numel())
        if layer_id % width:
            return
        # For width=1, wave i restores layers i, i+15, i+30 and i+45.
        # Every layer is in place before its own readiness event. Preserve
        # rank-local page order, storage keys and the existing transfer stream.
        limit = self.pages_per_chunk * self.layers_per_rank // width
        rows = self.device_slab.view(4, self.layers_per_rank, -1, self.row_bytes)
        rows = rows[:, layer_id : layer_id + width]
        for pos in range(0, device_indices.numel(), limit):
            end = pos + limit
            src, dst = host_indices[pos:end], device_indices[pos:end]
            local = self._pack_shard(src, layer_id, width)
            packed = local.new_empty((4 * len(src), width, self.row_bytes))
            dist.all_gather_into_tensor(packed, local, group=self.shard_group)
            blocks = packed.view(4, len(src), width, self.row_bytes)
            # The aligned 9216-byte rows are opaque. Copy eight bytes per
            # element without casting the quantized payload or its scales.
            dtype = torch.int64 if self.wide_scatter else torch.uint8
            rows.view(dtype).index_copy_(
                2, dst.long(), blocks.view(dtype).transpose(1, 2)
            )

    def _pack_shard(self, pages, offset, width):
        first = self.shard_rank * self.layers_per_rank + offset
        if not self.device_slab.is_cuda:
            return self.kv_buffer[pages, first : first + width, 0]
        from sglang.kernels.ops.kvcache.nvfp4_hicache import transfer_page_rows

        local = self.device_slab.new_empty((len(pages), width, self.row_bytes))
        # page_first contiguous rows allow one wide row copy per page.
        size = width * self.row_bytes
        ptr = torch.full((1,), local.data_ptr(), dtype=torch.uint64, device=local.device)
        transfer_page_rows(
            self._page_row_tables[0][first : first + 1],
            ptr,
            pages,
            self._packed_indices[: len(pages)].to(pages.dtype),
            host_stride=self._host_stride,
            device_stride=size,
            row_bytes=size,
            load=True,
        )
        return local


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
