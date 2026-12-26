"""Backend-independent MLA broadcast adapter for external cache linkers."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.mla_host_dedup import MLAHostDedupBroadcaster
from sglang.srt.utils import get_device_module

device_module = get_device_module()


class LinkerMLADedupBroadcaster(MLAHostDedupBroadcaster):
    """Adapt hybrid pool geometry to HiCache's existing broadcast primitive.

    Native MLA/DSA pools can use MLAHostDedupBroadcaster directly. This adapter
    covers multiple physical pools and sparse layers (e.g. DSV4). The caller
    must provide the same pools and logical page order on all ranks; only
    physical slots may differ. The caller orders source writes before the
    broadcast and consumption after it.
    """

    @classmethod
    def build(cls, device_pool, tp_group, attn_tp_group, *, kv_sharded: bool):
        if kv_sharded:
            # Shard ranks own different pages, so each attention-TP group
            # needs its own reader even without attention DP.
            tp_group, attn_tp_group = attn_tp_group, None
        return super().build(device_pool, tp_group, attn_tp_group)

    def __init__(self, pool_group, group, src_global_rank):
        if not pool_group.rank_replicated:
            raise ValueError("Linker broadcasts require rank-replicated pools.")
        self.pools = pool_group.entry_map
        self.buffers = {
            name: [
                [buf.view(torch.uint8).view(buf.shape[0], -1) for buf in component]
                for component in pool.components
            ]
            for name, pool in self.pools.items()
        }
        first = next(iter(self.buffers.values()))[0][0]
        # Reuse HiCache's allocation and token-based chunk budget, even when
        # the physical buffers store page rows rather than individual tokens.
        bytes_per_token = max(
            (size + pool.page_size - 1) // pool.page_size
            for pool in self.pools.values()
            for component in pool.buffer_meta
            for _, _, size in component
        )
        super().__init__(
            SimpleNamespace(
                device=first.device,
                layer_num=pool_group.num_layers,
                kv_cache_dim=bytes_per_token,
                kv_buffer=[first],
            ),
            group,
            src_global_rank,
        )
        self.is_src = torch.distributed.get_rank(group) == 0
        # A physical page cannot be split into smaller rows by _bcast_layer.
        max_row_bytes = max(
            buf.shape[1]
            for components in self.buffers.values()
            for component in components
            for buf in component
        )
        self.kv_staging.resize_(max(self.kv_staging.numel(), max_row_bytes))

    def prepare_broadcast(self, indices_by_pool, load_stream):
        """Map already-translated device slots to each physical pool's rows."""
        prepared = {}
        for name, indices in indices_by_pool.items():
            pool = self.pools[name]
            # The allocator has already supplied page-aligned slots. Form
            # their rows on-device so a host read cannot drain the load stream.
            if indices.is_cuda:
                indices.record_stream(load_stream)
            starts = indices.flatten()[:: pool.page_size].to(
                device=self.device, dtype=torch.int64, non_blocking=True
            )
            if pool._row_span == 1:
                rows = starts // pool.page_size
            else:
                offsets = torch.arange(pool._row_span, device=starts.device)
                rows = (starts[:, None] + offsets).flatten()
            prepared[name] = super().prepare_broadcast(rows, load_stream)
        return prepared

    def broadcast_loaded_layer(self, layer_id, prepared):
        for name, pool in self.pools.items():
            mapped = pool.layer_mapping.get(layer_id)
            if mapped is None or name not in prepared:
                continue
            indices, _ = prepared[name]
            if indices.is_cuda:
                indices.record_stream(device_module.current_stream())
            # A packed draft maps extra buffers onto a target layer.
            for index in [mapped] if isinstance(mapped, int) else mapped:
                for buffers in self.buffers[name]:
                    self._bcast_layer(
                        buffers,
                        self.kv_staging,
                        indices,
                        buffers[index].shape[1],
                        index,
                    )
