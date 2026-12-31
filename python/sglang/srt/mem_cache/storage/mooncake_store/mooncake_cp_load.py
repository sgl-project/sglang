"""Layer-wise restore of replicated DeepSeek-V4.1 pages over attention CP."""

from __future__ import annotations

import torch
import torch.distributed as dist

from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.runtime_context import get_disagg, get_parallel

# _dsv4_low_ratio_regions stores globally ordered compression outputs.
# SWA, including packed draft buffers, still belongs to each CP rank.
_REPLICATED = {
    PoolName.DEEPSEEK_V4_C1,
    PoolName.DEEPSEEK_V4_C1_INDEXER,
    PoolName.DEEPSEEK_V4_C1_INDEXER_SCALE,
    PoolName.DEEPSEEK_V4_C2,
    PoolName.DEEPSEEK_V4_C2_INDEXER,
    PoolName.DEEPSEEK_V4_C2_INDEXER_SCALE,
}
# Bound each all-gather allocation independently of the restored prefix length.
_GATHER_BYTES = 16 << 20


def cp_load_topology(params, pools, *, tp_size, load_mode, staged):
    parallel = get_parallel()
    if not (
        params.attn_cp_size > 1
        and tp_size == params.pp_size == parallel.attn_dcp_size == 1
        and parallel.enable_prefill_cp
        and parallel.cp_strategy == "interleave"
        and parallel.cp_kv_layout is None
        and not parallel.enable_dsa_cache_layer_split
        and check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED)
        and get_disagg().disaggregation_mode == "null"
        and load_mode == "layer_wise"
        and not staged
        and _REPLICATED.intersection(pools)
        and all(pool.placement is None for pool in pools.values())
    ):
        raise ValueError(
            "cp_striped_load requires unsharded DeepSeek-V4.1 layer-wise reads "
            "with eager interleave CP, attention TP=PP=DCP=1 and no staging."
        )
    layout = {
        name: (pool.layer_mapping, [n for _, _, n in pool.buffer_meta[0]])
        for name, pool in pools.items()
        if name in _REPLICATED
    }
    return parallel.attn_cp_group, layout


def cp_load_plans_match(group, digest: bytes) -> bool:
    # The digest has a fixed length, so even an empty batch needs just one
    # collective. An object gather would exchange lengths separately.
    local = torch.tensor(list(digest), dtype=torch.uint8, device="cpu")
    gathered = local.new_empty((group.world_size, len(digest)))
    all_gather_single(gathered.view(-1), local, group=group.cpu_group)
    return torch.equal(gathered, local.expand_as(gathered))


class CPStripedLoad:
    def __init__(self, group, pools):
        self.group = group
        self.pools = pools
        self.next_layer = 0
        self.failed = False
        self.chunks = {}
        self.stream = None

    def partition(self, batches, layer_groups):
        # The first successful layer future publishes both the read groups and
        # the destination chunks to the forward thread.
        self.layer_groups = iter(layer_groups)
        size = self.group.world_size
        rank = self.group.rank_in_group
        for name, (keys, rows) in batches.items():
            if name not in _REPLICATED:
                continue
            # The store suffix can differ across CP ranks. Assign owners by
            # first occurrence in the agreed logical order, never by local slot.
            by_slot = {}
            for key, row in zip(keys, rows, strict=True):
                if by_slot.setdefault(row, key) != key:
                    raise ValueError("Conflicting keys for a CP restore slot.")
            targets = {}
            for row, key in by_slot.items():
                targets.setdefault(key, []).append(row)
            unique = list(targets)
            owned = unique[rank::size]
            sources = [targets[key][0] for key in owned]
            batches[name] = owned, sources
            row_bytes = max(n for _, _, n in self.pools[name].buffer_meta[0])
            step = max(1, _GATHER_BYTES // (size * row_bytes))
            chunks = self.chunks[name] = []
            for start in range(0, len(unique), step * size):
                keys = unique[start : start + step * size]
                width = -(-len(keys) // size)
                # Order destinations like the rank-major gather. Full stripes
                # without repeated keys need no intermediate reordering copy.
                dst, offsets = [], []
                for owner in range(size):
                    for i, key in enumerate(keys[owner::size]):
                        dst.extend(targets[key])
                        offsets.extend([owner * width + i] * len(targets[key]))
                first = start // size
                indices = [sources[first : first + width], dst]
                if len(dst) != len(keys) or len(keys) != width * size:
                    indices.append(offsets)
                tensors = [
                    torch.tensor(x, dtype=torch.long, device="cpu") for x in indices
                ]
                chunks.append((width, tensors))

    def gather_through(self, threshold, futures):
        # A later wait (or the final drain) can run on a different stream.
        if self.stream is not None:
            current = torch.cuda.current_stream(self.stream.device)
            if current != self.stream:
                current.wait_stream(self.stream)
                self.stream = current
        while self.next_layer <= threshold and not self.failed:
            # The worker resolves a group only after all its I/O has drained.
            # All ranks must skip the same collectives on a short or failed read.
            landed = futures[self.next_layer].exception() is None
            ok = torch.tensor([landed], dtype=torch.int, device="cpu")
            dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
            if not ok.item():
                self.failed = True
                return
            layers = next(self.layer_groups)
            for layer in layers:
                for name, chunks in self.chunks.items():
                    pool = self.pools[name]
                    mapped = pool.layer_mapping.get(layer)
                    if mapped is not None:
                        self._gather(pool.kv_buffer[mapped], chunks)
            self.next_layer = layers.stop

    def _gather(self, buffer, chunks):
        rows = buffer.view(torch.uint8).view(buffer.shape[0], -1)
        if buffer.is_cuda and self.stream is None:
            self.stream = torch.cuda.current_stream(buffer.device)
        for width, indices in chunks:
            if indices[0].device != buffer.device:
                indices[:] = [t.to(buffer.device, non_blocking=True) for t in indices]
            if self.stream is not None:
                for tensor in indices:
                    tensor.record_stream(self.stream)
            src, dst = indices[:2]
            if len(src) == width:
                local = rows.index_select(0, src)
            else:
                local = rows.new_zeros((width, rows.shape[1]))
                torch.index_select(rows, 0, src, out=local[: len(src)])
            gathered = rows.new_empty((width * self.group.world_size, rows.shape[1]))
            all_gather_single(gathered, local, group=self.group.device_group)
            if len(indices) == 2:
                rows.index_copy_(0, dst, gathered)
                continue
            # One shared prefix may fan out to many more slots than unique pages.
            step = max(1, _GATHER_BYTES // rows.shape[1])
            for start in range(0, len(dst), step):
                chunk = slice(start, start + step)
                rows.index_copy_(
                    0, dst[chunk], gathered.index_select(0, indices[2][chunk])
                )
