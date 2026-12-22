"""CPU-only TP4 DirectLinker storage check with an in-memory object map.

Run from the SGLang checkout with PYTHONPATH=python. Four local Gloo ranks
use the linker's production object names and byte ranges. This measures
serialized payload size only. No model weights, GPUs or RDMA are involved.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import msa_v1_page_row_bytes
from sglang.srt.mem_cache.storage.mooncake_store.minimax_index import configure_index
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    _storage_sharing,
    _storage_suffix,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore

TP = 4
PAGE = 128


def make_entry(name, rank, layers, width):
    # Make index pages identical across ranks. KV and draft must never alias.
    seed = 41 if name == PoolName.INDEXER else 101 + rank
    gen = torch.Generator().manual_seed(seed)
    slab = torch.randint(256, (layers, 2, width), dtype=torch.uint8, generator=gen)
    pool = SimpleNamespace(
        is_minimax_m3_nvfp4_index=name == PoolName.INDEXER,
        head_num=1,
        head_dim=128,
        layer_num=layers,
        row_bytes=width,
        slab=slab,
    )
    return DevicePoolEntry(
        name=name,
        indices_from_pool=PoolName.KV,
        device_pool=pool,
        components=[slab.unbind(0)],
        layer_mapping={i: i for i in range(layers)},
        page_size=PAGE,
        rows_are_pages=True,
    )


def check(rank, shared):
    kv_width, index_width = msa_v1_page_row_bytes(1, 128, 128, PAGE)
    # One 128-token page per layer, with draft K/V packed into each row.
    pools = {
        PoolName.KV: make_entry(PoolName.KV, rank, 60, kv_width),
        PoolName.INDEXER: make_entry(PoolName.INDEXER, rank, 60, index_width),
        PoolName.DRAFT: make_entry(PoolName.DRAFT, rank, 5, 2 * 128 * PAGE),
    }
    store = MooncakeStore.__new__(MooncakeStore)
    store.registered_pools = pools
    store.config_prefix = "synthetic"
    store.unified_suffixes = None
    store.mla_suffix = _storage_suffix(
        rank_replicated=False, tp_rank=rank, attn_cp_rank=0, pp_rank=0
    )
    store.config = SimpleNamespace(
        master_address_for_rank=lambda _: "local",
        tenant_id="test",
        standalone_storage=False,
    )
    if shared:
        configure_index(
            "shared",
            pools[PoolName.INDEXER],
            store,
            tp_rank=rank,
            tp_size=TP,
            tp_group=dist.group.WORLD,
            plain_tp=True,
        )
    store.pool_suffixes, writers, _ = _storage_sharing(
        pools,
        rank_replicated=False,
        tp_rank=rank,
        tp_size=TP,
        attn_cp_rank=0,
        pp_rank=0,
        offload_owner=True,
        dcp_size=1,
        dcp_rank=0,
    )
    objects, expected = {}, {}
    slots = torch.cat((torch.arange(PAGE, 2 * PAGE), torch.arange(PAGE)))
    for name, entry in pools.items():
        transfer = PoolTransfer(name, host_indices=slots, keys=["page-b", "page-a"])
        keys, mult = store._get_hybrid_page_component_keys(transfer.keys, transfer)
        keys = store._tag_keys(keys)
        ptrs, sizes = store._build_pool_buffer_meta(entry, slots, keys, mult, None)
        slab = entry.device_pool.slab
        for key, row, addresses, lengths in zip(keys, [1, 0], ptrs, sizes, strict=True):
            assert addresses == [layer[row].data_ptr() for layer in slab]
            payload = slab[:, row].contiguous().numpy().tobytes()
            assert sum(lengths) == len(payload)
            expected[key] = payload
            if name in writers:
                objects[key] = payload
    per_rank = [None] * TP
    dist.all_gather_object(per_rank, objects)
    merged = {key: value for shard in per_rank for key, value in shard.items()}
    assert len(merged) == sum(map(len, per_rank)) == (18 if shared else 24)
    assert all(merged[key] == value for key, value in expected.items())
    return sum(map(len, merged.values())) // 2


def run(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=TP,
        timeout=timedelta(seconds=90),
    )
    try:
        private, shared = check(rank, False), check(rank, True)
        assert (private, shared) == (7290880, 5632000)
        if rank == 0:
            print(json.dumps(dict(private_bytes=private, shared_bytes=shared)))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(run, args=(f"file://{tmp}/init",), nprocs=TP)
