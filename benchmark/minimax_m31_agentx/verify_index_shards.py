"""TP4 packed index restore check. Run with torchrun --nproc-per-node=4."""

import argparse
import datetime
import os
import socket
import statistics
import subprocess
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.pool_host.minimax_m3_index_shards import TP4IndexHost
from sglang.srt.mem_cache.pool_host.minimax_m3_nvfp4 import (
    MiniMaxM3Nvfp4IndexKPoolHost,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore


def build(kind, slab, group):
    # Bypass the production memory budget and allocate only the test pages.
    p = kind.__new__(kind)
    p.layout, p.dtype = "page_first", torch.uint8
    p.page_size, p.row_bytes, p.layer_num = 128, 9216, 60
    p.pin_memory = slab.is_cuda
    p.device_slab = slab
    p.device_rows = slab.unbind(0)
    p.kv_buffer = torch.empty(
        (slab.shape[1], 60, 1, 9216), dtype=p.dtype, pin_memory=p.pin_memory
    )
    p._init_page_row_transfer()
    if isinstance(p, TP4IndexHost):
        p.enable_sharding(group)
    return p


def check_keys(pool, rank):
    s = MooncakeStore.__new__(MooncakeStore)
    s.registered_pools = {PoolName.INDEXER: pool}
    s.unified_suffixes = None
    s.mla_suffix = ""
    keys, mult = s._get_hybrid_page_component_keys(
        ["test"], PoolTransfer(name=PoolName.INDEXER)
    )
    assert mult == 1 and keys == [f"test_m31_nvfp4_layers_v1_tp4_r{rank}_indexer"]
    pages = torch.tensor([2, 0, 1])
    slots = (pages[:, None] * 128 + torch.arange(128)).reshape(-1)
    ptrs, sizes = pool.get_page_buffer_meta(slots)
    assert sizes == [138240] * 3
    assert ptrs == [
        pool.kv_buffer.data_ptr() + i * 552960 + rank * 138240 for i in pages.tolist()
    ]


def check_store(pool, hp, rank):
    """One process-local TCP master per rank. Exercise real host buffer offsets."""
    from mooncake.store import MooncakeDistributedStore

    with socket.socket() as a, socket.socket() as b:
        a.bind(("127.0.0.1", 0))
        b.bind(("127.0.0.1", 0))
        port, metrics = a.getsockname()[1], b.getsockname()[1]
    server = subprocess.Popen(
        [
            "mooncake_master",
            "--rpc_address=127.0.0.1",
            f"--rpc_port={port}",
            "--metrics_host=127.0.0.1",
            f"--metrics_port={metrics}",
            "--rpc_thread_num=2",
            "--memory_allocator=offset",
            "--default_kv_lease_ttl=500",
        ],
        stdout=subprocess.DEVNULL,
    )
    native = MooncakeDistributedStore()
    try:
        for _ in range(100):
            if server.poll() is not None:
                raise RuntimeError("Mooncake master exited")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            raise TimeoutError("master readiness")
        rc = native.setup(
            "127.0.0.1", "P2PHANDSHAKE", 128 << 20, 32 << 20,
            "tcp", "", f"127.0.0.1:{port}"
        )
        assert rc == 0
        s = MooncakeStore.__new__(MooncakeStore)
        s.registered_pools = {PoolName.INDEXER: pool}
        s.unified_suffixes, s.mla_suffix = None, ""
        s.store, s.config_prefix = native, "tp4-test"
        s._use_group_semantics = False
        s.use_probe_key = False
        # Isolate the index by assuming every main KV page was available.
        s.mem_pool_host = SimpleNamespace(kv_buffer=None)
        s.register_buffer(pool.kv_buffer)
        try:
            keys = [f"page-{i}" for i in range(len(hp))]
            slots = (hp[:, None] * 128 + torch.arange(128)).flatten()
            tr = PoolTransfer(PoolName.INDEXER, keys=keys, host_indices=slots)
            assert all(s._batch_io_v2([tr], is_set=True)[PoolName.INDEXER])
            trial = list(keys)
            if rank == 2:
                trial[17] = "missing"
            local = s.batch_exists_v2(trial, [tr], probe=False).kv_hit_pages
            assert local == (17 if rank == 2 else len(hp))
            agreed = torch.tensor(local, device=pool.device_slab.device)
            dist.all_reduce(agreed, op=dist.ReduceOp.MIN)
            assert agreed.item() == 17
            pool.kv_buffer.fill_(211)
            assert all(s._batch_io_v2([tr], is_set=False)[PoolName.INDEXER])
            if rank == 0:
                print("STORE_PASS missing_rank=2 prefix=17", flush=True)
        finally:
            native.unregister_buffer(pool.kv_buffer.data_ptr())
    finally:
        try:
            native.close()
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def bench_pipeline(group, rank, device):
    # The live large-restore median was about 1.29M tokens. Time just the
    # index transfer in isolation, with different physical slots per rank.
    count = 10080
    slab = torch.empty((60, count, 9216), device=device, dtype=torch.uint8)
    pool = build(TP4IndexHost, slab, group)
    rng = torch.Generator().manual_seed(411 + rank)
    hp = torch.randperm(count, generator=rng).to(device)
    dp = torch.randperm(count, generator=rng).to(device)
    # Distinct byte patterns identify the source layer and logical page.
    host = pool.kv_buffer[:, 15 * rank : 15 * (rank + 1), 0]
    hp_cpu = hp.cpu()
    for i in range(15):
        host[hp_cpu, i] = (
            torch.arange(count)[:, None] + 37 * (15 * rank + i)
        ).to(torch.uint8)
    for n in (1024, count):
        for piped, wide in ((False, False), (False, True), (True, False), (True, True)):
            pool.pipeline_layers, pool.wide_scatter = piped, wide
            samples = []
            slab.fill_(77)
            for rep in range(8):
                start, first, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                torch.cuda.synchronize()
                dist.barrier(device_ids=[rank])
                start.record()
                for layer in range(60):
                    pool.load_to_device_per_layer_physical(
                        None, hp[:n], dp[:n], layer, "kernel"
                    )
                    if layer == 0:
                        first.record()
                    if rep == 0:
                        # Read at this layer's publication boundary. A final
                        # slab check alone would miss late writes.
                        expected = (torch.arange(n, device=device) + 37 * layer).byte()
                        assert torch.equal(slab[layer, dp[:n], 0], expected)
                        assert torch.equal(slab[layer, dp[:n], -1], expected)
                end.record()
                end.synchronize()
                if rep:
                    samples.append((start.elapsed_time(first), start.elapsed_time(end)))
            times = torch.tensor(samples, device=device)
            dist.all_reduce(times, op=dist.ReduceOp.MAX)
            first_ms, total_ms = times.median(dim=0).values.tolist()
            if rank == 0:
                print(
                    f"INDEX_WAVE_PASS pages={n} pipeline={int(piped)} wide={int(wide)} "
                    f"first_ms={first_ms:.3f} total_ms={total_ms:.3f}", flush=True
                )


def run(cpu, native, pipeline=False):
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cpu" if cpu else f"cuda:{rank}")
    if not cpu:
        torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    backend = "gloo" if cpu else "nccl"
    dist.init_process_group(backend, timeout=datetime.timedelta(seconds=150))
    assert dist.get_world_size() == 4
    group = dist.new_group(ranks=list(range(4)), backend=backend)
    slab = torch.empty((60, 260, 9216), device=device, dtype=torch.uint8)
    full = build(MiniMaxM3Nvfp4IndexKPoolHost, slab, group)
    part = build(TP4IndexHost, slab, group)
    check_keys(part, rank)
    rng = torch.Generator().manual_seed(324)
    reference = torch.randint(256, (256, 60, 9216), dtype=torch.uint8, generator=rng)
    hp = torch.randperm(260, generator=torch.Generator().manual_seed(10 + rank))[:256]
    dp = torch.randperm(260, generator=torch.Generator().manual_seed(30 + rank))[:256]
    full.kv_buffer[hp, :, 0] = reference
    part.kv_buffer.fill_(211)
    layers = slice(15 * rank, 15 * (rank + 1))
    part.kv_buffer[hp, layers, 0] = reference[:, layers]
    if native:
        check_store(part, hp, rank)
    hp, dp = hp.to(device), dp.to(device)

    def restore(pool, n):
        for layer in range(60):
            pool.load_to_device_per_layer_physical(
                None, hp[:n], dp[:n], layer, "kernel"
            )

    for n in (1, 33, 256):
        for pool in (full, part):
            # Exercise chunk boundaries and non-contiguous local allocations.
            pool.pages_per_chunk = 16
            slab.fill_(77)
            for layer in range(60):
                pool.load_to_device_per_layer_physical(
                    None, hp[:n], dp[:n], layer, "kernel"
                )
                assert torch.equal(slab[layer, dp[:n]].cpu(), reference[:n, layer])
            rows = slab.index_select(1, dp[:n]).transpose(0, 1).cpu()
            assert torch.equal(rows, reference[:n]), (rank, n, type(pool))
            if n < 256:
                assert (slab[:, dp[n]] == 77).all()
            pool.pages_per_chunk = 256
            slab.fill_(77)
            restore(pool, n)
            rows = slab.index_select(1, dp[:n]).transpose(0, 1).cpu()
            assert torch.equal(rows, reference[:n]), (rank, n, type(pool), "timed")
        if rank == 0:
            print(f"SHARD_PASS pages={n} layers=60 bytes_per_page=552960", flush=True)
        if cpu:
            continue
        for pool in (full, part):
            restore(pool, n)
            torch.cuda.synchronize()
            dist.barrier(device_ids=[rank])
            samples = []
            for _ in range(9):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                restore(pool, n)
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end))
            times = torch.tensor(samples, device=device)
            dist.all_reduce(times, op=dist.ReduceOp.MAX)
            if rank == 0:
                median = statistics.median(times.tolist())
                print(
                    f"RESTORE pages={n} pool={type(pool).__name__} median_ms={median:.3f}",
                    flush=True,
                )
    if pipeline and not cpu:
        bench_pipeline(group, rank, device)
    dist.destroy_process_group(group)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--pipeline", action="store_true")
    args = parser.parse_args()
    run(args.cpu, args.native, args.pipeline)
