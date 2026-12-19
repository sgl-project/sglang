"""8-rank check of the TLX column all-gather (communication.tlx.all_gather_columns, gfx950): bitwise vs torch all_gather +
cat(dim=-1) for BF16 [T, 1024] (the DFlash context fc slices, decode and prefill widths) and FP32 [T, 25256], then
timing at 8 and 16384 rows (CUDA graph)
vs TLX pull + permute copy and vs RCCL all_gather_into_tensor + permute copy.
Needs 8 gfx950 GPUs: python test/manual/kernels/test_tlx_all_gather_columns.py"""

import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

W = 8


def bench(fn, iters=400):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        for _ in range(20):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    dist.barrier()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters // 20):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / iters


def run(rank, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=W, device_id=torch.device("cuda", rank)
    )
    from sglang.kernels.ops.communication import tlx as tlx_comm
    from sglang.kernels.ops.communication.tlx import (
        all_gather_columns,
        all_gather_columns_supported,
    )

    ws = tlx_comm.make_workspace(32 << 20, dist.group.WORLD)
    dev = torch.device("cuda", rank)
    ok = True
    for T, C, dt in (
        (1, 1024, torch.bfloat16),
        (8, 1024, torch.bfloat16),
        (37, 1024, torch.bfloat16),
        (128, 1024, torch.bfloat16),
        (8, 25256, torch.float32),
        (3, 8, torch.bfloat16),
        # From 1 MiB per peer block: the one-peer-per-program kernel (prefill fc slices of a 16K-token chunk).
        (513, 1024, torch.bfloat16),
        (100, 25256, torch.float32),
        (16384, 1024, torch.bfloat16),
    ):
        g = torch.Generator(device=dev).manual_seed(rank * 7 + T)
        local = torch.randn(T, C, device=dev, generator=g).to(dt)
        x = ws.input(T, C, dtype=dt)
        x.copy_(local)
        out = torch.full((T, W * C), float("nan"), device=dev, dtype=dt)
        assert all_gather_columns_supported(x, ws, out)
        all_gather_columns(x, ws, out)
        parts = [torch.empty_like(local) for _ in range(W)]
        dist.all_gather(parts, local)
        same = torch.equal(out, torch.cat(parts, dim=-1))
        ok &= same
        if rank == 0:
            print(f"T={T} C={C} {dt}: bitwise={same}", flush=True)
    T, C = 8, 1024
    x = ws.input(T, C, dtype=torch.bfloat16)
    x.normal_()
    out = torch.empty(T, W * C, device=dev, dtype=torch.bfloat16)
    rm = torch.empty(W * T, C, device=dev, dtype=torch.bfloat16)
    local = torch.randn(T, C, device=dev).bfloat16()
    t1 = bench(lambda: all_gather_columns(x, ws, out))
    t2 = bench(
        lambda: (
            tlx_comm.all_gather(x, ws, rm),
            out.view(T, W, C).copy_(rm.view(W, T, C).transpose(0, 1)),
        )
    )
    t3 = bench(
        lambda: (
            dist.all_gather_into_tensor(rm, local),
            out.view(T, W, C).copy_(rm.view(W, T, C).transpose(0, 1)),
        )
    )
    if rank == 0:
        print(
            f"8x1024 bf16: columns {t1:.1f} us, TLX pull + permute {t2:.1f} us, RCCL + permute {t3:.1f} us",
            flush=True,
        )
    T = 16384
    x = ws.input(T, C, dtype=torch.bfloat16)
    x.normal_()
    out = torch.empty(T, W * C, device=dev, dtype=torch.bfloat16)
    rm = torch.empty(W * T, C, device=dev, dtype=torch.bfloat16)
    local = torch.randn(T, C, device=dev).bfloat16()
    t1 = bench(lambda: all_gather_columns(x, ws, out))
    t3 = bench(
        lambda: (
            dist.all_gather_into_tensor(rm, local),
            out.view(T, W, C).copy_(rm.view(W, T, C).transpose(0, 1)),
        )
    )
    if rank == 0:
        print(
            f"16384x1024 bf16: columns {t1:.1f} us, RCCL + permute {t3:.1f} us",
            flush=True,
        )
    f = torch.tensor([int(ok)], device=dev)
    dist.all_reduce(f, op=dist.ReduceOp.MIN)
    if rank == 0:
        print("ALL OK" if f.item() else "MISMATCH", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    mp.spawn(run, args=(port,), nprocs=W)
