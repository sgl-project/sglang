"""8-rank check of the TLX push all-gather (communication.tlx_push_all_gather, gfx950): bitwise vs RCCL all_gather for
0.03-24 MB per rank (pieces larger than the 8 MB slot take several launches), back-to-back calls whose outputs stay
live, then timing vs the TLX pull and RCCL.   Needs 8 gfx950 GPUs: python test/manual/kernels/test_tlx_push_all_gather.py
"""

import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

W = 8


def bench(fn, iters=30):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / iters


def run(rank, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=W, device_id=dev)
    from sglang.kernels.ops.communication import tlx as tlx_comm
    from sglang.kernels.ops.communication.tlx_push_all_gather import (
        PushGatherWorkspace,
        push_all_gather,
        push_all_gather_supported,
    )

    ws = PushGatherWorkspace(8 << 20, dist.group.WORLD)
    ok = True
    outs = []
    for nbytes in (
        32 << 10,
        1 << 20,
        (8 << 20) - 4096,
        8 << 20,
        24 << 20,
        3 * (1 << 20) + 16,
    ):
        g = torch.Generator(device=dev).manual_seed(rank * 31 + nbytes % 997)
        x = torch.randint(0, 255, (nbytes,), device=dev, dtype=torch.uint8, generator=g)
        out = torch.empty(W * nbytes, device=dev, dtype=torch.uint8)
        assert push_all_gather_supported(x, ws, out)
        push_all_gather(x, ws, out)
        ref = torch.empty_like(out)
        dist.all_gather_into_tensor(ref, x)
        outs.append((out, ref))
    for i, (out, ref) in enumerate(outs):
        same = torch.equal(out, ref)
        ok &= same
        if rank == 0:
            print(f"case {i} ({ref.numel() // W} B/rank): bitwise={same}", flush=True)
    pull_ws = tlx_comm.make_workspace(16 << 20, dist.group.WORLD)
    for mb in (1, 4, 8, 16):
        n = mb << 20
        x = torch.empty(n, device=dev, dtype=torch.uint8)
        out = torch.empty(W * n, device=dev, dtype=torch.uint8)
        staged = pull_ws.input(n // 2).view(torch.uint8)
        t_push = bench(lambda: push_all_gather(x, ws, out))
        t_pull = bench(lambda: tlx_comm.all_gather(staged, pull_ws, out))
        t_rccl = bench(lambda: dist.all_gather_into_tensor(out, x))
        if rank == 0:
            print(
                f"{mb:3} MB/rank: push {t_push:7.1f} us, pull {t_pull:7.1f} us, RCCL {t_rccl:7.1f} us",
                flush=True,
            )
    f = torch.tensor([int(ok)], device=dev)
    dist.all_reduce(f, op=dist.ReduceOp.MIN)
    if rank == 0:
        print("ALL OK" if f.item() else "MISMATCH", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    mp.spawn(run, args=(port,), nprocs=W)
