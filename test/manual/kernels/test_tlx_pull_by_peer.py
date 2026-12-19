"""8-rank check of the TLX pulled all-gather and all-to-all (communication.tlx_collectives_pull, gfx950) on both of its
kernels: the all-peers one below 1 MiB per peer block and the one-peer-per-program one from 1 MiB. Bitwise vs RCCL for
ragged and 16-byte-multiple sizes, then timing vs RCCL.   Needs 8 gfx950 GPUs:
python test/manual/kernels/test_tlx_pull_by_peer.py"""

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

    ws = tlx_comm.make_workspace(64 << 20, dist.group.WORLD)
    ok = True
    for nbytes in (
        256 << 10,
        (1 << 20) - 16,
        1 << 20,
        3 * (1 << 20) + 16,
        16 << 20,
        32 << 20,
    ):
        g = torch.Generator(device=dev).manual_seed(rank * 31 + nbytes % 997)
        x = ws.input(nbytes, dtype=torch.uint8)
        x.copy_(
            torch.randint(0, 255, (nbytes,), device=dev, dtype=torch.uint8, generator=g)
        )
        out = torch.empty(W * nbytes, device=dev, dtype=torch.uint8)
        tlx_comm.all_gather(x, ws, out)
        ref = torch.empty_like(out)
        dist.all_gather_into_tensor(ref, x.clone())
        ag_ok = torch.equal(out, ref)
        # all-to-all: W blocks of nbytes // W (16-byte multiples)
        blk = nbytes // W // 16 * 16
        xa = ws.input(W * blk, dtype=torch.uint8).view(W, blk)
        outa = torch.empty(W, blk, device=dev, dtype=torch.uint8)
        tlx_comm.all_to_all(xa, ws, outa)
        refa = torch.empty_like(outa)
        dist.all_to_all_single(refa, xa.clone())
        a2a_ok = torch.equal(outa, refa)
        ok &= ag_ok and a2a_ok
        t = bench(lambda: tlx_comm.all_gather(x, ws, out))
        t_rccl = bench(lambda: dist.all_gather_into_tensor(ref, x))
        if rank == 0:
            print(
                f"{nbytes / 2**20:8.3f} MB/rank: all_gather ok={ag_ok} all_to_all ok={a2a_ok} | TLX {t:7.1f} us  RCCL "
                f"{t_rccl:7.1f} us",
                flush=True,
            )
    flags = torch.tensor([int(ok)], device=dev)
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    if rank == 0:
        print("ALL OK" if flags.item() else "FAILURES")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    mp.spawn(run, args=(port,), nprocs=W)
