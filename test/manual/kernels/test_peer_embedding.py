"""8-rank check of communication.peer_embedding (gfx950): bitwise vs reduce-scatter / all-reduce of zero-padded
local lookups at the Muse shard (25256 x 8192 BF16 per rank), for a 16384-token SP prefill (each rank its 2048-row
shard, with padding ids) and an 8-row decode (every rank all rows); timing vs RCCL reduce-scatter (prefill).
Needs 8 gfx950 GPUs: python test/manual/kernels/test_peer_embedding.py"""

import os
import socket

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import torch.multiprocessing as mp

W, S, H = 8, 25256, 8192
V = W * S


def bench(fn, iters=50):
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
    from sglang.kernels.ops.communication.peer_embedding import peer_embedding

    g = torch.Generator(device=dev).manual_seed(rank)
    table = symm_mem.empty((S, H), dtype=torch.bfloat16, device=dev)
    table.copy_(torch.randn(S, H, device=dev, generator=g).bfloat16())
    handle = symm_mem.rendezvous(table, group=dist.group.WORLD)
    ptrs = torch.tensor(handle.buffer_ptrs, device=dev, dtype=torch.int64)

    def local(ids):
        m = (ids >= rank * S) & (ids < (rank + 1) * S)
        out = table[(ids - rank * S).clamp(0, S - 1)]
        return out * m[:, None]

    ok = True
    # SP prefill: 16380 real tokens padded to 16384 with -1, each rank its 2048-row shard.
    gi = torch.Generator(device=dev).manual_seed(123)
    T = 16384
    ids = torch.randint(0, V, (T,), device=dev, generator=gi)
    ids[-4:] = -1
    R = T // W
    mine = ids[rank * R : (rank + 1) * R]
    out = peer_embedding(mine, ptrs, S, V, H)
    part = local(ids)
    ref = torch.empty(R, H, device=dev, dtype=torch.bfloat16)
    dist.reduce_scatter_tensor(ref, part)
    same = torch.equal(out, ref)
    ok &= same
    # Decode: every rank looks up all 8 rows.
    dids = torch.randint(0, V, (8,), device=dev, generator=gi)
    dout = peer_embedding(dids, ptrs, S, V, H)
    dref = local(dids)
    dist.all_reduce(dref)
    same2 = torch.equal(dout, dref)
    ok &= same2
    if rank == 0:
        print(f"prefill shard bitwise={same}  decode bitwise={same2}", flush=True)
    t_peer = bench(lambda: peer_embedding(mine, ptrs, S, V, H))
    t_rs = bench(lambda: dist.reduce_scatter_tensor(ref, part))
    t_lk = bench(lambda: local(ids))
    if rank == 0:
        print(
            f"16384-token prefill: peer gather {t_peer:.1f} us vs RCCL reduce-scatter {t_rs:.1f} us "
            f"(+ the local lookup {t_lk:.1f} us)",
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
