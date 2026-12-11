"""8-rank check of the vendored tlx.ops mm_all_reduce_norm_residual_norm (gfx950): bitwise vs the unfused chain (TLX mm
partial, FP32 rank-order sum rounded to BF16, norm_residual_norm) at 1-64 rows, then timing at 8 rows vs TLX mm + TLX
one-stage all-reduce + norm_residual_norm.   Needs 8 gfx950 GPUs: python test/manual/kernels/test_tlx_mm_all_reduce_norm_residual_norm.py"""

import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

H, K, W = 8192, 1024, 8


def run(rank, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=W, device_id=torch.device("cuda", rank)
    )
    from sglang.kernels.ops.communication import (
        tlx_mm_all_reduce_norm_residual_norm as f1,
    )
    from sglang.kernels.ops.gemm.tlx import linear
    from sglang.kernels.ops.layernorm.tlx import norm_residual_norm

    ws = f1.Workspace(H)
    dev = torch.device("cuda", rank)
    ok = True
    for T in (1, 8, 16, 37, 64):
        g = torch.Generator(device=dev).manual_seed(
            1000 + T
        )  # shared: stream and norm weights
        gr = torch.Generator(device=dev).manual_seed(
            rank * 97 + T
        )  # per rank: x and weight columns
        stream = torch.randn(T, H, device=dev, generator=g) * 4
        post_w = (1 + 0.1 * torch.randn(H, device=dev, generator=g)).bfloat16()
        pre_w = (1 + 0.1 * torch.randn(H, device=dev, generator=g)).bfloat16()
        alpha = torch.rand(H, device=dev, generator=g)
        beta = torch.rand(H, device=dev, generator=g)
        x = torch.randn(T, K, device=dev, generator=gr).bfloat16()
        w = (torch.randn(H, K, device=dev, generator=gr) * 0.03).bfloat16()
        kw = dict(
            post_weight=post_w,
            post_norm_input_scale=True,
            pre_weight=pre_w,
            alpha=alpha,
            beta=beta,
            post_eps=1e-6,
            pre_eps=1e-6,
            pre_norm_bf16=False,
        )
        out, new_stream, _, _ = f1.mm_all_reduce_norm_residual_norm(
            x, w, stream, ws, **kw
        )
        torch.cuda.synchronize()
        part = linear(x, w)  # BF16 partial, K-sequential
        parts = [torch.empty_like(part) for _ in range(W)]
        dist.all_gather(parts, part)
        acc = torch.zeros(T, H, device=dev)
        for p in parts:
            acc += p.float()  # FP32 sum in rank order
        ref_out, ref_stream = norm_residual_norm(stream, acc.bfloat16(), **kw)
        eq = torch.equal(out, ref_out) and torch.equal(new_stream, ref_stream)
        frac = (out == ref_out).float().mean().item()
        ok &= eq
        if rank == 0:
            print(
                f"T={T:2d}: bitwise {'equal' if eq else 'DIFFERENT'} (out equal frac {frac:.6f}, max abs "
                f"{(out.float() - ref_out.float()).abs().max().item():.2e})",
                flush=True,
            )
    # timing at T = 8 (decode verify width): fused vs mm + one-stage AR + boundary
    from sglang.kernels.ops.communication import tlx as tlx_comm

    T = 8
    x = torch.randn(T, K, device=dev).bfloat16()
    w = (torch.randn(H, K, device=dev) * 0.03).bfloat16()
    stream = torch.randn(T, H, device=dev)
    ar = tlx_comm.make_all_reduce_state(dist.group.WORLD, 128 * 1024)

    def fused():
        return f1.mm_all_reduce_norm_residual_norm(x, w, stream, ws, **kw)

    def chain():
        y = tlx_comm.all_reduce(ar, linear(x, w))
        return norm_residual_norm(stream, y, **kw)

    res = {}
    for name, fn in (("fused", fused), ("chain", chain)):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(20):
                fn()
        torch.cuda.synchronize()
        dist.barrier()
        ts = []
        for _ in range(10):
            dist.barrier()
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            g.replay()
            b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3 / 20)
        res[name] = sorted(ts)[len(ts) // 2]
    if rank == 0:
        print(
            f"T=8 per call (graph, median): fused {res['fused']:.1f} us  chain {res['chain']:.1f} us "
            f"({res['fused'] / res['chain']:.2f}x)  | {'ALL BITWISE' if ok else 'MISMATCH'}",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    mp.spawn(run, args=(port,), nprocs=W)
