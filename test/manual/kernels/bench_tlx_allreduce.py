"""TLX all-reduce (vendored fbtriton tlx.ops allreduce, SGLANG_USE_TLX_ALLREDUCE) vs aiter's CustomAllreduce as sglang
drives it, on all visible GPUs (gfx950; 2, 4 or 8 of them).

aiter: ``custom_all_reduce`` under ``ca.capture()`` + graph capture (registered input, no copy), so it dispatches like
sglang's decode graphs do: ``ar_ll_gfx9`` up to 64 KiB at TP8, ``cross_device_reduce_2stage`` from 80 KiB.
TLX variants:
  one_stage_zc   one_stage reading the caller's tensor directly (it only reads its own input, so no copy is needed)
  two_stage_reg  two_stage on inputs already in the registered IPC input buffer (ideal: no copy)
  two_stage_cp   copy into the registered input buffer, then two_stage (what a drop-in needs without registration)
Timing: a HIP graph of ITERS back-to-back calls, median over TRIALS replays of the slowest rank, us per call.
    python test/manual/kernels/bench_tlx_allreduce.py [SHAPES]   e.g. 8x4096,8x8192   (ITERS / TRIALS env vars)
"""

import os
import socket
import statistics
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ITERS, TRIALS = int(os.environ.get("ITERS", 50)), int(os.environ.get("TRIALS", 15))
SHAPES = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "1x4096,4x4096,8x4096,16x4096,1x8192,4x8192,8x8192,16x8192,32x8192"
)


def _time(fn, group):
    torch.cuda.synchronize()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(ITERS):
            fn()
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(TRIALS):
        dist.barrier(group=group)
        torch.cuda._sleep(20000)
        fn()
        s, e = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) * 1e3 / ITERS)
    del g
    return statistics.median(ts)


def _time_aiter(ca, x, group):
    torch.cuda.synchronize()
    for _ in range(3):
        ca.custom_all_reduce(x)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with ca.capture():
        with torch.cuda.graph(g):
            outs = [ca.custom_all_reduce(x) for _ in range(ITERS)]
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(TRIALS):
        dist.barrier(group=group)
        torch.cuda._sleep(20000)
        ca.custom_all_reduce(x)
        s, e = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) * 1e3 / ITERS)
    out = outs[-1].clone()
    del g
    return statistics.median(ts), out


def _worker(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    group = dist.group.WORLD
    from aiter.dist.device_communicators.custom_all_reduce import (
        CustomAllreduce as AiterCA,
    )

    from sglang.kernels.ops.communication import tlx_allreduce as tlx_ar

    ca = AiterCA(group, torch.device("cuda", rank), max_size=64 * 1024 * 1024)
    tlx = tlx_ar.CustomAllReduce(group, max_bytes=8 * 1024 * 1024)

    def one_stage_zc(x, out):
        n = x.numel()
        grid = (min(tlx_ar.ONE_STAGE_PROGRAMS, -(-n // (2 * 64 * tlx_ar.PACK))),)
        tlx_ar._one_stage_kernel[grid](
            x,
            tlx._stages,
            tlx._sigs,
            tlx._self_sig,
            tlx._one_ctr,
            out,
            tlx.rank,
            n,
            STAGE=tlx.max_bytes // 2,
            NGPUS=tlx.world_size,
            BLOCK=2 * 64 * tlx_ar.PACK,
            num_warps=2,
        )

    def two_stage_cp(x, out):
        tlx.input_buffer(x.numel()).copy_(x.view(-1))
        tlx.two_stage(x.numel(), out)

    rows = []
    for shape in SHAPES.split(","):
        t, h = map(int, shape.split("x"))
        n = t * h
        gen = torch.Generator(device="cuda").manual_seed(n)
        xs = torch.randn(world, t, h, generator=gen, device="cuda").to(torch.bfloat16)
        ref = xs.float().sum(0)
        tol = 2**-7 * ref.abs().max().item() + 1e-2
        x = xs[rank].clone()
        row = {}
        us, out = _time_aiter(ca, x, group)
        row["aiter"] = (us, (out.float() - ref).abs().max().item() <= tol)
        variants = {
            "one_stage_zc": lambda out: one_stage_zc(x, out.view(-1)),
            "two_stage_reg": lambda out: tlx.two_stage(n, out.view(-1)),
            "two_stage_cp": lambda out: two_stage_cp(x, out.view(-1)),
        }
        for name, fn in variants.items():
            tlx.input_buffer(n).copy_(x.view(-1))
            out = torch.full_like(x, float("nan"))
            us = _time(lambda: fn(out), group)
            ok = (out.float() - ref).abs().max().item() <= tol
            gathered = [None] * world
            dist.all_gather_object(gathered, out.view(torch.int16).cpu(), group=group)
            ok = ok and all(torch.equal(gathered[0], o) for o in gathered)
            row[name] = (us, ok)
        res = [None] * world
        dist.all_gather_object(res, row, group=group)
        rows.append(
            (
                shape,
                n * 2 / 1024,
                {
                    k: (max(r[k][0] for r in res), all(r[k][1] for r in res))
                    for k in row
                },
            )
        )
    if rank == 0:
        names = list(rows[0][2])
        print(
            f"world={world} iters={ITERS} trials={TRIALS}  us/call, slowest rank, X = wrong"
        )
        print(f"{'shape':>8} {'KiB':>6} " + " ".join(f"{k:>14}" for k in names))
        for shape, kib, row in rows:
            print(
                f"{shape:>8} {kib:>6.0f} "
                + " ".join(
                    f"{row[k][0]:>13.2f}{' ' if row[k][1] else 'X'}" for k in names
                )
            )
    torch.cuda.synchronize()
    dist.barrier(group=group)
    tlx.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    world = torch.cuda.device_count()
    mp.spawn(_worker, args=(world, port), nprocs=world)
