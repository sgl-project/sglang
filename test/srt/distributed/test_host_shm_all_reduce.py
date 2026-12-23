# SPDX-License-Identifier: Apache-2.0
import os
import warnings

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed.device_communicators.host_shm_all_reduce import (
    HostShmAllreduce,
)
from sglang.srt.utils import is_cuda, is_hip


def _worker(rank: int, world_size: int, master_port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    group = dist.group.WORLD

    comm = HostShmAllreduce(group=group, device=f"cuda:{rank}")
    assert not comm.disabled, "HostShmAllreduce failed to initialize"

    try:
        torch.manual_seed(123 + rank)
        cases = [
            (torch.bfloat16, 1024),   # 2 KB (SmallBank)
            (torch.bfloat16, 2048),   # 4 KB (SmallBank)
            (torch.bfloat16, 2051),   # non-aligned tail (SmallBank)
            (torch.float16, 8192),    # 16 KB (SmallBank)
            (torch.bfloat16, 32768),  # 64 KB (LargeBank)
            (torch.float32, 65536),   # 256 KB (LargeBank)
            (torch.float16, 131069),  # non-aligned tail (LargeBank)
        ]
        for dt, ne in cases:
            x = torch.randn((ne,), device=f"cuda:{rank}", dtype=dt)
            assert comm.should_host_shm_ar(x)
            out = comm.host_shm_all_reduce(x)
            torch.cuda.synchronize()

            ref_cpu = x.detach().cpu().float()
            dist.all_reduce(ref_cpu, group=group)
            ref = ref_cpu.to(dtype=dt)
            assert torch.allclose(out.cpu(), ref, atol=2e-2, rtol=2e-2)

            gathered = [torch.empty_like(out.cpu()) for _ in range(world_size)]
            dist.all_gather(gathered, out.cpu(), group=group)
            assert all(torch.equal(gathered[0], g) for g in gathered[1:])

        big = torch.empty((200000,), device=f"cuda:{rank}", dtype=torch.bfloat16)
        assert not comm.should_host_shm_ar(big)

        # Mixed-size CUDA/HIP Graph capture + 50 replays with fresh random inputs.
        xs = torch.zeros((2048,), device=f"cuda:{rank}", dtype=torch.bfloat16)
        xl = torch.zeros((32768,), device=f"cuda:{rank}", dtype=torch.bfloat16)
        s_cap = torch.cuda.Stream()
        dist.barrier(group=group)
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s_cap):
                ys = comm.host_shm_all_reduce(xs)
                yl = comm.host_shm_all_reduce(xl)
            empty_warns = [w for w in wlist if "empty" in str(w.message).lower()]
            assert not empty_warns, f"Captured graph was empty: {empty_warns}"
        torch.cuda.synchronize()

        for it in range(50):
            nxs = torch.randn_like(xs) * 0.5
            nxl = torch.randn_like(xl) * 0.5
            xs.copy_(nxs)
            xl.copy_(nxl)
            torch.cuda.synchronize()
            dist.barrier(group=group)
            g.replay()
            torch.cuda.synchronize()
            if it in (0, 24, 49):
                rs = nxs.cpu().float()
                rl = nxl.cpu().float()
                dist.all_reduce(rs, group=group)
                dist.all_reduce(rl, group=group)
                assert torch.allclose(ys.cpu(), rs.to(torch.bfloat16), atol=2e-2, rtol=2e-2)
                assert torch.allclose(yl.cpu(), rl.to(torch.bfloat16), atol=2e-2, rtol=2e-2)
                gs = [torch.empty_like(ys.cpu()) for _ in range(world_size)]
                dist.all_gather(gs, ys.cpu(), group=group)
                assert all(torch.equal(gs[0], t) for t in gs[1:])
    finally:
        comm.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    not (is_cuda() or is_hip()) or torch.cuda.device_count() < 2,
    reason="Requires >= 2 CUDA or ROCm GPUs",
)
def test_host_shm_all_reduce_tp2():
    mp.spawn(_worker, args=(2, 29563), nprocs=2, join=True)


def _worker_init_failure(rank: int, world_size: int, fail_rank: int, master_port: int) -> None:
    import sglang.srt.distributed.device_communicators.host_shm_all_reduce as mod

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    group = dist.group.WORLD

    orig_init = mod.host_shm_ar_init

    def _failing_init(shm_name, r, ws, create):
        if r == fail_rank:
            raise RuntimeError(f"Injected init failure on rank {r}")
        return orig_init(shm_name, r, ws, create)

    mod.host_shm_ar_init = _failing_init
    try:
        comm = HostShmAllreduce(group=group, device=f"cuda:{rank}")
        assert comm.disabled, f"All ranks must disable cleanly when rank {fail_rank} fails"
    finally:
        mod.host_shm_ar_init = orig_init
        dist.destroy_process_group()


@pytest.mark.skipif(
    not (is_cuda() or is_hip()) or torch.cuda.device_count() < 2,
    reason="Requires >= 2 CUDA or ROCm GPUs",
)
@pytest.mark.parametrize("fail_rank", [0, 1])
def test_host_shm_all_reduce_init_failure_no_hang(fail_rank: int):
    mp.spawn(_worker_init_failure, args=(2, fail_rank, 29565 + fail_rank), nprocs=2, join=True)
