"""Benchmark the TP group's push all-gather against the NCCL path it replaces.

Providers:
- ``nccl`` : ``GroupCoordinator.all_gather_into_tensor`` without the push kernel
- ``push`` : ``PushAllGather.all_gather_into_tensor``

Usage::

    python test/registered/kernels/benchmark/communication/bench_push_all_gather.py
    python test/registered/kernels/benchmark/communication/bench_push_all_gather.py --num-gpu 8
"""

from __future__ import annotations

import atexit
import os

import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import get_benchmark_range, multigpu_bench_main
from sglang.kernels.jit.utils import cache_once
from sglang.srt.distributed.device_communicators.push_all_gather import (
    MAX_GATHERED_BYTES,
    PushAllGather,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=120,
    stage="base-b-kernel-benchmark",
    runner_config="1-gpu-large",
    disabled="requires multi-GPU, self-skips in CI",
)

DTYPE = torch.bfloat16
# Gathered output per call, up to the push kernel's cap.
GATHERED_KB = [2**x for x in range(4, 16)]
WORLD_SIZES = get_benchmark_range([4, 8], [4])


@cache_once
def _init_world() -> ps.GroupCoordinator:
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)),
        local_rank=local_rank,
        backend="nccl",
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    torch.cuda.set_stream(torch.cuda.Stream())
    return coord


@cache_once
def _init_push() -> PushAllGather:
    coord = _init_world()
    comm = PushAllGather.create(
        group=coord.cpu_group,
        device=coord.device,
        rank=coord.rank_in_group,
        world_size=coord.world_size,
        backend="nccl",
        symm_mem_enabled=False,
        group_name="bench",
    )
    assert comm is not None, "push all-gather unavailable on this system"
    return comm


@marker.parametrize("gathered_KB", GATHERED_KB, [64, 1024, 16384])
@marker.benchmark("provider", ["nccl", "push"], gate=["push"])
def benchmark(gathered_KB: int, provider: str):
    if not (current_arch().is_sm(10, 0) or current_arch().is_sm(10, 3)):
        marker.skip("the push all-gather serves SM100 and SM103 GPUs only")
    coord = _init_world()
    world_size = coord.world_size
    gathered_bytes = gathered_KB * 1024
    if world_size not in MAX_GATHERED_BYTES or (
        gathered_bytes > MAX_GATHERED_BYTES[world_size]
    ):
        marker.skip(f"outside the push kernel's range for world_size={world_size}")
    push = _init_push()
    x = torch.randn(
        gathered_bytes // world_size // DTYPE.itemsize, dtype=DTYPE, device="cuda"
    )
    out = torch.empty(world_size * x.numel(), dtype=DTYPE, device="cuda")
    if provider == "push":
        assert push.fits(out, x)
        fn = lambda inp: push.all_gather_into_tensor(out, inp)
    else:
        fn = lambda inp: coord.all_gather_into_tensor(out, inp)
    gpu_group = coord.device_group
    return marker.do_bench(
        fn,
        input_args=(x,),
        sync_multigpu_fn=lambda: dist.barrier(gpu_group),
        memory_args=None,
        memory_output=None,
        extra_memory_footprint=out.nbytes,
    )


if __name__ == "__main__":
    multigpu_bench_main(
        name=__name__,
        file=__file__,
        num_gpus=WORLD_SIZES,
        main_fn=benchmark.run,
    )
