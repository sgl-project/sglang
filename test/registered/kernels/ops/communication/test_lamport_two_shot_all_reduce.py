"""Correctness test for CustomAllReduceV2's lamport_two_shot (bf16, 8 / 16 ranks).

The kernel sums the partials in fp32 in rank order and rounds once, so its output
must match that sum bit for bit on every rank.

Usage::

    python test_lamport_two_shot_all_reduce.py              # 8 GPUs of one node
    # 16 ranks (GB300 NVL72, 4 trays): launch pytest under torchrun on every tray
    torchrun --nnodes 4 --nproc-per-node 4 ... -m pytest test_lamport_two_shot_all_reduce.py
"""

from __future__ import annotations

import atexit
import itertools
import multiprocessing
import os
from typing import List

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication.lamport_two_shot import (
    SUPPORTED_WORLD_SIZES,
    get_lamport_two_shot_module,
)
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
    Range,
)
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.distributed.device_communicators.lamport_two_shot_all_reduce import (
    LamportTwoShotAllReduce,
    agree_on_build,
    build_lamport_two_shot,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=120, stage="extra-b", runner_config="8-gpu-h200")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPUs")

SERVED = Range(96 * 1024, 2 * 1024 * 1024)
# 16 * 16 B multiples: both ends of the range, the launch-width steps, odd vectors
TEST_BYTES = [
    96 * 1024,
    96 * 1024 + 256,
    256 * 1024,
    256 * 1024 + 256,
    1024 * 1024 + 768,
    2 * 1024 * 1024,
]

# Both ends of the tuned range, and the sizes / dtypes it leaves to the other kernels
TUNED_CASES = [
    (torch.bfloat16, 96 * 1024 - 256),
    (torch.bfloat16, 96 * 1024),
    (torch.bfloat16, 192 * 1024),
    (torch.bfloat16, 256 * 1024),
    (torch.bfloat16, 1024 * 1024),
    (torch.bfloat16, 1024 * 1024 + 16),
    (torch.bfloat16, 2 * 1024 * 1024),
    (torch.bfloat16, 2 * 1024 * 1024 + 256),
    (torch.float16, 1024 * 1024),
    (torch.float32, 1024 * 1024),
]


def _compile(world_size: int) -> None:
    get_lamport_two_shot_module(world_size)


def _precompile(num_gpus: List[int]) -> None:
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=_compile, args=(n,))
        for n in num_gpus
        if n in SUPPORTED_WORLD_SIZES
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        assert p.exitcode == 0, "lamport_two_shot precompile failed"


@cache_once
def _cpu_group() -> dist.ProcessGroup:
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)), local_rank=local_rank, backend="nccl"
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    torch.cuda.set_stream(torch.cuda.Stream())
    return coord.cpu_group


@cache_once
def _plane() -> LamportTwoShotAllReduce:
    group = _cpu_group()
    world_size = dist.get_world_size(group=group)
    if world_size not in SUPPORTED_WORLD_SIZES:
        pytest.skip(f"lamport_two_shot runs on {SUPPORTED_WORLD_SIZES} ranks")
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    results = [None] * world_size
    dist.all_gather_object(
        results,
        build_lamport_two_shot(world_size=world_size, device=device),
        group=group,
    )
    max_blocks, error = agree_on_build(results)
    assert error is None, error
    plane = LamportTwoShotAllReduce(
        group=group,
        device=device,
        rank=dist.get_rank(group=group),
        world_size=world_size,
        served=SERVED,
        max_blocks=max_blocks,
    )
    register_comm_cleanup(plane)
    return plane


def _rank_input(rank: int, nbytes: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed * 1000 + rank)
    return torch.randn(
        nbytes // 2, generator=gen, device="cuda", dtype=torch.float32
    ).bfloat16()


def _expected(world_size: int, nbytes: int, seed: int) -> torch.Tensor:
    acc = torch.zeros(nbytes // 2, device="cuda", dtype=torch.float32)
    for rank in range(world_size):
        acc += _rank_input(rank, nbytes, seed).float()
    return acc.bfloat16()


def _assert_bitwise(out: torch.Tensor, ref: torch.Tensor) -> None:
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("nbytes", TEST_BYTES)
@torch.inference_mode()
def test_rank_order_sum(nbytes: int) -> None:
    plane = _plane()
    world_size = dist.get_world_size(group=_cpu_group())
    # a [tokens, hidden] activation; every test size is whole 128-element rows
    x = _rank_input(plane.rank, nbytes, seed=0).view(-1, 128)
    out = plane.all_reduce(x)
    assert out.shape == x.shape
    _assert_bitwise(out, _expected(world_size, nbytes, seed=0).view(-1, 128))


@torch.inference_mode()
def test_back_to_back_and_graph() -> None:
    """Mixed sizes with no sync in between, then the same calls replayed from a
    CUDA graph twice: both phases cycle many times and the epoch lives on device."""
    plane = _plane()
    world_size = dist.get_world_size(group=_cpu_group())
    calls = list(itertools.product(TEST_BYTES, range(3)))
    inputs = [_rank_input(plane.rank, n, seed=s + 1) for n, s in calls]
    refs = [_expected(world_size, n, seed=s + 1) for n, s in calls]
    outs = [plane.all_reduce(x) for x in inputs]
    torch.cuda.synchronize()
    for out, ref in zip(outs, refs):
        _assert_bitwise(out, ref)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_outs = [plane.all_reduce(x) for x in inputs]
    for _ in range(2):
        for out in graph_outs:
            out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        for out, ref in zip(graph_outs, refs):
            _assert_bitwise(out, ref)


@torch.inference_mode()
def test_negative_zero_input() -> None:
    """-0 marks an empty slot, so an input -0 must arrive (as +0), not hang."""
    plane = _plane()
    x = torch.full((SERVED.min_bytes // 2,), -0.0, dtype=torch.bfloat16, device="cuda")
    out = plane.all_reduce(x)
    assert torch.equal(out.view(torch.int16), torch.zeros_like(out).view(torch.int16))


@torch.inference_mode()
def test_tuned_communicator() -> None:
    """Where the tuned table picks lamport_two_shot (SM103, 16 ranks), the
    communicator runs it and its view exposes the same buffer and counter."""
    group = _cpu_group()
    comm = CustomAllReduceV2(
        group, torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    )
    register_comm_cleanup(comm)
    nbytes = 1024 * 1024
    if comm.disabled or not comm.uses_lamport_two_shot(nbytes):
        pytest.skip("the tuned table does not pick lamport_two_shot here")
    view = comm.lamport_two_shot_view()
    assert len(view.peer_ptrs) == comm.world_size
    assert (view.min_bytes, view.max_bytes) == tuple(SERVED)
    torch.cuda.synchronize()
    epoch = int(view.epoch_counter[0].item())
    x = _rank_input(comm.rank, nbytes, seed=7)
    assert comm.should_custom_ar(x)
    for _ in range(3):
        _assert_bitwise(
            comm.custom_all_reduce(x), _expected(comm.world_size, nbytes, 7)
        )
    torch.cuda.synchronize()
    # every launch adds exactly 1 << 32: the contract a kernel sharing the buffer keeps
    assert int(view.epoch_counter[0].item()) == epoch + (3 << 32)


@torch.inference_mode()
def test_tuned_communicator_graph() -> None:
    """Captured with the tuned table, new inputs on every replay: lamport_two_shot
    next to the push / multicast kernels on one stream, matching NCCL."""
    group = _cpu_group()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    comm = CustomAllReduceV2(group, device)
    register_comm_cleanup(comm)
    if comm.disabled or not comm.uses_lamport_two_shot(1024 * 1024):
        pytest.skip("the tuned table does not pick lamport_two_shot here")
    xs = [
        torch.zeros(nbytes // dtype.itemsize, dtype=dtype, device=device)
        for dtype, nbytes in TUNED_CASES
    ]
    assert all(comm.should_custom_ar(x) for x in xs)
    lamport_calls = sum(
        x.dtype == torch.bfloat16
        and comm.uses_lamport_two_shot(x.numel() * x.element_size())
        for x in xs
    )
    assert lamport_calls == 5
    for x in xs:
        comm.custom_all_reduce(x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with comm.capture(), torch.cuda.graph(graph, capture_error_mode="thread_local"):
        outs = [comm.custom_all_reduce(x) for x in xs]
    torch.cuda.synchronize()
    epoch_counter = comm.lamport_two_shot_view().epoch_counter
    epoch = int(epoch_counter[0].item())
    nccl = ps._WORLD.device_group
    for replay in range(2):
        gen = torch.Generator(device=device).manual_seed(100 * replay + comm.rank)
        for x in xs:
            # small integers: every summation order gives the same result
            x.copy_(torch.randint(-8, 8, x.shape, generator=gen, device=device))
        graph.replay()
        torch.cuda.synchronize()
        for x, out in zip(xs, outs):
            ref = x.clone()
            dist.all_reduce(ref, group=nccl)
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
    assert int(epoch_counter[0].item()) == epoch + ((2 * lamport_calls) << 32)


if __name__ == "__main__":
    multigpu_pytest_main(
        __name__, __file__, num_gpus=(8, 16), pre_launch_fn=_precompile
    )
