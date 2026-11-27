"""Correctness test for the two-rank pinned-host all-reduce and all-gather.

Compares against NCCL for every mode (LL lines, flag, copy engine, and the
all-gather + add path above 2 MB) and dtype, eager and under CUDA-graph replay.
The results must be bitwise equal: both ranks add in float32 and round once,
which is NCCL's two-rank sum, and the all-gather is pure data movement.

The communicators are built directly, so the test also runs on GPUs that have
peer access (where the server would not select this backend).

Usage::

    python test/registered/kernels/ops/communication/test_pinned_host_all_reduce.py
"""

from __future__ import annotations

import atexit
import logging
import os

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once, get_ci_test_range
from sglang.srt.distributed.device_communicators.pinned_host_all_reduce import (
    PinnedHostAllGather,
    PinnedHostAllReduce,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=120, stage="extra-b", runner_config="2-gpu-large")

# Bytes: LL (<= 16 KB), flag (<= 48 KB), copy engine (<= 2 MB), all-gather + add (> 2 MB).
TEST_BYTES = [
    16,
    4608,
    9216,
    16384,
    16400,
    49152,
    73728,
    147456,
    2 * 1024 * 1024,
    3 * 1024 * 1024 + 32,
    13676544,
]
TEST_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
TEST_GATHER_BYTES = [16, 402048, 6432768, 25731072]
TEST_BYTES = get_ci_test_range(TEST_BYTES, [4608, 147456, 13676544])
TEST_DTYPES = get_ci_test_range(TEST_DTYPES, [torch.bfloat16, torch.float32])
TEST_LOOP = 8


@cache_once
def _init_groups_once():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    nccl_group = dist.new_group(
        backend="nccl", device_id=torch.device(f"cuda:{local_rank}")
    )
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    return dist.group.WORLD, nccl_group


@cache_once
def _comms_once():
    cpu_group, _ = _init_groups_once()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    ar = PinnedHostAllReduce(group=cpu_group, device=device)
    ag = PinnedHostAllGather(group=cpu_group, device=device)
    if ar.disabled or ag.disabled:
        raise RuntimeError("pinned-host collectives could not be set up on this system")
    atexit.register(ag.close)
    atexit.register(ar.close)
    return ar, ag


def _inputs(numel, dtype, n):
    g = torch.Generator(device="cuda").manual_seed(1234 + dist.get_rank())
    return [
        (torch.randn(numel, device="cuda", generator=g) * 3).to(dtype) for _ in range(n)
    ]


@pytest.fixture(scope="module", autouse=True)
def _require_two_ranks():
    if int(os.environ.get("WORLD_SIZE", "1")) != 2:
        pytest.skip("pinned-host collectives are two-rank only")


@pytest.mark.parametrize("use_graph", [False, True])
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("nbytes", TEST_BYTES)
def test_pinned_host_all_reduce(
    nbytes: int, dtype: torch.dtype, use_graph: bool
) -> None:
    _, nccl_group = _init_groups_once()
    ar, _ = _comms_once()
    numel = nbytes // torch.tensor([], dtype=dtype).element_size()
    if numel == 0 or (numel * torch.tensor([], dtype=dtype).element_size()) % 16:
        pytest.skip("not a multiple of 16 bytes")
    inputs = _inputs(numel, dtype, TEST_LOOP)
    assert ar.should_use(inputs[0])
    if use_graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for x in inputs:
                ar.all_reduce(x)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = [ar.all_reduce(x) for x in inputs]
        graph.replay()
    else:
        outputs = [ar.all_reduce(x) for x in inputs]
    torch.cuda.synchronize()
    for x, y in zip(inputs, outputs):
        ref = x.clone()
        dist.all_reduce(ref, group=nccl_group)
        torch.testing.assert_close(y, ref, atol=0, rtol=0)


@pytest.mark.parametrize("use_graph", [False, True])
@pytest.mark.parametrize("nbytes", TEST_GATHER_BYTES)
def test_pinned_host_all_gather(nbytes: int, use_graph: bool) -> None:
    _, nccl_group = _init_groups_once()
    _, ag = _comms_once()
    inputs = _inputs(nbytes // 4, torch.float32, 2)
    outputs = [torch.empty(2 * x.numel(), dtype=x.dtype, device="cuda") for x in inputs]
    assert ag.should_use(inputs[0])
    if use_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for x, y in zip(inputs, outputs):
                ag.all_gather_into(y, x)
        graph.replay()
    else:
        for x, y in zip(inputs, outputs):
            ag.all_gather_into(y, x)
    torch.cuda.synchronize()
    for x, y in zip(inputs, outputs):
        ref = torch.empty_like(y)
        dist.all_gather_into_tensor(ref, x, group=nccl_group)
        torch.testing.assert_close(y, ref, atol=0, rtol=0)


def _leave_a_pending_cuda_error():
    """Leave an error pending in every CUDA runtime loaded in the process, as a
    failed runtime call elsewhere does (on GPUs without peer access, the custom
    all-reduce's setup leaves "peer access is not supported" behind). Returns the
    runtimes, to clear the error afterwards."""
    import ctypes

    with open("/proc/self/maps") as f:
        paths = sorted(
            {line.split()[-1] for line in f if "/libcudart.so" in line.split()[-1]}
        )
    libs = [ctypes.CDLL(p) for p in paths]
    for lib in libs:
        lib.cudaSetDevice(ctypes.c_int(1 << 20))  # cudaErrorInvalidDevice
        assert lib.cudaPeekAtLastError() != 0
    return libs


def test_launch_ignores_an_unrelated_pending_error() -> None:
    """A launch reports its own error only, not one an earlier call left behind."""
    _, nccl_group = _init_groups_once()
    ar, ag = _comms_once()
    # LL, flag, copy engine, all-gather + add; then the all-gather.
    for nbytes in (4608, 49152, 147456, 3 * 1024 * 1024 + 32):
        (x,) = _inputs(nbytes // 2, torch.bfloat16, 1)
        libs = _leave_a_pending_cuda_error()
        if not libs:
            pytest.skip("no dynamically loaded CUDA runtime to leave an error in")
        try:
            y = ar.all_reduce(x)
        finally:
            for lib in libs:
                lib.cudaGetLastError()
        torch.cuda.synchronize()
        ref = x.clone()
        dist.all_reduce(ref, group=nccl_group)
        torch.testing.assert_close(y, ref, atol=0, rtol=0)
    (x,) = _inputs(402048 // 4, torch.float32, 1)
    y = torch.empty(2 * x.numel(), dtype=x.dtype, device="cuda")
    libs = _leave_a_pending_cuda_error()
    try:
        ag.all_gather_into(y, x)
    finally:
        for lib in libs:
            lib.cudaGetLastError()
    torch.cuda.synchronize()
    ref = torch.empty_like(y)
    dist.all_gather_into_tensor(ref, x, group=nccl_group)
    torch.testing.assert_close(y, ref, atol=0, rtol=0)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2,))
