"""Correctness test for the two-rank pinned-host all-reduce.

Compares against NCCL for every dtype and sizes up to the 64 KB cutoff,
eager and under CUDA-graph replay. Results must be bitwise equal: both ranks add
in float32 and round once, which is NCCL's two-rank sum. The communicator is
built directly, so the test also runs on GPUs that have peer access.

Usage::

    python test/registered/kernels/ops/communication/test_pinned_host_all_reduce.py
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import os

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once, get_ci_test_range
from sglang.srt.distributed.device_communicators.pinned_host_ar import (
    PinnedHostAllReduce,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=60, stage="extra-a", runner_config="2-gpu-large")

TEST_BYTES = [16, 4096, 16400, 49152, 65536]
TEST_BYTES = get_ci_test_range(TEST_BYTES, [4096, 65536])
TEST_DTYPES = get_ci_test_range(
    [torch.float16, torch.bfloat16, torch.float32], [torch.bfloat16, torch.float32]
)


@cache_once
def _setup():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    device = torch.device(f"cuda:{local_rank}")
    nccl_group = dist.new_group(backend="nccl", device_id=device)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    ar = PinnedHostAllReduce(group=dist.group.WORLD, device=device)
    assert not ar.disabled, "pinned-host all-reduce could not be set up"
    atexit.register(ar.close)
    return ar, nccl_group


def _inputs(nbytes, dtype, n):
    numel = nbytes // torch.tensor([], dtype=dtype).element_size()
    g = torch.Generator(device="cuda").manual_seed(1234 + dist.get_rank())
    return [
        (torch.randn(numel, device="cuda", generator=g) * 3).to(dtype) for _ in range(n)
    ]


def _check(outputs, inputs, nccl_group):
    torch.cuda.synchronize()
    for x, y in zip(inputs, outputs):
        ref = x.clone()
        dist.all_reduce(ref, group=nccl_group)
        torch.testing.assert_close(y, ref, atol=0, rtol=0)


@pytest.mark.parametrize("use_graph", [False, True])
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("nbytes", TEST_BYTES)
def test_pinned_host_all_reduce(nbytes: int, dtype: torch.dtype, use_graph: bool):
    ar, nccl_group = _setup()
    inputs = _inputs(nbytes, dtype, 8)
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
    _check(outputs, inputs, nccl_group)


def test_larger_messages_stay_on_nccl():
    ar, _ = _setup()
    assert not ar.should_use(_inputs(ar.MAX_SIZE + 16, torch.bfloat16, 1)[0])


def test_launch_ignores_an_unrelated_pending_error():
    """On GPUs without peer access the custom all-reduce setup leaves "peer access
    is not supported" pending in the CUDA runtime; a launch must not report it."""
    ar, nccl_group = _setup()
    with open("/proc/self/maps") as f:
        paths = sorted({l.split()[-1] for l in f if "/libcudart.so" in l.split()[-1]})
    libs = [ctypes.CDLL(p) for p in paths]
    if not libs:
        pytest.skip("no dynamically loaded CUDA runtime to leave an error in")
    for nbytes in (4096, 65536):
        inputs = _inputs(nbytes, torch.bfloat16, 1)
        for lib in libs:
            lib.cudaSetDevice(ctypes.c_int(1 << 20))  # cudaErrorInvalidDevice
        try:
            outputs = [ar.all_reduce(inputs[0])]
        finally:
            for lib in libs:
                lib.cudaGetLastError()
        _check(outputs, inputs, nccl_group)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2,))
