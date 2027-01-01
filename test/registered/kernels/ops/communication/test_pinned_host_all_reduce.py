"""Correctness test for the two-rank pinned-host all-reduce.

Compares against NCCL for every dtype and sizes up to the 64 KB cutoff,
eager and under CUDA-graph replay. Results must be bitwise equal: both ranks add
in float32 and round once, which is NCCL's two-rank sum. The shared host buffer
is set up here as a caller would (one shared-memory segment, registered as mapped
pinned memory on both ranks), so the test also runs on GPUs that have peer access.

Usage::

    python test/registered/kernels/ops/communication/test_pinned_host_all_reduce.py
"""

from __future__ import annotations

import atexit
import ctypes
import os
from multiprocessing import shared_memory
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once, get_ci_test_range
from sglang.kernels.ops.communication import pinned_host_all_reduce as ops
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=60, stage="extra-a", runner_config="2-gpu-large")

MAX_SIZE = 64 * 1024
TEST_BYTES = [16, 4096, 16400, 49152, 65536]
TEST_BYTES = get_ci_test_range(TEST_BYTES, [4096, 65536])
TEST_DTYPES = get_ci_test_range(
    [torch.float16, torch.bfloat16, torch.float32], [torch.bfloat16, torch.float32]
)


class _Exchange:
    """Both ranks map one zero-filled shared-memory segment and register it as
    mapped pinned memory; ``state`` holds the last call's sequence number."""

    def __init__(self, device: torch.device):
        self.rank = dist.get_rank()
        size = ops.buffer_size(MAX_SIZE)
        name = [None]
        if self.rank == 0:
            self.shm = shared_memory.SharedMemory(create=True, size=size)
            name[0] = self.shm.name
        dist.broadcast_object_list(name, src=0)
        if self.rank != 0:
            # Python tracks shared memory it did not create; do not let it unlink.
            with patch(
                "multiprocessing.resource_tracker.register", lambda *a, **k: None
            ):
                self.shm = shared_memory.SharedMemory(name=name[0])
        self.view = (ctypes.c_char * size).from_buffer(self.shm.buf)
        self.host = ctypes.addressof(self.view)
        self.dev = ops.register_host(self.host, size)
        dist.barrier()
        if self.rank == 0:
            self.shm.unlink()
        self.state = torch.zeros(1, dtype=torch.int64, device=device)

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(inp)
        ops.all_reduce(inp, out, self.state, self.dev, self.rank, MAX_SIZE)
        return out

    def close(self) -> None:
        ops.unregister_host(self.host)
        self.view = None
        self.shm.close()


@cache_once
def _setup():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    device = torch.device(f"cuda:{local_rank}")
    nccl_group = dist.new_group(backend="nccl", device_id=device)
    atexit.register(dist.destroy_process_group)
    ar = _Exchange(device)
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


def _reduce(ar, inputs, use_graph):
    """``ar.all_reduce`` of each input, eager or captured in a CUDA graph and replayed."""
    if not use_graph:
        return [ar.all_reduce(x) for x in inputs]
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
    return outputs


@pytest.mark.parametrize("use_graph", [False, True])
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("nbytes", TEST_BYTES)
def test_pinned_host_all_reduce(nbytes: int, dtype: torch.dtype, use_graph: bool):
    ar, nccl_group = _setup()
    inputs = _inputs(nbytes, dtype, 8)
    _check(_reduce(ar, inputs, use_graph), inputs, nccl_group)


def test_rejects_what_it_cannot_reduce():
    """Larger, ragged or misaligned messages raise on both ranks before any launch,
    so the ranks stay in step."""
    ar, nccl_group = _setup()
    bad = [
        _inputs(MAX_SIZE + 16, torch.bfloat16, 1)[0],
        _inputs(4100, torch.float32, 1)[0],
        _inputs(4112, torch.bfloat16, 1)[0][1:2049],  # 2-byte offset
    ]
    for x in bad:
        with pytest.raises(RuntimeError, match="pinned-host all-reduce needs"):
            ar.all_reduce(x)
    inputs = _inputs(4096, torch.bfloat16, 1)
    _check([ar.all_reduce(inputs[0])], inputs, nccl_group)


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
