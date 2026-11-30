"""Regression tests for PyNCCL stream handles and variable-sized collectives under torch.compile (#54048).

Under ``--enable-torch-compile`` with DP attention + EP, Dynamo can restore a
generic ``torch.Stream`` (which exposes ``native_handle``, not ``cuda_stream``),
and variable-sized ``reduce_scatterv``/``all_gatherv`` previously entered
PyNCCL ctypes calls directly inside the traced graph. These tests guard both
stream-handle resolution across all PyNCCL collectives and fullgraph tracing of
``reduce_scatterv`` / ``all_gatherv`` via registered custom ops.
"""

import ctypes
import sys
import weakref
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend

from sglang.srt.distributed import parallel_state
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.layers.layer_boundary import ops
from sglang.srt.utils import device
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


@pytest.mark.parametrize("cuda_handle", [None, 0, 0xCAFE])
def test_nccl_uses_current_stream_native_handle(monkeypatch, cuda_handle):
    if cuda_handle is None:
        # Generic torch.Stream restored by Dynamo exposes native_handle, not cuda_stream.
        class GenericStream(torch.Stream):
            native_handle = 0x123400

        stream = GenericStream(device="cpu")
        assert stream.stream_id != stream.native_handle
        expected = stream.native_handle
    else:
        # torch.cuda.Stream exposes cuda_stream directly (including default stream 0).
        class CudaStreamStub(torch.cuda.Stream):
            pass

        stream = object.__new__(CudaStreamStub)
        stream.cuda_stream = cuda_handle
        expected = cuda_handle
    module = SimpleNamespace(
        current_device=lambda: 0, current_stream=lambda index: stream
    )
    monkeypatch.setattr(torch, "get_device_module", lambda: module)
    monkeypatch.setattr(device, "cached_device_index", -1)
    comm = PyNcclCommunicator.__new__(PyNcclCommunicator)
    comm.disabled = False
    comm.device = torch.device("cpu")
    comm.comm = None
    comm.nccl = Mock()
    comm.rank, comm.world_size = 0, 2
    local, full = torch.empty(1), torch.ones(2)
    comm.reduce_scatter(local, full, sizes=[1, 1])
    comm.reduce_scatter(local, full)
    comm.all_reduce(local)
    comm.outplace_all_reduce(local)
    comm.all_gather(full, local, sizes=[1, 1])
    comm.all_gather(full, local)
    comm.send(local, 1)
    comm.recv(local, 1)
    comm.broadcast(local, 0)
    comm.all_to_all_single(full, full.clone())
    # GroupStart/End take no arguments. Every collective takes a stream last.
    calls = [call for call in comm.nccl.mock_calls if call.args]
    assert calls
    assert all((call.args[-1].value or 0) == expected for call in calls)


class CpuCommunicator:
    """Transport for rank 1 that keeps the host pointer access real."""

    available = True
    disabled = True
    change_state = PyNcclCommunicator.change_state

    def reduce_scatter(self, output, input, sizes):
        assert not self.disabled
        offset = sizes[0] if sizes is not None else input.size(0) // 2
        if output.numel():
            ctypes.memmove(
                output.data_ptr(),
                input[offset:].data_ptr(),
                output.numel() * output.element_size(),
            )

    def group_start(self):
        self.grouped = True

    def group_end(self):
        self.grouped = False

    def all_gather(self, output, input, sizes):
        assert self.grouped and not self.disabled
        offset = sizes[0] if sizes is not None else input.size(0)
        output[:offset].fill_(-1)
        ctypes.memmove(
            output[offset:].data_ptr(),
            input.data_ptr(),
            input.numel() * input.element_size(),
        )


@pytest.fixture
def group(monkeypatch):
    group = parallel_state.GroupCoordinator.__new__(parallel_state.GroupCoordinator)
    group.rank_in_group = 1
    group.world_size = 2
    group.unique_name = "test_pynccl_compile"
    group.pynccl_comm = CpuCommunicator()
    group.use_symmetric_memory = lambda *args, **kwargs: nullcontext()
    monkeypatch.setitem(parallel_state._groups, group.unique_name, weakref.ref(group))
    monkeypatch.setenv("SGLANG_ENABLE_DETERMINISTIC_INFERENCE", "0")
    return group


@contextmanager
def compile_on_cpu(fn, name):
    # Use the production kernel with CPU buffers and the test communicator.
    def cpu_kernel(*args):
        op = getattr(torch.ops.sglang, name).default
        return op.redispatch(torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA), *args)

    backend = CompileCounterWithBackend("aot_eager")
    with torch.library._scoped_library("sglang", "IMPL", "CPU") as lib:
        lib.impl(name, cpu_kernel)
        yield torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
    (graph,) = backend.graphs
    assert any(n.target == getattr(torch.ops.sglang, name) for n in graph.graph.nodes)


@pytest.mark.parametrize("sizes", [[1, 3], [4, 0], None])
def test_compile_to_dp_local_reduce_scatterv(group, monkeypatch, sizes):
    parallel = SimpleNamespace(tp_size=2, attn_dp_size=2, tp_group=group)
    monkeypatch.setattr(ops, "get_parallel", lambda: parallel)
    monkeypatch.setattr(ops, "get_dp_global_num_tokens", lambda: sizes)
    out = torch.empty(sizes[1] if sizes is not None else 2)
    monkeypatch.setattr(ops, "get_local_dp_buffer", lambda group: out)

    def combine(x):
        return ops.to_dp_local(ops.dp_reduce_scatterv, None, x), group.reduce_scatterv(
            x, sizes=sizes
        )

    with compile_on_cpu(combine, "reg_reduce_scatterv") as compiled:
        for offset in (0, 10):
            x = torch.arange(4, dtype=torch.float32) + offset
            supplied, allocated = compiled(x)
            assert supplied is out
            expected = x[sizes[0] if sizes is not None else 2 :]
            torch.testing.assert_close(out, expected)
            torch.testing.assert_close(allocated, expected)
            assert group.pynccl_comm.disabled


@pytest.mark.parametrize("sizes", [[1, 3], [3, 3], None])
def test_compile_all_gatherv(group, sizes):
    x = torch.arange(3)
    out = torch.empty((sum(sizes) if sizes else 6,), dtype=x.dtype)

    def gather(x, out):
        (a,) = group.all_gatherv(x, sizes=sizes, output=out)
        b, c = group.all_gatherv([x + 1, x + 2], sizes=sizes)
        return a, b, c

    with compile_on_cpu(gather, "reg_all_gatherv") as compiled:
        a, b, c = compiled(x, out)
    assert a is out
    for i, t in enumerate((a, b, c)):
        torch.testing.assert_close(
            t, torch.cat((x.new_full((out.numel() - 3,), -1), x + i))
        )
    assert group.pynccl_comm.disabled and not group.pynccl_comm.grouped


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
