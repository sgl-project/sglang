"""Two-rank CUDA coverage for Qwen4 prefill overlap without model weights."""

import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.layers.moe.qwen4_moe_prefill_overlap import run_qwen4_moe_overlap
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.model_executor.runner.qwen4_prefill_overlap import (
    ROWS,
    Qwen4PrefillOverlap,
    same_reduction,
)
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
    eager_on_graph,
)
from sglang.srt.prefill_overlap_plans import QWEN4_DEFAULT_MODE, QWEN4_FOUR_CHUNK_MODE
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=25, stage="base-b", runner_config="2-gpu-large")

_WORLD_SIZE = 2
_WIDTH = 16
_LAYERS = 4


class _ScratchMLP:
    def __init__(self, source):
        self.experts = SimpleNamespace(
            forward_modelopt_fp4_into=self.forward_modelopt_fp4_into
        )
        self.shared_expert_gate = SimpleNamespace(weight=source.new_zeros((1, _WIDTH)))

    def gate(self, hidden_states):
        return hidden_states[:, :1], None

    def topk(self, _hidden_states, router_logits):
        ids = torch.zeros_like(router_logits, dtype=torch.int32)
        return StandardTopKOutput(router_logits, ids, router_logits)

    def _forward_shared_experts(self, hidden_states, *, apply_gate):
        assert not apply_gate
        return hidden_states.clone()

    def forward_modelopt_fp4_into(self, hidden_states, _routes, output):
        torch.mul(hidden_states, 0.5, out=output)


@eager_on_graph
def _add_after_sum(output):
    output.add_(1)


def _run_scratch_layers(layer, overlap, source, output):
    output.zero_()
    for step in range(_LAYERS):
        if step == _LAYERS // 2:
            _add_after_sum(output)
        # The full-size input and output are released between layers. Distinct
        # contents expose stale reads when the pool reuses their allocations.
        output.add_(run_qwen4_moe_overlap(layer, source + step, overlap))
    output.mul_(2)


def _capture(graph, layer, overlap, source, output, stream):
    stream.wait_stream(torch.cuda.current_stream(source.device))
    pool = torch.cuda.graph_pool_handle()
    with BreakableCUDAGraphCapture(graph, stream=stream, pool=pool):
        _run_scratch_layers(layer, overlap, source, output)


def _fill_input(source, rank, shift):
    for rows, scale in zip(source.split(ROWS // 4), (1, -2, 3, -4)):
        rows.fill_(shift + scale * (rank + 1))


def _assert_replay(output, shift):
    expected = torch.empty_like(output)
    offsets = _WORLD_SIZE * sum(range(_LAYERS))
    for rows, rank_sum in zip(expected.split(ROWS // 4), (3, -6, 9, -12)):
        rows.fill_(2 * (_LAYERS * (_WORLD_SIZE * shift + rank_sum) + offsets + 1))
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def _set_up_runner():
    runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
    runner.device_module = torch.cuda
    runner._qwen4_overlap = None
    runner.attn_metadata_buffers = {}
    # Exercise the real discard path without constructing an inference engine.
    runner.backend = BreakableCudaGraphBackend.__new__(BreakableCudaGraphBackend)
    runner.backend._graphs = {}
    runner.backend._outputs = {}
    runner.backend._capture_inputs = {}
    return runner


def _worker(rank, init_method):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=_WORLD_SIZE,
        timeout=timedelta(seconds=90),
    )
    stock = None
    runner = None
    try:
        stock = PyNcclCommunicator(dist.group.WORLD, device)
        assert stock.available, "PyNccl must be available on the CUDA runner"
        runner = _set_up_runner()
        source = torch.empty((ROWS, _WIDTH), device=device, dtype=torch.bfloat16)
        output = torch.empty_like(source)
        stream = torch.cuda.Stream(device)
        layer = SimpleNamespace(mlp=_ScratchMLP(source))

        plans = ((QWEN4_DEFAULT_MODE, 4096), (QWEN4_FOUR_CHUNK_MODE, 2048))
        for capture_number, (mode, chunk_rows) in enumerate(plans):
            key = runner._qwen4_overlap_key(mode)
            overlap = Qwen4PrefillOverlap(device, mode, None, stock)
            assert overlap.chunk_rows == chunk_rows
            assert len(overlap.ar1_events) == ROWS // chunk_rows
            assert len(overlap.ar2_events) == ROWS // chunk_rows
            runner._qwen4_overlap = overlap
            graph = BreakableCUDAGraph()
            runner.backend._graphs[key] = graph
            runner.backend._outputs[key] = output
            runner.backend._capture_inputs[key] = source
            runner.attn_metadata_buffers[key] = object()

            _fill_input(source, rank, capture_number)
            assert same_reduction(
                [(stock, source.clone())], stock, source.clone(), chunk_rows=chunk_rows
            )
            if capture_number == 0:
                changed = source.clone()
                changed[-1, 0].add_(1)
                assert not same_reduction(
                    [(stock, source.clone())], stock, changed, chunk_rows=chunk_rows
                )

            _run_scratch_layers(layer, overlap, source, output)
            _assert_replay(output, capture_number)
            _capture(graph, layer, overlap, source, output, stream)
            assert len(graph._segments) == 2
            for offset in (3, -2):
                shift = capture_number + offset
                _fill_input(source, rank, shift)
                graph.replay()
                _assert_replay(output, shift)

            # Leave one replay on the device when calling the production release path.
            final_shift = capture_number + 7
            _fill_input(source, rank, final_shift)
            graph.replay()
            runner.release_qwen4_overlap()
            assert not graph._segments and not graph._break_fns
            assert key not in runner.backend._capture_inputs
            assert stock.available
            _assert_replay(output, final_shift)
            assert runner._qwen4_overlap is None
            assert key not in runner.backend._graphs
            assert key not in runner.backend._outputs
            assert key not in runner.attn_metadata_buffers
            runner.release_qwen4_overlap()
    finally:
        try:
            if runner is not None:
                runner.release_qwen4_overlap()
            if stock is not None and stock.available:
                torch.cuda.synchronize(device)
                stock.nccl.ncclCommDestroy(stock.comm)
        finally:
            dist.destroy_process_group()


@unittest.skipUnless(
    torch.version.cuda is not None and torch.cuda.device_count() >= _WORLD_SIZE,
    "requires two CUDA GPUs",
)
class TestQwen4PrefillOverlapCuda(CustomTestCase):
    def test_split_reduction_replay_and_recapture(self):
        with TemporaryDirectory() as directory:
            init_method = (Path(directory) / "rendezvous").as_uri()
            mp.spawn(_worker, args=(init_method,), nprocs=_WORLD_SIZE, join=True)


if __name__ == "__main__":
    unittest.main()
