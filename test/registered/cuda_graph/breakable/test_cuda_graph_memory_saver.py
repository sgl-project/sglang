"""CUDA regression tests for CUDA graph output/bridge buffers under torch_memory_saver."""

import os
import subprocess
import sys
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

try:
    import torch_memory_saver
except ImportError:
    torch_memory_saver = None


@dataclass(frozen=True)
class _ShapeKey:
    size: int


def _make_dummy_runner():
    return SimpleNamespace(
        device_module=torch.cuda,
        cuda_graph_output_capacity_rows=lambda out: out.shape[0],
        cuda_graph_output_rows=lambda out: out.shape[0],
        enable_profile_cuda_graph=False,
        model_runner=SimpleNamespace(token_to_kv_pool=None),
    )


def _patch_parallel():
    tp = SimpleNamespace(barrier=lambda: None)
    return (
        patch(
            "sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend.get_parallel",
            return_value=SimpleNamespace(tp_group=tp),
        ),
        patch(
            "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend.get_parallel",
            return_value=SimpleNamespace(tp_group=tp),
        ),
    )


def _measure_freed_mib(adapter, tag):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free_before, _ = torch.cuda.mem_get_info()
    adapter.pause(tag)
    torch.cuda.empty_cache()
    free_after, _ = torch.cuda.mem_get_info()
    return (free_after - free_before) / (1024 * 1024)


def _child_breakable_shared_output():
    from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
    from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
        BreakableCudaGraphBackend,
    )
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
        eager_on_graph,
    )
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

    os.environ["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] = "1"
    os.environ["SGLANG_ENABLE_CUDA_GRAPH_DEDUP"] = "0"
    adapter = TorchMemorySaverAdapter.create(enable=True)
    assert adapter.enabled

    @eager_on_graph(True)
    def double_op(src, dst):
        dst.copy_(src * 2.0)

    p1, p2 = _patch_parallel()
    runner = _make_dummy_runner()
    x = torch.zeros((16384, 4096), dtype=torch.bfloat16, device="cuda")
    mid = torch.empty_like(x)
    out_buf = torch.empty_like(x)

    def fwd():
        torch.add(x, 1.0, out=mid)
        double_op(mid, out_buf)
        torch.add(out_buf, 3.0, out=out_buf)
        return out_buf

    with p1, p2:
        backend = BreakableCudaGraphBackend(
            cuda_graph_runner=runner, enable_memory_saver=True
        )
        sk = _ShapeKey(size=16384)
        with backend.capture_session(torch.cuda.Stream()):
            backend.capture_one(sk, fwd)

        x.fill_(2.0)
        with backend.replay_session():
            res1 = backend.replay(sk, SimpleNamespace())
        torch.cuda.synchronize()
        assert torch.equal(res1, torch.full_like(res1, 9.0))

        freed_mib = _measure_freed_mib(adapter, GPU_MEMORY_TYPE_CUDA_GRAPH)
        assert freed_mib >= 120.0, f"expected >=120 MiB freed, got {freed_mib:.1f}"

        adapter.resume(GPU_MEMORY_TYPE_CUDA_GRAPH)
        x.fill_(4.0)
        with backend.replay_session():
            res2 = backend.replay(sk, SimpleNamespace())
        torch.cuda.synchronize()
        assert torch.equal(res2, torch.full_like(res2, 13.0))
        backend.cleanup()


def _child_full_output_buffer():
    from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend,
    )
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

    os.environ["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] = "1"
    adapter = TorchMemorySaverAdapter.create(enable=True)
    assert adapter.enabled

    p1, p2 = _patch_parallel()
    runner = _make_dummy_runner()
    x = torch.zeros((16384, 4096), dtype=torch.bfloat16, device="cuda")
    out_buf = torch.empty_like(x)

    def fwd():
        torch.add(x, 1.0, out=out_buf)
        return out_buf

    with p1, p2:
        backend = FullCudaGraphBackend(
            cuda_graph_runner=runner,
            enable_memory_saver=True,
            reuse_output_buffer=True,
        )
        sk = _ShapeKey(size=16384)
        with backend.capture_session(torch.cuda.Stream()):
            backend.capture_one(sk, fwd)

        x.fill_(3.0)
        res1 = backend.replay(sk, SimpleNamespace())
        torch.cuda.synchronize()
        assert torch.equal(res1, torch.full_like(res1, 4.0))

        freed_mib = _measure_freed_mib(adapter, GPU_MEMORY_TYPE_CUDA_GRAPH)
        assert freed_mib >= 120.0, f"expected >=120 MiB freed, got {freed_mib:.1f}"

        adapter.resume(GPU_MEMORY_TYPE_CUDA_GRAPH)
        x.fill_(6.0)
        res2 = backend.replay(sk, SimpleNamespace())
        torch.cuda.synchronize()
        assert torch.equal(res2, torch.full_like(res2, 7.0))
        backend.cleanup()


def _child_qsa_topk_bridge():
    from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
    )
    from sglang.srt.models import qwen4_exp
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

    os.environ["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] = "1"
    adapter = TorchMemorySaverAdapter.create(enable=True)
    assert adapter.enabled

    rows, topk_k = 65536, 512  # 128 MiB int32 bridge
    context = SimpleNamespace(forward_batch=SimpleNamespace(rows=rows))
    layer = SimpleNamespace(_qsa_prefill_topk_bridges=[])
    layer._compute_qsa_topk_indices_eager = (
        lambda hidden_states, forward_batch, **kw: hidden_states[: forward_batch.rows]
    )
    x = torch.zeros((rows, topk_k), dtype=torch.int32, device="cuda")
    graph = BreakableCUDAGraph()
    with (
        patch.object(qwen4_exp, "get_tc_piecewise_forward_context", return_value=context),
        patch.object(
            qwen4_exp,
            "get_exec",
            return_value=SimpleNamespace(
                features=SimpleNamespace(enable_memory_saver=True)
            ),
        ),
    ):
        qwen4_exp._breakable_qsa_indexer(
            layer=layer, hidden_states=x + 1, positions=None, output=None
        )
        assert len(layer._qsa_prefill_topk_bridges) == 1
        bridge = layer._qsa_prefill_topk_bridges[0]
        with BreakableCUDAGraphCapture(graph, stream=torch.cuda.Stream()):
            qwen4_exp._breakable_qsa_indexer(
                layer=layer, hidden_states=x + 1, positions=None, output=bridge
            )

        freed_mib = _measure_freed_mib(adapter, GPU_MEMORY_TYPE_CUDA_GRAPH)
        assert freed_mib >= 120.0, f"expected >=120 MiB freed, got {freed_mib:.1f}"

        adapter.resume(GPU_MEMORY_TYPE_CUDA_GRAPH)
        x.fill_(5)
        graph.replay()
        torch.cuda.synchronize()
        assert int(bridge[0, 0]) == 6 and int(bridge[-1, -1]) == 6


_CHILD_CASES = {
    "breakable_shared_output": _child_breakable_shared_output,
    "full_output_buffer": _child_full_output_buffer,
    "qsa_topk_bridge": _child_qsa_topk_bridge,
}


@unittest.skipUnless(
    torch.cuda.is_available() and torch_memory_saver is not None,
    "CUDA and torch_memory_saver are required",
)
class TestCudaGraphMemorySaver(CustomTestCase):
    def _run_case(self, case_name: str):
        with torch_memory_saver.configure_subprocess():
            proc = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--case", case_name],
                env=os.environ.copy(),
                capture_output=True,
                text=True,
                timeout=120,
            )
        self.assertEqual(
            proc.returncode,
            0,
            f"case {case_name} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_breakable_shared_output_buffer_released_on_pause(self):
        self._run_case("breakable_shared_output")

    def test_full_output_buffer_released_on_pause(self):
        self._run_case("full_output_buffer")

    def test_qsa_prefill_topk_bridge_released_on_pause(self):
        self._run_case("qsa_topk_bridge")


if __name__ == "__main__":
    if "--case" in sys.argv:
        idx = sys.argv.index("--case")
        _CHILD_CASES[sys.argv[idx + 1]]()
    else:
        unittest.main()
