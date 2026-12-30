"""Warmups belong to a model's live rebuild, not to the lifetime of a worker."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend import breakable_cuda_graph_backend as bcg
from sglang.srt.model_executor.runner_backend import full_cuda_graph_backend as full
from sglang.srt.model_executor.runner_utils import pool
from sglang.srt.runtime_context import get_forward
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.mark.parametrize("kind", ["full", "breakable"])
@pytest.mark.parametrize(
    "live, profile, passes", [(False, False, 4), (True, True, 4), (True, False, 3)]
)
def test_capture_warmups(monkeypatch, kind, live, profile, passes):
    model = object()
    runner = SimpleNamespace(
        model_runner=model,
        enable_profile_cuda_graph=profile,
        _profiler=Mock(),
        cuda_graph_output_capacity_rows=lambda out: None,
        cuda_graph_output_rows=lambda out: None,
    )
    monkeypatch.setattr(pool, "is_cuda", lambda: True)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Mock())
    monkeypatch.setattr(
        full, "get_foundry_adapter", lambda: SimpleNamespace(enabled=False)
    )
    monkeypatch.setattr(bcg, "BreakableCUDAGraph", Mock())
    monkeypatch.setattr(bcg, "BreakableCUDAGraphCapture", lambda **kw: nullcontext())
    for mod in (full, bcg):
        monkeypatch.setattr(mod, "graph_pool_capture_scope", nullcontext)
    runner.device_module = SimpleNamespace(
        synchronize=Mock(), graph=lambda **kw: nullcontext()
    )
    parallel = SimpleNamespace(tp_group=SimpleNamespace(barrier=Mock()))
    backend = full if kind == "full" else bcg
    monkeypatch.setattr(backend, "get_parallel", lambda: parallel)
    if kind == "full":
        b = full.FullCudaGraphBackend(runner, reuse_output_buffer=True)
    else:
        b = bcg.BreakableCudaGraphBackend(runner)
    b._precarve = SimpleNamespace(measure=nullcontext, mint=Mock())
    reset = Mock()
    with get_forward().scoped(recapturing_model=model) if live else nullcontext():
        for size in (8, 4):
            key = ShapeKey(size=size)
            forward = Mock(side_effect=lambda: torch.full((size, 3), 7.0))
            b.capture_one(key, forward, post_warmup_hook=reset)
            assert forward.call_count == (3 if size == 8 else passes - 1)
            torch.testing.assert_close(b._outputs[key], torch.full((size, 3), 7.0))
    assert (
        reset.call_count
        == b._device_module.synchronize.call_count
        == b._tp_group.barrier.call_count
        == passes
    )
    assert b._precarve.mint.call_count == 2
    if kind == "full":
        assert runner._profiler.step.call_count == (6 if profile else 0)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
