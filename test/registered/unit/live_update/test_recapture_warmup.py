"""Warmups belong to a model's live rebuild, not to the lifetime of a worker."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.live_update.worker import SchedulerAdapter
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend import breakable_cuda_graph_backend as bcg
from sglang.srt.model_executor.runner_backend import full_cuda_graph_backend as full
from sglang.srt.model_executor.runner_utils import pool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def test_scope_resets_on_failure(monkeypatch):
    monkeypatch.setattr(pool, "is_cuda", lambda: True)
    model = object()
    runner = SimpleNamespace(model_runner=model)
    scheduler = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=model))

    def steps():
        return pool.graph_warmup_steps(runner, ready=True)

    def fail():
        assert steps() == 1
        with pool.recapture_scope(object()):
            assert steps() == 2
        assert steps() == 1
        monkeypatch.setattr(pool, "is_cuda", lambda: False)
        assert steps() == 2
        monkeypatch.setattr(pool, "is_cuda", lambda: True)
        raise ValueError("capture failed")

    scheduler.init_all_cuda_graphs = fail
    assert steps() == 2
    with pytest.raises(ValueError, match="capture failed"):
        SchedulerAdapter(scheduler).init_all_cuda_graphs()
    assert steps() == 2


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
    cls = full.FullCudaGraphBackend if kind == "full" else bcg.BreakableCudaGraphBackend
    b = cls.__new__(cls)
    b._cuda_graph_runner = runner
    b._graphs, b._outputs, b._capture_inputs = {}, {}, {}
    b._precarve = SimpleNamespace(measure=nullcontext, mint=Mock())
    b._device_module = SimpleNamespace(
        synchronize=Mock(), graph=lambda **kw: nullcontext()
    )
    b._tp_group = SimpleNamespace(barrier=Mock())
    b._memory_saver_adapter = b._capture_stream = b._pool = None
    b._hicache_graph_events = b._segment_capture = None
    b._shared_output_buffer = b._output_buffer = None
    b._reuse_output_buffer, b._debug_eager = True, False
    reset = Mock()
    with pool.recapture_scope(model) if live else nullcontext():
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
