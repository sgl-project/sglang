"""CPU-only contract tests for experimental Prefill/BREAKABLE recapture."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sglang_forward_hot_reload import prefill_recapture as p  # noqa: E402


class Segment:
    def __init__(self, events, name):
        self.events, self.name = events, name

    def reset(self):
        self.events.append(f"reset-{self.name}")


class Graph:
    def __init__(self, events):
        self._segments = [Segment(events, "first"), Segment(events, "second")]
        self._break_fns = [lambda: None]
        self._hicache_wait_nodes = [object()]


class Backend:
    def __init__(self, events):
        self.events = events
        self.graph = Graph(events)
        self._graphs = {1: self.graph}

    def close(self):
        self.events.append("dedup-close")

    def cleanup(self):
        self.events.append("cleanup-prefill")
        self._graphs.clear()


class Runner:
    def __init__(self, name="full"):
        self.events = []
        self.eager_runner = object()
        self.decode_cuda_graph_runner = object()
        self.layer_model = types.SimpleNamespace(forward=lambda: "inner")
        self.prefill_cuda_graph_runner = types.SimpleNamespace(
            prefill_backend_name=name,
            layer_model=self.layer_model,
            backend=Backend(self.events),
        )
        self.is_draft_worker = False
        self.name = name
        self.init_error = None

    def init_prefill_cuda_graph(self):
        self.events.append("init-prefill")
        if self.init_error is not None:
            error = self.init_error
            self.init_error = None
            raise error
        self.prefill_cuda_graph_runner = types.SimpleNamespace(
            prefill_backend_name=self.name,
            layer_model=self.layer_model,
            backend=Backend(self.events),
        )

    def recapture_decode_cuda_graph(self):
        self.events.append("recapture-decode")


def setup_stubs(events):
    setup = types.ModuleType(
        "sglang.srt.model_executor.model_runner_components.cuda_graph_setup"
    )

    def release_decode_cuda_graph(**kwargs):
        assert kwargs["decode_runner"] is not None
        events.append("cleanup-decode")

    setup.release_decode_cuda_graph = release_decode_cuda_graph
    pool = types.ModuleType("sglang.srt.model_executor.runner_utils.pool")
    pool.set_global_graph_memory_pool = lambda val: events.append(("reset-pool", val))
    return {setup.__name__: setup, pool.__name__: pool}


def test_backend_detection_and_rejection():
    runner = Runner()
    assert p.active_prefill_backend(runner) == "full"
    assert p.validate_prefill_backend(runner) == "full"
    runner.prefill_cuda_graph_runner = runner.eager_runner
    assert p.active_prefill_backend(runner) is None
    with pytest.raises(RuntimeError, match="not supported"):
        p.validate_prefill_backend(runner)


def test_breakable_requires_explicit_opt_in():
    runner = Runner("breakable")
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError, match="experimental"):
            p.validate_prefill_backend(runner)
        with pytest.raises(RuntimeError, match="explicit opt-in"):
            p.recapture_prefill_and_decode(runner, expected_backend="breakable")
    assert runner.events == []
    with patch.dict(os.environ, {p.BREAKABLE_OPT_IN: "1"}):
        assert p.validate_prefill_backend(runner) == "breakable"


def test_full_recapture_order():
    runner = Runner()
    with (
        patch.dict(sys.modules, setup_stubs(runner.events)),
        patch("torch.cuda.synchronize"),
        patch("torch.cuda.empty_cache"),
        patch.object(torch._C, "_host_emptyCache", lambda: None, create=True),
    ):
        p.recapture_prefill_and_decode(runner, expected_backend="full")
    assert runner.events == [
        "cleanup-decode",
        "cleanup-prefill",
        ("reset-pool", None),
        "init-prefill",
        "recapture-decode",
    ]


def _breakable_recapture(env):
    runner = Runner("breakable")
    old_graph = runner.prefill_cuda_graph_runner.backend.graph
    cache = []
    with (
        patch.dict(os.environ, {p.BREAKABLE_OPT_IN: "1", **env}),
        patch.dict(sys.modules, setup_stubs(runner.events)),
        patch("torch.cuda.synchronize"),
        patch("torch.cuda.empty_cache", side_effect=lambda: cache.append("device")),
        patch(
            "sglang_forward_hot_reload.prefill_recapture.gc.collect",
            side_effect=lambda: cache.append("gc"),
        ),
        patch.object(
            torch._C, "_host_emptyCache", lambda: cache.append("host"), create=True
        ),
    ):
        p.recapture_prefill_and_decode(runner, expected_backend="breakable")
    return runner, old_graph, cache


def test_breakable_resets_segments_into_a_fresh_graph_pool():
    runner, old_graph, cache = _breakable_recapture({})
    assert runner.events == [
        "cleanup-decode",
        "dedup-close",
        "reset-first",
        "reset-second",
        "cleanup-prefill",
        ("reset-pool", None),
        "init-prefill",
        "recapture-decode",
    ]
    assert cache == ["gc", "device", "host"]
    assert old_graph._segments == []
    assert old_graph._break_fns == []
    assert old_graph._hicache_wait_nodes == []


def test_graph_pool_kept_on_request_and_under_registered_custom_allreduce():
    for env, mode in (({p.KEEP_POOL_OPT_IN: "1"}, None), ({}, "registered")):
        with patch.object(p.custom_allreduce, "capture_mode", return_value=mode):
            runner, _, cache = _breakable_recapture(env)
        assert ("reset-pool", None) not in runner.events, (env, mode)
        assert cache == ["gc"], (env, mode)


def test_dedup_segments_already_reset_by_close():
    backend = Backend([])

    class Dedup:
        def __init__(self):
            self.registry = object()
            self.original_graph = None

    backend.graph._segments = [Dedup()]
    p._release_breakable_segments(backend)
    assert backend.graph._segments == []


def test_upstream_contract_mismatch_fails_before_teardown():
    runner = Runner("breakable")
    del runner.prefill_cuda_graph_runner.backend._graphs
    with patch.dict(os.environ, {p.BREAKABLE_OPT_IN: "1"}):
        with pytest.raises(RuntimeError, match="_graphs"):
            p.validate_prefill_backend(runner)
        with pytest.raises(RuntimeError, match="_graphs"):
            p.recapture_prefill_and_decode(runner, expected_backend="breakable")
    assert runner.events == []


def test_unknown_segment_fails_closed():
    backend = Backend([])
    backend.graph._segments = [object()]
    with pytest.raises(RuntimeError, match="cannot reset BREAKABLE"):
        p._release_breakable_segments(backend)


def test_failed_prefill_capture_does_not_start_decode():
    runner = Runner("breakable")
    runner.init_error = RuntimeError("GPU graph capture failed")
    with (
        patch.dict(os.environ, {p.BREAKABLE_OPT_IN: "1"}),
        patch.dict(sys.modules, setup_stubs(runner.events)),
        patch("torch.cuda.synchronize"),
        patch("torch.cuda.empty_cache"),
        patch("sglang_forward_hot_reload.prefill_recapture.gc.collect"),
    ):
        with pytest.raises(RuntimeError, match="GPU graph capture failed"):
            p.recapture_prefill_and_decode(runner, expected_backend="breakable")
    assert runner.events[-1] == "init-prefill"
    assert runner.decode_cuda_graph_runner is None
    # The caller must rollback all forwards and graphs, or fail-stop.


def test_mismatch_and_unsupported_backends_rejected():
    runner = Runner("breakable")
    with patch.dict(os.environ, {p.BREAKABLE_OPT_IN: "1"}):
        with pytest.raises(RuntimeError, match="changed"):
            p.recapture_prefill_and_decode(runner, expected_backend="full")
    assert runner.events == []
    for name in ("tc_piecewise", "unknown"):
        runner = Runner(name)
        with pytest.raises(RuntimeError, match="not supported"):
            p.validate_prefill_backend(runner)
    runner = Runner("full")
    runner.is_draft_worker = True
    with pytest.raises(RuntimeError, match="draft-worker"):
        p.validate_prefill_backend(runner)
