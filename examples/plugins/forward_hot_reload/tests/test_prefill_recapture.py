"""CPU-only contract tests for experimental FULL/BREAKABLE prefill recapture."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sglang_forward_hot_reload import prefill_recapture as p  # noqa: E402


class Backend:
    def __init__(self, events):
        self.events = events

    def cleanup(self):
        self.events.append("cleanup-prefill")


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


def _recapture(runner, backend, *, env=None, capture_mode=None, core_fix=True):
    with (
        patch.dict(os.environ, env or {}),
        patch.dict(sys.modules, setup_stubs(runner.events)),
        patch.object(p, "breakable_cleanup_releases_pool", return_value=core_fix),
        patch.object(p.custom_allreduce, "capture_mode", return_value=capture_mode),
        patch("torch.cuda.synchronize"),
        patch("sglang_forward_hot_reload.prefill_recapture.gc.collect"),
    ):
        p.recapture_prefill_and_decode(runner, expected_backend=backend)


def test_backend_detection_and_rejection():
    runner = Runner()
    assert p.active_prefill_backend(runner) == "full"
    assert p.validate_prefill_backend(runner) == "full"
    runner.prefill_cuda_graph_runner = runner.eager_runner
    assert p.active_prefill_backend(runner) is None
    with pytest.raises(RuntimeError, match="not supported"):
        p.validate_prefill_backend(runner)


def test_full_recapture_order():
    runner = Runner()
    _recapture(runner, "full")
    assert runner.events == [
        "cleanup-decode",
        "cleanup-prefill",
        ("reset-pool", None),
        "init-prefill",
        "recapture-decode",
    ]


def test_full_graph_pool_kept_on_request_and_under_registered_custom_allreduce():
    for env, mode in (({p.KEEP_POOL_OPT_IN: "1"}, None), ({}, "registered")):
        runner = Runner()
        _recapture(runner, "full", env=env, capture_mode=mode)
        assert ("reset-pool", None) not in runner.events, (env, mode)


def test_breakable_recapture_leaves_segments_and_pool_to_cleanup():
    runner = Runner("breakable")
    _recapture(runner, "breakable")
    assert runner.events == [
        "cleanup-decode",
        "cleanup-prefill",
        "init-prefill",
        "recapture-decode",
    ]


def test_breakable_needs_the_core_reset():
    runner = Runner("breakable")
    with patch.object(p, "breakable_cleanup_releases_pool", return_value=False):
        with pytest.raises(RuntimeError, match="reset on cleanup"):
            p.validate_prefill_backend(runner)
    with pytest.raises(RuntimeError, match="reset on cleanup"):
        _recapture(runner, "breakable", core_fix=False)
    assert runner.events == []
    with patch.object(p, "breakable_cleanup_releases_pool", return_value=True):
        assert p.validate_prefill_backend(runner) == "breakable"


def test_breakable_refused_under_registered_custom_allreduce():
    runner = Runner("breakable")
    with pytest.raises(RuntimeError, match="registered capture"):
        _recapture(runner, "breakable", capture_mode="registered")
    assert runner.events == []


def test_failed_prefill_capture_does_not_start_decode():
    runner = Runner("breakable")
    runner.init_error = RuntimeError("GPU graph capture failed")
    with pytest.raises(RuntimeError, match="GPU graph capture failed"):
        _recapture(runner, "breakable")
    assert runner.events[-1] == "init-prefill"
    assert runner.decode_cuda_graph_runner is None
    # The caller must rollback all forwards and graphs, or fail-stop.


def test_mismatch_and_unsupported_backends_rejected():
    runner = Runner("breakable")
    with pytest.raises(RuntimeError, match="changed"):
        _recapture(runner, "full")
    assert runner.events == []
    for name in ("tc_piecewise", "unknown"):
        runner = Runner(name)
        with pytest.raises(RuntimeError, match="not supported"):
            p.validate_prefill_backend(runner)
    runner = Runner("full")
    runner.is_draft_worker = True
    with pytest.raises(RuntimeError, match="draft-worker"):
        p.validate_prefill_backend(runner)
