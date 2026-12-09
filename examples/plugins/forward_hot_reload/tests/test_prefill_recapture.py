"""CPU-only contract tests for experimental FULL/BREAKABLE prefill recapture."""

from __future__ import annotations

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
    return {setup.__name__: setup}


def _recapture(runner, backend, *, capture_mode=None):
    with (
        patch.dict(sys.modules, setup_stubs(runner.events)),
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


@pytest.mark.parametrize("backend", ["full", "breakable"])
def test_recapture_releases_both_phases_before_capturing_prefill_first(backend):
    runner = Runner(backend)
    _recapture(runner, backend)
    assert runner.events == [
        "cleanup-decode",
        "cleanup-prefill",
        "init-prefill",
        "recapture-decode",
    ]


@pytest.mark.parametrize("backend", ["full", "breakable"])
def test_refused_under_registered_custom_allreduce(backend):
    runner = Runner(backend)
    with pytest.raises(RuntimeError, match="registered capture"):
        _recapture(runner, backend, capture_mode="registered")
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
    runner = Runner("full")
    runner.prefill_cuda_graph_runner.layer_model = None
    with pytest.raises(RuntimeError, match="layer_model"):
        p.validate_prefill_backend(runner)
