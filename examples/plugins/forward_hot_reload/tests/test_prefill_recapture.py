"""CPU-only contract tests for experimental prefill graph recapture."""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sglang_forward_hot_reload import prefill_recapture as p  # noqa: E402


class Runner:
    def __init__(self, name="full"):
        self.events = []
        self.eager_runner = object()
        self.decode_cuda_graph_runner = object()
        layer_model = types.SimpleNamespace(forward=lambda: "inner")
        self.prefill_cuda_graph_runner = types.SimpleNamespace(
            prefill_backend_name=name,
            layer_model=layer_model,
            backend=types.SimpleNamespace(
                cleanup=lambda: self.events.append("cleanup-prefill")
            ),
        )
        self.is_draft_worker = False
        self.name = name
        self.layer_model = layer_model

    def init_prefill_cuda_graph(self):
        self.events.append("init-prefill")
        self.prefill_cuda_graph_runner = types.SimpleNamespace(
            prefill_backend_name=self.name,
            layer_model=self.layer_model,
        )

    def recapture_decode_cuda_graph(self):
        self.events.append("recapture-decode")


def test_backend_detection_and_rejection():
    r = Runner()
    assert p.active_prefill_backend(r) == "full"
    assert p.validate_prefill_backend(r) == "full"
    r.prefill_cuda_graph_runner = r.eager_runner
    assert p.active_prefill_backend(r) is None
    with pytest.raises(RuntimeError, match="not supported"):
        p.validate_prefill_backend(r)


def test_breakable_requires_explicit_opt_in():
    r = Runner("breakable")
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError, match="experimental"):
            p.validate_prefill_backend(r)
    with patch.dict(os.environ, {p.BREAKABLE_OPT_IN: "1"}):
        assert p.validate_prefill_backend(r) == "breakable"


def test_full_recapture_order():
    r = Runner()

    def release_decode_cuda_graph(**kwargs):
        assert kwargs["decode_runner"] is not None
        r.events.append("cleanup-decode")

    setup = types.ModuleType(
        "sglang.srt.model_executor.model_runner_components.cuda_graph_setup"
    )
    setup.release_decode_cuda_graph = release_decode_cuda_graph
    with patch.dict(sys.modules, {setup.__name__: setup}), patch(
        "torch.cuda.synchronize"
    ):
        p.recapture_prefill_and_decode(r, expected_backend="full")
    assert r.events == [
        "cleanup-decode", "cleanup-prefill", "init-prefill", "recapture-decode"
    ]


def test_unexpected_backend_rejected_before_cleanup():
    r = Runner("breakable")
    with pytest.raises(RuntimeError, match="changed"):
        p.recapture_prefill_and_decode(r, expected_backend="full")
    assert r.events == []


def test_draft_worker_and_unknown_backend_rejected():
    r = Runner("full")
    r.is_draft_worker = True
    with pytest.raises(RuntimeError, match="draft-worker"):
        p.validate_prefill_backend(r)
    r = Runner("tc_piecewise")
    with pytest.raises(RuntimeError, match="not supported"):
        p.validate_prefill_backend(r)
