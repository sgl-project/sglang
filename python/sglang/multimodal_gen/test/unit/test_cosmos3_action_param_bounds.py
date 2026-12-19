# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Cosmos3 action sampling-parameter bounds.

Verifies that the ``POST /v1/actions/generations`` request boundary rejects
out-of-range ``height`` / ``width`` / ``num_inference_steps`` /
``action_horizon`` / ``num_frames`` / ``max_sequence_length`` before any GPU
work happens, mapping them
to HTTP 400 instead of a CUDA OOM (HTTP 500) or an unbounded denoising loop
that denies service to concurrent requests.

Pure CPU: no model weights are loaded. ``Cosmos3SamplingParams._adjust`` is
stubbed in the direct tests because parameter validation runs before it; the
happy-path HTTP behaviour of the action router is already covered by
``test_pi05_action_api.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.multimodal_gen.configs.sample.cosmos3 import Cosmos3SamplingParams
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.entrypoints.action import cosmos3 as cosmos3_mod
from sglang.multimodal_gen.runtime.entrypoints.action.cosmos3 import (
    COSMOS3_ACTION_MAX_ACTION_HORIZON,
    COSMOS3_ACTION_MAX_HEIGHT,
    COSMOS3_ACTION_MAX_NUM_INFERENCE_STEPS,
    COSMOS3_ACTION_MAX_SEQUENCE_LENGTH,
    COSMOS3_ACTION_MAX_WIDTH,
    build_cosmos3_action_sampling_params,
)


def _resolve_task_type(*args, **kwargs):
    return ModelTaskType.VLA_ACTION


def _pipeline_config() -> SimpleNamespace:
    return SimpleNamespace(
        action_stats_path=None,
        distilled_sigmas=None,
        is_edge=True,
        resolve_task_type=_resolve_task_type,
    )


def _server_args() -> SimpleNamespace:
    return SimpleNamespace(
        model_path="test-cosmos3",
        served_model_name="cosmos3-edge",
        output_path=None,
        comfyui_mode=False,
        batching_max_size=1,
        pipeline_config=_pipeline_config(),
    )


def _observation() -> dict:
    return {
        "image": np.zeros((480, 832, 3), dtype=np.uint8),
        "task": "pick up the block",
    }


def _payload(**parameters) -> dict:
    return {"parameters": {"domain_name": "droid_lerobot", **parameters}}


def _build(**parameters):
    return build_cosmos3_action_sampling_params(
        _payload(**parameters), _observation(), _server_args(), Cosmos3SamplingParams
    )


@pytest.fixture
def no_adjust(monkeypatch):
    # Parameter validation runs before _adjust; stub it to keep these unit
    # tests focused on the request boundary without loading a model config.
    monkeypatch.setattr(
        Cosmos3SamplingParams, "_adjust", lambda self, server_args: None
    )


def test_valid_defaults_are_accepted(no_adjust):
    params = _build()
    assert params.height == 480
    assert params.width == 832
    assert params.num_inference_steps == 35
    assert params.num_frames == 17  # default action_horizon=16 -> num_frames=17


def test_max_allowed_values_are_accepted(no_adjust):
    params = _build(
        height=COSMOS3_ACTION_MAX_HEIGHT,
        width=COSMOS3_ACTION_MAX_WIDTH,
        num_inference_steps=COSMOS3_ACTION_MAX_NUM_INFERENCE_STEPS,
        action_horizon=COSMOS3_ACTION_MAX_ACTION_HORIZON,
        max_sequence_length=COSMOS3_ACTION_MAX_SEQUENCE_LENGTH,
    )
    assert params.height == COSMOS3_ACTION_MAX_HEIGHT
    assert params.width == COSMOS3_ACTION_MAX_WIDTH
    assert params.num_inference_steps == COSMOS3_ACTION_MAX_NUM_INFERENCE_STEPS
    assert params.num_frames == COSMOS3_ACTION_MAX_ACTION_HORIZON + 1
    assert params.max_sequence_length == COSMOS3_ACTION_MAX_SEQUENCE_LENGTH


def test_raised_cap_allows_previously_rejected_value(no_adjust, monkeypatch):
    # The cap is a module-level constant (overridable via env var at import);
    # raising it must permit a value that the default cap rejects.
    monkeypatch.setattr(
        cosmos3_mod, "COSMOS3_ACTION_MAX_NUM_INFERENCE_STEPS", 1_000_000
    )
    params = _build(num_inference_steps=999_999)
    assert params.num_inference_steps == 999_999


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("0", 4096), ("-1", 4096), ("invalid", 4096), ("8192", 8192)],
)
def test_env_int_override_is_validated(monkeypatch, raw, expected):
    monkeypatch.setenv("SGLANG_COSMOS3_TEST_BOUND", raw)
    assert cosmos3_mod._env_int("SGLANG_COSMOS3_TEST_BOUND", 4096) == expected


@pytest.mark.parametrize(
    "parameters, match",
    [
        ({"height": COSMOS3_ACTION_MAX_HEIGHT + 1}, "height"),
        ({"width": COSMOS3_ACTION_MAX_WIDTH + 1}, "width"),
        (
            {"num_inference_steps": COSMOS3_ACTION_MAX_NUM_INFERENCE_STEPS + 1},
            "num_inference_steps",
        ),
        ({"action_horizon": COSMOS3_ACTION_MAX_ACTION_HORIZON + 1}, "action_horizon"),
        ({"num_frames": COSMOS3_ACTION_MAX_ACTION_HORIZON + 2}, "num_frames"),
        (
            {"max_sequence_length": COSMOS3_ACTION_MAX_SEQUENCE_LENGTH + 1},
            "max_sequence_length",
        ),
        # non-positive
        ({"height": 0}, "height"),
        ({"width": -1}, "width"),
        ({"num_inference_steps": 0}, "num_inference_steps"),
        ({"action_horizon": 0}, "action_horizon"),
        ({"num_frames": 1}, "num_frames"),
        # non-integer
        ({"height": "abc"}, "height"),
        ({"num_inference_steps": None}, "num_inference_steps"),
        ({"width": True}, "width"),
        ({"height": 480.5}, "height"),
        ({"num_inference_steps": float("inf")}, "num_inference_steps"),
        ({"action_horizon": 16, "num_frames": 17.5}, "num_frames"),
    ],
)
def test_invalid_parameters_are_rejected(no_adjust, parameters, match):
    with pytest.raises(ValueError, match=match):
        _build(**parameters)


# --- HTTP route: ValueError must surface as HTTP 400, not 500 ---------------


@pytest.fixture
def cosmos3_client(monkeypatch):
    # Imported lazily so the direct (non-HTTP) tests do not pull the heavier
    # pipeline-config import chain at collection time.
    from sglang.multimodal_gen.runtime.entrypoints.action import api, protocol

    app = FastAPI()
    app.include_router(api.router)
    app.state.server_args = _server_args()
    app.state.server_args.attention_backend_config = {}
    app.state.server_args.enable_trace = False

    # Route the action endpoint to the Cosmos3 builder without going through
    # the model registry (which would require a real model path).
    monkeypatch.setattr(
        protocol,
        "_resolve_action_sampling_params_cls",
        lambda server_args: Cosmos3SamplingParams,
    )

    async def forward(req):
        return SimpleNamespace(
            output=[{"request_id": req.request_id, "actions": [[0.0]]}]
        )

    monkeypatch.setattr(protocol.async_scheduler_client, "forward", forward)
    with TestClient(app) as client:
        yield client


def _http_payload(**parameters) -> dict:
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    return {
        "request_id": "cosmos3-http-1",
        "model": "cosmos3-edge",
        "input": {
            "task": "pick up the block",
            "observation": {
                "image": {
                    "dtype": "uint8",
                    "shape": [8, 8, 3],
                    "values": image.tolist(),
                },
            },
        },
        "parameters": {"domain_name": "droid_lerobot", **parameters},
    }


def test_route_returns_400_for_oversized_num_inference_steps(cosmos3_client):
    reply = cosmos3_client.post(
        "/v1/actions/generations", json=_http_payload(num_inference_steps=999_999)
    )
    assert reply.status_code == 400
    assert "num_inference_steps" in reply.json()["detail"]


def test_route_returns_400_for_oversized_resolution(cosmos3_client):
    reply = cosmos3_client.post(
        "/v1/actions/generations", json=_http_payload(height=99_999, width=99_999)
    )
    assert reply.status_code == 400
    assert "height" in reply.json()["detail"] or "width" in reply.json()["detail"]


def test_route_returns_400_for_oversized_action_horizon(cosmos3_client):
    reply = cosmos3_client.post(
        "/v1/actions/generations", json=_http_payload(action_horizon=99_999)
    )
    assert reply.status_code == 400
    assert "action_horizon" in reply.json()["detail"]
