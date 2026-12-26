# SPDX-License-Identifier: Apache-2.0
"""Unit tests for HttpActionClient, codec, metadata and wire translation."""

from __future__ import annotations

import json
from collections.abc import Callable
from urllib.parse import urlsplit

import numpy as np
import pytest
import requests
from requests.adapters import BaseAdapter

from sglang_robotics_client import (
    ActionClientError,
    HttpActionClient,
    Observation,
    Parameters,
    RuntimeOptions,
    packb,
    unpackb,
)


def _sample_metadata() -> dict:
    return {
        "object": "action.metadata",
        "model": "pi05_droid",
        "model_path": "/models/pi05_droid",
        "policy_family": "pi05",
        "input": {
            "image_keys": ["exterior_image_1_left", "wrist_image_left"],
            "image_size": [224, 224],
            "state_dim": 8,
        },
        "output": {
            "action_type": "continuous",
            "action_horizon": 10,
            "action_dim": 7,
            "padded_action_dim": 32,
            "dtype": "float32",
        },
        "defaults": {"num_inference_steps": 10},
        "capabilities": {
            "exact_prefix_cache": True,
            "cuda_graph": True,
            "realtime_websocket": True,
            "openpi_websocket": True,
        },
    }


def _sample_observation() -> Observation:
    return Observation(
        task="pick up the cup",
        images={
            "exterior_image_1_left": np.zeros((224, 224, 3), dtype=np.uint8),
            "wrist_image_left": np.ones((224, 224, 3), dtype=np.uint8),
        },
        state=np.zeros((8,), dtype=np.float32),
    )


def _make_response(
    status_code: int,
    *,
    json_body: object | None = None,
    content: bytes = b"",
    headers: dict[str, str] | None = None,
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp.encoding = "utf-8"
    if headers:
        resp.headers.update(headers)
    if json_body is not None:
        resp._content = json.dumps(json_body).encode("utf-8")
        resp.headers.setdefault("content-type", "application/json")
    else:
        resp._content = content
    return resp


class _MockAdapter(BaseAdapter):
    def __init__(
        self, handler: Callable[[requests.PreparedRequest], requests.Response]
    ) -> None:
        super().__init__()
        self._handler = handler

    def send(self, request: requests.PreparedRequest, **kwargs) -> requests.Response:
        resp = self._handler(request)
        resp.request = request
        return resp

    def close(self) -> None:
        pass


def _request_path(request: requests.PreparedRequest) -> str:
    return urlsplit(request.url or "").path


def _client_with_transport(
    handler: Callable[[requests.PreparedRequest], requests.Response],
) -> HttpActionClient:
    client = HttpActionClient("http://testserver")
    adapter = _MockAdapter(handler)
    client._session.mount("http://", adapter)
    client._session.mount("https://", adapter)
    return client


def test_codec_roundtrip() -> None:
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    raw = packb({"arr": arr, "scalar": np.float32(1.5), "text": "ok"})
    out = unpackb(raw)
    assert np.array_equal(out["arr"], arr)
    assert out["arr"].dtype == np.float32
    assert out["scalar"] == pytest.approx(1.5)
    assert out["text"] == "ok"


def test_metadata_caching_and_refresh() -> None:
    calls = 0

    def handler(request: requests.PreparedRequest) -> requests.Response:
        nonlocal calls
        assert request.method == "GET"
        assert _request_path(request) == "/v1/actions/metadata"
        calls += 1
        return _make_response(200, json_body=_sample_metadata())

    with _client_with_transport(handler) as client:
        m1 = client.metadata()
        m2 = client.metadata()
        m3 = client.metadata(refresh=True)
        assert m1 == m2 == m3
        assert m1.policy_family == "pi05"
        assert m1.action_horizon == 10
        assert m1.action_dim == 7
        assert calls == 2


def test_generate_envelope_msgpack() -> None:
    expected_actions = np.ones((10, 7), dtype=np.float32)

    def handler(request: requests.PreparedRequest) -> requests.Response:
        if _request_path(request) == "/v1/actions/metadata":
            return _make_response(200, json_body=_sample_metadata())
        assert request.method == "POST"
        assert _request_path(request) == "/v1/actions/generations"
        assert request.headers["Content-Type"] == "application/msgpack"
        assert request.headers["Accept"] == "application/msgpack"
        assert isinstance(request.body, bytes)
        body = unpackb(request.body)
        assert body["request_id"] == "req_1"
        assert body["input"]["task"] == "pick up the cup"
        assert body["runtime"]["output_format"] == "numpy"
        assert body["runtime"]["response_format"] == "envelope"
        assert body["parameters"]["seed"] == 42
        assert body["parameters"]["rtc_guidance"]["inference_delay"] == 2
        assert body["input"]["observation"]["reset"] is True

        reply = {
            "id": "req_1",
            "object": "action.generation",
            "data": [{"index": 0, "action": {"values": expected_actions}}],
            "usage": {"action_horizon": 10, "action_dim": 7},
            "timings": {"total_ms": 12.5},
        }
        return _make_response(
            200,
            content=packb(reply),
            headers={"content-type": "application/msgpack"},
        )

    with _client_with_transport(handler) as client:
        obs = _sample_observation()
        obs_with_extra = Observation(
            task=obs.task,
            images=obs.images,
            state=obs.state,
            extra={"reset": True},
        )
        result = client.generate(
            obs_with_extra,
            parameters=Parameters(
                seed=42,
                extra={
                    "rtc_guidance": {
                        "actions": np.zeros((4, 7), dtype=np.float32),
                        "inference_delay": 2,
                    }
                },
            ),
            request_id="req_1",
        )
        assert result.request_id == "req_1"
        assert np.array_equal(result.actions, expected_actions)
        assert result.usage == {"action_horizon": 10, "action_dim": 7}
        assert result.timings == {"total_ms": 12.5}
        assert result.received_at > 0


def test_generate_raw_format() -> None:
    expected_actions = np.full((10, 7), 0.25, dtype=np.float32)

    def handler(request: requests.PreparedRequest) -> requests.Response:
        if _request_path(request) == "/v1/actions/metadata":
            return _make_response(200, json_body=_sample_metadata())
        return _make_response(
            200,
            content=packb({"actions": expected_actions}),
            headers={"content-type": "application/msgpack"},
        )

    with _client_with_transport(handler) as client:
        result = client.generate(_sample_observation(), response_format="raw")
        assert result.request_id is None
        assert np.array_equal(result.actions, expected_actions)


def test_generate_local_validation_sends_nothing() -> None:
    post_called = False

    def handler(request: requests.PreparedRequest) -> requests.Response:
        nonlocal post_called
        if _request_path(request) == "/v1/actions/metadata":
            return _make_response(200, json_body=_sample_metadata())
        post_called = True
        return _make_response(500)

    with _client_with_transport(handler) as client:
        bad_obs = Observation(
            task="bad",
            images={"wrong_cam": np.zeros((224, 224, 3), dtype=np.uint8)},
            state=np.zeros((8,), dtype=np.float32),
        )
        with pytest.raises(ValueError, match="image keys"):
            client.generate(bad_obs)

        with pytest.raises(ValueError, match="deadline_ms"):
            client.generate(
                _sample_observation(),
                runtime=RuntimeOptions(deadline_ms=0.0),
            )
        assert not post_called


def test_generate_http_errors() -> None:
    status_to_return = 504

    def handler(request: requests.PreparedRequest) -> requests.Response:
        if _request_path(request) == "/v1/actions/metadata":
            return _make_response(200, json_body=_sample_metadata())
        return _make_response(status_to_return, json_body={"detail": "boom"})

    with _client_with_transport(handler) as client:
        with pytest.raises(ActionClientError) as exc_info:
            client.generate(_sample_observation())
        assert exc_info.value.status == 504

        status_to_return = 400
        with pytest.raises(ActionClientError) as exc_info:
            client.generate(_sample_observation())
        assert exc_info.value.status == 400
        assert exc_info.value.detail == "boom"


def test_release_session() -> None:
    seen_paths: list[str] = []

    def handler(request: requests.PreparedRequest) -> requests.Response:
        assert request.method == "DELETE"
        seen_paths.append(_request_path(request))
        return _make_response(204)

    with _client_with_transport(handler) as client:
        client.release_session("ep-123")
        assert seen_paths == ["/v1/actions/sessions/ep-123"]
