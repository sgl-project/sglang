# SPDX-License-Identifier: Apache-2.0
"""Live smoke tests for HttpActionClient against a running SGLang Pi0.5 server.

Run against a local server on port 30000:
    SGLANG_ACTION_SERVER_URL=http://127.0.0.1:30000 pytest tests/test_smoke.py -v
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from sglang_robotics_client import (
    HttpActionClient,
    Observation,
    Parameters,
    PolicyMetadata,
    RuntimeOptions,
)

SERVER_URL = os.environ.get("SGLANG_ACTION_SERVER_URL")

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(
        not SERVER_URL,
        reason="Set SGLANG_ACTION_SERVER_URL (e.g. http://127.0.0.1:30000) to run live smoke tests",
    ),
]


@pytest.fixture(scope="module")
def client() -> HttpActionClient:
    assert SERVER_URL is not None
    with HttpActionClient(SERVER_URL, timeout=60.0) as c:
        yield c


def _make_observation(
    meta: PolicyMetadata,
    *,
    task: str = "pick up the block",
    noise: np.ndarray | None = None,
) -> Observation:
    h, w = meta.image_size
    image = np.zeros((h, w, 3), dtype=np.uint8)
    return Observation(
        task=task,
        images={k: image for k in meta.image_keys},
        state=np.zeros((meta.state_dim,), dtype=np.float32),
        noise=noise,
    )


def test_smoke_metadata(client: HttpActionClient) -> None:
    meta = client.metadata(refresh=True)
    assert meta.policy_family == "pi05"
    assert meta.image_keys
    assert meta.action_horizon > 0
    assert meta.action_dim > 0
    assert meta.state_dim > 0


def test_smoke_generate_envelope(client: HttpActionClient) -> None:
    meta = client.metadata()
    obs = _make_observation(meta)
    result = client.generate(
        obs,
        runtime=RuntimeOptions(return_timing=True),
        request_id="smoke_envelope",
    )
    assert result.request_id == "smoke_envelope"
    assert result.actions.shape == (meta.action_horizon, meta.action_dim)
    assert result.actions.dtype == np.float32
    assert np.all(np.isfinite(result.actions))
    assert result.timings is not None


def test_smoke_generate_raw(client: HttpActionClient) -> None:
    meta = client.metadata()
    obs = _make_observation(meta)
    result = client.generate(
        obs,
        response_format="raw",
        runtime=RuntimeOptions(return_timing=True, prefix_cache=False),
    )
    assert result.request_id is None
    assert result.actions.shape == (meta.action_horizon, meta.action_dim)
    assert result.actions.dtype == np.float32
    assert np.all(np.isfinite(result.actions))


def test_smoke_deterministic_noise(client: HttpActionClient) -> None:
    meta = client.metadata()
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((meta.action_horizon, meta.padded_action_dim)).astype(
        np.float32
    )
    obs = _make_observation(meta, noise=noise)

    r1 = client.generate(obs, runtime=RuntimeOptions(prefix_cache=False))
    r2 = client.generate(obs, runtime=RuntimeOptions(prefix_cache=False))
    assert np.allclose(r1.actions, r2.actions, atol=1e-4, rtol=1e-4)


def test_smoke_rtc_guidance(client: HttpActionClient) -> None:
    meta = client.metadata()
    obs = _make_observation(meta)
    first = client.generate(obs, runtime=RuntimeOptions(prefix_cache=False))

    guided = client.generate(
        obs,
        parameters=Parameters(
            extra={
                "rtc_guidance": {
                    "actions": first.actions[4:],
                    "inference_delay": 2,
                }
            }
        ),
        runtime=RuntimeOptions(prefix_cache=False),
    )
    assert guided.actions.shape == (meta.action_horizon, meta.action_dim)
    assert np.all(np.isfinite(guided.actions))


def test_smoke_release_session(client: HttpActionClient) -> None:
    client.release_session("smoke-session-id")
