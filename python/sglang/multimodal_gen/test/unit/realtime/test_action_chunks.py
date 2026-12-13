# SPDX-License-Identifier: Apache-2.0
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.multimodal_gen.action_client import ActionChunkBuffer
from sglang.multimodal_gen.configs.sample.praxis import PraxisSamplingParams
from sglang.multimodal_gen.runtime.entrypoints.action import api, protocol
from sglang.multimodal_gen.runtime.realtime.action_chunk import (
    ActionChunkConflict,
    ActionDeadlineExceeded,
    parse_chunk_request,
)
from sglang.multimodal_gen.runtime.realtime.session import (
    RealtimeSessionCache,
)


def reply(tag, commands):
    return {
        "realtime": {k: v for k, v in tag.items() if k != "action_prefix"},
        "data": [{"action": {"values": commands}}],
    }


def test_controller_keeps_the_remaining_old_commands(monkeypatch):
    now = 1000
    monkeypatch.setattr(time, "time_ns", lambda: now * 1_000_000)
    buf = ActionChunkBuffer("robot")
    bootstrap = buf.request(1010, 0)
    assert buf.accept(reply(bootstrap, [[1], [2], [3], [4]]))
    assert buf.pop().item() == 1
    pending = buf.request(1010, 2)
    assert pending["action_prefix"] == [[2], [3]]
    assert buf.pop().item() == 2
    now = 1010
    assert not buf.accept(reply(pending, [[2], [3], [8]]))
    assert buf.pop().item() == 3
    older = buf.request(1050, 1)
    newer = buf.request(1050, 1)
    assert not buf.accept(reply(older, [[4], [8]]))
    assert buf.accept(reply(newer, [[-4], [9]]))
    assert [buf.pop().item(), buf.pop().item()] == [4, 9]
    assert buf.pop() is None


def test_request_prefix_contract():
    config = SimpleNamespace(action_dim=2, action_horizon=4)
    tag = {
        "session_id": "left",
        "start_step": 1,
        "deadline_unix_ms": time.time_ns() // 1_000_000 + 60000,
    }
    assert parse_chunk_request(
        {**tag, "action_prefix": [[0, 1]]}, config, supports_prefix=True
    )["action_prefix"].shape == (1, 2)
    for malformed in ([[1]], [[0, np.nan]], 4):
        with pytest.raises(ValueError):
            parse_chunk_request(
                {**tag, "action_prefix": malformed}, config, supports_prefix=True
            )
    with pytest.raises(ActionDeadlineExceeded):
        parse_chunk_request(
            {**tag, "deadline_unix_ms": 1}, config, supports_prefix=True
        )


def test_step_guard_tracks_commits_not_attempts():
    cache = RealtimeSessionCache()
    item = SimpleNamespace(
        realtime_session_id="action/robot",
        extra={"action_session": True, "action_realtime": {"start_step": 7}},
    )
    cache.attach(item)
    cache.attach(item)  # a failed forward must not reserve the step
    cache.commit_actions([item])
    with pytest.raises(ActionChunkConflict):
        cache.attach(item)
    item.extra["action_realtime"]["start_step"] = 8
    cache.attach(item)
    assert item.session.last_action_step == 8


@pytest.mark.parametrize("late_reply", [False, True])
def test_timed_action_http(monkeypatch, late_reply):
    now_ms = 1000
    monkeypatch.setattr(time, "time_ns", lambda: now_ms * 1_000_000)
    app = FastAPI()
    app.include_router(api.router)
    app.state.server_args = SimpleNamespace(
        pipeline_config=SimpleNamespace(default_num_inference_steps=10),
        num_gpus=1,
        served_model_name="test",
    )
    monkeypatch.setattr(
        protocol, "build_action_sampling_params", lambda *_: PraxisSamplingParams()
    )
    monkeypatch.setattr(
        protocol,
        "prepare_request",
        lambda *_: SimpleNamespace(extra={}, realtime_session_id=None),
    )
    calls = []

    async def forward(req, timeout_ms):
        nonlocal now_ms
        assert req.realtime_session_id == "action/robot"
        assert 0 < timeout_ms <= 60000
        calls.append(req)
        if len(calls) > 1:
            return SimpleNamespace(error="action_chunk_conflict")
        if late_reply:
            now_ms = tag["deadline_unix_ms"] + 1
        return SimpleNamespace(error=None, output=[{"actions": [[1.0]]}])

    monkeypatch.setattr(protocol.async_scheduler_client, "forward", forward)
    url = "/v1/actions/generations"
    buf = ActionChunkBuffer("robot")
    tag = buf.request(time.time_ns() // 1_000_000 + 60000, 0)
    with TestClient(app) as client:
        response = client.post(url, json={"realtime": tag})
        assert response.status_code == 200
        result = response.json()
        assert result["realtime"]["start_step"] == tag["start_step"]
        assert result["data"][0]["action"]["values"] == [[1.0]]
        assert buf.accept(result) is not late_reply
        # Retry the committed step with a fresh deadline.
        tag["deadline_unix_ms"] = now_ms + 60000
        assert client.post(url, json={"realtime": tag}).status_code == 409
        tag["deadline_unix_ms"] = 1
        assert client.post(url, json={"realtime": tag}).status_code == 504
    assert len(calls) == 2
