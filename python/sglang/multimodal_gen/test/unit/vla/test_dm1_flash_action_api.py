# SPDX-License-Identifier: Apache-2.0
"""DM1-Flash Dexinf HTTP router, history concurrency, unified /v1/infer, and /v1/actions."""

import asyncio
import base64
import io
import json
import pickle
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    DM1_FLASH_ROBOTS,
    DM1FlashPipelineConfig,
)
from sglang.multimodal_gen.runtime.entrypoints.action import dm1_flash as api_mod
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
    pack_msgpack,
    unpack_msgpack,
)


def _png_bytes(w=32, h=24, color=(10, 20, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _v1_payload(**obs_overrides):
    img = np.zeros((8, 8, 3), dtype=np.uint8).tolist()
    obs = {
        "images": {"head": img, "left_wrist": img, "right_wrist": img},
        "state": [0.0] * 14,
    }
    obs.update(obs_overrides)
    return {"input": {"task": "pick up cube", "observation": obs}}


@pytest.fixture
def client():
    app = FastAPI()
    cfg = DM1FlashPipelineConfig()
    app.state.server_args = SimpleNamespace(
        model_path="/tmp/dm1-flash",
        served_model_name="Dexmal/DM1-Flash",
        revision=None,
        tp_size=1,
        pipeline_config=cfg,
        pipeline_class_name="DM1FlashPipeline",
        output_path=None,
        comfyui_mode=False,
    )
    app.state.worker_processes = []
    app.state.disagg_server = app.state.broker_task = None
    app.include_router(cfg.custom_action_router())
    return TestClient(app), app


def _stub_infer_output(
    robot="piperx", control="tcp", mode="no_cot", history_steps=None
):
    width = 7 if robot in ("nexarm", "franka", "so101") else 14
    actions = [[0.1] * width for _ in range(50)]
    steps = list(history_steps or [])
    dexinf = {
        "mode": mode,
        "robot": robot,
        "output": control,
        "tcp_frame": "canonical_contact_in_each_arm_base",
        "enable_cot": mode == "cot",
        "cot_generated_tokens": 12 if mode == "cot" else 0,
        "checkpoint_step": 6000,
        "worker": 0,
        "step": 30,
        "history_steps": steps,
        "history_frames_per_view": {
            "head": len(steps),
            "left_wrist": len(steps),
            "right_wrist": len(steps),
        },
        "response": actions,
        "ik_hold_steps": 0,
        "timings": {
            "prompt_tokens": 960,
            "generated_tokens": 12 if mode == "cot" else 0,
            "memory_video_patches": len(steps) * 96,
            "total_ms": 25.0,
        },
    }
    return {
        "request_id": "req-1",
        "actions": np.asarray(actions, dtype=np.float32),
        "parameters": {"num_inference_steps": 10},
        "timings": dexinf["timings"],
        "extras": {"dexinf": dexinf, "cot": None},
    }


def test_scoped_health_and_all_robot_metadata_routes(client, monkeypatch):
    tc, app = client
    for robot in DM1_FLASH_ROBOTS:
        resp = tc.get(f"/{robot}/metadata")
        assert resp.status_code == 200
        assert resp.json()["robot"] == robot

    app.state.server_args.tp_size = 4
    h = tc.get("/no_cot/piperx/tcp/health")
    assert h.status_code == 200
    assert h.json()["tensor_parallel_size"] == 4
    assert h.json()["response_shape"] == [50, 14]
    app.state.server_args.tp_size = 1

    nh = tc.get("/cot/nexarm/tcp/front_first/health")
    assert nh.status_code == 200
    assert nh.json()["unlabeled_image_streams"] == ["front", "left", "right", "wrist"]
    assert tc.get("/no_cot/unknown_robot/health").status_code == 404
    assert tc.get("/no_cot/piperx/tcp/front_first/health").status_code == 404

    from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
        async_scheduler_client,
    )

    monkeypatch.setattr(
        async_scheduler_client, "failure_reason", "Scheduler worker exited"
    )
    for failed_path in ("/no_cot/health", "/no_cot/piperx/tcp/health", "/ready"):
        r_fail = tc.get(failed_path)
        assert r_fail.status_code == 503
        assert r_fail.json()["ready"] is False


def test_dexinf_episode_lifecycle_history_and_races(client, monkeypatch):
    tc, app = client
    app.state.server_args.tp_size = 2
    captured = []

    async def fake_infer(payload, server_args):
        captured.append(payload)
        return _stub_infer_output(
            history_steps=payload["input"]["observation"]["history_steps"]
        )

    monkeypatch.setattr(api_mod, "infer_action", fake_infer)
    png = _png_bytes()
    cams = json.dumps(["head", "left_wrist", "right_wrist"])
    three = [("image", (f"v{i}.png", png, "image/png")) for i in range(3)]

    assert (
        tc.post(
            "/no_cot/piperx/tcp/start_episode", data={"session_id": "ep-1"}
        ).status_code
        == 200
    )
    for step_str in ("0", "10", "27", "58"):
        r_push = tc.post(
            "/no_cot/piperx/tcp/push_history_frame",
            data={
                "session_id": "ep-1",
                "logical_action_step": step_str,
                "image_keys": cams,
            },
            files=three,
        )
        assert r_push.status_code == 200

    r_infer = tc.post(
        "/no_cot/piperx/tcp/process_frame",
        data={
            "session_id": "ep-1",
            "current_action_step": "90",
            "text": "pick up the blue block",
            "states": json.dumps([0.0] * 14),
            "state_space": "joint",
            "image_keys": cams,
        },
        files=three,
    )
    assert r_infer.status_code == 200
    assert r_infer.headers["x-dm05-tp-size"] == "2"
    assert r_infer.headers["x-dm05-memory-frames"] == "3"
    assert captured[0]["input"]["observation"]["history_steps"] == [0, 27, 58]
    assert (
        tc.post(
            "/no_cot/piperx/tcp/push_history_frame",
            data={"session_id": "ep-1", "logical_action_step": "90"},
            files=[("image", ("h.png", _png_bytes(64, 48), "image/png"))],
        ).status_code
        == 400
    )
    assert (
        tc.post(
            "/no_cot/piperx/tcp/end_episode", data={"session_id": "ep-1"}
        ).status_code
        == 200
    )

    async def _check_races():
        store = api_mod.DM1EpisodeHistoryStore(max_sessions=4)
        arr = np.zeros((8, 8, 3), dtype=np.uint8)
        sel = dict(step=30, instruction="a", memory_enabled=True, tolerance_steps=5)

        # In-flight finish must not resurrect a session ended concurrently.
        k1 = ("no_cot", "piperx", "r1")
        await store.start(k1)
        await store.push(k1, 0, [arr, None, None], reset_memory=False)
        c1, _, g1, s1 = await store.select(k1, reset_memory=False, **sel)
        await store.end(k1)
        await store.finish(
            k1,
            step=30,
            instruction="a",
            memory_enabled=True,
            clear=c1,
            expected_generation=g1,
            clear_up_to_seq=s1,
        )
        assert k1 not in store._episodes

        # Reset finish must keep frames pushed after select.
        k2 = ("no_cot", "piperx", "r2")
        await store.start(k2)
        await store.push(k2, 0, [arr, None, None], reset_memory=False)
        c2, _, g2, s2 = await store.select(k2, reset_memory=True, **sel)
        await store.push(k2, 60, [arr, None, None], reset_memory=False)
        await store.finish(
            k2,
            step=30,
            instruction="a",
            memory_enabled=True,
            clear=c2,
            expected_generation=g2,
            clear_up_to_seq=s2,
        )
        assert list(store._episodes[k2].frames.keys()) == [60]

        # Finish from before start_episode must not clobber the new episode.
        k3 = ("no_cot", "piperx", "r3")
        c3, _, g3, s3 = await store.select(k3, reset_memory=True, **sel)
        await store.start(k3)
        await store.push(k3, 0, [arr, None, None], reset_memory=False)
        await store.finish(
            k3,
            step=90,
            instruction="a",
            memory_enabled=True,
            clear=c3,
            expected_generation=g3,
            clear_up_to_seq=s3,
        )
        assert list(store._episodes[k3].frames.keys()) == [0]

        # A push during the first request of a session must not hide its instruction.
        k4 = ("no_cot", "piperx", "r4")
        c4, _, g4, s4 = await store.select(k4, reset_memory=False, **sel)
        await store.push(k4, 0, [arr, None, None], reset_memory=False)
        await store.finish(
            k4,
            step=30,
            instruction="a",
            memory_enabled=True,
            clear=c4,
            expected_generation=g4,
            clear_up_to_seq=s4,
        )
        other = {**sel, "instruction": "b"}
        assert (await store.select(k4, reset_memory=False, **other))[:2] == (True, [])

    asyncio.run(_check_races())


def test_session_end_keeps_frames_of_a_running_request_then_frees_them():
    """Eviction must not disturb pages a worker reads, nor leak them afterwards."""

    async def _run():
        store = api_mod.DM1EpisodeHistoryStore(max_sessions=1, share_frames=True)
        key = ("no_cot", "piperx", "s")
        frames = {s: np.full((8, 8, 3), s, dtype=np.uint8) for s in (0, 30)}
        for step, frame in frames.items():
            await store.push(key, step, [frame, None, None], reset_memory=False)
        _, selected, _, _ = await store.select(
            key,
            step=60,
            instruction="a",
            memory_enabled=True,
            reset_memory=False,
            tolerance_steps=5,
        )
        segment = weakref.ref(selected[0][1][0].segment)
        worker = pickle.loads(pickle.dumps(selected))
        del selected
        await store.start(("no_cot", "piperx", "other"))
        assert key not in store._episodes
        # an executor thread holds its last result until it is joined
        await asyncio.get_running_loop().shutdown_default_executor()
        assert segment() is None
        for step, (view, _, _) in worker:
            np.testing.assert_array_equal(view, frames[step])

    asyncio.run(_run())


def test_history_push_cannot_land_after_a_later_episode_request(client):
    """Frames decode in threads, so a later request must wait for them."""
    _, app = client
    route = "/no_cot/piperx/{}".format

    async def _overlap() -> int:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://x") as http:
            old = {"session_id": "s", "logical_action_step": "900"}
            push = asyncio.create_task(
                http.post(
                    route("push_history_frame"),
                    data=old,
                    files=[("image", ("h.png", _png_bytes(640, 480), "image/png"))],
                )
            )
            later = asyncio.create_task(
                http.post(route("start_episode"), data={"session_id": "s"})
            )
            assert {(await r).status_code for r in (push, later)} == {200}
        store = app.state.dm1_flash_history_store
        return len(store._episodes["no_cot", "piperx", "s"].frames)

    assert asyncio.run(_overlap()) == 0


def test_wire_error_status_codes_and_disabled_cot(client, monkeypatch):
    tc, app = client
    png = _png_bytes()
    three = [("image", ("v.png", png, "image/png"))] * 3
    cams = json.dumps(["head", "left_wrist", "right_wrist"])
    base_form = {
        "text": "pick up cube",
        "states": json.dumps([0.0] * 14),
        "state_space": "joint",
        "image_keys": cams,
    }

    assert (
        tc.post(
            "/no_cot/piperx/tcp/process_frame?cot=true", data={"text": "grasp"}
        ).status_code
        == 400
    )
    assert (
        tc.post(
            "/no_cot/piperx/tcp/process_frame",
            data={**base_form, "action_head": "other"},
            files=three,
        ).status_code
        == 400
    )
    assert (
        tc.post(
            "/no_cot/aloha/tcp/push_history_frame",
            data={"session_id": "s1", "logical_action_step": "0"},
            files=[("image", ("h.png", png, "image/png"))],
        ).status_code
        == 400
    )
    assert (
        tc.post(
            "/no_cot/piperx/tcp/process_frame",
            data={**base_form, "states": "[" * 10000 + "]" * 10000},
            files=three,
        ).status_code
        == 400
    )
    assert (
        tc.post(
            "/no_cot/so101/eef/process_frame",
            data={
                "text": "pick up cube",
                "states": json.dumps([0.0] * 6),
                "robot_type": "dm05_so101",
                "control_mode": "eef",
                "output_mode": "joint",
                "joint_units": "lerobot_degrees",
                "state_space": "joint",
                "control_frequency": "0",
                "image_keys": json.dumps(["top", "wrist"]),
            },
            files=[("image", ("v.png", png, "image/png"))] * 2,
        ).status_code
        == 400
    )

    app.state.server_args.pipeline_config.enable_cot = False
    assert tc.get("/cot/health").status_code == 503
    assert (
        tc.post("/cot/piperx/tcp/start_episode", data={"session_id": "s1"}).status_code
        == 503
    )

    app.state.server_args.pipeline_config.enable_cot = True
    monkeypatch.setattr(
        api_mod,
        "infer_action",
        AsyncMock(side_effect=RuntimeError("DM1 CoT reached token limit")),
    )
    assert (
        tc.post(
            "/cot/piperx/tcp/process_frame", data=base_form, files=three
        ).status_code
        == 502
    )
    assert (
        tc.post("/v1/actions/generations", json=_v1_payload(mode="cot")).status_code
        == 502
    )

    monkeypatch.setattr(
        api_mod,
        "infer_action",
        AsyncMock(
            side_effect=RuntimeError("DM1 prompt exceeds the available context (5000)")
        ),
    )
    assert (
        tc.post(
            "/no_cot/piperx/tcp/process_frame", data=base_form, files=three
        ).status_code
        == 400
    )
    assert tc.post("/v1/actions/generations", json=_v1_payload()).status_code == 400


def _capture_observations(monkeypatch):
    seen = []

    async def infer(payload, server_args):
        seen.append(payload["input"]["observation"])
        return _stub_infer_output()

    monkeypatch.setattr(api_mod, "infer_action", infer)
    return seen


def test_standard_v1_actions_endpoint_json_and_msgpack(client, monkeypatch):
    tc, _ = client
    seen = _capture_observations(monkeypatch)
    assert tc.get("/v1/actions/metadata").json()["policy_family"] == "dm1_flash"

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    payload = {
        "input": {
            "task": "pick up block",
            "observation": {
                "images": {"head": frame, "left_wrist": frame, "right_wrist": frame},
                "state": [0.0] * 14,
            },
        },
        "parameters": {"robot": "yam", "control": "tcp", "mode": "cot"},
    }
    resp = tc.post(
        "/v1/actions/generations",
        content=pack_msgpack(payload),
        headers={
            "content-type": "application/msgpack",
            "accept": "application/msgpack",
        },
    )
    assert resp.status_code == 200
    decoded = unpack_msgpack(resp.content)
    assert (seen[0]["robot"], seen[0]["mode"]) == ("yam", "cot")
    assert decoded["data"][0]["action"]["shape"] == [50, 14]


def test_unified_dexinf_infer_and_ready_routes(client, monkeypatch):
    tc, _ = client
    png = _png_bytes()
    b64_png = base64.b64encode(png).decode("ascii")

    r_ready = tc.get("/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["ready"] is True

    seen = _capture_observations(monkeypatch)
    views = [_png_bytes(color=(red, 0, 0)) for red in (10, 20, 30)]
    r_mp = tc.post(
        "/v1/infer",
        data={
            "mode": "cot",
            "robot_type": "piperx",
            "output": "tcp",
            "state_space": "joint",
            "text": "pick up the blue block",
            "states": json.dumps([0.0] * 14),
            "image_keys": json.dumps(["head", "left_wrist", "right_wrist"]),
        },
        files=[("image", ("v.png", png, "image/png")) for png in views],
    )
    assert r_mp.status_code == 200
    assert seen[0]["mode"] == "cot"
    assert [int(v[0, 0, 0]) for v in seen[0]["images"].values()] == [10, 20, 30]
    body_mp = r_mp.json()
    assert body_mp["actions"] == body_mp["response"]
    assert body_mp["metadata"]["robot_type"] == "piperx"
    assert r_mp.headers["x-dm05-output-mode"] == "tcp"

    json_req = {
        "mode": "no_cot",
        "robot_type": "so101_nexarm",
        "output": "joint",
        "state_space": "joint",
        "text": "pick up the blue block",
        "states": [0.0] * 12,
        "image_keys": ["head", "left_wrist", "right_wrist"],
        "joint_units": {"left": "lerobot_degrees", "right": "urdf_radians"},
        "calibration_sha256": {"left": api_mod.SO101_NEXARM_CALIBRATION_SHA256},
        "images": [b64_png, b64_png, b64_png],
    }
    assert tc.post("/v1/infer", json=json_req).status_code == 200
    mixed = {**json_req, "joint_units": '"mixed"'}
    assert tc.post("/v1/infer", json=mixed).status_code == 400
    assert (
        tc.post(
            "/process_frame",
            json={
                "mode": "no_cot",
                "robot_type": "piperx",
                "output": "tcp",
                "state_space": "joint",
                "text": "pick up the blue block",
                "states": [0.0] * 14,
                "images": [b64_png, b64_png, b64_png],
            },
        ).status_code
        == 200
    )

    assert (
        tc.post("/v1/infer", json={**json_req, "images": ["bad!!!"]}).status_code == 400
    )
    assert tc.post("/v1/infer", json={**json_req, "control": "tcp"}).status_code == 400
    assert (
        tc.post(
            "/v1/infer",
            content='{"mode":"no_cot","robot_type":"piperx","output":"tcp","text":"g","states":[NaN],"images":["'
            + b64_png
            + '"]}',
            headers={"content-type": "application/json"},
        ).status_code
        == 400
    )
    assert (
        tc.post(
            "/v1/infer", content="plain", headers={"content-type": "text/plain"}
        ).status_code
        == 400
    )
