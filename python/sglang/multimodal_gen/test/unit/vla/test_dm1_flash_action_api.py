# SPDX-License-Identifier: Apache-2.0

import asyncio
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
    if mode == "cot":
        dexinf["thinking"] = "Look at block."
        dexinf["answer"] = "Move to block."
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
    body = h.json()
    assert body["enable_cot"] is False
    assert body["default_robot_type"] == "piperx"
    assert body["response_shape"] == [50, 14]
    assert body["tensor_parallel_size"] == 4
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
    for failed_path in ("/no_cot/health", "/no_cot/piperx/tcp/health"):
        r_fail = tc.get(failed_path)
        assert r_fail.status_code == 503
        fail_body = r_fail.json()
        assert fail_body["ready"] is False
        assert fail_body["fully_ready"] is False
        assert "Scheduler worker exited" in fail_body["error"]


def test_dexinf_episode_lifecycle_history_and_headers(client, monkeypatch):
    tc, app = client
    app.state.server_args.tp_size = 2
    captured = []

    async def fake_infer(payload, server_args):
        captured.append(payload)
        hsteps = payload["input"]["observation"]["history_steps"]
        return _stub_infer_output(history_steps=hsteps)

    monkeypatch.setattr(api_mod, "infer_action", fake_infer)
    png = _png_bytes()

    r_start = tc.post(
        "/no_cot/piperx/tcp/start_episode",
        data={"session_id": "ep-1"},
    )
    assert r_start.status_code == 200
    assert r_start.json()["ok"] is True

    r_push = tc.post(
        "/no_cot/piperx/tcp/push_history_frame",
        data={
            "session_id": "ep-1",
            "logical_action_step": "0",
            "image_keys": json.dumps(["head", "left_wrist", "right_wrist"]),
        },
        files=[
            ("image", ("h.png", png, "image/png")),
            ("image", ("l.png", png, "image/png")),
            ("image", ("r.png", png, "image/png")),
        ],
    )
    assert r_push.status_code == 200
    assert r_push.json()["buffer_size"] == 1

    for step_str in ("10", "27", "58"):
        r_more = tc.post(
            "/no_cot/piperx/tcp/push_history_frame",
            data={
                "session_id": "ep-1",
                "logical_action_step": step_str,
                "image_keys": json.dumps(["head", "left_wrist", "right_wrist"]),
            },
            files=[
                ("image", ("h.png", png, "image/png")),
                ("image", ("l.png", png, "image/png")),
                ("image", ("r.png", png, "image/png")),
            ],
        )
        assert r_more.status_code == 200

    r_infer = tc.post(
        "/no_cot/piperx/tcp/process_frame",
        data={
            "session_id": "ep-1",
            "current_action_step": "90",
            "text": "pick up the blue block",
            "states": json.dumps([0.0] * 14),
            "state_space": "joint",
            "image_keys": json.dumps(["head", "left_wrist", "right_wrist"]),
        },
        files=[
            ("image", ("v1.png", png, "image/png")),
            ("image", ("v2.png", png, "image/png")),
            ("image", ("v3.png", png, "image/png")),
        ],
    )
    assert r_infer.status_code == 200
    assert r_infer.headers["x-dm05-tp-size"] == "2"
    assert r_infer.headers["x-dm05-memory-frames"] == "3"
    assert r_infer.headers["x-dm05-cot"] == "false"
    assert r_infer.headers["x-dm05-output-mode"] == "tcp"
    assert len(r_infer.json()["response"]) == 50
    assert captured[0]["input"]["observation"]["history_steps"] == [0, 27, 58]

    r_bad_res = tc.post(
        "/no_cot/piperx/tcp/push_history_frame",
        data={"session_id": "ep-1", "logical_action_step": "90"},
        files=[("image", ("h.png", _png_bytes(64, 48), "image/png"))],
    )
    assert r_bad_res.status_code == 400

    r_end = tc.post(
        "/no_cot/piperx/tcp/end_episode",
        data={"session_id": "ep-1"},
    )
    assert r_end.status_code == 200

    async def _check_race():
        store = api_mod.DM1EpisodeHistoryStore(max_sessions=4)
        key = ("no_cot", "piperx", "race-1")
        arr = np.zeros((8, 8, 3), dtype=np.uint8)
        await store.start(key)
        await store.push(key, 0, [arr, None, None], reset_memory=False)
        clear, _, gen, seq = await store.select(
            key,
            step=30,
            instruction="a",
            memory_enabled=True,
            reset_memory=False,
            tolerance_steps=5,
        )
        await store.end(key)
        await store.finish(
            key,
            step=30,
            instruction="a",
            memory_enabled=True,
            clear=clear,
            expected_generation=gen,
            clear_up_to_seq=seq,
        )
        assert key not in store._episodes

        key2 = ("no_cot", "piperx", "race-2")
        await store.start(key2)
        await store.push(key2, 0, [arr, None, None], reset_memory=False)
        clear2, _, gen2, seq2 = await store.select(
            key2,
            step=30,
            instruction="new-task",
            memory_enabled=True,
            reset_memory=True,
            tolerance_steps=5,
        )
        await store.push(key2, 60, [arr, None, None], reset_memory=False)
        await store.finish(
            key2,
            step=30,
            instruction="new-task",
            memory_enabled=True,
            clear=clear2,
            expected_generation=gen2,
            clear_up_to_seq=seq2,
        )
        assert list(store._episodes[key2].frames.keys()) == [60]

        key3 = ("no_cot", "piperx", "race-3")
        clear3, _, gen3, seq3 = await store.select(
            key3,
            step=0,
            instruction="old",
            memory_enabled=True,
            reset_memory=True,
            tolerance_steps=5,
        )
        assert gen3 is None
        await store.start(key3)
        await store.push(key3, 0, [arr, None, None], reset_memory=False)
        await store.finish(
            key3,
            step=90,
            instruction="old",
            memory_enabled=True,
            clear=clear3,
            expected_generation=gen3,
            clear_up_to_seq=seq3,
        )
        assert list(store._episodes[key3].frames.keys()) == [0]
        next_clear, next_sel, _, _ = await store.select(
            key3,
            step=30,
            instruction="new",
            memory_enabled=True,
            reset_memory=False,
            tolerance_steps=5,
        )
        assert next_clear is False
        assert [s for s, _ in next_sel] == [0]

    asyncio.run(_check_race())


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
        # a second session evicts the first one
        await store.start(("no_cot", "piperx", "other"))
        assert key not in store._episodes
        # the event loop holds the last thread result until this task yields
        await asyncio.sleep(0)
        assert segment() is None
        for step, (view, _, _) in worker:
            np.testing.assert_array_equal(view, frames[step])

    asyncio.run(_run())


@pytest.mark.parametrize("operation", ["start_episode", "end_episode"])
def test_history_push_cannot_land_after_a_later_episode_request(client, operation):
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
                http.post(route(operation), data={"session_id": "s"})
            )
            assert {(await r).status_code for r in (push, later)} == {200}
        episode = app.state.dm1_flash_history_store._episodes.get(
            ("no_cot", "piperx", "s")
        )
        return len(episode.frames) if episode is not None else 0

    assert asyncio.run(_overlap()) == 0


def test_negative_wire_status_codes_and_disabled_cot(client, monkeypatch):
    tc, app = client
    png = _png_bytes()

    r_conflict = tc.post(
        "/no_cot/piperx/tcp/process_frame?cot=true",
        data={"text": "grasp"},
    )
    assert r_conflict.status_code == 400
    assert "cot" in r_conflict.json()["error"].lower()

    r_fixed = tc.post(
        "/no_cot/piperx/tcp/process_frame",
        data={
            "action_head": "other",
            "text": "grasp",
            "states": json.dumps([0.0] * 14),
        },
        files=[("image", ("a.png", png, "image/png"))] * 3,
    )
    assert r_fixed.status_code == 400
    assert "fixed" in r_fixed.json()["error"].lower()

    r_zero_steps = tc.post(
        "/no_cot/piperx/tcp/process_frame",
        data={
            "diffusion_steps": "0",
            "text": "grasp",
            "states": json.dumps([0.0] * 14),
        },
        files=[("image", ("a.png", png, "image/png"))] * 3,
    )
    assert r_zero_steps.status_code == 400
    assert "10 diffusion steps" in r_zero_steps.json()["error"]

    r_aloha = tc.post(
        "/no_cot/aloha/tcp/push_history_frame",
        data={"session_id": "s1", "logical_action_step": "0"},
        files=[("image", ("h.png", png, "image/png"))],
    )
    assert r_aloha.status_code == 400
    assert (
        "three" in r_aloha.json()["error"].lower()
        or "aloha" in r_aloha.json()["error"].lower()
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
    r_inc = tc.post(
        "/cot/piperx/tcp/process_frame",
        data={
            "text": "pick up cube",
            "states": json.dumps([0.0] * 14),
            "state_space": "joint",
            "image_keys": json.dumps(["head", "left_wrist", "right_wrist"]),
        },
        files=[("image", ("v.png", png, "image/png"))] * 3,
    )
    assert r_inc.status_code == 502
    assert "DM1 CoT reached token limit" in r_inc.json()["error"]

    r_v1_inc = tc.post(
        "/v1/actions/generations",
        json={
            "input": {
                "task": "pick up cube",
                "observation": {
                    "images": {
                        "head": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                        "left_wrist": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                        "right_wrist": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                    },
                    "state": [0.0] * 14,
                    "mode": "cot",
                },
            },
        },
    )
    assert r_v1_inc.status_code == 502
    assert "DM1 CoT reached token limit" in r_v1_inc.json()["detail"]

    monkeypatch.setattr(
        api_mod,
        "infer_action",
        AsyncMock(
            side_effect=RuntimeError(
                "DM1 prompt exceeds the available context (5000 tokens)"
            )
        ),
    )
    r_dex_long = tc.post(
        "/no_cot/piperx/tcp/process_frame",
        data={
            "text": "pick up cube",
            "states": json.dumps([0.0] * 14),
            "state_space": "joint",
            "image_keys": json.dumps(["head", "left_wrist", "right_wrist"]),
        },
        files=[("image", ("v.png", png, "image/png"))] * 3,
    )
    assert r_dex_long.status_code == 400
    assert "DM1 prompt exceeds" in r_dex_long.json()["error"]

    r_nested = tc.post(
        "/no_cot/piperx/tcp/process_frame",
        data={
            "text": "pick up cube",
            "states": "[" * 10000 + "]" * 10000,
            "state_space": "joint",
            "image_keys": json.dumps(["head", "left_wrist", "right_wrist"]),
        },
        files=[("image", ("v.png", png, "image/png"))] * 3,
    )
    assert r_nested.status_code == 400
    assert "Invalid JSON" in r_nested.json()["error"]

    from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
        build_action_sampling_params,
    )

    async def validated_infer(payload, server_args):
        sp = build_action_sampling_params(payload, server_args)
        return _stub_infer_output(robot=sp.robot or "piperx")

    monkeypatch.setattr(api_mod, "infer_action", validated_infer)

    r_mm = tc.post(
        "/v1/actions/generations",
        json={
            "input": {
                "task": "pick up cube",
                "observation": {
                    "images": {
                        "head": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                        "left_wrist": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                        "right_wrist": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                    },
                    "state": [500.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] * 2,
                    "robot": "piperx",
                    "control": "tcp",
                    "state_space": "tcp",
                },
            },
        },
    )
    assert r_mm.status_code == 400
    assert "position units" in r_mm.json()["detail"]

    r_mm_dexinf = tc.post(
        "/no_cot/piperx/tcp/process_frame",
        data={
            "text": "pick up cube",
            "states": json.dumps([500.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] * 2),
            "state_space": "tcp",
            "image_keys": json.dumps(["head", "left_wrist", "right_wrist"]),
        },
        files=[("image", ("v.png", png, "image/png"))] * 3,
    )
    assert r_mm_dexinf.status_code == 400
    assert "position units" in r_mm_dexinf.json()["error"]

    r_null_step = tc.post(
        "/v1/actions/generations",
        json={
            "input": {
                "task": "pick up cube",
                "observation": {
                    "images": {
                        "head": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                        "left_wrist": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                        "right_wrist": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                    },
                    "state": [0.0] * 14,
                    "current_action_step": None,
                },
            },
        },
    )
    assert r_null_step.status_code == 400
    assert "current_action_step" in r_null_step.json()["detail"]

    r_none_task = tc.post(
        "/v1/actions/generations",
        json={
            "input": {
                "task": "none",
                "observation": {
                    "images": {
                        "head": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                        "left_wrist": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                        "right_wrist": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                    },
                    "state": [0.0] * 14,
                },
            },
        },
    )
    assert r_none_task.status_code == 400
    assert "nonempty instruction" in r_none_task.json()["detail"]

    r_comp_ok = tc.post(
        "/no_cot/so101_nexarm/tcp/process_frame",
        data={
            "text": "pick up cube",
            "states": json.dumps([0.0] * 12),
            "state_space": "joint",
            "joint_units": json.dumps(
                {"left": "lerobot_degrees", "right": "urdf_radians"}
            ),
            "calibration_sha256": json.dumps(
                {
                    "left": "106a649b7b619468bd83195fb19d880659188f3b72bb26f1682a021258156708"
                }
            ),
            "image_keys": json.dumps(["head", "left_wrist", "right_wrist"]),
        },
        files=[("image", ("v.png", png, "image/png"))] * 3,
    )
    assert r_comp_ok.status_code == 200

    r_so101_freq0 = tc.post(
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
    )
    assert r_so101_freq0.status_code == 400
    assert "30 Hz" in r_so101_freq0.json()["error"]

    monkeypatch.setattr(
        api_mod,
        "infer_action",
        AsyncMock(
            side_effect=RuntimeError(
                "DM1 prompt exceeds the available context (4097 tokens)"
            )
        ),
    )
    r_ctx = tc.post(
        "/v1/actions/generations",
        json={
            "input": {
                "task": "pick up cube",
                "observation": {
                    "images": {
                        "head": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                        "left_wrist": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                        "right_wrist": np.zeros((8, 8, 3), dtype=np.uint8).tolist(),
                    },
                    "state": [0.0] * 14,
                },
            }
        },
    )
    assert r_ctx.status_code == 400
    assert "DM1 prompt exceeds" in r_ctx.json()["detail"]


def test_standard_v1_actions_endpoint_json_and_msgpack(client, monkeypatch):
    tc, _ = client
    monkeypatch.setattr(
        api_mod, "infer_action", AsyncMock(return_value=_stub_infer_output())
    )
    meta = tc.get("/v1/actions/metadata")
    assert meta.status_code == 200
    assert meta.json()["policy_family"] == "dm1_flash"

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    payload = {
        "input": {
            "task": "pick up block",
            "observation": {
                "images": {"head": frame, "left_wrist": frame, "right_wrist": frame},
                "state": [0.0] * 14,
            },
        },
        "parameters": {"robot": "piperx", "control": "tcp", "mode": "no_cot"},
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
    assert decoded["object"] == "action.generation"
    assert decoded["data"][0]["action"]["shape"] == [50, 14]


def test_unified_dexinf_infer_and_ready_routes(client, monkeypatch):
    import base64

    tc, app = client
    png = _png_bytes()
    b64_png = base64.b64encode(png).decode("ascii")

    r_ready = tc.get("/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["ready"] is True
    assert r_ready.json()["status"] == "ready"

    monkeypatch.setattr(
        api_mod, "infer_action", AsyncMock(return_value=_stub_infer_output())
    )
    r_mp = tc.post(
        "/v1/infer",
        data={
            "mode": "no_cot",
            "robot_type": "piperx",
            "output": "tcp",
            "state_space": "joint",
            "text": "pick up the blue block",
            "states": json.dumps([0.0] * 14),
            "image_keys": json.dumps(["head", "left_wrist", "right_wrist"]),
        },
        files=[("image", ("v.png", png, "image/png"))] * 3,
    )
    assert r_mp.status_code == 200
    body_mp = r_mp.json()
    assert body_mp["actions"] == body_mp["response"]
    assert len(body_mp["actions"]) == 50
    assert body_mp["metadata"]["latency_ms"] >= 0.0
    assert body_mp["metadata"]["robot_type"] == "piperx"
    assert body_mp["metadata"]["output"] == "tcp"
    assert r_mp.headers["x-dm05-output-mode"] == "tcp"

    r_json = tc.post(
        "/v1/infer",
        json={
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
        },
    )
    assert r_json.status_code == 200
    assert r_json.json()["actions"] == r_json.json()["response"]

    r_alias = tc.post(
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
    )
    assert r_alias.status_code == 200
    assert r_alias.json()["actions"] == r_alias.json()["response"]

    assert (
        tc.post(
            "/v1/infer",
            json={
                "mode": "no_cot",
                "robot_type": "piperx",
                "output": "tcp",
                "text": "grasp",
                "states": [0.0] * 14,
                "images": ["not-valid-base64!!!"],
            },
        ).status_code
        == 400
    )
    assert (
        tc.post(
            "/v1/infer",
            content='{"mode":"no_cot","robot_type":"piperx","output":"tcp","text":"grasp","states":[NaN],"images":["'
            + b64_png
            + '"]}',
            headers={"content-type": "application/json"},
        ).status_code
        == 400
    )
    assert (
        tc.post(
            "/v1/infer",
            json={
                "mode": "no_cot",
                "robot_type": "piperx",
                "output": "tcp",
                "control": "joint",
                "text": "grasp",
                "states": [0.0] * 14,
                "images": [b64_png, b64_png, b64_png],
            },
        ).status_code
        == 400
    )
    assert (
        tc.post(
            "/v1/infer",
            content="plain",
            headers={"content-type": "text/plain"},
        ).status_code
        == 400
    )

    from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
        async_scheduler_client,
    )

    monkeypatch.setattr(
        async_scheduler_client, "failure_reason", "Scheduler worker exited"
    )
    r_dead = tc.get("/ready")
    assert r_dead.status_code == 503
    assert r_dead.json()["ready"] is False
    assert "Scheduler worker exited" in r_dead.json()["error"]


def test_custom_router_does_not_shadow_standard_sglang_routes():
    paths = {route.path for route in api_mod.router.routes}
    assert "/health" not in paths
    assert "/v1/models" not in paths
    assert "/v1/images/generations" not in paths
    assert "/v1/videos" not in paths
    assert all(not p.startswith("/{") for p in paths), (
        f"Unconstrained leading wildcard route found: {paths}"
    )
