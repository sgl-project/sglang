# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import numpy as np
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from transformers import Qwen2VLImageProcessorPil

from sglang.multimodal_gen.configs.pipeline_configs import LingBotVLA2PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.lingbot_vla_v2 import (
    ROBOTWIN_CAMERAS,
)
from sglang.multimodal_gen.configs.sample import LingBotVLA2SamplingParams
from sglang.multimodal_gen.runtime.entrypoints.action import lingbot_vla_v2 as compat
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
    pack_msgpack,
    unpack_msgpack,
)
from sglang.multimodal_gen.runtime.pipelines.lingbot_vla_v2 import LingBotActionStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.lingbot_vla_v2_preprocess import (
    LingBotVLA2Processor,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    VLAObservationPreprocessStage,
)
from sglang.multimodal_gen.runtime.vla.overlap import batch_overlap


class ExampleTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and not add_generation_prompt
        return messages[0]["content"]

    def __call__(self, prompt, **kwargs):
        assert prompt == ["move the object"]
        assert kwargs["padding_side"] == "right"
        return {
            "input_ids": torch.arange(72)[None],
            "attention_mask": torch.ones(1, 72),
        }


def image_processor(frame):
    assert frame.shape == (3, 256, 256)
    return {"pixel_values": frame[0, :4, :8].clone(), "image_grid_thw": [[1, 2, 2]]}


def make_processor(robotwin):
    qwen = SimpleNamespace(
        tokenizer=ExampleTokenizer(), image_processor=image_processor
    )
    return LingBotVLA2Processor(qwen, robotwin=robotwin)


@pytest.mark.parametrize("overlap", [False, True])
def test_grouped_robotwin_requests_keep_their_own_actions_and_format(overlap):
    processor = make_processor(True)
    model = Mock()
    canonical = torch.stack([torch.full((50, 55), v) for v in (-0.5, -0.25, 0.5, 0.25)])
    # A premature decode of a pending host copy would read invalid values.
    pending = torch.full_like(canonical, torch.nan) if overlap else canonical
    model.predict_grouped.side_effect = [pending[::2], pending[1::2]]
    requests = [
        SimpleNamespace(
            extra={
                "vla": {
                    "observation": {},
                    "observation_batch": i,
                    "options": {"output_format": fmt, "return_timing": True},
                    "timings": {"preprocess_ms": 1.0},
                }
            },
            request_id=str(i),
            seed=i,
            num_inference_steps=10,
            quality=quality,
            metrics=None,
        )
        for i, (fmt, quality) in enumerate(
            (
                ("list", "high"),
                ("list", "lossless"),
                ("numpy", "high"),
                ("numpy", "lossless"),
            )
        )
    ]
    stage = LingBotActionStage(model, processor)
    with batch_overlap(None, None) if overlap else nullcontext():
        result = stage.run_grouped_requests(requests, None)
    if overlap:
        pending.copy_(canonical)
    assert model.predict_grouped.call_args_list == [
        call(ids, [None, None], ids, 10, quality=quality, enable_cuda_graph=True)
        for ids, quality in (([0, 2], "high"), ([1, 3], "lossless"))
    ]
    for i, (req, output) in enumerate(zip(requests, result, strict=True)):
        if overlap:
            stage.finish(req, output)
        row = output.output[0]
        assert row["request_id"] == str(i)
        assert isinstance(row["actions"], (list, np.ndarray)[i // 2])
        assert row["timings"]["policy_ms"] >= 1.0
        np.testing.assert_array_equal(
            row["actions"], processor.decode(canonical[i]).numpy()
        )


def test_robotwin_request_returns_calibrated_actions():
    processor = make_processor(True)
    frame = np.full((16, 32, 3), 91, dtype=np.uint8)
    model = Mock()
    model.predict.return_value = torch.full((50, 55), -1.0)
    obs = {
        "images": {name: frame for name in ROBOTWIN_CAMERAS},
        "state": torch.zeros(14),
        "prompt": "move the object",
        "noise": np.zeros((50, 55), dtype=np.float32),
    }
    req = SimpleNamespace(
        extra={
            "vla": {
                "observation": obs,
                "options": {
                    "output_format": "numpy",
                    "return_timing": False,
                    "enable_cuda_graph": False,
                },
            }
        },
        prompt=obs["prompt"],
        num_inference_steps=10,
        quality="exact",
        seed=41,
        request_id="first",
        metrics=None,
    )
    args = SimpleNamespace()
    VLAObservationPreprocessStage(processor).forward(req, args)
    result = req.extra["vla"]["observation_batch"]
    output = LingBotActionStage(model, processor).forward(req, args).output[0]
    model.predict.assert_called_once_with(
        result,
        noise=obs["noise"],
        seed=41,
        num_steps=10,
        quality="exact",
        enable_cuda_graph=False,
    )
    assert output["parameters"]["num_inference_steps"] == 10
    assert "timings" not in output
    assert result["images"].shape == (1, 3, 4, 8)
    assert result["image_grid_thw"].shape == (1, 3, 3)
    assert result["state"].shape == (1, 55)
    assert result["img_masks"].tolist() == [[True] * 3]
    assert result["lang_masks"].dtype == torch.bool
    assert torch.count_nonzero(result["state"][:, 12:28]) == 0
    assert torch.count_nonzero(result["state"][:, 30:]) == 0
    decoded = output["actions"]
    assert isinstance(decoded, np.ndarray)
    assert decoded.shape == (50, 14)
    assert decoded[0, 0].item() == pytest.approx(-1.0185421916961674)
    assert decoded[0, 7].item() == pytest.approx(-0.1715596118927003)
    assert decoded[0, 6].item() == pytest.approx(-1e-10)
    assert decoded[0, 13].item() == pytest.approx(-1e-10)


def test_base_partial_observation_has_mask_and_canonical_values():
    processor = make_processor(False)
    state = torch.arange(55, dtype=torch.float32)
    frame = np.full((8, 8, 3), 0.5, dtype=np.float32)
    batch = processor.prepare({"camera_wrist_left": frame}, state, "move the object")
    assert batch["img_masks"].tolist() == [[False, True, False]]
    torch.testing.assert_close(batch["state"][0], state)
    assert batch["images"][0, 1, 0, 0].item() == 128
    chunk = torch.randn(50, 55)
    torch.testing.assert_close(processor.decode(chunk), chunk)


@pytest.mark.parametrize("level", [1, 2])
def test_dark_uint8_and_normalized_float_frames_preserve_intensity(level):
    processor = make_processor(False)
    frame = np.full((16, 32, 3), level, dtype=np.uint8)
    batch = processor.prepare(
        {
            "camera_top": frame,
            "camera_wrist_left": frame.astype(np.float32) / 255,
        },
        torch.zeros(55),
        "move the object",
    )
    assert torch.all(batch["images"][0, :2] == level)


def test_pil_processor_accepts_resized_dark_byte_frames():
    processor = make_processor(False)
    processor.qwen.image_processor = Qwen2VLImageProcessorPil(patch_size=16)
    frame = np.zeros((16, 32, 3), dtype=np.uint8)
    frame[:, 16:] = 2
    batch = processor.prepare(
        {"camera_top": frame, "camera_wrist_left": frame.astype(np.float32) / 255},
        torch.zeros(55),
        "move the object",
    )
    torch.testing.assert_close(
        batch["images"][0, 0], batch["images"][0, 1], rtol=0, atol=0
    )


def test_robotwin_preserves_raw_state_precision_through_normalization():
    processor = make_processor(True)
    config = LingBotVLA2PipelineConfig(inputs_normalized=False)
    config.state_dim = 14
    config.image_keys = ROBOTWIN_CAMERAS
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    state = np.zeros(14, dtype=np.float64)
    # Midpoint of the published left-gripper normalization interval.
    low, high = -1e-10, 0.99980000009996
    state[6] = low + (high - low + 1e-6) / 2
    request = LingBotVLA2SamplingParams(
        images={key: frame for key in ROBOTWIN_CAMERAS},
        state=state,
        prompt="move the object",
    )
    request._adjust(SimpleNamespace(pipeline_config=config, output_path=None))
    observation = request.build_request_extra()["vla"]["observation"]
    assert processor(observation)["state"][0, 28].item() == 0


@pytest.fixture
def websocket_app(monkeypatch):
    app = FastAPI()
    app.state.server_args = SimpleNamespace(
        model_path="robbyant/lingbot-vla-v2-6b-robotwin"
    )
    app.include_router(compat.router)
    monkeypatch.setattr(
        compat, "action_metadata", lambda args: {"model": args.model_path}
    )
    return app


def test_official_client_can_reset_and_read_action_chunk(websocket_app, monkeypatch):
    action = np.zeros((50, 14), dtype=np.float32)
    infer = AsyncMock(return_value={"actions": action})
    monkeypatch.setattr(compat, "infer_action", infer)
    with TestClient(websocket_app).websocket_connect("/") as socket:
        assert (
            unpack_msgpack(socket.receive_bytes())["model"]
            == websocket_app.state.server_args.model_path
        )
        for _ in range(2):
            socket.send_bytes(pack_msgpack({"reset": True, "robo_name": "robotwin"}))
            assert unpack_msgpack(socket.receive_bytes())["action"] is None
            socket.send_bytes(
                pack_msgpack({"task": "stack", "observation.state": [0] * 14})
            )
            response = unpack_msgpack(socket.receive_bytes())
            np.testing.assert_array_equal(response["action"], action)
            assert response["server_timing"]["infer_ms"] >= 0
        socket.send_bytes(pack_msgpack({"reset": True, "robo_name": "other_robot"}))
        assert "robotwin" in socket.receive_text()
    assert infer.await_count == 2


def test_official_client_receives_worker_error_as_text(websocket_app, monkeypatch):
    monkeypatch.setattr(
        compat, "infer_action", AsyncMock(side_effect=RuntimeError("policy failed"))
    )
    with TestClient(websocket_app).websocket_connect("/") as socket:
        socket.receive_bytes()
        socket.send_bytes(pack_msgpack({"task": "stack"}))
        assert "policy failed" in socket.receive_text()
        assert socket.receive()["code"] == 1011
