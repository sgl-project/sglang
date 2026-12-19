# SPDX-License-Identifier: Apache-2.0

import argparse
import dataclasses
import json
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.configs.sample.pi05 import Pi05SamplingParams
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.entrypoints.action import api, protocol
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
    action_generation_response,
    action_metadata,
    action_raw_response,
    build_action_sampling_params,
    pack_msgpack,
    unpack_msgpack,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch


def _server_args(config: Pi05PipelineConfig | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        model_id=None,
        model_path="lerobot/pi05_base",
        served_model_name="pi05-production",
        output_path=None,
        comfyui_mode=False,
        num_gpus=1,
        tp_size=1,
        sp_degree=1,
        ulysses_degree=1,
        ring_degree=1,
        kv_gather_degree=1,
        pipeline_config=config or Pi05PipelineConfig(),
    )


def test_pi05_uses_action_sampling_params_not_visual_sampling_params():
    params = Pi05SamplingParams()
    field_names = {field.name for field in dataclasses.fields(params)}

    assert isinstance(params, ActionSamplingParams)
    assert not isinstance(params, SamplingParams)
    assert "action_horizon" in field_names
    assert "action_dim" in field_names
    assert "height" not in field_names
    assert "width" not in field_names
    assert "fps" not in field_names
    assert "negative_prompt" not in field_names
    assert "return_frames" not in field_names
    assert "diffusers_kwargs" not in field_names


def test_action_adjust_skips_visual_image_video_logic():
    params = SamplingParams()
    params.num_frames = 0
    params.adjust_frames = True
    params.return_file_paths_only = True

    params._adjust(_server_args())

    assert params.data_type == DataType.ACTION
    assert params.num_frames == 1
    assert params.adjust_frames is False
    assert params.return_file_paths_only is False


@pytest.mark.parametrize("batching", [None, False, True])
def test_action_request_schema_builds_pi05_sampling_params(batching):
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    payload = {
        "request_id": "action-req-1",
        "model": "lerobot/pi05_base",
        "input": {
            "task": "pick up the block",
            "observation": {
                "images": {
                    "base_0_rgb": {
                        "dtype": "uint8",
                        "shape": [8, 8, 3],
                        "values": image.tolist(),
                    },
                },
                "state": {
                    "dtype": "float32",
                    "shape": [32],
                    "values": np.arange(32, dtype=np.float32).tolist(),
                },
            },
        },
        "parameters": {
            "action_horizon": 25,
            "action_dim": 32,
            "num_inference_steps": 4,
        },
        "runtime": {
            "return_timing": "false",
            "prefix_cache": False,
            "cuda_graph": "0",
        },
    }

    if batching is not None:
        payload["runtime"]["allow_dynamic_batching"] = batching
    params = build_action_sampling_params(payload, _server_args())

    assert params.prompt == "pick up the block"
    assert params.request_id == "action-req-1"
    assert params.action_horizon == 25
    assert params.action_dim == 32
    assert params.num_inference_steps == 4
    assert not params.return_timing
    assert params.allow_dynamic_batching is batching
    assert not params.enable_prefix_cache
    assert not params.enable_cuda_graph
    assert params.return_file_paths_only is False
    assert params.save_output is False
    assert set(params.images) == {"base_0_rgb"}
    assert params.images["base_0_rgb"].shape == (8, 8, 3)
    assert params.state.shape == (32,)

    vla_state = params.build_request_extra()["vla"]
    assert vla_state["observation"]["prompt"] == "pick up the block"
    assert not vla_state["options"]["enable_prefix_cache"]


def test_openpi_raw_observation_compatibility_fields_are_normalized():
    payload = {
        "task": "push the cube",
        "observation.images.base_0_rgb": np.ones((4, 4, 3), dtype=np.uint8),
        "observation.state": {
            "dtype": "float32",
            "shape": [32],
            "data": [0.25] * 32,
        },
        "observation.noise": {
            "dtype": "float32",
            "shape": [50, 32],
            "data": np.zeros((50, 32), dtype=np.float32).tolist(),
        },
        "enable_pi_prefix_cache": False,
        "enable_pi_cuda_graph": False,
    }

    params = build_action_sampling_params(payload, _server_args())

    assert params.prompt == "push the cube"
    assert set(params.images) == {"base_0_rgb"}
    assert params.state.shape == (32,)
    assert params.noise.shape == (50, 32)
    assert not params.enable_prefix_cache
    assert not params.enable_cuda_graph


def test_action_metadata_reports_policy_shape_and_capabilities():
    config = Pi05PipelineConfig(
        image_keys=("front", "wrist"),
        image_size=(256, 256),
        state_dim=8,
        action_horizon=10,
        action_dim=32,
        output_action_dim=7,
        prompt_token_buckets=[32, 64, 128, 200],
        prefix_cuda_graph_max_entries=4,
        enable_action_cuda_graph=True,
        action_cuda_graph_max_entries=6,
    )

    metadata = action_metadata(_server_args(config))

    assert metadata["object"] == "action.metadata"
    assert metadata["model"] == "pi05-production"
    assert metadata["policy_family"] == "pi05"
    assert metadata["input"]["image_keys"] == ["front", "wrist"]
    assert metadata["input"]["image_size"] == [256, 256]
    assert metadata["input"]["state_dim"] == 8
    assert metadata["output"]["action_horizon"] == 10
    assert metadata["output"]["action_dim"] == 7
    assert metadata["output"]["padded_action_dim"] == 32
    assert metadata["runtime"]["materialize_dtype"] == "bf16"
    assert metadata["runtime"]["enable_autocast"] is True
    assert metadata["runtime"]["cuda_graph"] == {
        "prefix_enabled": True,
        "prefix_max_entries": 4,
        "action_enabled": True,
        "action_max_entries": 6,
        "prompt_token_buckets": [32, 64, 128, 200],
    }
    assert metadata["runtime"]["parallelism"]["num_gpus"] == 1
    assert metadata["runtime"]["parallelism"]["kv_gather_degree"] == 1
    assert metadata["runtime"]["parallelism"]["prefix_strategy"] == "tp"
    assert metadata["runtime"]["parallelism"]["action_strategy"] == "sp"
    assert metadata["defaults"]["prefix_cache"] is False
    assert metadata["capabilities"]["realtime_websocket"]
    assert metadata["capabilities"]["openpi_websocket"]


def test_action_metadata_reports_effective_graph_availability():
    config = Pi05PipelineConfig(
        prefix_cuda_graph_max_entries=0,
        offload_action_expert_after_denoise=True,
    )

    metadata = action_metadata(_server_args(config))

    assert metadata["runtime"]["cuda_graph"]["prefix_enabled"] is False
    assert metadata["runtime"]["cuda_graph"]["action_enabled"] is False
    assert metadata["defaults"]["cuda_graph"] is False
    assert metadata["capabilities"]["cuda_graph"] is False


def test_action_generation_response_uses_actual_output_parameters():
    output = {
        "request_id": "action-response-1",
        "actions": [[1.0, 2.0], [3.0, 4.0]],
        "parameters": {"num_inference_steps": 3},
        "timings": {"preprocess_ms": 1.5},
        "cache": {"hit": True},
        "parallel": {"split_group": False},
    }

    response = action_generation_response(output, _server_args())

    assert response["id"] == "action-response-1"
    assert response["object"] == "action.generation"
    assert response["model"] == "pi05-production"
    assert response["data"][0]["action"]["shape"] == [2, 2]
    assert response["data"][0]["action"]["values"] == output["actions"]
    assert response["usage"]["action_horizon"] == 2
    assert response["usage"]["action_dim"] == 2
    assert response["usage"]["denoise_steps"] == 3
    assert response["usage"]["prefix_cache_hit"] is True
    assert response["timings"] == output["timings"]
    assert response["cache"] == output["cache"]
    assert response["parallel"] == output["parallel"]


def test_action_raw_response_preserves_policy_payload_shape():
    actions = np.arange(6, dtype=np.float32).reshape(2, 3)
    output = {
        "actions": actions,
        "timings": {"preprocess_ms": 1.5},
    }

    response = action_raw_response(output)

    assert response["actions"] == actions.tolist()
    assert response["timings"] == output["timings"]


def test_action_raw_response_can_preserve_numpy_for_msgpack():
    actions = np.arange(6, dtype=np.float32).reshape(2, 3)

    response = action_raw_response({"actions": actions}, preserve_numpy=True)

    assert response["actions"] is actions


def test_msgpack_roundtrip_preserves_string_keys_and_numpy_payloads():
    payload = {
        "task": "pick",
        "array": np.arange(6, dtype=np.float32).reshape(2, 3),
        "scalar": np.float32(1.25),
    }

    decoded = unpack_msgpack(pack_msgpack(payload))

    assert decoded["task"] == "pick"
    np.testing.assert_array_equal(decoded["array"], payload["array"])
    assert decoded["scalar"] == payload["scalar"]


@pytest.fixture
def action_client(monkeypatch):
    app = FastAPI()
    app.include_router(api.router)
    app.state.server_args = _server_args()
    app.state.server_args.attention_backend_config = {}
    app.state.server_args.enable_trace = False

    async def forward(req):
        # Echo the observation as one action so the wire test checks both directions.
        state = np.asarray(req.sampling_params.state, dtype=np.float32)
        output = {"request_id": req.request_id, "actions": state[None, :]}
        budget = req.sampling_params.deadline_ms
        if budget is not None and budget < 1000:
            return OutputBatch(error="deadline expired", deadline_expired=True)
        return OutputBatch(output=[output])

    monkeypatch.setattr(protocol.async_scheduler_client, "forward", forward)
    with TestClient(app) as client:
        yield client


def _observation(request_id, state):
    return {
        "request_id": request_id,
        "input": {"task": "pick", "observation": {"state": state}},
    }


def _assert_binary_action(action, expected):
    # Decode the cookbook's msgpack array layout independently of the server codec.
    assert action[b"__ndarray__"]
    assert action[b"shape"] == [1, len(expected)]
    dtype = np.dtype(action[b"dtype"])
    assert dtype == np.float32
    np.testing.assert_array_equal(np.frombuffer(action[b"data"], dtype=dtype), expected)


def test_action_http_client_formats(action_client):
    endpoint = "/v1/actions/generations"
    state = [1.25, -2.5]
    payload = _observation("http-1", state)
    reply = action_client.post(endpoint, json=payload)
    assert reply.status_code == 200
    envelope = reply.json()
    assert (envelope["object"], envelope["id"]) == ("action.generation", "http-1")
    assert envelope["data"][0]["action"]["values"] == [state]

    payload["runtime"] = {"response_format": "raw"}
    reply = action_client.post(
        endpoint,
        content=msgpack.packb(payload),
        headers={
            "Content-Type": "application/msgpack",
            "Accept": "application/msgpack",
        },
    )
    assert reply.status_code == 200
    assert reply.headers["content-type"] == "application/msgpack"
    _assert_binary_action(msgpack.unpackb(reply.content)["actions"], state)


def test_action_realtime_client_session(action_client):
    reply = action_client.get("/v1/actions/metadata")
    assert reply.status_code == 200
    metadata = reply.json()
    assert metadata["object"] == "action.metadata"
    with action_client.websocket_connect("/v1/actions/realtime") as ws:
        assert msgpack.unpackb(ws.receive_bytes()) == metadata
        for request_id, state in (("ws-1", [1.0, 2.0]), ("ws-2", [-3.0, 4.0])):
            ws.send_bytes(msgpack.packb(_observation(request_id, state)))
            envelope = msgpack.unpackb(ws.receive_bytes())
            assert (envelope["object"], envelope["id"]) == (
                "action.generation",
                request_id,
            )
            _assert_binary_action(envelope["data"][0]["action"]["values"], state)


def test_action_unsupported_output_format_is_a_client_error(action_client):
    payload = _observation("format", [0.0])
    payload["runtime"] = {"output_format": "csv"}
    reply = action_client.post("/v1/actions/generations", json=payload)
    assert reply.status_code == 400
    assert "output_format" in reply.json()["detail"]


_LIBERO_CHECKPOINT_CONFIG = {
    "chunk_size": 50,
    "n_action_steps": 10,
    "max_action_dim": 32,
    "max_state_dim": 32,
    "empty_cameras": 1,
    "image_resolution": [224, 224],
    "input_features": {
        "observation.images.image": {"type": "VISUAL", "shape": [3, 256, 256]},
        "observation.images.image2": {"type": "VISUAL", "shape": [3, 256, 256]},
        "observation.state": {"type": "STATE", "shape": [8]},
    },
    "output_features": {"action": {"type": "ACTION", "shape": [7]}},
}


def test_server_args_validation_adopts_checkpoint_camera_layout(tmp_path):
    """The HTTP process routes flat OpenPI cameras by the checkpoint's names."""
    (tmp_path / "config.json").write_text(json.dumps(_LIBERO_CHECKPOINT_CONFIG))
    config = Pi05PipelineConfig()
    config.validate_server_args(
        SimpleNamespace(model_path=str(tmp_path), revision=None)
    )
    server_args = _server_args(config)

    metadata = action_metadata(server_args)
    assert metadata["input"]["image_keys"] == ["image", "image2", "empty_camera_0"]
    assert metadata["input"]["state_dim"] == 8
    assert metadata["output"]["action_dim"] == 7

    image = np.zeros((224, 224, 3), dtype=np.uint8)
    params = build_action_sampling_params(
        {
            "prompt": "pick up the bowl",
            "observation.images.image": image,
            "observation.images.image2": image,
            "state": np.zeros(8, dtype=np.float32),
        },
        server_args,
    )
    assert sorted(params.images) == ["image", "image2"]


def test_action_horizon_follows_checkpoint_without_override(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_LIBERO_CHECKPOINT_CONFIG))
    config = Pi05PipelineConfig()
    config.validate_server_args(
        SimpleNamespace(model_path=str(tmp_path), revision=None)
    )

    assert config.action_horizon == 50
    assert config.n_action_steps == 10
    assert action_metadata(_server_args(config))["output"]["action_horizon"] == 50


def test_action_horizon_override_wins_over_checkpoint_chunk_size(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_LIBERO_CHECKPOINT_CONFIG))
    config = Pi05PipelineConfig(action_horizon_override=10)
    config.validate_server_args(
        SimpleNamespace(model_path=str(tmp_path), revision=None)
    )
    server_args = _server_args(config)

    assert config.action_horizon == 10
    assert config.n_action_steps == 10
    assert action_metadata(server_args)["output"]["action_horizon"] == 10

    image = np.zeros((224, 224, 3), dtype=np.uint8)
    params = build_action_sampling_params(
        {
            "prompt": "pick up the bowl",
            "parameters": {"action_horizon": 10},
            "observation.images.image": image,
            "observation.images.image2": image,
            "state": np.zeros(8, dtype=np.float32),
            "observation.noise": np.zeros((10, 32), dtype=np.float32),
        },
        server_args,
    )
    assert params.action_horizon == 10


def test_action_horizon_override_cli_arg():
    parser = argparse.ArgumentParser()
    Pi05PipelineConfig.add_pipeline_cli_args(parser)

    assert parser.parse_args(["--action-horizon", "10"]).action_horizon_override == 10
    assert parser.parse_args([]).action_horizon_override is None


def test_action_horizon_cli_arg_is_registered_for_pi05_checkpoint():
    from sglang.multimodal_gen.runtime.entrypoints.cli.utils import (
        add_resolved_pipeline_config_cli_args,
    )

    parser = argparse.ArgumentParser()
    add_resolved_pipeline_config_cli_args(
        parser, argv=["serve", "lerobot/pi05_libero_base"]
    )

    assert parser.parse_args(["--action-horizon", "10"]).action_horizon_override == 10


@pytest.mark.parametrize("value", [0, -1, True])
def test_action_horizon_override_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="action_horizon_override"):
        Pi05PipelineConfig(action_horizon_override=value)


def test_checkpoint_without_config_keeps_defaults(tmp_path):
    config = Pi05PipelineConfig()
    config.validate_server_args(
        SimpleNamespace(model_path=str(tmp_path), revision=None)
    )
    assert config.image_keys == Pi05PipelineConfig().image_keys


def test_action_deadline_requires_segmented_scheduling(action_client):
    """A server that cannot honor a deadline must not silently ignore it."""
    payload = _observation("unsupported", [0.0])
    payload["runtime"] = {"deadline_ms": 5000}
    reply = action_client.post("/v1/actions/generations", json=payload)
    assert reply.status_code == 400
    assert "segmented" in reply.json()["detail"]


def test_expired_deadline_is_per_request(action_client):
    action_client.app.state.server_args.pipeline_config = Pi05PipelineConfig(
        enable_segmented_actions=True
    )
    payload = _observation("late", [0.0])
    payload["runtime"] = {"deadline_ms": 5}
    reply = action_client.post("/v1/actions/generations", json=payload)
    assert reply.status_code == 504
    with action_client.websocket_connect("/v1/actions/realtime") as ws:
        ws.receive_bytes()
        ws.send_bytes(msgpack.packb(payload))
        error = msgpack.unpackb(ws.receive_bytes())
        assert error["error_type"] == "deadline_expired"
        ws.send_bytes(msgpack.packb(_observation("next", [1.0])))
        assert msgpack.unpackb(ws.receive_bytes())["id"] == "next"
