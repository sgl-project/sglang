# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import io
import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import torch
from fastapi import FastAPI, HTTPException
from starlette.datastructures import UploadFile as StarletteUploadFile

from sglang.multimodal_gen.configs.pipeline_configs.wan import WanT2V480PConfig
from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.entrypoints import http_server
from sglang.multimodal_gen.runtime.entrypoints.http_server import forward_to_scheduler
from sglang.multimodal_gen.runtime.entrypoints.openai import utils as openai_utils
from sglang.multimodal_gen.runtime.entrypoints.openai.media_input import (
    _save_upload_to_path,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    ImageGenerationsRequest,
    VideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
    _MAX_SEQUENCE_LENGTH,
    _parse_size_or_raise,
    _validate_diffusers_kwargs,
    _validate_positive_int,
    _validate_request_profiling,
    build_sampling_params,
    process_generation_batch,
    request_field_value,
    request_model_kwargs,
)
from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
    async_scheduler_client,
)
from sglang.multimodal_gen.runtime.observability.perf_logger import (
    MemorySnapshot,
    RequestMetrics,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.srt.utils.json_response import orjson_response


def test_ephemeral_media_uses_configured_volume_and_cleans_on_cancel(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    with pytest.raises(asyncio.CancelledError):
        with openai_utils.temp_dir_if_disabled(None) as scratch:
            path = Path(scratch)
            assert path.parent == tmp_path
            (path / "fixture").write_bytes(b"synthetic")
            raise asyncio.CancelledError
    assert not path.exists()

    monkeypatch.setenv("TMPDIR", str(tmp_path / "missing-volume"))
    with pytest.raises(FileNotFoundError), openai_utils.temp_dir_if_disabled(None):
        pytest.fail("must not fall back to the system temporary directory")
    persistent = tmp_path / "outputs"
    with openai_utils.temp_dir_if_disabled(str(persistent)) as target:
        (Path(target) / "fixture").write_bytes(b"kept")
    assert (persistent / "fixture").read_bytes() == b"kept"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"output": [torch.zeros(3, 8, 8)]},
        {"output_file_paths": ["partial.png"], "output_image_bytes": [b"partial"]},
        {"raw_frame_batches": [b"partial"]},
    ],
    ids=["empty", "tensor", "encoded", "raw-frames"],
)
def test_generation_rejects_errors_before_publishing_partial_output(
    monkeypatch, tmp_path, payload
):
    monkeypatch.setattr(
        openai_utils,
        "get_global_server_args",
        lambda: SimpleNamespace(batching_max_size=1),
    )
    batch = Req(
        sampling_params=SamplingParams(
            prompt="test", output_path=str(tmp_path), output_file_name="retry.png"
        )
    )
    recovered = OutputBatch(output_file_paths=["recovered.png"])
    client = SimpleNamespace(
        forward=AsyncMock(
            side_effect=[OutputBatch(error="output save failed", **payload), recovered]
        )
    )

    async def run():
        with pytest.raises(RuntimeError, match="output save failed"):
            await process_generation_batch(client, batch)
        assert list(tmp_path.iterdir()) == []
        paths, result = await process_generation_batch(client, batch)
        assert paths == ["recovered.png"] and result is recovered

    asyncio.run(run())


@pytest.mark.parametrize("error", [None, "output save failed"])
@pytest.mark.parametrize("file_state", ["valid", "missing", "empty"])
def test_vertex_response_does_not_publish_failed_output(
    monkeypatch, tmp_path, error, file_state
):
    path = tmp_path / "out.mp4"
    if file_state != "missing":
        path.write_bytes(b"encoded video" if file_state == "valid" else b"")
    metrics = RequestMetrics("test")
    metrics.denoising_stages.add("denoising")
    metrics.record_step(0.1)
    metrics.record_memory_snapshot("peak", MemorySnapshot(1, 2, 3, 4))
    monkeypatch.setattr(
        async_scheduler_client,
        "forward",
        AsyncMock(
            return_value=OutputBatch(
                output_file_paths=[str(path)],
                error=error,
                metrics=metrics,
                metrics_list=[metrics, None],
            )
        ),
    )
    sampling = SamplingParams(prompt="test")
    response = asyncio.run(
        forward_to_scheduler(Req(sampling_params=sampling), sampling)
    )
    response = json.loads(orjson_response(response).body)
    if error:
        assert response == {"error": error}
    elif file_state != "valid":
        assert set(response) == {"error"}
        assert str(path) in response["error"]
    else:
        assert base64.b64decode(response["output"]) == path.read_bytes()
        assert response["metrics"] == metrics.to_dict()
        assert response["metrics_list"] == [metrics.to_dict(), None]


def test_vertex_slow_output_read_does_not_block_liveness(monkeypatch, tmp_path):
    path = tmp_path / "out.mp4"
    path.write_bytes(b"encoded video")
    started, release = threading.Event(), threading.Event()

    def slow_open(*args, **kwargs):
        started.set()
        assert release.wait(3), "HTTP loop could not release the output reader"
        return open(*args, **kwargs)

    monkeypatch.setattr(http_server, "open", slow_open, raising=False)
    monkeypatch.setattr(
        async_scheduler_client,
        "forward",
        AsyncMock(return_value=OutputBatch(output_file_paths=[str(path)])),
    )
    app = FastAPI()
    app.include_router(http_server.health_router)

    async def run():
        sampling = SamplingParams(prompt="test")
        task = asyncio.create_task(
            forward_to_scheduler(Req(sampling_params=sampling), sampling)
        )
        try:
            assert await asyncio.to_thread(started.wait, 3)
            assert not task.done(), "output read blocked the HTTP event loop"
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:
                assert (await client.get("/liveness")).status_code == 200
        finally:
            release.set()
            response = await task
        assert base64.b64decode(response["output"]) == path.read_bytes()

    asyncio.run(run())


@pytest.mark.parametrize(
    "invalid", [{}, {"prompt": 123}], ids=["missing-prompt", "numeric-prompt"]
)
def test_vertex_validates_batch_before_dispatch(monkeypatch, tmp_path, invalid):
    model_path = tmp_path / "Wan2.1-T2V-1.3B-Diffusers"
    model_path.mkdir()
    (model_path / "model_index.json").write_text('{"_class_name": "WanPipeline"}')
    server_args = SimpleNamespace(
        model_path=str(model_path),
        pipeline_class_name="WanPipeline",
        pipeline_config=WanT2V480PConfig(),
        output_path=str(tmp_path),
        num_gpus=1,
        comfyui_mode=False,
        attention_backend_config={},
        enable_trace=False,
        backend="auto",
        model_id=None,
    )
    for module in (http_server, openai_utils):
        monkeypatch.setattr(module, "get_global_server_args", lambda: server_args)
    path = tmp_path / "out.mp4"
    path.write_bytes(b"encoded video")
    forward = AsyncMock(return_value=OutputBatch(output_file_paths=[str(path)]))
    monkeypatch.setattr(async_scheduler_client, "forward", forward)
    app = FastAPI()
    app.include_router(http_server.vertex_router)

    async def run():
        valid = {"prompt": "test"}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            for instances in ([invalid], [valid, invalid], [invalid, valid]):
                response = await client.post(
                    http_server.VERTEX_ROUTE, json={"instances": instances}
                )
                assert response.status_code == 400, response.text
                assert "prompt" in response.json()["detail"]
                forward.assert_not_awaited()
            response = await client.post(
                http_server.VERTEX_ROUTE, json={"instances": [valid]}
            )
            assert response.status_code == 200, response.text
            assert (
                base64.b64decode(response.json()["predictions"][0]["output"])
                == path.read_bytes()
            )
            forward.assert_awaited_once()

    asyncio.run(run())


def test_request_fields_preserve_falsy_values_and_extra_precedence():
    for cls in (ImageGenerationsRequest, VideoGenerationsRequest):
        for container in ("extra_body", "extra_json", "extra_args", "extra_params"):
            for direct in (0, None):
                request = cls(
                    prompt="test",
                    seed=direct,
                    enable_cache_dit=False,
                    **{container: json.dumps({"seed": 42, "enable_cache_dit": True})},
                )
                before = request.model_dump()
                assert request_field_value(request, "seed") == (
                    42 if direct is None else 0
                )
                assert request_field_value(request, "enable_cache_dit") is False
                assert request.model_dump() == before


def test_video_model_kwargs_exclude_transport_only_aliases():
    request = VideoGenerationsRequest(
        prompt="test", extra_body={"task": "t2va", "audio_guidance_scale": 2.0}
    )
    assert request_model_kwargs(request, MiniMaxH3SamplingParams, "video") == {
        "task": "t2va"
    }
    assert request.model_extra["extra_body"]["audio_guidance_scale"] == 2.0
    assert request_model_kwargs(request, MiniMaxH3SamplingParams, "image") == {}


def test_save_upload_to_path_accepts_starlette_upload_file(tmp_path):
    upload = StarletteUploadFile(
        io.BytesIO(b"image-bytes"),
        filename="input.png",
    )
    target_path = tmp_path / "input.png"

    saved_path = asyncio.run(_save_upload_to_path(upload, str(target_path)))

    assert saved_path == str(target_path)
    assert target_path.read_bytes() == b"image-bytes"


def test_parse_size_or_raise_accepts_positive_size():
    assert _parse_size_or_raise("512x768") == (512, 768)


def test_parse_size_or_raise_rejects_malformed_size():
    try:
        _parse_size_or_raise("not-a-size")
    except Exception as exc:
        assert exc.status_code == 400
        assert "positive WIDTHxHEIGHT" in exc.detail
    else:
        raise AssertionError("expected bad request")


def test_parse_size_or_raise_rejects_non_positive_size():
    try:
        _parse_size_or_raise("0x512")
    except Exception as exc:
        assert exc.status_code == 400
        assert "positive WIDTHxHEIGHT" in exc.detail
    else:
        raise AssertionError("expected bad request")


def test_validate_positive_int_rejects_non_positive_sampling_fields():
    try:
        _validate_positive_int({"num_frames": 0}, "num_frames")
    except Exception as exc:
        assert exc.status_code == 400
        assert "num_frames must be positive" in exc.detail
    else:
        raise AssertionError("expected bad request")


def test_build_sampling_params_resolves_size_and_explicit_dimensions(monkeypatch):
    server_args = SimpleNamespace(model_path="zai-org/GLM-Image")
    monkeypatch.setattr(openai_utils, "get_global_server_args", lambda: server_args)
    captured = {}

    def fake_from_user_sampling_params_args(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(
        SamplingParams,
        "from_user_sampling_params_args",
        fake_from_user_sampling_params_args,
    )

    cases = [
        (
            {"size": "500x500", "width": None, "height": None},
            (500, 500),
        ),
        (
            {"size": "1024x1024", "width": None, "height": 600},
            (1024, 600),
        ),
        (
            {"size": "500x500", "width": None, "height": 600},
            (500, 600),
        ),
        (
            {"size": "500x500", "width": 600, "height": None},
            (600, 500),
        ),
        (
            {"size": "500x500", "width": 600, "height": 700},
            (600, 700),
        ),
    ]

    for request_fields, expected in cases:
        captured.clear()

        build_sampling_params("request-id", **request_fields)

        assert (captured["width"], captured["height"]) == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"profile": True},
        {"profile_all_stages": True},
        {"num_profiled_timesteps": 3},
        {"num_profiled_timesteps": 0},
        {"profile": True, "num_profiled_timesteps": -1, "profile_all_stages": True},
    ],
)
def test_validate_request_profiling_rejects_when_disabled(monkeypatch, kwargs):
    monkeypatch.delenv("SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING", raising=False)

    with pytest.raises(Exception) as exc_info:
        _validate_request_profiling(kwargs)

    assert exc_info.value.status_code == 400
    assert "SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING" in exc_info.value.detail


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"profile": False},
        {"profile": False, "profile_all_stages": False, "num_profiled_timesteps": None},
    ],
)
def test_validate_request_profiling_allows_no_profiling_request(monkeypatch, kwargs):
    monkeypatch.delenv("SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING", raising=False)

    _validate_request_profiling(kwargs)


@pytest.mark.parametrize("num_steps", [-1, 0, 5, 1000])
def test_validate_request_profiling_allows_when_enabled(monkeypatch, num_steps):
    monkeypatch.setenv("SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING", "1")

    _validate_request_profiling({"profile": True, "num_profiled_timesteps": num_steps})


@pytest.mark.parametrize("num_steps", [-2, 1001, "3", 3.5, True])
def test_validate_request_profiling_bounds_num_profiled_timesteps(
    monkeypatch, num_steps
):
    monkeypatch.setenv("SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING", "1")

    with pytest.raises(Exception) as exc_info:
        _validate_request_profiling(
            {"profile": True, "num_profiled_timesteps": num_steps}
        )

    assert exc_info.value.status_code == 400
    assert "num_profiled_timesteps" in exc_info.value.detail


def test_build_sampling_params_rejects_profiling_when_disabled(monkeypatch):
    monkeypatch.delenv("SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING", raising=False)
    server_args = SimpleNamespace(model_path="zai-org/GLM-Image")
    monkeypatch.setattr(openai_utils, "get_global_server_args", lambda: server_args)

    with pytest.raises(Exception) as exc_info:
        build_sampling_params("request-id", prompt="a cat", profile=True)

    assert exc_info.value.status_code == 400


def test_build_sampling_params_forwards_profiling_when_enabled(monkeypatch):
    monkeypatch.setenv("SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING", "1")
    server_args = SimpleNamespace(model_path="zai-org/GLM-Image")
    monkeypatch.setattr(openai_utils, "get_global_server_args", lambda: server_args)
    captured = {}

    def fake_from_user_sampling_params_args(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(
        SamplingParams,
        "from_user_sampling_params_args",
        fake_from_user_sampling_params_args,
    )

    build_sampling_params(
        "request-id", prompt="a cat", profile=True, num_profiled_timesteps=3
    )

    assert captured["profile"] is True
    assert captured["num_profiled_timesteps"] == 3


@pytest.mark.parametrize(
    "field,value",
    [
        ("profile", "false"),
        ("profile_all_stages", 0),
        ("num_profiled_timesteps", False),
    ],
)
def test_profile_options_validate_types_independently(monkeypatch, field, value):
    monkeypatch.setenv("SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING", "1")
    with pytest.raises(HTTPException) as exc_info:
        _validate_request_profiling({field: value})
    assert exc_info.value.status_code == 400


def _assert_bad_request(kwargs, *fragments):
    try:
        _validate_diffusers_kwargs(kwargs)
    except Exception as exc:
        assert exc.status_code == 400
        for fragment in fragments:
            assert fragment in exc.detail
    else:
        raise AssertionError(f"expected bad request for {kwargs!r}")


def test_diffusers_kwargs_rejects_reserved_overrides():
    # Values the top level rejects (or bounds) must not sneak back in
    # through diffusers_kwargs and override the validated request.
    _assert_bad_request(
        {"diffusers_kwargs": {"num_inference_steps": 0}},
        "num_inference_steps",
        "top-level",
    )
    _assert_bad_request(
        {"diffusers_kwargs": {"width": 8192, "height": 8192}}, "height", "width"
    )
    for key in (
        "prompt",
        "negative_prompt",
        "guidance_scale",
        "true_cfg_scale",
        "num_frames",
        "generator",
        "seed",
        "image",
        "num_images_per_prompt",
        "num_outputs_per_prompt",
    ):
        _assert_bad_request({"diffusers_kwargs": {key: 1}}, key)


def test_diffusers_kwargs_allows_pipeline_specific_keys():
    # Model-owned extras and the documented output_type pass-through stay
    # allowed; only validated-field duplicates are reserved.
    _validate_diffusers_kwargs(
        {
            "diffusers_kwargs": {
                "action": "w-80,wl-80",
                "intrinsics": "/tmp/intrinsics.npy",
                "camera_to_world_path": "/tmp/cam.npy",
                "skip_refiner": True,
                "output_type": "latent",
                "max_sequence_length": 512,
                "flow_shift": 5.0,
            }
        }
    )
    _validate_diffusers_kwargs({})
    _validate_diffusers_kwargs({"diffusers_kwargs": None})
    _validate_diffusers_kwargs({"diffusers_kwargs": {}})


def test_max_sequence_length_bounds():
    for source in ("top", "nested"):
        for bad in (0, -1, 100000, _MAX_SEQUENCE_LENGTH + 1, True, 512.5, "512"):
            kwargs = (
                {"max_sequence_length": bad}
                if source == "top"
                else {"diffusers_kwargs": {"max_sequence_length": bad}}
            )
            _assert_bad_request(kwargs, "max_sequence_length")
        for good in (1, 512, _MAX_SEQUENCE_LENGTH):
            kwargs = (
                {"max_sequence_length": good}
                if source == "top"
                else {"diffusers_kwargs": {"max_sequence_length": good}}
            )
            _validate_diffusers_kwargs(kwargs)


def test_flow_shift_must_be_positive_finite():
    for source in ("top", "nested"):
        for bad in (0, -1, -0.5, math.nan, math.inf, -math.inf, True, "5"):
            kwargs = (
                {"flow_shift": bad}
                if source == "top"
                else {"diffusers_kwargs": {"flow_shift": bad}}
            )
            _assert_bad_request(kwargs, "flow_shift")
        for good in (1, 1.0, 5.0, 17):
            kwargs = (
                {"flow_shift": good}
                if source == "top"
                else {"diffusers_kwargs": {"flow_shift": good}}
            )
            _validate_diffusers_kwargs(kwargs)


def test_diffusers_kwargs_must_be_object():
    _assert_bad_request({"diffusers_kwargs": "num_inference_steps=0"}, "object")
    _assert_bad_request({"diffusers_kwargs": [("width", 8192)]}, "object")


def test_build_sampling_params_rejects_diffusers_override(monkeypatch):
    server_args = SimpleNamespace(model_path="zai-org/GLM-Image")
    monkeypatch.setattr(openai_utils, "get_global_server_args", lambda: server_args)
    captured = {}

    def fake_from_user_sampling_params_args(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(
        SamplingParams,
        "from_user_sampling_params_args",
        fake_from_user_sampling_params_args,
    )

    try:
        build_sampling_params(
            "request-id",
            num_inference_steps=1,
            diffusers_kwargs={"num_inference_steps": 0},
        )
    except Exception as exc:
        assert exc.status_code == 400
        assert "num_inference_steps" in exc.detail
    else:
        raise AssertionError("expected bad request")
    assert captured == {}

    build_sampling_params(
        "request-id",
        max_sequence_length=512,
        diffusers_kwargs={"action": "w-8", "flow_shift": 5.0},
    )
    assert captured["max_sequence_length"] == 512
    assert captured["diffusers_kwargs"] == {"action": "w-8", "flow_shift": 5.0}


@pytest.mark.parametrize(
    "name,top,nested", [("max_sequence_length", 128, 256), ("flow_shift", 1.0, 0.5)]
)
def test_promoted_diffusers_fields_have_one_value(name, top, nested):
    _validate_diffusers_kwargs({name: top, "diffusers_kwargs": {name: top}})
    with pytest.raises(HTTPException) as exc_info:
        _validate_diffusers_kwargs({name: top, "diffusers_kwargs": {name: nested}})
    assert exc_info.value.status_code == 400


def test_flow_shift_must_fit_a_backend_float():
    with pytest.raises(HTTPException) as exc_info:
        _validate_diffusers_kwargs({"flow_shift": 10**309})
    assert exc_info.value.status_code == 400
