import inspect
import os
from dataclasses import fields
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from sglang.multimodal_gen.configs.sample.cosmos3 import Cosmos3SamplingParams
from sglang.multimodal_gen.configs.sample.ernie_image import (
    ErnieImageSamplingParams,
)
from sglang.multimodal_gen.configs.sample.glmimage import GlmImageSamplingParams
from sglang.multimodal_gen.configs.sample.ideogram import Ideogram4SamplingParams
from sglang.multimodal_gen.configs.sample.longcat_image import (
    LongCatImageEditSamplingParams,
    LongCatImageSamplingParams,
)
from sglang.multimodal_gen.configs.sample.ming_image import (
    MingImageLayerSamplingParams,
)
from sglang.multimodal_gen.configs.sample.qwenimage import (
    QwenImageLayeredSamplingParams,
)
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.entrypoints.openai import image_api, utils
from sglang.multimodal_gen.runtime.entrypoints.openai.image_api import (
    _build_image_response_kwargs,
    _fallback_image_urls,
    _get_response_resize,
    _raise_if_image_variant_not_found,
    _runtime_sampling_quality,
    edits,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    ImageGenerationsRequest,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
    request_model_kwargs,
    select_output_variant,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch


def test_image_edits_declares_perf_dump_path_form_field():
    assert "perf_dump_path" in inspect.signature(edits).parameters


def test_image_edits_forwards_request_options(monkeypatch):
    monkeypatch.setattr(
        image_api,
        "get_global_server_args",
        lambda: SimpleNamespace(input_save_path=None, output_path=None),
    )
    monkeypatch.setattr(
        image_api, "resolve_sampling_params_cls", lambda _: SamplingParams
    )
    monkeypatch.setattr(image_api, "maybe_enhance_prompt", AsyncMock(return_value="p"))
    captured = {}

    def capture(request_id, **kwargs):
        captured.update(kwargs)
        raise HTTPException(status_code=400, detail="captured before inference")

    monkeypatch.setattr(image_api, "_build_request_sampling_params", capture)
    app = FastAPI()
    app.include_router(image_api.router)
    image = BytesIO()
    Image.new("RGB", (16, 16)).save(image, format="PNG")
    with TestClient(app) as client:
        response = client.post(
            "/v1/images/edits",
            data={
                "prompt": "p",
                "enable_cache_dit": "true",
                "allow_dynamic_batching": "false",
                "cache_dit_params": '{"residual_diff_threshold":0.12}',
            },
            files={"image": ("reference.png", image.getvalue(), "image/png")},
        )
        assert response.status_code == 400
        assert response.json()["detail"] == "captured before inference"
        assert captured["enable_cache_dit"] is True
        assert captured["allow_dynamic_batching"] is False
        assert captured["cache_dit_params"] == {"residual_diff_threshold": 0.12}
        response = client.post(
            "/v1/images/edits",
            data={"cache_dit_params": "not json"},
        )
        assert response.status_code == 422


@pytest.mark.parametrize("route", ["generations", "edits"])
@pytest.mark.parametrize(
    "params_cls,sent,expected",
    [
        (SamplingParams, None, "cuda"),
        (MingImageLayerSamplingParams, None, "cpu"),
        (MingImageLayerSamplingParams, "cuda", "cuda"),
    ],
)
def test_image_generator_device_default_is_model_owned(
    monkeypatch, route, params_cls, sent, expected
):
    monkeypatch.setattr(
        image_api,
        "get_global_server_args",
        lambda: SimpleNamespace(input_save_path=None, output_path=None),
    )
    monkeypatch.setattr(image_api, "resolve_sampling_params_cls", lambda _: params_cls)
    monkeypatch.setattr(image_api, "maybe_enhance_prompt", AsyncMock(return_value="p"))
    captured = {}

    def capture(request_id, **kwargs):
        captured.update(kwargs)
        raise HTTPException(status_code=400, detail="captured before inference")

    monkeypatch.setattr(image_api, "_build_request_sampling_params", capture)
    app = FastAPI()
    app.include_router(image_api.router)
    fields = {"prompt": "p", "response_format": "b64_json"}
    if sent is not None:
        fields["generator_device"] = sent
    with TestClient(app) as client:
        if route == "generations":
            response = client.post("/v1/images/generations", json=fields)
        else:
            image = BytesIO()
            Image.new("RGB", (16, 16)).save(image, format="PNG")
            response = client.post(
                "/v1/images/edits",
                data=fields,
                files={"image": ("reference.png", image.getvalue(), "image/png")},
            )
    assert response.json()["detail"] == "captured before inference"
    assert captured["generator_device"] == expected


def test_image_generations_forwards_cfg_gate_refresh_every(monkeypatch):
    monkeypatch.setattr(
        image_api,
        "get_global_server_args",
        lambda: SimpleNamespace(input_save_path=None, output_path=None),
    )
    monkeypatch.setattr(
        image_api, "resolve_sampling_params_cls", lambda _: SamplingParams
    )
    monkeypatch.setattr(image_api, "maybe_enhance_prompt", AsyncMock(return_value="p"))
    captured = {}

    def capture(request_id, **kwargs):
        captured.update(kwargs)
        raise HTTPException(status_code=400, detail="captured before inference")

    monkeypatch.setattr(image_api, "_build_request_sampling_params", capture)
    app = FastAPI()
    app.include_router(image_api.router)
    with TestClient(app) as client:
        response = client.post(
            "/v1/images/generations",
            json={
                "prompt": "p",
                "response_format": "b64_json",
                "cfg_gate_refresh_every": 2,
            },
        )

    assert response.status_code == 400, response.text
    assert response.json()["detail"] == "captured before inference"
    assert captured["cfg_gate_refresh_every"] == 2


def test_build_sampling_params_defaults_cfg_gate_refresh_every(monkeypatch):
    server_args = SimpleNamespace(
        model_path="/models/test",
        input_save_path=None,
        output_path=None,
        backend=None,
        model_id=None,
        pipeline_class_name=None,
        pipeline_config=None,
    )
    monkeypatch.setattr(utils, "get_global_server_args", lambda: server_args)
    monkeypatch.setattr(utils, "_validate_file_output_paths", lambda *args: None)
    monkeypatch.setattr(
        SamplingParams, "from_pretrained", lambda *args, **kwargs: SamplingParams()
    )
    monkeypatch.setattr(SamplingParams, "_adjust", lambda self, server_args: None)
    monkeypatch.setattr(
        SamplingParams, "_validate_with_pipeline_config", lambda self, config: None
    )

    params = utils.build_sampling_params(
        "request-id", prompt="p", cfg_gate_refresh_every=None
    )
    assert params.cfg_gate_refresh_every == 0

    params = utils.build_sampling_params(
        "request-id", prompt="p", cfg_gate_refresh_every=2
    )
    assert params.cfg_gate_refresh_every == 2


def test_image_edits_rejects_a_mask():
    app = FastAPI()
    app.include_router(image_api.router)
    image = BytesIO()
    Image.new("RGB", (16, 16)).save(image, format="PNG")
    with TestClient(app) as client:
        response = client.post(
            "/v1/images/edits",
            data={"prompt": "p"},
            files={
                "image": ("reference.png", image.getvalue(), "image/png"),
                "mask": ("mask.png", image.getvalue(), "image/png"),
            },
        )
    assert response.status_code == 400
    assert "mask" in response.json()["detail"]


def test_image_edits_rejects_unknown_fields_and_extra_containers(monkeypatch):
    """Image edits must reject undeclared form fields and unsupported extra containers."""
    monkeypatch.setattr(
        image_api,
        "get_global_server_args",
        lambda: SimpleNamespace(input_save_path=None, output_path=None),
    )
    monkeypatch.setattr(
        image_api, "resolve_sampling_params_cls", lambda _: SamplingParams
    )
    app = FastAPI()
    app.include_router(image_api.router)
    image = BytesIO()
    Image.new("RGB", (16, 16)).save(image, format="PNG")
    with TestClient(app) as client:
        for extra_field, value in (
            ("num_outputs", "2"),
            ("extra_body", '{"num_outputs": 2}'),
            ("extra_params", '{"num_outputs": 2}'),
        ):
            response = client.post(
                "/v1/images/edits",
                data={"prompt": "p", extra_field: value},
                files={"image": ("reference.png", image.getvalue(), "image/png")},
            )
            assert response.status_code == 400, response.text
            assert extra_field in response.json()["detail"]


def test_image_requests_accept_request_level_profiling():
    request = ImageGenerationsRequest(
        prompt="p", profile=True, num_profiled_timesteps=4, profile_all_stages=True
    )
    assert (request.profile, request.num_profiled_timesteps) == (True, 4)
    assert request.profile_all_stages is True
    edit_params = inspect.signature(edits).parameters
    sampling_fields = {f.name for f in fields(SamplingParams)}
    for name in ("profile", "num_profiled_timesteps", "profile_all_stages"):
        assert name in edit_params
        assert name in sampling_fields


def test_url_response_returns_one_item_per_output_path():
    paths = ["first.png", "second.png"]

    response = _build_image_response_kwargs(
        paths,
        "url",
        "a lantern",
        "req-123",
        OutputBatch(),
        cloud_urls=["https://cdn.example/first.png", "https://cdn.example/second.png"],
        fallback_urls=_fallback_image_urls("req-123", len(paths), True),
        is_persistent=True,
    )

    assert [item.url for item in response["data"]] == [
        "https://cdn.example/first.png",
        "https://cdn.example/second.png",
    ]
    assert [item.file_path for item in response["data"]] == [
        os.path.abspath("first.png"),
        os.path.abspath("second.png"),
    ]


def test_runtime_sampling_quality_preserves_the_openai_default():
    assert _runtime_sampling_quality(None) is None
    assert _runtime_sampling_quality("auto") is None
    assert _runtime_sampling_quality("lossless") == "lossless"
    assert _runtime_sampling_quality("lossless") == "lossless"
    assert _runtime_sampling_quality("high") == "high"


def test_longcat_image_fields_remain_model_specific():
    field_values = {
        "enable_cfg_renorm": False,
        "cfg_renorm_min": 0.25,
        "enable_prompt_rewrite": False,
    }
    request = ImageGenerationsRequest(prompt="a lantern", **field_values)
    base_fields = {field.name for field in fields(SamplingParams)}
    longcat_fields = {field.name for field in fields(LongCatImageSamplingParams)}

    for field_name, value in field_values.items():
        assert field_name not in ImageGenerationsRequest.model_fields
        assert field_name not in base_fields
        assert field_name in longcat_fields
        assert getattr(request, field_name) == value

    assert request_model_kwargs(request, LongCatImageSamplingParams, "image") == (
        field_values
    )
    assert request_model_kwargs(request, SamplingParams, "image") == {}


def test_longcat_image_fields_accept_nested_extra_body():
    request = ImageGenerationsRequest(
        prompt="a lantern",
        enable_prompt_rewrite=True,
        extra_body={
            "enable_prompt_rewrite": False,
            "enable_cfg_renorm": False,
            "cfg_renorm_min": 0.5,
        },
    )

    assert request_model_kwargs(request, LongCatImageSamplingParams, "image") == {
        "enable_prompt_rewrite": True,
        "enable_cfg_renorm": False,
        "cfg_renorm_min": 0.5,
    }


def test_other_image_extensions_remain_model_specific():
    cases = (
        (Cosmos3SamplingParams, "guidance_interval", [400.0, 1000.0]),
        (Cosmos3SamplingParams, "use_guardrails", False),
        (ErnieImageSamplingParams, "use_pe", False),
        (Ideogram4SamplingParams, "preset", "V4_TURBO_12"),
        (LongCatImageEditSamplingParams, "enable_cfg_renorm", True),
        (QwenImageLayeredSamplingParams, "use_en_prompt", False),
    )
    base_fields = {field.name for field in fields(SamplingParams)}

    for sampling_params_cls, field_name, value in cases:
        request = ImageGenerationsRequest(
            prompt="a lantern",
            extra_body={field_name: value},
        )
        model_fields = {field.name for field in fields(sampling_params_cls)}

        assert field_name not in ImageGenerationsRequest.model_fields
        assert field_name not in base_fields
        assert field_name in model_fields
        assert request_model_kwargs(request, sampling_params_cls, "image") == {
            field_name: value
        }
        assert request_model_kwargs(request, SamplingParams, "image") == {}

    # LongCat edit pipeline has no prompt rewrite stage; do not accept the field.
    edit_rewrite_req = ImageGenerationsRequest(
        prompt="a lantern", extra_body={"enable_prompt_rewrite": True}
    )
    assert (
        request_model_kwargs(edit_rewrite_req, LongCatImageEditSamplingParams, "image")
        == {}
    )
    assert (
        "enable_prompt_rewrite"
        not in LongCatImageEditSamplingParams.image_request_extra_fields()
    )


def test_cosmos_image_guardrails_alias_is_preserved():
    request = ImageGenerationsRequest(
        prompt="a lantern",
        extra_body={"guardrails": False},
    )

    assert request_model_kwargs(request, Cosmos3SamplingParams, "image") == {
        "use_guardrails": False
    }


def test_image_response_includes_resize_for_every_output():
    response = _build_image_response_kwargs(
        ["first.png", "second.png"],
        "b64_json",
        "a lantern",
        "req-123",
        OutputBatch(),
        b64_list=["first", "second"],
        resize="1280x736",
    )

    assert [item.resize for item in response["data"]] == [
        "1280x736",
        "1280x736",
    ]


def test_response_resize_is_only_populated_for_glm_image():
    glm_sampling = GlmImageSamplingParams(width=1280, height=736)

    assert _get_response_resize(glm_sampling) == "1280x736"
    assert _get_response_resize(SamplingParams(width=1280, height=736)) is None


def test_response_resize_prefers_requested_size_over_generation_canvas():
    glm_sampling = GlmImageSamplingParams(width=1280, height=736)
    glm_sampling.requested_width = 1280
    glm_sampling.requested_height = 720

    assert _get_response_resize(glm_sampling) == "1280x720"


def _png_bytes(size: tuple[int, int]) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size).save(buffer, format="PNG")
    return buffer.getvalue()


def test_response_resize_uses_actual_generated_image_size():
    glm_sampling = GlmImageSamplingParams(image_path="input.png")

    assert _get_response_resize(glm_sampling, _png_bytes((1280, 736))) == "1280x736"


def test_response_resize_prefers_final_output_over_sampling_canvas():
    glm_sampling = GlmImageSamplingParams(width=1280, height=736)

    assert _get_response_resize(glm_sampling, _png_bytes((2560, 1472))) == "2560x1472"


def test_url_response_uses_variant_fallback_urls_for_multiple_persistent_outputs():
    paths = ["first.png", "second.png"]

    response = _build_image_response_kwargs(
        paths,
        "url",
        "a lantern",
        "req-123",
        OutputBatch(),
        fallback_urls=_fallback_image_urls("req-123", len(paths), True),
        is_persistent=True,
    )

    assert [item.url for item in response["data"]] == [
        "/v1/images/req-123/content?variant=0",
        "/v1/images/req-123/content?variant=1",
    ]


def test_select_image_variant_path_reads_indexed_file_paths():
    item = {
        "file_path": "first.png",
        "file_paths": ["first.png", "second.png"],
    }

    assert select_output_variant(item, None, "file_paths", "file_path") == "first.png"
    assert select_output_variant(item, "1", "file_paths", "file_path") == "second.png"


def test_raise_if_image_variant_not_found_handles_out_of_range_variant():
    item = {
        "file_path": "first.png",
        "file_paths": ["first.png", "second.png"],
    }

    try:
        _raise_if_image_variant_not_found(item, "5")
    except HTTPException as exc:
        assert exc.status_code == 404
        assert exc.detail == "Image variant 5 not found"
    else:
        raise AssertionError("Expected HTTPException")


def test_select_image_variant_path_returns_none_for_cloud_only_variant():
    item = {
        "file_path": None,
        "file_paths": [None, "second.png"],
        "urls": ["https://cdn.example/first.png"],
    }

    assert select_output_variant(item, "0", "file_paths", "file_path") is None
    assert select_output_variant(item, "1", "file_paths", "file_path") == "second.png"


def test_select_image_variant_cloud_url_keeps_variant_alignment():
    item = {
        "url": "https://cdn.example/first.png",
        "urls": [
            "https://cdn.example/first.png",
            None,
            "https://cdn.example/third.png",
        ],
    }

    assert (
        select_output_variant(item, None, "urls", "url")
        == "https://cdn.example/first.png"
    )
    assert select_output_variant(item, "1", "urls", "url") is None
    assert (
        select_output_variant(item, "2", "urls", "url")
        == "https://cdn.example/third.png"
    )


def test_select_image_variant_cloud_url_falls_back_to_single_url():
    item = {"url": "https://cdn.example/only.png"}

    assert (
        select_output_variant(item, None, "urls", "url")
        == "https://cdn.example/only.png"
    )
    assert (
        select_output_variant(item, "0", "urls", "url")
        == "https://cdn.example/only.png"
    )
    assert select_output_variant(item, "1", "urls", "url") is None


def test_select_image_variant_path_falls_back_to_single_file_path():
    item = {"file_path": "only.png"}

    assert select_output_variant(item, None, "file_paths", "file_path") == "only.png"
    assert select_output_variant(item, "0", "file_paths", "file_path") == "only.png"


def test_request_validation_errors_are_client_errors(monkeypatch):
    """A request that fails sampling-parameter validation returns 400, not 500."""

    def reject(request_id, **kwargs):
        raise ValueError("unsupported size")

    monkeypatch.setattr(image_api, "build_sampling_params", reject)
    with pytest.raises(HTTPException) as error:
        image_api._build_request_sampling_params("request", size="7x7")
    assert error.value.status_code == 400
    assert "unsupported size" in error.value.detail
