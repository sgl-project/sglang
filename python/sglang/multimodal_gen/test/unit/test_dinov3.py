# SPDX-License-Identifier: Apache-2.0
"""``/v1/features`` with a tiny random DINOv3: the real app, stages and model."""

import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from transformers import DINOv3ViTConfig, DINOv3ViTImageProcessor, DINOv3ViTModel

from sglang.multimodal_gen.configs.pipeline_configs.dinov3 import DINOv3PipelineConfig
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
    pack_msgpack,
    unpack_msgpack,
)
from sglang.multimodal_gen.runtime.entrypoints.feature import api
from sglang.multimodal_gen.runtime.entrypoints.http_server import create_app
from sglang.multimodal_gen.runtime.models.encoders.dinov3 import DINOv3ViT
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.dinov3 import (
    DINOv3EncodeStage,
    DINOv3PostprocessStage,
    DINOv3PreprocessStage,
)
from sglang.srt.multimodal import media_budget
from sglang.srt.utils.auth import undeclared_routes

_PATH = "/v1/features/extractions"
_HIDDEN = 32


def _write_checkpoint(path, **overrides):
    hf = DINOv3ViTModel(
        DINOv3ViTConfig(
            hidden_size=_HIDDEN,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_register_tokens=4,
            **overrides,
        )
    )
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in hf.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
    hf.eval().save_pretrained(path)
    processor = DINOv3ViTImageProcessor(size={"height": 32, "width": 48}, resample=2)
    processor.save_pretrained(path)
    return hf, processor


def _serve(path, monkeypatch, *, dtype="fp32", api_key=None) -> TestClient:
    config = DINOv3PipelineConfig(materialize_dtype=dtype)
    config.load_checkpoint_config(path)
    model = DINOv3ViT.from_pretrained(path, config=config, device=torch.device("cpu"))
    stages = [
        DINOv3PreprocessStage(model=model, config=config),
        DINOv3EncodeStage(model=model),
        DINOv3PostprocessStage(config=config),
    ]

    async def forward(batch):
        with torch.inference_mode():
            for stage in stages:
                batch = stage.forward(batch, None)
        return batch

    monkeypatch.setattr(api, "async_scheduler_client", SimpleNamespace(forward=forward))
    args = SimpleNamespace(
        pipeline_config=config,
        served_model_name="dinov3",
        output_path=None,
        attention_backend_config=None,
        comfyui_mode=False,
        enable_trace=False,
        enable_metrics=False,
        media_gateway_key_file=None,
        api_key=api_key,
        admin_api_key=None,
    )
    return TestClient(create_app(args))


def _image(height, width) -> Image.Image:
    pixels = np.random.default_rng(height).integers(0, 256, (height, width, 3))
    return Image.fromarray(pixels.astype(np.uint8))


def _encoded(image: Image.Image) -> dict[str, str]:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return {"b64_json": base64.b64encode(buffer.getvalue()).decode()}


def _check_features(item, tokens, *, atol):
    """Served arrays of one image against its tokens: class, 4 registers, 2 x 3 patches."""
    lead = tokens.shape[:-2]
    expected = {
        "cls": tokens[..., 0, :],
        "registers": tokens[..., 1:5, :],
        "patch": tokens[..., 5:, :].reshape(*lead, 2, 3, _HIDDEN),
    }
    for name in item.keys() - {"index"}:
        np.testing.assert_allclose(item[name], expected[name], atol=atol)


@pytest.mark.parametrize(
    "overrides, dtype, atol",
    [
        ({}, "fp32", 2e-5),
        ({"use_gated_mlp": True, "hidden_act": "silu"}, "fp32", 2e-5),
        ({}, "bf16", 0.05),
    ],
)
def test_features_match_transformers(tmp_path, monkeypatch, overrides, dtype, atol):
    hf, processor = _write_checkpoint(tmp_path, **overrides)
    hf.to({"fp32": torch.float32, "bf16": torch.bfloat16}[dtype])
    images = [_image(40, 60), _image(64, 50)]
    pixels = processor(images=images, return_tensors="pt").pixel_values.to(hf.dtype)
    with torch.no_grad():
        output = hf(pixels, output_hidden_states=True)
        # hidden_states[0] is the embedding output, [i + 1] the output of block i.
        blocks = [hf.norm(output.hidden_states[index]) for index in (3, 1)]
    final = output.last_hidden_state.float().numpy()
    blocks = torch.stack(blocks, dim=1).float().numpy()

    # Small enough that every array is encoded in pieces.
    monkeypatch.setattr(api, "_MAX_VALUES_PER_ENCODE", _HIDDEN)
    client = _serve(tmp_path, monkeypatch, dtype=dtype)
    body = {"images": [_encoded(image) for image in images]}
    parameters = {"outputs": ["cls", "registers", "patch"], "layers": [-1, 0]}
    response = client.post(_PATH, json={**body, "parameters": parameters})
    assert response.status_code == 200, response.text
    for item, tokens in zip(response.json()["data"], blocks, strict=True):
        assert item.keys() == {"index", "cls", "registers", "patch"}
        _check_features(item, tokens, atol=atol)

    # The defaults: the final output, without registers.
    response = client.post(_PATH, json=body, headers={"Accept": "application/msgpack"})
    assert response.status_code == 200, response.text
    for item, tokens in zip(
        unpack_msgpack(response.content)["data"], final, strict=True
    ):
        assert item.keys() == {"index", "cls", "patch"}
        assert item["patch"].dtype == np.float32
        _check_features(item, tokens, atol=atol)


def test_pixels_match_the_encoded_image(tmp_path, monkeypatch):
    """The endpoint decodes pixel lists and arrays itself, and takes uint8 RGB only."""
    _write_checkpoint(tmp_path)
    client = _serve(tmp_path, monkeypatch)
    image = _image(40, 60)
    pixels = np.asarray(image)

    def post(value):
        return client.post(
            _PATH,
            content=pack_msgpack({"images": [value]}),
            headers={"Content-Type": "application/msgpack"},
        )

    expected = unpack_msgpack(post(_encoded(image)).content)["data"][0]["patch"]
    response = client.post(_PATH, json={"images": [pixels.tolist()]})
    actual = [response.json()["data"][0]["patch"]]
    for value in (pixels.tolist(), pixels):
        actual.append(unpack_msgpack(post(value).content)["data"][0]["patch"])
    for patch in actual:
        np.testing.assert_allclose(patch, expected, atol=1e-5)

    array = {"__ndarray__": True, "data": pixels.tobytes(), "dtype": "|u1"}
    for value in (
        pixels.astype(np.int8),
        (pixels.astype(int) + 1).tolist(),
        {**array, "shape": [40, 61, 3]},
        {**array, "shape": [60, 120]},
    ):
        response = post(value)
        assert response.status_code == 400, response.text
        assert "images[0] must be" in response.text


def test_oversized_requests_are_rejected(tmp_path, monkeypatch):
    """A small body must not make the server decode, compute or encode without a bound."""
    _write_checkpoint(tmp_path)
    client = _serve(tmp_path, monkeypatch)
    image = _encoded(_image(16, 16))
    # Two decoded images fit, three do not.
    monkeypatch.setattr(media_budget, "MAX_DECODED_BYTES", 2 * 16 * 16 * 3)

    def post(images, **parameters):
        response = client.post(_PATH, json={"images": images, "parameters": parameters})
        return response.status_code, response.text

    assert post([image] * 2)[0] == 200
    for images, parameters, message in (
        ([image] * 3, {}, "images[2]"),
        ([image] * 65, {}, "got 65"),
        # Nested images would not be counted.
        ([[image] * 3], {}, "images[0] must be a URL"),
        ([image], {"size": [4096, 4112]}, "tokens"),
        ([image] * 2, {"size": [4096, 4096]}, "tokens"),
        ([image], {"size": [4096, 4096], "layers": [0, 1]}, "tokens"),
        # Registers outnumber the patches here.
        (
            [image],
            {"size": [16, 16], "layers": [0] * 20000, "outputs": ["registers"]},
            "tokens",
        ),
    ):
        status, text = post(images, **parameters)
        assert status == 400 and message in text, text


def test_feature_routes_need_the_api_key(tmp_path, monkeypatch):
    """A model-owned router must not open a route around ``--api-key``."""
    _write_checkpoint(tmp_path)
    client = _serve(tmp_path, monkeypatch, api_key="secret")
    assert undeclared_routes(client.app) == []
    key = {"Authorization": "Bearer secret"}
    for method, path in (("POST", _PATH), ("GET", "/v1/features/metadata")):
        assert client.request(method, path, json={}).status_code == 401
        assert client.request(method, path, json={}, headers=key).status_code != 401
