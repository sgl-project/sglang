# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.multimodal_gen import registry
from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.entrypoints import http_server
from sglang.multimodal_gen.runtime.entrypoints.openai import common_api


@pytest.mark.parametrize(
    "name, class_name, explicit",
    [
        ("CustomPipeline", "CustomPipeline", True),
        ("AnimaModularPipeline", "AnimaPipeline", True),
        ("AnimaModularPipeline", "AnimaPipeline", False),
    ],
)
def test_explicit_pipeline_discovery_does_not_require_diffusers_index(
    monkeypatch, name, class_name, explicit
):
    class CustomPipeline:
        pipeline_name = "CustomPipeline"

    class MultiConfig(PipelineConfig):
        supported_task_types = (ModelTaskType.T2V, ModelTaskType.I2I)

    args = SimpleNamespace(
        model_path="/models/custom/dit.safetensors",
        pipeline_class_name=name if explicit else None,
        pipeline_config=MultiConfig(task_type=ModelTaskType.T2V),
        num_gpus=1,
        served_model_name="custom",
        backend="sglang",
        model_id=None,
    )

    def lookup(*args, **kwargs):
        assert not explicit, (
            "Explicit pipeline must bypass Diffusers model_index lookup"
        )
        return registry.ModelInfo(None, MultiConfig, name)

    def unexpected_import(module_name):
        raise AssertionError(f"A request handler must not import {module_name}")

    monkeypatch.setattr(common_api, "get_model_info", lookup)
    monkeypatch.setattr(
        registry, "_PIPELINE_REGISTRY", {"CustomPipeline": CustomPipeline}
    )
    monkeypatch.setattr(registry, "_register_pipeline_module", unexpected_import)
    monkeypatch.setattr(common_api, "get_global_server_args", lambda: args)
    app = FastAPI()
    app.state.server_args = args
    app.include_router(http_server.health_router)
    app.include_router(common_api.router)
    with TestClient(app) as client:
        for endpoint in ("/models", "/v1/models", "/model_info"):
            response = client.get(endpoint)
            assert response.status_code == 200, response.text
            data = response.json()
            if endpoint == "/v1/models":
                data = data["data"][0]
            assert data["task_type"] == "T2V"
            assert data["supported_task_types"] == ["T2V", "I2I"]
        info = client.get("/model_info").json()
        assert info["architectures"] == [class_name]
        card = client.get("/v1/models").json()["data"][0]
        assert (card["pipeline_name"], card["pipeline_class"]) == (name, class_name)
        assert info["output_types"] == ["IMAGE", "VIDEO"]
        assert info["has_image_understanding"] is True
