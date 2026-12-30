# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/model_loader/__init__.py

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from torch import nn

if TYPE_CHECKING:
    from sglang.srt.configs.device_config import DeviceConfig
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig

_LAZY_EXPORTS = {
    "BaseModelLoader": "loader",
    "get_model_loader": "loader",
    "get_architecture_class_name": "utils",
    "get_model_architecture": "utils",
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_LAZY_EXPORTS[name]}"), name)
    globals()[name] = value
    return value


def get_model(
    *,
    model_config: ModelConfig,
    load_config: LoadConfig,
    device_config: DeviceConfig,
) -> nn.Module:
    from sglang.srt.model_loader.loader import (
        get_model_loader,
        resolve_model_shared_experts,
    )
    from sglang.srt.runtime_context import get_model as get_model_config

    # No runner selects this model's values: bind its layout for the build.
    shared_experts = resolve_model_shared_experts(model_config, load_config)
    loader = get_model_loader(load_config, model_config)
    with get_model_config().override(shared_experts=shared_experts):
        return loader.load_model(
            model_config=model_config,
            device_config=device_config,
        )


__all__ = [
    "get_model",
    "get_model_loader",
    "BaseModelLoader",
    "get_architecture_class_name",
    "get_model_architecture",
]
