# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/model_loader/__init__.py

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from sglang.srt.model_loader.loader import BaseModelLoader, get_model_loader
from sglang.srt.model_loader.post_load import TwoPhaseWeightLoading
from sglang.srt.model_loader.utils import (
    get_architecture_class_name,
    get_model_architecture,
)

if TYPE_CHECKING:
    from sglang.srt.configs.device_config import DeviceConfig
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig


def get_model(
    *,
    model_config: ModelConfig,
    load_config: LoadConfig,
    device_config: DeviceConfig,
) -> nn.Module:
    from sglang.srt.model_loader.loader import resolve_model_shared_experts
    from sglang.srt.runtime_context import get_model as get_model_config

    # No runner selects this model's values: bind its layout for the build.
    shared_experts = resolve_model_shared_experts(model_config, load_config)
    loader = get_model_loader(load_config, model_config)
    with get_model_config().override(shared_experts=shared_experts):
        model = loader.load_model(
            model_config=model_config,
            device_config=device_config,
        )
        if isinstance(model, TwoPhaseWeightLoading):
            with torch.no_grad():
                model.bind_runtime()
        return model


__all__ = [
    "get_model",
    "get_model_loader",
    "BaseModelLoader",
    "get_architecture_class_name",
    "get_model_architecture",
]
