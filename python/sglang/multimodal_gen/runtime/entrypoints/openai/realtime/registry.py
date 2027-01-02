# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.realtime_adapter import (
        BaseRealtimeModelAdapter,
    )
    from sglang.multimodal_gen.runtime.server_args import ServerArgs


_ADAPTERS = "sglang.multimodal_gen.runtime.entrypoints.openai.realtime.adapters"
# An adapter class, or the module and name of a builtin one. A builtin adapter
# imports its pipeline's stages, and they the loaders, so it is imported for the
# model that uses it and not to answer whether a model has one.
_REALTIME_ADAPTER_REGISTRY: dict[
    type, type[BaseRealtimeModelAdapter] | tuple[str, str]
] = {}
_BUILTIN_ADAPTERS_REGISTERED = False


def register_realtime_model_adapter(
    pipeline_config_cls: type,
    adapter_cls: type[BaseRealtimeModelAdapter],
) -> None:
    _REALTIME_ADAPTER_REGISTRY[pipeline_config_cls] = adapter_cls


def _register_builtin_realtime_model_adapters() -> None:
    global _BUILTIN_ADAPTERS_REGISTERED
    if _BUILTIN_ADAPTERS_REGISTERED:
        return

    from sglang.multimodal_gen.configs.pipeline_configs.cosmos_dreams import (
        CosmosDreamsRealtimeConfig,
    )
    from sglang.multimodal_gen.configs.pipeline_configs.lingbot_world import (
        LingBotWorldCausalDMDConfig,
    )
    from sglang.multimodal_gen.configs.pipeline_configs.nomas import NomasPipelineConfig
    from sglang.multimodal_gen.configs.pipeline_configs.sana_wm import (
        SanaWMRealtimeConfig,
    )
    from sglang.multimodal_gen.configs.pipeline_configs.vidu_s3 import (
        ViduS3PipelineConfig,
    )

    _REALTIME_ADAPTER_REGISTRY.update(
        {
            CosmosDreamsRealtimeConfig: (
                "cosmos_dreams_realtime_adapter",
                "CosmosDreamsRealtimeAdapter",
            ),
            LingBotWorldCausalDMDConfig: (
                "lingbot_world_realtime_adapter",
                "LingBotWorldRealtimeAdapter",
            ),
            SanaWMRealtimeConfig: (
                "sana_wm_realtime_adapter",
                "SanaWMRealtimeAdapter",
            ),
            NomasPipelineConfig: ("nomas_realtime_adapter", "NomasRealtimeAdapter"),
            ViduS3PipelineConfig: ("vidu_s3_realtime_adapter", "ViduS3RealtimeAdapter"),
        }
    )
    _BUILTIN_ADAPTERS_REGISTERED = True


def _registered_config_cls(server_args: ServerArgs) -> type | None:
    _register_builtin_realtime_model_adapters()
    for config_cls in type(server_args.pipeline_config).__mro__:
        if config_cls in _REALTIME_ADAPTER_REGISTRY:
            return config_cls
    return None


def get_realtime_model_adapter_cls(
    server_args: ServerArgs,
) -> type[BaseRealtimeModelAdapter] | None:
    """The adapter class of the resolved pipeline config, imported if need be."""
    config_cls = _registered_config_cls(server_args)
    if config_cls is None:
        return None
    adapter_cls = _REALTIME_ADAPTER_REGISTRY[config_cls]
    if isinstance(adapter_cls, tuple):
        module, name = adapter_cls
        adapter_cls = getattr(importlib.import_module(f"{_ADAPTERS}.{module}"), name)
        _REALTIME_ADAPTER_REGISTRY[config_cls] = adapter_cls
    return adapter_cls


def get_realtime_model_adapter(
    server_args: ServerArgs,
) -> BaseRealtimeModelAdapter:
    adapter_cls = get_realtime_model_adapter_cls(server_args)
    if adapter_cls is not None:
        return adapter_cls()

    pipeline_config = server_args.pipeline_config
    raise ValueError(
        "Realtime video is not supported for pipeline config "
        f"{type(pipeline_config).__name__}; no realtime adapter is registered."
    )


def has_realtime_model_adapter(server_args: ServerArgs) -> bool:
    """Whether the resolved pipeline config has a registered adapter."""
    return (
        _registered_config_cls(server_args) is not None
        and server_args.pipeline_config.serves_realtime()
    )
