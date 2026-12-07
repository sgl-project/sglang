# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.realtime_adapter import (
        BaseRealtimeModelAdapter,
    )
    from sglang.multimodal_gen.runtime.server_args import ServerArgs


_REALTIME_ADAPTER_REGISTRY: dict[type, Callable[[], BaseRealtimeModelAdapter]] = {}
_BUILTIN_ADAPTERS_REGISTERED = False


def register_realtime_model_adapter(
    pipeline_config_cls: type,
    adapter_cls: type[BaseRealtimeModelAdapter],
) -> None:
    _REALTIME_ADAPTER_REGISTRY[pipeline_config_cls] = adapter_cls


def _load_builtin(module: str, name: str) -> BaseRealtimeModelAdapter:
    # Some adapters import GPU-only stages. Load just the requested adapter.
    return getattr(import_module(f"{__package__}.adapters.{module}"), name)()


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

    for config, module, name in (
        (
            CosmosDreamsRealtimeConfig,
            "cosmos_dreams_realtime_adapter",
            "CosmosDreamsRealtimeAdapter",
        ),
        (
            LingBotWorldCausalDMDConfig,
            "lingbot_world_realtime_adapter",
            "LingBotWorldRealtimeAdapter",
        ),
        (SanaWMRealtimeConfig, "sana_wm_realtime_adapter", "SanaWMRealtimeAdapter"),
        (NomasPipelineConfig, "nomas_realtime_adapter", "NomasRealtimeAdapter"),
        (ViduS3PipelineConfig, "vidu_s3_realtime_adapter", "ViduS3RealtimeAdapter"),
    ):
        _REALTIME_ADAPTER_REGISTRY[config] = partial(_load_builtin, module, name)
    _BUILTIN_ADAPTERS_REGISTERED = True


def _adapter_factory(
    server_args: ServerArgs,
) -> Callable[[], BaseRealtimeModelAdapter] | None:
    _register_builtin_realtime_model_adapters()
    config = server_args.pipeline_config
    if not getattr(config, "supports_realtime_variant", True):
        return None
    return next(
        (
            _REALTIME_ADAPTER_REGISTRY[cls]
            for cls in type(config).__mro__
            if cls in _REALTIME_ADAPTER_REGISTRY
        ),
        None,
    )


def get_realtime_model_adapter(server_args: ServerArgs) -> BaseRealtimeModelAdapter:
    factory = _adapter_factory(server_args)
    if factory is None:
        raise ValueError(
            "Realtime video is not supported for pipeline config "
            f"{type(server_args.pipeline_config).__name__}; no realtime adapter is registered for this variant."
        )
    return factory()


def has_realtime_model_adapter(server_args: ServerArgs) -> bool:
    """Whether the resolved pipeline variant supports realtime video."""
    return _adapter_factory(server_args) is not None
