"""Worker-side construction of built-in and out-of-tree cache linkers."""

from __future__ import annotations

import importlib
import inspect
import logging
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from sglang.srt.mem_cache.unified_cache.linker_config import (
    UnifiedCacheLinkerConfig,
    parse_linker_load_options,
)
from sglang.srt.runtime_context import get_memory

if TYPE_CHECKING:
    import torch

    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinker,
    )
    from sglang.srt.server_args import ServerArgs


logger = logging.getLogger(__name__)


def get_startup_linker_config() -> dict[str, Any] | None:
    return deepcopy(get_memory().unified_cache_external_linker_config)


def create_unified_cache_linker(
    server_args: ServerArgs,
    params: CacheInitParams,
    *,
    backend: str,
    config: dict[str, Any] | None,
    components: set[ComponentType],
    forward_stream: torch.cuda.Stream | None = None,
) -> UnifiedCacheLinker:
    options, backend_config = parse_linker_load_options(config)
    load_mode = options.load_mode
    prefetch_policy = options.prefetch_policy
    prefetch_async_lookup = options.prefetch_async_lookup
    extra_config = backend_config
    if backend == "dynamic":
        config = UnifiedCacheLinkerConfig.from_dict(
            backend_config if config is not None else None
        )
        # Do not mask ImportError from the plugin's own dependencies.
        module = importlib.import_module(config.linker_module_path)
        linker_cls = getattr(module, config.linker, None)
        from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
            UnifiedCacheLinker,
        )

        if not inspect.isclass(linker_cls) or not issubclass(
            linker_cls, UnifiedCacheLinker
        ):
            raise ValueError(
                f"{config.linker_module_path}.{config.linker} must be a "
                "UnifiedCacheLinker subclass."
            )
        if inspect.isabstract(linker_cls):
            raise ValueError(
                f"{config.linker_module_path}.{config.linker} must implement "
                f"all UnifiedCacheLinker methods: {sorted(linker_cls.__abstractmethods__)}"
            )
        extra_config = config.linker_extra_config
    elif backend == "mooncake":
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
            MooncakeDirectLinker,
        )

        linker_cls = MooncakeDirectLinker
    elif backend == "mori":
        from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
            UMBPDirectLinker,
        )

        linker_cls = UMBPDirectLinker
    elif backend == "supernode":
        from sglang.srt.mem_cache.storage.supernode.linker import SupernodeLinker

        linker_cls = SupernodeLinker
    else:
        raise ValueError(f"Unknown unified cache external linker backend: {backend!r}")
    default_load_mode = (
        linker_cls.load_mode if isinstance(linker_cls, type) else "layer_wise"
    )
    default_async_lookup = (
        linker_cls.prefetch_async_lookup if isinstance(linker_cls, type) else False
    )
    effective_load_mode = load_mode if load_mode is not None else default_load_mode
    effective_async_lookup = (
        prefetch_async_lookup
        if prefetch_async_lookup is not None
        else default_async_lookup
    )
    if backend != "dynamic" and effective_load_mode == "prefetch":
        # Built-ins need these options while constructing their workers.
        extra_config["load_mode"] = effective_load_mode
        extra_config["prefetch_async_lookup"] = effective_async_lookup
    kwargs: dict[str, Any] = dict(
        components=components,
        extra_config=deepcopy(extra_config),
        forward_stream=forward_stream,
    )
    try:
        if "load_mode" in inspect.signature(linker_cls).parameters:
            kwargs["load_mode"] = effective_load_mode
    except (TypeError, ValueError):
        pass
    linker = linker_cls(server_args, params, **kwargs)
    if load_mode is not None or not isinstance(linker_cls, type):
        linker.load_mode = effective_load_mode
    linker.prefetch_policy = prefetch_policy
    if prefetch_async_lookup is not None or not isinstance(linker_cls, type):
        linker.prefetch_async_lookup = effective_async_lookup
    linker.prefetch_lookahead = options.prefetch_lookahead
    linker.write_policy = options.write_policy
    linker.write_through_threshold = options.write_through_threshold
    linker.write_back_headroom_ratio = options.write_back_headroom_ratio
    return linker
