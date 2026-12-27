"""Registry for pluggable RadixCache factories.

If `--radix-cache-backend` is unset (by default), the built-in selection
chain is used to pick a cache implementation.

To plug in a custom backend, register it under a string name via
`register_radix_cache_backend(name, factory)`, then select it with
`--radix-cache-backend <name>` (the flag accepts only registered names).
Pass `prepare_worker` when the backend needs worker resources in place
before graph initialization. The factory still builds the tree cache later.
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional

import msgspec

from sglang.srt.hardware_backend.mlx.runtime import use_mlx
from sglang.srt.layers.cp.base import is_cp_sharded_padded
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_serving,
)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


@dataclass
class TreeCacheBuildContext:
    """Radix Cache construction arguments."""

    server_args: ServerArgs
    params: CacheInitParams
    is_hybrid_swa: bool
    is_hybrid_ssm: bool
    enable_hierarchical_cache: bool
    disable_radix_cache: bool
    tp_worker: Any
    model_config: ModelConfig
    tp_size: int
    tp_rank: int
    tp_group: Any
    full_tokens_per_layer: Optional[int] = None
    is_dsa: bool = False


RadixCacheFactory = Callable[[TreeCacheBuildContext], BasePrefixCache]


class _RadixCacheBackend(msgspec.Struct, frozen=True):
    factory: RadixCacheFactory
    prepare_worker: Callable[[TpModelWorker, bool], None] | None


_RADIX_CACHE_REGISTRY: dict[str, _RadixCacheBackend] = {}


def register_radix_cache_backend(
    name: str,
    factory: RadixCacheFactory,
    *,
    prepare_worker: Callable[[TpModelWorker, bool], None] | None = None,
) -> None:
    """Register a factory and an optional worker preparation callback.

    Registration works before runtime configuration is published. For the
    selected backend, `prepare_worker(worker, capture_decode_cuda_graph)` runs
    once at the start of each `TpModelWorker.init_cuda_graphs` call, including
    when the capture argument is False. An exception stops this call before
    any runner initializes graphs.

    The backend owns any resources it installs and must tolerate repeated
    preparation of the same worker. Direct runner recapture and
    `ensure_decode_cuda_graphs` do not invoke this callback.

    Raises ValueError for a blank or duplicate name and TypeError for a
    non-string name, non-callable factory, or non-callable callback other
    than None.
    """
    if not isinstance(name, str):
        raise TypeError("radix cache backend name must be a string")
    if not name.strip():
        raise ValueError(
            f"register_radix_cache_backend: name must be non-empty, got {name!r}"
        )
    if name in _RADIX_CACHE_REGISTRY:
        raise ValueError(
            f"register_radix_cache_backend: {name!r} is already registered"
        )
    if not callable(factory):
        raise TypeError("radix cache backend factory must be callable")
    if prepare_worker is not None and not callable(prepare_worker):
        raise TypeError("prepare_worker must be callable or None")
    _RADIX_CACHE_REGISTRY[name] = _RadixCacheBackend(
        factory=factory, prepare_worker=prepare_worker
    )


def get_radix_cache_factory(name: str) -> Optional[RadixCacheFactory]:
    backend = _RADIX_CACHE_REGISTRY.get(name)
    return backend.factory if backend is not None else None


def registered_radix_cache_backends() -> list[str]:
    return list(_RADIX_CACHE_REGISTRY.keys())


def _resolve_radix_cache_backend(name: str) -> _RadixCacheBackend:
    backend = _RADIX_CACHE_REGISTRY.get(name)
    if backend is None:
        raise ValueError(
            f"--radix-cache-backend={name!r} is not registered. "
            f"Registered backends: {registered_radix_cache_backends()}. "
            "External backends must call register_radix_cache_backend(...) at import time."
        )
    return backend


def prepare_radix_cache_worker(
    worker: TpModelWorker, *, capture_decode_cuda_graph: bool
) -> None:
    """Dispatch preparation for the backend selected by the runtime."""
    name = get_memory().radix_cache_backend
    if not name:
        return
    backend = _resolve_radix_cache_backend(name)
    if backend.prepare_worker is not None:
        backend.prepare_worker(worker, capture_decode_cuda_graph)


def default_radix_cache_factory(ctx: TreeCacheBuildContext) -> BasePrefixCache:
    """Built-in Radix Cache selection chain."""
    params = ctx.params

    is_pure_swa = ctx.is_hybrid_swa and ctx.full_tokens_per_layer == 0
    # A disabled cache publishes nothing, so no storage backend applies.
    # Host-pool retraction goes to UnifiedRadixCache, which validates it (and
    # rejects pure-SWA).
    if ctx.disable_radix_cache:
        if (
            is_pure_swa
            and get_disagg().disaggregation_decode_retraction_backup != "host_pool"
        ):
            from sglang.srt.mem_cache.pure_swa_radix_cache import PureSWARadixCache

            return PureSWARadixCache(params=params)
        return create_unified_radix_cache(ctx)

    if get_memory().enable_lmcache:
        from sglang.srt.mem_cache.kv.plan import TREE_TOKEN
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
        from sglang.srt.mem_cache.storage.lmcache.lmcache_unified_radix_cache import (
            LMCacheUnifiedRadixCache,
        )

        allocator = params.token_to_kv_pool_allocator
        storage = kv_storage_of(
            params.req_to_token_pool,
            allocator,
            shape=_static_tree_shape(ctx, allocator),
        )
        # A pure-window model keeps no full-attention prefix in LMCache.
        params.tree_slots = tuple(
            slot
            for slot in storage.tree_slots()
            if not (is_pure_swa and slot.family == TREE_TOKEN)
        )
        return LMCacheUnifiedRadixCache(
            params,
            model_config=ctx.model_config,
            tp_size=ctx.tp_size,
            tp_rank=ctx.tp_rank,
            lmcache_config_file=get_memory().lmcache_config_file,
            forward_stream=ctx.tp_worker.model_runner.forward_stream,
        )

    if get_memory().enable_unified_cache_external_linker:
        return create_unified_radix_cache(ctx)

    if is_pure_swa:
        from sglang.srt.mem_cache.pure_swa_radix_cache import PureSWARadixCache

        return PureSWARadixCache(params=params)

    if get_memory().enable_flexkv:
        # Importing the package side-effect registers the explicit
        # ``--radix-cache-backend=flexkv`` factory; we then call the
        # factory directly so --enable-flexkv stands on its own.
        import os

        from sglang.srt.mem_cache.storage.flexkv import _flexkv_factory

        # Honor a CLI --flexkv-config-file by forwarding it via the env
        # var that FlexKV's config loader actually reads.
        if get_memory().flexkv_config_file and not os.environ.get("FLEXKV_CONFIG_PATH"):
            os.environ["FLEXKV_CONFIG_PATH"] = get_memory().flexkv_config_file
        return _flexkv_factory(ctx)

    return create_unified_radix_cache(ctx)


def keep_full_kv_only(params: CacheInitParams, tree_slots) -> list:
    from sglang.srt.mem_cache.kv.plan import TREE_STATE

    params.request_mamba_only = True
    return [slot for slot in tree_slots if slot.family != TREE_STATE]


def _static_tree_shape(ctx: TreeCacheBuildContext, allocator):
    """What static pools tell their prefix tree (a unified pool's plan says it
    itself): which slots the model has, its window layers' attention window,
    and the token interval a cached recurrent state is valid at."""
    from sglang.srt.mem_cache.static_kv_storage import StaticPoolShape
    from sglang.srt.runtime_context import mamba_cache_chunk_size

    return StaticPoolShape(
        has_window=ctx.is_hybrid_swa,
        has_state=ctx.is_hybrid_ssm,
        token_capacity=allocator.size,
        window=ctx.params.sliding_window_size,
        checkpoint_interval=mamba_cache_chunk_size() if ctx.is_hybrid_ssm else None,
    )


def create_unified_radix_cache(
    ctx: TreeCacheBuildContext,
    *,
    cache_class: type[UnifiedRadixCache] | None = None,
) -> BasePrefixCache:
    """Initialize a UnifiedRadixCache with proper components and optional HiCache."""
    server_args, params = ctx.server_args, ctx.params
    if get_disagg().disaggregation_decode_retraction_backup == "host_pool":
        if ctx.is_hybrid_ssm:
            raise ValueError("Host-pool retraction does not support Mamba models.")
        if ctx.is_hybrid_swa and ctx.full_tokens_per_layer == 0:
            raise ValueError("Host-pool retraction does not support pure-SWA models.")

    from sglang.srt.mem_cache.kv.plan import TREE_BLOCK, TREE_STATE, TreeSlot
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    allocator = params.token_to_kv_pool_allocator
    storage = kv_storage_of(
        params.req_to_token_pool,
        allocator,
        shape=_static_tree_shape(ctx, allocator),
    )
    tree_slots = list(storage.tree_slots())
    if ctx.is_hybrid_ssm and get_exec().mamba.decode_state_free_radix:
        tree_slots = keep_full_kv_only(params, tree_slots)

    # C128 pages are owned through the allocator's dedicated C128 sub-allocator,
    # so the component only applies to models carrying ratio-128 layers (V4).
    # V4.1 reuses the NPU req pool but has no C128 pool and runs on the generic
    # SWA allocator, whose hooks would fail on the missing c128_attn_allocator.
    has_c128_layers = 128 in (getattr(ctx.model_config, "compress_ratios", None) or ())
    if has_c128_layers and hasattr(params.req_to_token_pool, "req_to_c128_sidecar"):
        from sglang.srt.hardware_backend.npu.dsv4.c128_sidecar_component import (
            C128SidecarComponent,
        )

        tree_slots.append(TreeSlot(component="C128", family=TREE_BLOCK))
        params.component_registry_override = {
            **(params.component_registry_override or {}),
            TREE_BLOCK: C128SidecarComponent,
        }

    params.tree_slots = tuple(tree_slots)
    if use_mlx() and ctx.is_hybrid_ssm:
        from sglang.srt.hardware_backend.mlx.kv_cache.auxiliary_state import (
            MlxAuxiliaryStateComponent,
        )

        params.component_registry_override = {
            TREE_STATE: MlxAuxiliaryStateComponent,
        }
    cache = (cache_class or UnifiedRadixCache)(params)
    if (
        ctx.enable_hierarchical_cache
        or get_disagg().disaggregation_decode_retraction_backup == "host_pool"
    ):
        cache.init_hicache(server_args, params)
        ctx.tp_worker.register_hicache_layer_transfer_counter(
            cache.cache_controller.layer_done_counter
        )
    elif get_memory().enable_unified_cache_external_linker:
        from sglang.srt.mem_cache.hicache_storage import PoolName
        from sglang.srt.mem_cache.unified_cache.linker_attachment import (
            LinkerAttachment,
        )
        from sglang.srt.mem_cache.unified_cache.linker_factory import (
            create_unified_cache_linker,
            get_startup_linker_config,
        )

        kvcache = params.token_to_kv_pool_allocator.get_kvcache()

        def publish_linker(linker):
            counter = draft_counter = None
            if linker is not None:
                counter = linker.layer_done_counter
                if PoolName.MAMBA in linker.pools:
                    kvcache.layer_router.load_parts_layer_wise()
                if PoolName.DRAFT in linker.pools:
                    draft_counter = linker.draft_layer_counter()
            kvcache.register_layer_transfer_counter(counter)
            for draft_pool in params.sidecar_draft_device_pools:
                draft_pool.register_layer_transfer_counter(draft_counter)
            ctx.tp_worker.register_hicache_layer_transfer_counter(counter)

        cache.linker_attachment = LinkerAttachment(
            cache,
            build_linker=functools.partial(
                create_unified_cache_linker,
                server_args,
                params,
                backend=get_memory().unified_cache_external_linker_backend,
                config=get_startup_linker_config(),
                components=set(cache.components),
                forward_stream=ctx.tp_worker.model_runner.forward_stream,
            ),
            publish_linker=publish_linker,
        )
        cache.linker_attachment.launch()
    return cache


def create_tree_cache(ctx: TreeCacheBuildContext) -> BasePrefixCache:
    """Route to the matching factory to construct Radix Cache."""
    name = get_memory().radix_cache_backend
    if name:
        cache = _resolve_radix_cache_backend(name).factory(ctx)
        source = f"registered({name!r})"
    else:
        cache = default_radix_cache_factory(ctx)
        source = "default"

    if (
        get_memory().enable_hierarchical_cache
        and get_memory().hicache_host_memory_mode == "buffer_only"
    ):
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        if not isinstance(cache, UnifiedRadixCache):
            raise ValueError(
                "--hicache-host-memory-mode buffer_only is only implemented for "
                f"the unified radix tree; this model selected {type(cache).__name__}."
            )

    if get_memory().enable_session_radix_cache and not getattr(
        cache, "enable_session_radix_cache", False
    ):
        raise ValueError(
            "--enable-session-radix-cache requires UnifiedRadixCache, but "
            f"tree_cache is {type(cache).__name__}. Drop the flag or the "
            "option that selected another tree cache for this model."
        )

    if get_memory().radix_eviction_policy == "tlru":
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        # T-LRU's per-node tail bookkeeping only exists on the unified tree;
        # any other cache would silently fall back to LRU ordering.
        if not isinstance(cache, UnifiedRadixCache):
            raise ValueError(
                "--radix-eviction-policy tlru requires UnifiedRadixCache, but "
                f"tree_cache is {type(cache).__name__}. Drop the flag or the "
                "option that selected another tree cache for this model."
            )

    # Radix trees and streaming-session tails align and free pages, not CP groups.
    if is_cp_sharded_padded() and (
        not cache.disable or get_serving().enable_streaming_session
    ):
        raise ValueError(
            "A sharded --cp-kv-layout does not support radix caching or streaming "
            "sessions; set --disable-radix-cache and drop --enable-streaming-session."
        )

    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    if get_serving().enable_streaming_session and not isinstance(
        cache, UnifiedRadixCache
    ):
        raise NotImplementedError(
            f"--enable-streaming-session is not verified with {type(cache).__name__}; "
            "streaming sessions run on UnifiedRadixCache. Please open an issue or "
            "a PR at https://github.com/sgl-project/sglang if you need this."
        )

    if ctx.is_hybrid_ssm and not cache.supports_mamba():
        raise NotImplementedError(
            f"Models with mamba state are not verified with {type(cache).__name__}; "
            "mamba state lives in UnifiedRadixCache. Please open an issue or a PR "
            "at https://github.com/sgl-project/sglang if you need this."
        )

    hicache_attached = cache.cache_controller is not None
    logger.info(
        "Tree cache initialized: source=%s impl=%s hybrid_swa=%s hybrid_ssm=%s "
        "hicache_attached=%s",
        source,
        type(cache).__name__,
        ctx.is_hybrid_swa,
        ctx.is_hybrid_ssm,
        hicache_attached,
    )
    return cache
