"""HiCache storage for immutable Engram tables."""

from __future__ import annotations

import json
import threading

from sglang.srt.mem_cache.engram.store import EngramOptions as EngramOptions
from sglang.srt.mem_cache.engram.store import EngramStore
from sglang.srt.runtime_context import get_memory, get_resources

# Backend assumed when --hi-engram-config omits "backend".
DEFAULT_BACKEND = "local"

_open_lock = threading.Lock()


def _parse_config(config: str | None) -> dict:
    """Parse --hi-engram-config as a JSON object."""
    try:
        options = {} if config is None else json.loads(config)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("--hi-engram-config must be a JSON object") from exc
    if not isinstance(options, dict):
        raise ValueError("--hi-engram-config must be a JSON object")
    return options


def _backend_class(backend: str) -> type[EngramStore]:
    if backend == "flashkv":
        from sglang.srt.mem_cache.storage.flashkv.flashkv_engram import (
            FlashKVEngramStore,
        )

        return FlashKVEngramStore
    if backend in ("local", "mooncake"):
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_engram import (
            MooncakeEngramStore,
        )

        return MooncakeEngramStore
    raise ValueError(f"Unknown Engram storage backend: {backend!r}")


def _select_backend(config: str | None) -> tuple[str, type[EngramStore], dict]:
    """Split a config into the backend name, its class and the backend's own options."""
    options = _parse_config(config)
    backend = options.pop("backend", DEFAULT_BACKEND)
    return backend, _backend_class(backend), options


def resolve_engram(cfg) -> EngramOptions | None:
    """Resolve --hi-engram-config, or None when hierarchical Engram is off.

    Validating here lets argument resolution reject an unusable config before a
    model or a storage connection exists.
    """
    if not cfg.enable_hi_engram:
        return None
    backend, backend_class, options = _select_backend(cfg.hi_engram_config)
    return backend_class.resolve_options(options, backend=backend)


def get_engram_store(*, layout: str) -> EngramStore:
    """Return this rank's store, opening it from --hi-engram-config on first use."""
    resources = get_resources()
    with _open_lock:
        store = resources.engram_store
        if store is None or store.closed:
            _, backend_class, options = _select_backend(get_memory().hi_engram_config)
            store = resources.engram_store = backend_class(options, layout=layout)
        elif store.layout != layout:
            raise ValueError(
                f"This rank's Engram store holds {store.layout!r} tables, "
                f"requested {layout!r}"
            )
        return store


def close_engram_store() -> None:
    """Close this rank's store. A store that fails to close stays for a retry."""
    resources = get_resources()
    with _open_lock:
        if resources.engram_store is not None:
            resources.engram_store.close()
            resources.engram_store = None
