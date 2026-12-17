"""HiCache storage for immutable Engram tables."""

from __future__ import annotations

import json
import threading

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
    if backend == "remote":
        raise NotImplementedError("Remote HiCache Engram storage is not supported yet")
    if backend == "local":
        from sglang.srt.mem_cache.storage.mooncake_engram import (
            MooncakeEngramStore,
        )

        return MooncakeEngramStore
    raise ValueError(f"Unknown Engram storage backend: {backend!r}")


def get_engram_store(*, layout: str) -> EngramStore:
    """Return this rank's store, opening it from --hi-engram-config on first use."""
    resources = get_resources()
    with _open_lock:
        store = resources.engram_store
        if store is None or store.closed:
            options = _parse_config(get_memory().hi_engram_config)
            backend_class = _backend_class(options.pop("backend", DEFAULT_BACKEND))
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
