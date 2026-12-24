"""Configuration shared by cache sizing, allocation, and linker construction.

Keep validation free of backend and device imports: argument parsing also runs
in the frontend, while the plugin is imported only in the cache-owning worker.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any

import msgspec


class LinkerCommonOptions(msgspec.Struct, frozen=True):
    load_mode: str | None = None
    prefetch_policy: str = "timeout"
    prefetch_async_lookup: bool | None = None
    prefetch_lookahead: int = 0


def parse_linker_load_options(
    config: dict[str, Any] | None,
) -> tuple[LinkerCommonOptions, dict[str, Any]]:
    """Separate common load options from backend-specific configuration."""
    if config is not None and not isinstance(config, dict):
        raise ValueError(
            "--unified-cache-external-linker-config must be a JSON object."
        )
    backend_config = dict(config or {})
    load_mode = backend_config.pop("load_mode", None)
    prefetch_policy = backend_config.pop("prefetch_policy", "timeout")
    prefetch_async_lookup = backend_config.pop("prefetch_async_lookup", None)
    prefetch_lookahead = backend_config.pop("prefetch_lookahead", 0)
    if load_mode is not None and load_mode not in ("layer_wise", "prefetch"):
        raise ValueError(f"Invalid linker load_mode: {load_mode!r}.")
    if prefetch_policy not in ("best_effort", "wait_complete", "timeout"):
        raise ValueError(f"Invalid linker prefetch_policy: {prefetch_policy!r}.")
    if prefetch_async_lookup is not None and not isinstance(
        prefetch_async_lookup, bool
    ):
        raise ValueError("Linker prefetch_async_lookup must be a boolean.")
    if (
        isinstance(prefetch_lookahead, bool)
        or not isinstance(prefetch_lookahead, int)
        or not -1 <= prefetch_lookahead <= sys.maxsize
    ):
        raise ValueError(
            f"Invalid linker prefetch_lookahead: {prefetch_lookahead!r}; "
            f"expected an integer in [-1, {sys.maxsize}]."
        )
    options = LinkerCommonOptions(
        load_mode=load_mode,
        prefetch_policy=prefetch_policy,
        prefetch_async_lookup=prefetch_async_lookup,
        prefetch_lookahead=prefetch_lookahead,
    )
    return options, backend_config


@dataclass(frozen=True)
class UnifiedCacheLinkerConfig:
    linker: str
    linker_module_path: str
    linker_extra_config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> UnifiedCacheLinkerConfig:
        flag = "--unified-cache-external-linker-config"
        if not isinstance(value, dict):
            raise ValueError(f"{flag} must be a JSON object.")
        unknown = value.keys() - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f"{flag}: unknown fields: {sorted(unknown)}")
        for name in ("linker", "linker_module_path"):
            entry = value.get(name)
            if not isinstance(entry, str) or not entry.strip():
                raise ValueError(f"{flag}: {name} must be a non-empty string.")
        extra = value.get("linker_extra_config", {})
        if not isinstance(extra, dict):
            raise ValueError(f"{flag}: linker_extra_config must be a JSON object.")
        return cls(value["linker"], value["linker_module_path"], dict(extra))


def peer_transport_backend(config: dict[str, Any]) -> str:
    """Use the same transport name for KV allocation and peer construction."""
    spec = config.get("transport", "nvlink_ipc")
    backend = spec.get("backend", "nvlink_ipc") if isinstance(spec, dict) else spec
    if not isinstance(backend, str):
        raise ValueError("Peer transport backend must be a string")
    backend = backend.strip().lower()
    return {"ipc": "nvlink_ipc", "fabric": "nvlink_fabric"}.get(backend, backend)


def resolve_supernode_peer(config: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Resolve the legacy flat and nested peer configurations before allocating KV."""
    peer = config.get("peer")
    if peer is None:
        return ("default", dict(config)) if "peers" in config else None
    if not isinstance(peer, dict):
        raise ValueError("Supernode 'peer' config must be a JSON object")
    backend = peer.get("backend", "default")
    if peer.get("enabled") is False or backend in ("none", "disabled"):
        return None
    defaults = {
        k: config[k] for k in ("model_id", "domain", "transport") if k in config
    }
    return backend, {**defaults, **peer}


def parse_supernode_fallbacks(config: dict[str, Any]) -> list[dict[str, Any]]:
    has_mooncake = config.get("mooncake") is not None
    has_single = config.get("fallback_linker") is not None
    has_list = config.get("fallback_linkers") is not None
    if sum((has_mooncake, has_single, has_list)) > 1:
        raise ValueError(
            "Configure at most one of 'mooncake', 'fallback_linker', or 'fallback_linkers'"
        )
    if has_mooncake:
        mooncake_cfg = config["mooncake"]
        if not isinstance(mooncake_cfg, dict):
            raise ValueError("Supernode 'mooncake' config must be a JSON object")
        return [{"backend": "mooncake", "config": dict(mooncake_cfg)}]
    if has_single:
        spec = config["fallback_linker"]
        if not isinstance(spec, dict):
            raise ValueError("Supernode 'fallback_linker' must be a JSON object")
        return [spec]
    if has_list:
        specs = config["fallback_linkers"]
        if not isinstance(specs, list) or not all(isinstance(s, dict) for s in specs):
            raise ValueError(
                "Supernode 'fallback_linkers' must be a list of JSON objects"
            )
        return list(specs)
    return []


def _dynamic_requires_fabric(config: dict[str, Any]) -> bool:
    if not isinstance(config, dict):
        raise ValueError("Dynamic linker or peer config must be a JSON object")
    # Accept the original plugin option while callers migrate to use_fabric_backend.
    if config.get("use_fabric_backend", config.get("fixed_fabric_pool")) is True:
        return True
    return (
        isinstance(config.get("transport"), (str, dict))
        and peer_transport_backend(config) == "nvlink_fabric"
    )


def _linker_requires_fabric(backend: str, config: dict[str, Any]) -> bool:
    if not isinstance(config, dict):
        raise ValueError("Linker config must be a JSON object")
    if backend == "dynamic":
        return _dynamic_requires_fabric(config.get("linker_extra_config", config))
    if backend != "supernode":
        return False

    peer = resolve_supernode_peer(config)
    if peer is not None:
        peer_backend, options = peer
        if peer_backend == "dynamic":
            # A custom peer receives only its nested config.
            if _dynamic_requires_fabric(options.get("config", {})):
                return True
        elif peer_transport_backend(options) == "nvlink_fabric":
            return True

    return any(
        _linker_requires_fabric(spec.get("backend"), spec.get("config") or {})
        for spec in parse_supernode_fallbacks(config)
    )


def requires_fabric_backend(memory_config) -> bool:
    """Does any enabled linker need exportable CUDA FABRIC handles for local KV?"""
    if not memory_config.enable_unified_cache_external_linker:
        return False
    config = memory_config.unified_cache_external_linker_config
    return _linker_requires_fabric(
        memory_config.unified_cache_external_linker_backend, config or {}
    )
