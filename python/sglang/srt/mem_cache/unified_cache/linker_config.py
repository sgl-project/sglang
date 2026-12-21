"""Serializable configuration for the dynamic linker backend.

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
