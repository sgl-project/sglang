# SPDX-License-Identifier: Apache-2.0
"""Request-level LoRA selection: the ``lora`` field of a generation request."""

import json
import math
from typing import Any

import msgspec

# LoRAPipeline targets an adapter can be applied to ("critic" is the DMD
# fake-score transformer).
LORA_TARGETS: tuple[str, ...] = ("all", "transformer", "transformer_2", "critic")

# Accepted spellings, following vLLM-Omni's request LoRA object.
_NAME_KEYS = ("name", "lora_name", "adapter")
_PATH_KEYS = ("path", "local_path", "lora_path", "lora_local_path")
_SCALE_KEYS = ("scale", "lora_scale", "strength", "lora_strength")
# vLLM-Omni's cache id; adapters here are keyed by name, so it is accepted and unused.
_IGNORED_KEYS = ("int_id", "lora_int_id")


class LoRAAdapterRequest(msgspec.Struct, frozen=True):
    """One adapter a request applies on top of the base DiT weights."""

    name: str
    # None selects an adapter the server already knows by ``name``.
    path: str | None = None
    scale: float = 1.0
    target: str = "all"


def _first_present(entry: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if entry.get(key) is not None:
            return entry[key]
    return None


def _parse_adapter(entry: Any) -> LoRAAdapterRequest:
    if isinstance(entry, LoRAAdapterRequest):
        return entry
    if not isinstance(entry, dict):
        raise ValueError(
            f"lora entries must be objects with name/path/scale, got {entry!r}"
        )
    known = {*_NAME_KEYS, *_PATH_KEYS, *_SCALE_KEYS, *_IGNORED_KEYS, "target"}
    unknown = sorted(set(entry) - known)
    if unknown:
        raise ValueError(f"Unknown lora field(s) {unknown}")

    name = _first_present(entry, _NAME_KEYS)
    path = _first_present(entry, _PATH_KEYS)
    if name is None and path is None:
        raise ValueError("lora entries need a name, a path, or both")
    for label, value in (("name", name), ("path", path)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"lora {label} must be a non-empty string, got {value!r}")

    scale = _first_present(entry, _SCALE_KEYS)
    if scale is None:
        scale = 1.0
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise ValueError(f"lora scale must be a number, got {scale!r}")
    if not math.isfinite(scale):
        raise ValueError(f"lora scale must be finite, got {scale!r}")

    target = entry.get("target", "all")
    if target not in LORA_TARGETS:
        raise ValueError(f"lora target must be one of {LORA_TARGETS}, got {target!r}")
    return LoRAAdapterRequest(
        name=name if name is not None else path,
        path=path,
        scale=float(scale),
        target=target,
    )


def normalize_request_lora(value: Any) -> tuple[LoRAAdapterRequest, ...] | None:
    """Canonical form of a request's ``lora`` field.

    Accepts one adapter object, a list of them, or the same as a JSON string
    (multipart forms, CLI). None means the request uses the server's LoRA
    state; an explicit adapter list replaces it for this request.
    """
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("lora must be a JSON object or array") from exc
    entries = value if isinstance(value, (list, tuple)) else [value]
    if not entries:
        raise ValueError("lora must name at least one adapter")
    adapters = tuple(_parse_adapter(entry) for entry in entries)
    names = [adapter.name for adapter in adapters]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"lora lists adapter(s) {duplicates} more than once")
    return adapters


def parse_lora_paths(specs: list[str] | None) -> dict[str, str]:
    """``--lora-paths`` entries (``NAME=PATH`` or ``PATH``) as a name->path map."""
    registry: dict[str, str] = {}
    for spec in specs or ():
        name, sep, path = spec.partition("=")
        if not sep:
            name, path = spec, spec
        name, path = name.strip(), path.strip()
        if not name or not path:
            raise ValueError(f"--lora-paths entries must be NAME=PATH, got {spec!r}")
        if name in registry and registry[name] != path:
            raise ValueError(f"--lora-paths registers {name!r} twice")
        registry[name] = path
    return registry
