# SPDX-License-Identifier: Apache-2.0
"""Lazy plugin registration and lookup contract for standalone AMD op kernels.

Mirrors ``sglang.kernels.plugin_kernels.amd.spec`` (whole-layer monokernels) and
follows SGLang's external-kernel lookup convention (like FlashInfer): plugins
register lazy ``"module[:attribute]"`` targets through ``sglang.srt.plugins``,
and SGLang callers request ops via ``find_op(name)`` or ``require_op(name)``.
"""

from __future__ import annotations

import importlib
from typing import Any, Optional

import msgspec

OP_API_VERSION = 1


class OpRegistration(msgspec.Struct, frozen=True):
    name: str
    path: str
    devices: frozenset[str] = frozenset({"gfx950"})
    api_version: int = OP_API_VERSION


_OP_REGISTRY: dict[str, OpRegistration] = {}
_RESOLVED_CACHE: dict[tuple[str, Optional[str]], Any] = {}
_PLUGINS_LOADED = False


def _ensure_plugins_loaded() -> None:
    global _PLUGINS_LOADED
    if _PLUGINS_LOADED or _OP_REGISTRY:
        return
    _PLUGINS_LOADED = True
    try:
        from sglang.srt.plugins import load_plugins

        load_plugins()
    except Exception:
        pass


def _detect_device_isa() -> Optional[str]:
    try:
        from sglang.srt.kernel_plugins.amd.binding import device_isa

        return device_isa()
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
            return arch.split(":", 1)[0] or None
    except Exception:
        pass
    return None


def register_op(
    *,
    name: str,
    path: str,
    devices: frozenset[str] = frozenset({"gfx950"}),
    api_version: int = OP_API_VERSION,
) -> None:
    """Register a lazy ``module[:attribute]`` op path from a general plugin entry point."""
    reg = OpRegistration(
        name=name,
        path=path,
        devices=frozenset(devices),
        api_version=api_version,
    )
    existing = _OP_REGISTRY.get(name)
    if existing is not None and existing != reg:
        raise ValueError(
            f"AMD plugin op {name!r} is already registered to {existing.path!r} "
            f"(attempted to register {path!r})"
        )
    _OP_REGISTRY[name] = reg


def op_registered(name: str) -> bool:
    _ensure_plugins_loaded()
    return name in _OP_REGISTRY


def registered_ops() -> tuple[str, ...]:
    _ensure_plugins_loaded()
    return tuple(sorted(_OP_REGISTRY))


def find_op(name: str, *, isa: Optional[str] = None) -> tuple[Optional[Any], str]:
    """Return ``(op, "")`` when served, or ``(None, reason)`` when missing or declined."""
    _ensure_plugins_loaded()
    reg = _OP_REGISTRY.get(name)
    if reg is None:
        return None, (
            f"AMD plugin op {name!r} is not registered "
            f"({len(_OP_REGISTRY)} ops registered); install sgl-amd-mono"
        )
    if reg.api_version != OP_API_VERSION:
        return None, (
            f"AMD plugin op {name!r} ({reg.path}) uses op API version "
            f"{reg.api_version}; this SGLang requires version {OP_API_VERSION}"
        )
    active_isa = isa if isa is not None else _detect_device_isa()
    if active_isa is not None and active_isa not in reg.devices:
        return None, (
            f"AMD plugin op {name!r} supports {sorted(reg.devices)}, not {active_isa!r}"
        )

    cache_key = (name, active_isa)
    if cache_key in _RESOLVED_CACHE:
        return _RESOLVED_CACHE[cache_key], ""

    mod_name, _, attr = reg.path.partition(":")
    try:
        mod = importlib.import_module(mod_name)
        target = getattr(mod, attr) if attr else mod
    except Exception as exc:
        return None, (
            f"AMD plugin op {name!r} ({reg.path}) failed to import: "
            f"{type(exc).__name__}: {exc}"
        )

    _RESOLVED_CACHE[cache_key] = target
    return target, ""


def require_op(name: str, *, isa: Optional[str] = None) -> Any:
    """Resolve registered op ``name`` or raise ``ImportError`` with the decline reason."""
    op, why = find_op(name, isa=isa)
    if op is None:
        raise ImportError(why)
    return op
