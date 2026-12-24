# SPDX-License-Identifier: Apache-2.0
"""Standalone AMD operators registered by general plugin entry points."""

from __future__ import annotations

import importlib
from functools import cache
from typing import Any, Optional

import msgspec

from sglang.kernels.arch import current_arch

OP_API_VERSION = 1


class _Op(msgspec.Struct, frozen=True):
    path: str
    devices: frozenset[str]
    api_version: int


_REGISTRY: dict[str, _Op] = {}


def register_op(
    *,
    name: str,
    path: str,
    devices: frozenset[str],
    api_version: int,
) -> None:
    """Register a module or module:attribute without importing the implementation."""
    op = _Op(path, frozenset(devices), api_version)
    existing = _REGISTRY.setdefault(name, op)
    if existing != op:
        raise ValueError(f"AMD op {name!r} already registered as {existing}")


def op_registered(name: str) -> bool:
    """Check registration without initializing the device or importing kernels."""
    return name in _REGISTRY


def registered_ops() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


@cache
def _resolve(path: str) -> Any:
    module, _, attr = path.partition(":")
    target = importlib.import_module(module)
    return getattr(target, attr) if attr else target


def find_op(name: str, *, isa: Optional[str] = None) -> tuple[Optional[Any], str]:
    """Return the operator or a reason the caller should use its fallback."""
    op = _REGISTRY.get(name)
    if op is None:
        return None, f"AMD op {name!r} is not registered"
    if op.api_version != OP_API_VERSION:
        return None, (
            f"AMD op {name!r} uses API version {op.api_version}, "
            f"expected {OP_API_VERSION}"
        )
    if isa is None:
        arch = current_arch().hip
        if arch is None:
            return None, f"AMD op {name!r} requires a HIP device"
        isa = arch.gcn_arch
    if isa not in op.devices:
        return None, f"AMD op {name!r} supports {sorted(op.devices)}, got {isa!r}"
    try:
        return _resolve(op.path), ""
    except Exception as exc:
        # A plugin may lack a driver or fail while loading a compiled extension.
        return None, f"{op.path} failed to import: {type(exc).__name__}: {exc}"


def require_op(name: str, *, isa: Optional[str] = None) -> Any:
    """Resolve an operator required by an already selected backend."""
    op, reason = find_op(name, isa=isa)
    if op is None:
        raise ImportError(reason)
    return op
