# SPDX-License-Identifier: Apache-2.0
"""Lazy registration of standalone AMD operator factories."""

from __future__ import annotations

import logging
from importlib import import_module
from typing import TYPE_CHECKING, Callable

import msgspec

from sglang.kernels.arch import current_arch

if TYPE_CHECKING:
    from sgl_amd_mono.common.operators import Prepared

logger = logging.getLogger(__name__)

OPERATOR_API_VERSION = (1, 0)


class _Operator(msgspec.Struct, frozen=True):
    path: str
    devices: frozenset[str]
    api_version: tuple[int, int]


_REGISTRY: dict[str, _Operator] = {}


def register(
    *, name: str, path: str, devices: frozenset[str], api_version: tuple[int, int]
) -> None:
    """Register a model-qualified operation and its module:factory at plugin load."""
    module, _, factory = path.partition(":")
    if not module or not factory.isidentifier():
        raise ValueError(f"Expected module:factory for {name!r}, got {path!r}")
    if not (
        isinstance(api_version, tuple)
        and len(api_version) == 2
        and all(type(v) is int and v >= 0 for v in api_version)
    ):
        raise ValueError(
            f"Expected (major, minor) API version for {name!r}, got {api_version!r}"
        )
    op = _Operator(path, frozenset(devices), api_version)
    previous = _REGISTRY.setdefault(name, op)
    if previous != op:
        raise ValueError(f"AMD operator {name!r} already registered as {previous}")


def _resolve(name: str) -> Callable[..., Prepared | str] | str:
    op = _REGISTRY.get(name)
    if op is None:
        return "no plugin registered this operator"
    major, minor = OPERATOR_API_VERSION
    plugin_major, plugin_minor = op.api_version
    if plugin_major != major or plugin_minor < minor:
        return (
            f"requires operator API {major}.{minor} or later in major {major}, "
            f"got {plugin_major}.{plugin_minor}"
        )
    hip = current_arch().hip
    if hip is None:
        return "requires a HIP device"
    if hip.gcn_arch not in op.devices:
        return f"supports {sorted(op.devices)}, got {hip.gcn_arch}"

    module, _, factory = op.path.partition(":")
    try:
        prepare_op = getattr(import_module(module), factory)
    except (ImportError, OSError, AttributeError) as exc:
        return f"cannot load {op.path}: {exc}"
    if not callable(prepare_op):
        raise TypeError(f"{op.path} is not a factory")
    return prepare_op


def prepare(name: str, /, *args, **kwargs) -> Prepared | str:
    """Return a handle or a logged refusal. Only explicit refusals allow fallback."""
    factory = _resolve(name)
    # Factory failures may follow writes. Never turn them into import refusals.
    result = factory if isinstance(factory, str) else factory(*args, **kwargs)
    if isinstance(result, str):
        if not result.strip():
            raise ValueError(f"{name} declined without a reason")
        logger.warning("AMD operator %s declined: %s", name, result)
        return result
    if not (
        callable(result)
        and callable(getattr(result, "blocker", None))
        and callable(getattr(result, "warm_up", None))
    ):
        raise TypeError(f"{name} did not return a Prepared operator or a reason")
    logger.info_once("Prepared AMD operator %s", name)
    return result
