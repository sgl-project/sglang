"""Startup-only loading of operator-installed monitor factories."""

from __future__ import annotations

import re
from typing import Any

import msgspec

from sglang.srt.activation_monitors.base import (
    ActivationMonitor,
    MonitorIdentity,
    validate_monitor_specs,
)
from sglang.srt.model_executor.hook_manager import resolve_callable


class MonitorConfig(msgspec.Struct, forbid_unknown_fields=True):
    name: str
    factory: str
    config: dict[str, Any] = msgspec.field(default_factory=dict)


def load_monitors(config: list[dict[str, Any]]) -> tuple[ActivationMonitor, ...]:
    specs = msgspec.convert(config, type=list[MonitorConfig])
    names = [spec.name for spec in specs]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Activation monitor names must be nonempty and unique")
    monitors = []
    for spec in specs:
        factory = resolve_callable(spec.factory)
        monitor = factory(name=spec.name, config=spec.config)
        if monitor.name != spec.name:
            raise ValueError(
                "Monitor factory must preserve the configured instance name"
            )
        validate_monitor_specs(monitor.tap_ids, monitor.output_specs)
        identity = monitor.identity
        if (
            not isinstance(identity, MonitorIdentity)
            or not identity.implementation
            or not identity.implementation_version
            or any(
                not isinstance(digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                for digest in (identity.weights_digest, identity.config_digest)
            )
        ):
            raise ValueError(
                f"Monitor {spec.name!r} must declare a versioned SHA-256 identity"
            )
        monitors.append(monitor)
    return tuple(monitors)
