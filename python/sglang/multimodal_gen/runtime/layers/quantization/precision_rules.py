# SPDX-License-Identifier: Apache-2.0
"""The ``--quantization-overrides`` rules. The launcher checks them, so this module
imports no layer."""

from __future__ import annotations

import msgspec


class PrecisionRule(msgspec.Struct, frozen=True):
    """One ``<pattern>=<format>`` routing rule."""

    pattern: str
    format: str


def parse_precision_rules(
    entries: list[str],
    *,
    supported_formats: frozenset[str],
) -> tuple[PrecisionRule, ...]:
    """Turn ``--quantization-overrides`` entries into ordered routing rules."""
    rules: list[PrecisionRule] = []
    for entry in entries:
        pattern, separator, format_name = (
            part.strip() for part in entry.partition("=")
        )
        if not separator or not pattern or not format_name:
            raise ValueError(
                f"--quantization-overrides entry {entry!r} must be written as "
                "<layer-pattern>=<format>"
            )
        format_name = format_name.lower()
        if format_name not in supported_formats:
            raise ValueError(
                f"--quantization-overrides names format {format_name!r}, which is "
                "not quantized after load; online formats are "
                f"{', '.join(sorted(supported_formats))}"
            )
        rules.append(PrecisionRule(pattern=pattern, format=format_name))
    return tuple(dict.fromkeys(rules))
