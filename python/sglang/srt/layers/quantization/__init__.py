# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec
from typing import Any

from sglang.srt.layers.quantization.base_config import QuantizationConfig


def __getattr__(name: str) -> Any:
    # Importing one method must not import the kernels of all others, so the
    # registry loads when one of its names is first used.
    if name.startswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if find_spec(f"{__name__}.{name}") is not None:
        return import_module(f"{__name__}.{name}")
    from sglang.srt.layers.quantization import registry

    value = getattr(registry, name)
    globals()[name] = value
    return value
