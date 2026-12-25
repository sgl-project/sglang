# SPDX-License-Identifier: Apache-2.0
"""Dependencies of the optional MiniMax TP4 GPU tests."""

from importlib import import_module


def has_minimax_tp4_ops() -> bool:
    # Earlier wheels contain only the whole-layer kernel. Keep failures in
    # a declared operator visible, including missing transitive dependencies.
    package = "sgl_amd_mono.minimax_m31.ops"
    try:
        return getattr(import_module(package), "API_VERSION", None) == 2
    except ModuleNotFoundError as exc:
        if exc.name == package or (exc.name and package.startswith(exc.name + ".")):
            return False
        raise
