# SPDX-License-Identifier: Apache-2.0
"""Dependencies of the optional MiniMax TP4 GPU tests."""

from importlib.util import find_spec


def has_minimax_tp4_ops() -> bool:
    # Earlier wheels contain only the whole-layer kernel. Keep failures in
    # a declared operator visible, including missing transitive dependencies.
    package = "sgl_amd_mono.minimax_m31.ops.routes"
    try:
        return find_spec(package) is not None
    except ModuleNotFoundError as exc:
        if exc.name and package.startswith(exc.name + "."):
            return False
        raise
