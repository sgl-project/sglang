# SPDX-License-Identifier: Apache-2.0
"""Dependencies of the optional MiniMax TP4 GPU tests."""

from sglang.kernels.plugin_kernels.amd import operators
from sglang.srt.plugins import load_plugins


def has_minimax_tp4_ops() -> bool:
    # Older wheels register only whole-layer kernels. Once a wheel advertises
    # standalone operators, a broken installation should fail the test.
    load_plugins()
    return "minimax_m31.mxfp8_linear" in operators._REGISTRY
