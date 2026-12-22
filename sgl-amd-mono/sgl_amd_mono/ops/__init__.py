# SPDX-License-Identifier: Apache-2.0
"""Model- and shape-scoped FlyDSL op kernels for AMD Instinct GPUs (gfx950).

Layout: ``sgl_amd_mono/ops/<family>/<model>/<dtype>/<shape>/`` plus shared helpers in
``sgl_amd_mono/ops/common/`` and ``sgl_amd_mono/ops/gemm/common/``.

One-way dependency invariant: nothing under ``sgl_amd_mono/ops/`` imports from
``sglang`` or ``aiter`` (tensors in, tensors out). SGLang discovers and calls these
ops through ``sglang.kernels.plugin_kernels.amd.ops``, registered by
``sgl_amd_mono:register_specs``.
"""

from __future__ import annotations

from sgl_amd_mono.ops.routes import OPS, SUPPORTED_ISAS, available, resolve, route_shape

__all__ = [
    "OPS",
    "SUPPORTED_ISAS",
    "available",
    "resolve",
    "route_shape",
]
