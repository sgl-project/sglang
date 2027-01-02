# SPDX-License-Identifier: Apache-2.0
"""Quality-gated fused Triton norm/residual/QK-RoPE sites for Kandinsky6.

Mounted for high quality only. Fused rounding can accumulate across video frames.
"""

from __future__ import annotations

from importlib import import_module

from torch import nn

from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion


def _static_reject_reason(_site: nn.Module) -> str | None:
    try:
        import_module("triton")
    except ImportError:
        return "triton unavailable"
    return None


KANDINSKY6_FUSED_OPS = QualityGatedFusion(
    name="Kandinsky6 fused QK-norm+RoPE and residual+LayerNorm",
    marker_attr="_sgl_kandinsky6_fused_ops_site",
    enabled_attr="_sgl_kandinsky6_fused_ops_enabled",
    reject_reason=_static_reject_reason,
)
