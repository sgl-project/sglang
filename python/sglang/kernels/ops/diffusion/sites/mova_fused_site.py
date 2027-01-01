# SPDX-License-Identifier: Apache-2.0
"""Quality-gated fused DiT & dual-tower bridge ops for MOVA.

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


MOVA_FUSED_OPS = QualityGatedFusion(
    name="MOVA fused DiT/bridge norm/residual/QK-RoPE",
    marker_attr="_sgl_mova_fused_ops_site",
    enabled_attr="_sgl_mova_fused_ops_enabled",
    reject_reason=_static_reject_reason,
)
