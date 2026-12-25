# SPDX-License-Identifier: Apache-2.0
"""Quality-gated fusion marker for ABot-World-Iris DiT fused Triton ops."""

from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion

IRIS_FUSED_OPS = QualityGatedFusion(
    name="Iris fused DiT ops",
    marker_attr="_sgl_iris_fused_ops_site",
    enabled_attr="_sgl_iris_fused_ops_enabled",
)

__all__ = ["IRIS_FUSED_OPS"]
