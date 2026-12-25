# SPDX-License-Identifier: Apache-2.0
"""Quality-gated fusion marker for LongLive-2.0 causal Wan DiT Triton ops."""

from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion

LONGLIVE2_FUSED_OPS = QualityGatedFusion(
    name="LongLive-2.0 fused DiT ops",
    marker_attr="_sgl_longlive2_fused_ops_site",
    enabled_attr="_sgl_longlive2_fused_ops_enabled",
)

__all__ = ["LONGLIVE2_FUSED_OPS"]
