# SPDX-License-Identifier: Apache-2.0
"""Quality-gated fused QKV/RMSNorm/RoPE and segmented ResNorm sites for Wan2.2-S2V.

All fused kernels behind ``WAN_S2V_FUSED_OPS`` preserve FP32 normalization
statistics and exact FP64 complex RoPE arithmetic, differing only in reduction
order / rounding boundaries (``lossless`` tier). Mounted at batch boundaries for
``quality="lossless"`` and ``"high"`` requests; ``quality="exact"`` keeps the
bit-exact reference numerics.
"""

from __future__ import annotations

from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion


def _static_reject_reason(_site: nn.Module) -> str | None:
    if current_arch().cuda is None:
        return "NVIDIA CUDA unavailable"
    return None


WAN_S2V_FUSED_OPS = QualityGatedFusion(
    name="Wan2.2-S2V fused QKV-RMSNorm-RoPE & segmented ResNorm",
    marker_attr="_sgl_wan_s2v_fused_ops_site",
    enabled_attr="_sgl_wan_s2v_fused_ops_enabled",
    reject_reason=_static_reject_reason,
)
