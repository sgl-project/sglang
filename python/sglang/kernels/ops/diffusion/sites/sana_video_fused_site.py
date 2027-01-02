# SPDX-License-Identifier: Apache-2.0
"""Quality-gated fusion site for SANA-Video 3D DiT fused Triton & attention ops."""

from __future__ import annotations

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion


def _site_reject_reason(_site: nn.Module) -> str | None:
    if torch.version.cuda is None:
        return "CUDA is unavailable"
    return None


SANA_VIDEO_FUSED_OPS = QualityGatedFusion(
    name="SANA-Video fused DiT ops",
    marker_attr="_sgl_sana_video_fused_ops_site",
    enabled_attr="_sgl_sana_video_fused_ops_enabled",
    reject_reason=_site_reject_reason,
)

__all__ = ["SANA_VIDEO_FUSED_OPS"]
