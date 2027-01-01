# SPDX-License-Identifier: Apache-2.0
"""Quality-gated fusion site for SANA Hopper SM90 fused DiT kernels.

Covers Triton packed-QKV linear attention, SM90 FA3 cross-attention, and
zero-copy CNHW GLUMBConv. Strictly gated on NVIDIA Hopper SM90 (cap == (9, 0))
and mounted at the ``lossless`` tier so ``quality="exact"`` stays bit-exact.
"""

from __future__ import annotations

import torch.nn as nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion

_SM90 = (9, 0)


def is_sana_sm90_supported() -> bool:
    return current_arch().is_sm(*_SM90)


def _site_reject_reason(_site: nn.Module) -> str | None:
    if not is_sana_sm90_supported():
        return "requires NVIDIA Hopper SM90"
    return None


SANA_FUSED_DIT = QualityGatedFusion(
    name="SANA SM90 fused linear attention, cross attention FA3, and GLUMBConv",
    marker_attr="_sgl_sana_fused_dit_site",
    enabled_attr="_sgl_sana_fused_dit_enabled",
    reject_reason=_site_reject_reason,
)

__all__ = ["SANA_FUSED_DIT", "is_sana_sm90_supported"]
