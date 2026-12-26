# SPDX-License-Identifier: Apache-2.0
"""Quality-gated fusion site for Kandinsky 6 SR DiT cross-block & QK-RoPE kernels."""

from __future__ import annotations

import torch
from torch import nn

from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion


def _reject_kandinsky6_sr(module: nn.Module) -> str | None:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return "requires NVIDIA CUDA"
    blocks = getattr(module, "visual_transformer_blocks", None)
    if blocks is None or len(blocks) == 0:
        return "missing visual_transformer_blocks"
    out_layer = getattr(module, "out_layer", None)
    if out_layer is None or getattr(out_layer, "norm", None) is None:
        return "missing out_layer.norm"
    return None


KANDINSKY6_SR_FUSED_OPS = QualityGatedFusion(
    name="kandinsky6_sr_fused_ops",
    marker_attr="_sgl_kandinsky6_sr_fused_site",
    enabled_attr="_sgl_kandinsky6_sr_fused_enabled",
    reject_reason=_reject_kandinsky6_sr,
)
