# SPDX-License-Identifier: Apache-2.0
"""Quality-gated fused Triton norm/residual/QK-RoPE sites for Kandinsky6.

All fused kernels behind ``KANDINSKY6_FUSED_OPS`` perform RMSNorm, LayerNorm,
interleaved RoPE, modulation, and gated residual updates in FP32 while keeping
BF16/FP16 inputs and outputs resident in HBM (eliminating ``x.float()`` copies
and separate residual/norm/RoPE launches). Mounted at batch boundaries for
``quality="lossless"`` and ``"high"`` requests; ``quality="exact"`` keeps the
unmodified eager reference path bit-for-bit.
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
