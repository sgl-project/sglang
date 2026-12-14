# SPDX-License-Identifier: Apache-2.0
"""Quality-gated fused elementwise/norm/QK-RoPE sites for Vidu S3 transformers.

All fused kernels behind ``VIDU_S3_FUSED_OPS`` preserve FP32 reduction statistics,
FP32 RoPE arithmetic, and the reference BF16 rounding boundaries, differing only in
reduction order / fusion boundaries (``lossless`` tier). Mounted at batch boundaries
for ``quality="lossless"`` and ``"high"`` requests; ``quality="exact"`` keeps the
unmodified eager reference chain bit-for-bit.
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


VIDU_S3_FUSED_OPS = QualityGatedFusion(
    name="Vidu S3 fused norm/modulate/QK-RoPE",
    marker_attr="_sgl_vidu_s3_fused_ops_site",
    enabled_attr="_sgl_vidu_s3_fused_ops_enabled",
    reject_reason=_static_reject_reason,
)
