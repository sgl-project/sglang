# SPDX-License-Identifier: Apache-2.0
"""Quality-gated fused DiT block ops for LingBot-World transformers.

All kernels behind ``LINGBOT_WORLD_FUSED_OPS`` preserve FP32 normalization,
per-frame modulation, camera conditioning, and rotary projections while
eliminating intermediate BF16 round-trips and redundant HBM passes
(``lossless`` tier). Mounted at batch boundaries for ``quality="lossless"``
and ``"high"`` requests; ``quality="exact"`` keeps the unmodified eager
reference chain bit-for-bit.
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


LINGBOT_WORLD_FUSED_OPS = QualityGatedFusion(
    name="LingBot-World fused QKV-RoPE/Cam-LN/cross-block AdaLN",
    marker_attr="_sgl_lingbot_world_fused_ops_site",
    enabled_attr="_sgl_lingbot_world_fused_ops_enabled",
    reject_reason=_static_reject_reason,
)
