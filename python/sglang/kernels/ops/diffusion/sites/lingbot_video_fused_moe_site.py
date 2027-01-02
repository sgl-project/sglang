# SPDX-License-Identifier: Apache-2.0
"""Quality-gated fused MoE/router/shared-MLP fast path for LingBot-Video MoE.

All kernels behind ``LINGBOT_VIDEO_FUSED_MOE`` preserve reference operand and
accumulator precision (``lossless`` tier):

* Blackwell SM100/SM103 FlashInfer Prims-TS BF16 routed MoE with invertible
  in-place ``BlockMajorK`` weight packing (``+0 MB`` persistent VRAM; bit-exact
  unshuffle on fallback or ``quality="exact"``).
* 3-split Ozaki BF16-Tensor-Core router GEMM (full 24-bit IEEE FP32 weight
  reconstruction with FP32 accumulation) + fused sigmoid / group-limited top-k
  / normalization / packed ``int32`` routing output.
* Fused 2-arg ``SiLU(gate) * up`` and cuBLAS ``addmm`` epilogue adding the
  shared-expert down projection directly into the routed MoE output.

Mounted at batch boundaries for ``quality="lossless"`` and ``"high"`` requests;
``quality="exact"`` stays on the unmodified reference path bit-for-bit.
"""

from __future__ import annotations

from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion


def _static_reject_reason(_site: nn.Module) -> str | None:
    if current_arch().cuda is None:
        return "NVIDIA CUDA unavailable"
    return None


LINGBOT_VIDEO_FUSED_MOE = QualityGatedFusion(
    name="LingBot Video fused MoE and router",
    marker_attr="_sgl_lingbot_video_fused_moe_site",
    enabled_attr="_sgl_lingbot_video_fused_moe_enabled",
    reject_reason=_static_reject_reason,
)
