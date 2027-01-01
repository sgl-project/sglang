# SPDX-License-Identifier: Apache-2.0
"""Keep padded Qwen-Image text and image attention in one Hopper graph.

FA3 sees two sequences, the padding and then the valid text followed by the
image. Only the short text block moves. Keeping valid keys in reference order
avoids changing the softmax reduction across denoising steps.
"""

from __future__ import annotations

import torch.nn as nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.common.platform import platform_key
from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion


def _site_reject_reason(site: nn.Module) -> str | None:
    if platform_key() != "cuda" or not current_arch().is_sm(9, 0):
        return "requires NVIDIA Hopper SM90 CUDA"
    return None


class _QwenImageSm90TailAttnFusion(QualityGatedFusion):
    def mark(self, module: nn.Module, metadata=True) -> None:
        if platform_key() in ("npu", "musa"):
            return
        super().mark(module, metadata)


QWEN_IMAGE_SM90_TAIL_ATTN = _QwenImageSm90TailAttnFusion(
    name="qwen image sm90 tail attn",
    marker_attr="_sgl_qwen_image_sm90_tail_attn_site",
    enabled_attr="_sgl_qwen_image_sm90_tail_attn_enabled",
    reject_reason=_site_reject_reason,
)

__all__ = ["QWEN_IMAGE_SM90_TAIL_ATTN"]
