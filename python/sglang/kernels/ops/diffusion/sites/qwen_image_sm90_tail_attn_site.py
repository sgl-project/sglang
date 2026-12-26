# SPDX-License-Identifier: Apache-2.0
"""Hopper SM90 single-segment zero-pack tail-masked FA3 path for Qwen-Image.

Under Breakable CUDA Graph (BCG) text bucketing, single-request Qwen-Image
pads text tokens on the right (``[valid_txt | pad_txt]``) and passes a
prefix-contiguous ``encoder_hidden_states_mask``. The reference path runs
separate QK-norm+RoPE, breaks the CUDA graph on every block (61 segments),
packs valid text+image tokens into an unpadded buffer, runs varlen FA3, and
scatters the output back.

Under ``quality="lossless"`` / ``"high"`` on NVIDIA Hopper (SM90) with FA3
(``ver=3``) and ``B=1, SP=1``, this site places ``[img | valid_txt | pad_txt]``
via a single ``qwen_qkv_epilogue`` launch so all valid tokens are contiguous
at ``[0 : S_img + valid_txt]``. Varlen FA3 then runs directly inside the
captured CUDA graph using a GPU-computed ``cu_seqlens = [0, S_img + valid_txt]``
(zero CPU sync, zero pack/scatter kernels, 61 segments -> 1 monolithic segment).

Because permuting ``[txt, img]`` -> ``[img, txt]`` changes softmax summation
order at the BF16 rounding level (~1 ULP, mathematically identical attention),
this optimization is gated under ``QualityGatedFusion`` (``"lossless"`` tier)
and remains unmounted and 100% bit-exact untouched under ``quality="exact"``.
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
