# SPDX-License-Identifier: Apache-2.0
"""Quality-gated CUDA & Ascend NPU fast-path wiring for ``AutoencoderKLLTX2Video``.

Installs a shared :class:`VaeFastPathGate` on eligible
``LTX2VideoResnetBlock3d``, ``LTX2VideoDecoder3d``, and ``LTX23VideoDecoder3d``
modules so ``quality="lossless"`` / ``"high"`` dispatch to the fused Triton
``ltx2_pixel_norm_adaln_silu`` kernel in ``sglang.kernels.ops.diffusion.norm``,
while ``quality="exact"`` runs the original eager path bit-for-bit.
"""

from __future__ import annotations

import importlib.util

import torch.nn as nn

from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_HAS_TRITON = importlib.util.find_spec("triton") is not None


def maybe_optimize_ltx2_vae(vae: nn.Module) -> nn.Module:
    """Install the quality-gated CUDA/NPU Triton AdaLN norm+SiLU fast path on LTX-2 VAE."""
    from sglang.multimodal_gen.runtime.models.vaes.ltx_2_vae import (
        AutoencoderKLLTX2Video,
        LTX2VideoDecoder3d,
        LTX2VideoResnetBlock3d,
        LTX23VideoDecoder3d,
        PerChannelRMSNorm,
    )

    if not isinstance(vae, AutoencoderKLLTX2Video):
        return vae
    if not _HAS_TRITON or not (current_platform.is_cuda() or current_platform.is_npu()):
        return vae
    if getattr(vae, "_sgl_ltx2_gate", None) is not None:
        return vae

    gate = getattr(vae, "_fast_path_gate", None) or VaeFastPathGate()
    n_res = 0
    n_dec = 0
    for module in vae.modules():
        if (
            type(module) is LTX2VideoResnetBlock3d
            and type(module.nonlinearity) is nn.SiLU
            and type(module.norm1) is PerChannelRMSNorm
            and module.norm1.channel_dim == 1
            and type(module.norm2) is PerChannelRMSNorm
            and module.norm2.channel_dim == 1
        ):
            module._sgl_gate = gate
            n_res += 1
        elif (
            type(module) in (LTX2VideoDecoder3d, LTX23VideoDecoder3d)
            and type(module.conv_act) is nn.SiLU
            and type(module.norm_out) is PerChannelRMSNorm
            and module.norm_out.channel_dim == 1
        ):
            module._sgl_gate = gate
            n_dec += 1

    if n_res == 0 and n_dec == 0:
        return vae

    vae._sgl_ltx2_gate = gate
    register_vae_fast_path_gate(vae, gate)
    logger.info(
        "LTX-2 VAE: installed quality-gated Triton AdaLN RMSNorm+SiLU fast path on "
        "%d ResNet blocks and %d decoders.",
        n_res,
        n_dec,
    )
    return vae


__all__ = ["maybe_optimize_ltx2_vae"]
