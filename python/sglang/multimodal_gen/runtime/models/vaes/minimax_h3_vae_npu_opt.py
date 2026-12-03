# SPDX-License-Identifier: Apache-2.0
"""Quality-gated Ascend NPU 2D encode fast path for MiniMaxH3ImageVAE.

MiniMaxH3ImageVAE reuses the video VAE's 3D CNN encoder, so static images
(``D == 1``) otherwise hit Ascend's slower 5D ``Conv3d`` / ``F.pad`` ops. Under
``quality="lossless"`` / ``"high"`` this rewrites them to equivalent 4D ops
(~4.8x faster cold 2K visual encode with tile batching); ``quality="exact"``
runs the original 3D modules bit-for-bit.
"""

from __future__ import annotations

from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.conv import (
    BaseConv3d,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.vae_cnn import (
    Downsample3D,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def _base_conv3d_nopad_2d_forward(
    self: BaseConv3d, x: torch.Tensor, *, pre_padded: bool = False
) -> torch.Tensor:
    # For D == 1, a no-pad 1xkHxkW Conv3d (e.g. nin_shortcut, Downsample3D.conv)
    # is identical to 4D F.conv2d (~1.9x-3.0x faster than 5D Conv3d on A3).
    if (
        self._sgl_gate.enabled
        and not pre_padded
        and not torch.is_grad_enabled()
        and x.ndim == 5
        and x.shape[2] == 1
    ):
        return F.conv2d(
            x.squeeze(2),
            self.weight.squeeze(2),
            self.bias,
            stride=self.stride[1:],
            padding=0,
            dilation=self.dilation[1:],
            groups=self.groups,
        ).unsqueeze(2)
    return type(self).forward(self, x, pre_padded=pre_padded)


def _base_conv3d_causal_2d_forward(
    self: BaseConv3d, x: torch.Tensor, *, pre_padded: bool = False
) -> torch.Tensor:
    # On a single frame (D == 1), causal zero padding turns [x] into [0, ..., 0, x],
    # so only weight[:, :, -1] contributes. Running 4D F.conv2d on that slice skips
    # the zero-frame pad, drops 2/3 of the MACs for kT == 3, and avoids 5D Conv3d
    # (~3.8x faster per 3x3x3 conv on A3; ~4.8x cold 2K visual encode with batching).
    if (
        self._sgl_gate.enabled
        and not pre_padded
        and not torch.is_grad_enabled()
        and x.ndim == 5
        and x.shape[2] == 1
    ):
        x2 = x.squeeze(2)
        spatial_pad = self._sgl_spatial_pad
        if spatial_pad is not None:
            x2 = F.pad(x2, spatial_pad, mode=self.pad_mode)
        return F.conv2d(
            x2,
            self.weight[:, :, -1, :, :],
            self.bias,
            stride=self.stride[1:],
            padding=self._sgl_conv2d_padding,
            dilation=self.dilation[1:],
            groups=self.groups,
        ).unsqueeze(2)
    return type(self).forward(self, x, pre_padded=pre_padded)


def _downsample3d_2d_pad_forward(self: Downsample3D, x: torch.Tensor) -> torch.Tensor:
    # Pad on the squeezed 4D frame to avoid 5D spatial F.pad; self.conv then runs
    # via _base_conv3d_nopad_2d_forward (~1.9x faster for 1x3x3 stride-2 on A3).
    if (
        self._sgl_gate.enabled
        and not torch.is_grad_enabled()
        and x.ndim == 5
        and x.shape[2] == 1
    ):
        x = F.pad(x.squeeze(2), (0, 1, 0, 1), mode=self.pad_mode).unsqueeze(2)
        return self.conv(x)
    return type(self).forward(self, x)


def _quant_conv_2d_forward(self: nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
    # Equivalent 1x1 F.conv2d on D == 1 (~1.6x-4.0x faster than 5D Conv3d on A3).
    if (
        self._sgl_gate.enabled
        and not torch.is_grad_enabled()
        and x.ndim == 5
        and x.shape[2] == 1
    ):
        return F.conv2d(
            x.squeeze(2),
            self.weight.squeeze(2),
            self.bias,
            groups=self.groups,
        ).unsqueeze(2)
    return type(self).forward(self, x)


def _install_conv2d_fast_path(module: nn.Module, gate: VaeFastPathGate) -> bool:
    # Temporal dilation > 1 breaks the D_padded == kT equivalence on D == 1.
    if type(module) is not BaseConv3d or module.dilation[0] != 1:
        return False
    # No-pad 1xkHxkW convs (e.g. nin_shortcut): weight squeezes cleanly to 4D.
    if sum(module.padding) == 0 and module.kernel_size[0] == 1:
        module._sgl_gate = gate
        module.forward = MethodType(_base_conv3d_nopad_2d_forward, module)
        return True
    # Causal zero temporal padding leaves only weight[:, :, -1] active;
    # non-constant modes (e.g. replicate) expand x across kT and stay on 3D.
    if sum(module.padding) != 0 and module.causal and module.pad_mode_t == "constant":
        module._sgl_gate = gate
        # Zero padding can be fused into F.conv2d; reflect/replicate need 4D F.pad.
        if module.pad_mode == "constant":
            module._sgl_spatial_pad = None
            module._sgl_conv2d_padding = module.padding[1:]
        else:
            module._sgl_spatial_pad = (
                (
                    module.padding[2],
                    module.padding[2],
                    module.padding[1],
                    module.padding[1],
                )
                if (module.padding[1] or module.padding[2])
                else None
            )
            module._sgl_conv2d_padding = 0
        module.forward = MethodType(_base_conv3d_causal_2d_forward, module)
        return True
    return False


def _install_quant_conv_fast_path(
    quant_conv: nn.Module | None, gate: VaeFastPathGate
) -> bool:
    if (
        type(quant_conv) is nn.Conv3d
        and quant_conv.kernel_size == (1, 1, 1)
        and quant_conv.stride == (1, 1, 1)
        and quant_conv.padding == (0, 0, 0)
        and quant_conv.dilation == (1, 1, 1)
    ):
        quant_conv._sgl_gate = gate
        quant_conv.forward = MethodType(_quant_conv_2d_forward, quant_conv)
        return True
    return False


def maybe_optimize_minimax_h3_vae_npu(vae: nn.Module) -> nn.Module:
    """Install the quality-gated 2D encoder fast path on MiniMaxH3ImageVAE."""
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3ImageVAE

    if not isinstance(vae, MiniMaxH3ImageVAE):
        return vae

    gate = vae._sgl_gate
    if gate is None:
        gate = VaeFastPathGate()
        vae._sgl_gate = gate
    register_vae_fast_path_gate(vae, gate)

    conv_count = 0
    downsample_count = 0
    encoder = getattr(vae, "encoder", None)
    if isinstance(encoder, nn.Module):
        for module in encoder.modules():
            if _install_conv2d_fast_path(module, gate):
                conv_count += 1
            elif type(module) is Downsample3D and module.space_stride == 2:
                module._sgl_gate = gate
                module.forward = MethodType(_downsample3d_2d_pad_forward, module)
                downsample_count += 1

    quant_installed = _install_quant_conv_fast_path(
        getattr(vae, "quant_conv", None), gate
    )

    logger.info(
        "MiniMax-H3-Image VAE (NPU): installed quality-gated 2D encode fast "
        "path (%d BaseConv3d, %d Downsample3D, quant_conv=%s).",
        conv_count,
        downsample_count,
        quant_installed,
    )
    return vae
