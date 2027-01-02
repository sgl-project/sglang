# SPDX-License-Identifier: Apache-2.0
"""Quality-gated Ascend NPU fast-path wiring for ``AutoencoderKLQwenImage21``.

Under ``quality="lossless"`` (the default) or ``"high"``, installs fused
Triton NCHW ``RMS_norm -> SiLU`` (from ``sglang.kernels.ops.diffusion.norm``),
symmetric-pad-folded 2D convolutions, and zero-cast 6D-expand nearest-2x
upsampling on both the decoder and encoder. Under ``quality="exact"``, every
wrapper falls back to the original module path bit-for-bit.

Parameter names are preserved (``...norm1.gamma``, ``...conv1.weight``), so
checkpoint loading and weight transfer are unaffected.
"""

from __future__ import annotations

import importlib.util

import torch
import torch.nn.functional as F
from torch import nn

from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_HAS_TRITON = importlib.util.find_spec("triton") is not None

if _HAS_TRITON and current_platform.is_npu():
    from sglang.kernels.ops.diffusion import (
        can_use_qwen21_rmsnorm_silu_npu,
        qwen21_rmsnorm_silu_npu,
    )
else:
    can_use_qwen21_rmsnorm_silu_npu = None
    qwen21_rmsnorm_silu_npu = None


def _is_plain_channel_rmsnorm(norm: nn.Module, rms_norm_cls: type) -> bool:
    return (
        type(norm) is rms_norm_cls
        and norm.channel_first
        and isinstance(norm.bias, float)
        and norm.bias == 0.0
    )


def _has_symmetric_spatial_pad(conv: nn.Module) -> bool:
    left, right, top, bottom = conv._padding
    return left == right and top == bottom


def _is_nearest_2x_upsample(up: nn.Module) -> bool:
    return (
        up.size is None
        and up.mode in ("nearest", "nearest-exact")
        and (
            up.scale_factor == 2.0
            or (
                isinstance(up.scale_factor, (tuple, list))
                and tuple(up.scale_factor) == (2.0, 2.0)
            )
        )
    )


class NpuFusedChannelRMSNormSiLU(nn.Module):
    """Quality-gated fused Triton ``SiLU(RMS_norm(x))`` for Ascend NPU."""

    def __init__(self, norm: nn.Module, gate: VaeFastPathGate) -> None:
        super().__init__()
        object.__setattr__(self, "_norm", norm)
        self.gamma = norm.gamma
        self.scale = float(norm.scale)
        self._sgl_gate = gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._sgl_gate.enabled
            and qwen21_rmsnorm_silu_npu is not None
            and can_use_qwen21_rmsnorm_silu_npu(x, self.gamma)
        ):
            return qwen21_rmsnorm_silu_npu(x, self.gamma, self.scale)
        return F.silu(self._norm(x))


class NpuFoldedPadConv2d(nn.Module):
    """Fold symmetric spatial ``F.pad`` into ``F.conv2d`` on Ascend NPU."""

    def __init__(self, conv: nn.Module, gate: VaeFastPathGate) -> None:
        super().__init__()
        object.__setattr__(self, "_conv", conv)
        self.weight = conv.weight
        self.bias = conv.bias
        self._sgl_gate = gate
        left, _right, top, _bottom = conv._padding
        self._padding = (top, left)

    def forward(self, x: torch.Tensor, cache_x=None) -> torch.Tensor:
        conv = self._conv
        if (
            self._sgl_gate.enabled
            and cache_x is None
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and x.ndim == 5
            and x.shape[2] == 1
            and x.device.type == "npu"
        ):
            return F.conv2d(
                x.squeeze(2),
                self.weight,
                self.bias,
                conv.stride,
                self._padding,
                conv.dilation,
                conv.groups,
            ).unsqueeze(2)
        return conv(x, cache_x)


class NpuExpand2xUpsample(nn.Module):
    """Zero-cast 6D-expand nearest-2x upsample for Ascend NPU.

    Avoids CANN's fp32 cast in ``F.interpolate(..., mode="nearest-exact")``
    while keeping ``Conv2d`` (which is 1.1x-2.1x faster than ``ConvTranspose2d``
    on Ascend CANN).
    """

    def __init__(self, upsample: nn.Upsample, gate: VaeFastPathGate) -> None:
        super().__init__()
        self._sgl_upsample = upsample
        self._sgl_gate = gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._sgl_gate.enabled
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and x.ndim == 4
            and x.device.type == "npu"
        ):
            b, c, h, w = x.shape
            return (
                x.unsqueeze(3)
                .unsqueeze(5)
                .expand(b, c, h, 2, w, 2)
                .reshape(b, c, h * 2, w * 2)
            )
        return self._sgl_upsample(x)


def _install_npu_branch(
    branch: nn.Module,
    gate: VaeFastPathGate,
    residual_block_cls: type,
    rms_norm_cls: type,
    causal_conv_cls: type,
    upsample_cls: type,
) -> tuple[int, int, int]:
    n_norm = 0
    if _HAS_TRITON:
        for module in branch.modules():
            if (
                type(module) is residual_block_cls
                and type(module.nonlinearity) is nn.SiLU
                and not module.nonlinearity.inplace
                and _is_plain_channel_rmsnorm(module.norm1, rms_norm_cls)
                and _is_plain_channel_rmsnorm(module.norm2, rms_norm_cls)
            ):
                module.norm1 = NpuFusedChannelRMSNormSiLU(module.norm1, gate)
                module.norm2 = NpuFusedChannelRMSNormSiLU(module.norm2, gate)
                module.nonlinearity = nn.Identity()
                n_norm += 2
        if (
            _is_plain_channel_rmsnorm(branch.norm_out, rms_norm_cls)
            and type(branch.nonlinearity) is nn.SiLU
            and not branch.nonlinearity.inplace
        ):
            branch.norm_out = NpuFusedChannelRMSNormSiLU(branch.norm_out, gate)
            branch.nonlinearity = nn.Identity()
            n_norm += 1

    n_conv = 0
    targets = [
        (parent, name)
        for parent in branch.modules()
        for name, child in parent.named_children()
        if type(child) is causal_conv_cls and _has_symmetric_spatial_pad(child)
    ]
    for parent, name in targets:
        setattr(parent, name, NpuFoldedPadConv2d(getattr(parent, name), gate))
        n_conv += 1

    n_up = 0
    up_targets = [
        (parent, name)
        for parent in branch.modules()
        for name, child in parent.named_children()
        if type(child) is upsample_cls and _is_nearest_2x_upsample(child)
    ]
    for parent, name in up_targets:
        setattr(parent, name, NpuExpand2xUpsample(getattr(parent, name), gate))
        n_up += 1

    return n_norm, n_conv, n_up


def maybe_optimize_qwen_image21_vae_npu(vae: nn.Module) -> nn.Module:
    """Install quality-gated Ascend NPU fast paths on ``AutoencoderKLQwenImage21``."""
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage21 import (
        AutoencoderKLQwenImage21,
        QwenImage21CausalConv3d,
        QwenImage21Decoder3d,
        QwenImage21Encoder3d,
        QwenImage21ResidualBlock,
        QwenImage21RMS_norm,
        QwenImage21Upsample,
    )

    if not isinstance(vae, AutoencoderKLQwenImage21):
        return vae
    if not current_platform.is_npu():
        return vae
    if getattr(vae, "_sgl_npu_opt_installed", False):
        return vae

    decoder = vae.decoder if vae.config.load_decoder else None
    encoder = vae.encoder if vae.config.load_encoder else None
    opt_dec = type(decoder) is QwenImage21Decoder3d and not vae.spatial_parallel
    opt_enc = type(encoder) is QwenImage21Encoder3d
    if not opt_dec and not opt_enc:
        return vae

    gate = VaeFastPathGate()
    n_norm = n_conv = n_up = 0

    if opt_dec:
        dn, dc, du = _install_npu_branch(
            decoder,
            gate,
            QwenImage21ResidualBlock,
            QwenImage21RMS_norm,
            QwenImage21CausalConv3d,
            QwenImage21Upsample,
        )
        n_norm += dn
        n_conv += dc
        n_up += du
        if type(
            vae.post_quant_conv
        ) is QwenImage21CausalConv3d and _has_symmetric_spatial_pad(
            vae.post_quant_conv
        ):
            vae.post_quant_conv = NpuFoldedPadConv2d(vae.post_quant_conv, gate)
            n_conv += 1

    if opt_enc:
        en, ec, eu = _install_npu_branch(
            encoder,
            gate,
            QwenImage21ResidualBlock,
            QwenImage21RMS_norm,
            QwenImage21CausalConv3d,
            QwenImage21Upsample,
        )
        n_norm += en
        n_conv += ec
        n_up += eu
        if type(
            vae.quant_conv
        ) is QwenImage21CausalConv3d and _has_symmetric_spatial_pad(vae.quant_conv):
            vae.quant_conv = NpuFoldedPadConv2d(vae.quant_conv, gate)
            n_conv += 1

    vae._sgl_npu_opt_installed = True
    register_vae_fast_path_gate(vae, gate)
    logger.info(
        "Qwen-Image 2.1 VAE (Ascend NPU): %d fused RMSNorm+SiLU sites, "
        "%d convs with folded padding, %d zero-cast 2x upsamplers.",
        n_norm,
        n_conv,
        n_up,
    )
    return vae


__all__ = [
    "NpuExpand2xUpsample",
    "NpuFoldedPadConv2d",
    "NpuFusedChannelRMSNormSiLU",
    "maybe_optimize_qwen_image21_vae_npu",
]
