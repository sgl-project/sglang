# SPDX-License-Identifier: Apache-2.0
"""Quality-gated Ascend NPU fast-path wiring for Wan 2.1/2.2 and Qwen-Image VAEs.

Covers ``AutoencoderKLWan`` (both Wan 2.1 and Wan 2.2 ``is_residual=True``,
including spatial-parallel residual blocks) and ``AutoencoderKLQwenImage``
(which uses the same Wan 2.1 channel-first RMSNorm + residual block layout).

Under ``quality="lossless"`` (the default) or ``"high"``, installs:
- Fused Triton 5D NCDHW ``RMS_norm -> SiLU`` (with optional deferred
  ``conv_bias`` from ``WanResidualBlock.conv1``) via
  ``sglang.kernels.ops.diffusion.wan_rmsnorm_silu_npu``.
- Ascend-950-gated 6D-expand nearest-2x upsample on ``WanUpsample`` /
  ``QwenImageUpsample`` (native ``F.interpolate`` is kept on Ascend 910B where
  it is faster).

Under ``quality="exact"``, every wrapper falls back to the original module path
bit-for-bit. Parameter names (``...norm1.gamma``, ``...norm1.bias``) are
preserved so checkpoint loading and weight transfer are unaffected.
"""

from __future__ import annotations

import importlib.util

import torch
import torch.nn as nn
import torch.nn.functional as F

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
        can_use_wan_rmsnorm_silu_npu,
        wan_npu_prefer_expand_upsample,
        wan_rmsnorm_silu_npu,
    )
else:
    can_use_wan_rmsnorm_silu_npu = None
    wan_npu_prefer_expand_upsample = None
    wan_rmsnorm_silu_npu = None


def _is_plain_silu(act: object) -> bool:
    return isinstance(act, nn.SiLU) and not act.inplace


def _is_fusable_wan_rmsnorm(norm: object, rms_norm_cls: type) -> bool:
    if type(norm) is not rms_norm_cls or not getattr(norm, "channel_first", False):
        return False
    if not isinstance(getattr(norm, "gamma", None), torch.Tensor):
        return False
    bias = getattr(norm, "bias", 0.0)
    return isinstance(bias, torch.Tensor) or (isinstance(bias, float) and bias == 0.0)


def _is_nearest_2x_upsample(up: nn.Upsample) -> bool:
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


class NpuFusedWanRMSNormSiLU(nn.Module):
    """Quality-gated fused Triton 5D ``SiLU(WanRMS_norm(x, conv_bias))`` on NPU."""

    def __init__(self, norm: nn.Module, gate: VaeFastPathGate) -> None:
        super().__init__()
        self.gamma = norm.gamma
        self.bias = norm.bias
        self.scale = float(norm.scale)
        self._sgl_gate = gate

    def forward(
        self, x: torch.Tensor, conv_bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self._sgl_gate.enabled and wan_rmsnorm_silu_npu is not None:
            bias = self.bias if isinstance(self.bias, torch.Tensor) else None
            if can_use_wan_rmsnorm_silu_npu(x, self.gamma, bias, conv_bias):
                return wan_rmsnorm_silu_npu(
                    x,
                    self.gamma,
                    bias,
                    rms_scale=self.scale,
                    conv_bias=conv_bias,
                )
        if conv_bias is not None:
            x = x + conv_bias.to(x.dtype).view(1, -1, 1, 1, 1)
        return F.silu(F.normalize(x, dim=1) * self.scale * self.gamma + self.bias)


class NpuWanUpsample2x(nn.Module):
    """Per-generation Ascend NPU nearest-2x upsample wrapper.

    Uses 6D-expand on Ascend 950 (A5), where it is ~1.9x-2.5x faster than
    native ``F.interpolate``, and preserves native ``F.interpolate`` on Ascend
    910B (A2) and under ``quality="exact"``.
    """

    def __init__(self, upsample: nn.Upsample, gate: VaeFastPathGate) -> None:
        super().__init__()
        self._sgl_upsample = upsample
        self._sgl_gate = gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._sgl_gate.enabled
            and wan_npu_prefer_expand_upsample is not None
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and x.ndim == 4
            and x.device.type == "npu"
            and wan_npu_prefer_expand_upsample(x.device)
        ):
            b, c, h, w = x.shape
            return (
                x.unsqueeze(3)
                .unsqueeze(5)
                .expand(b, c, h, 2, w, 2)
                .reshape(b, c, h * 2, w * 2)
            )
        return self._sgl_upsample(x)


def _install_wan_branch_npu(
    branch: nn.Module,
    gate: VaeFastPathGate,
    *,
    residual_block_cls: tuple[type, ...],
    rms_norm_cls: type,
    upsample_cls: type | None = None,
) -> tuple[int, int]:
    n_norm = 0
    if _HAS_TRITON:
        for module in branch.modules():
            if (
                type(module) in residual_block_cls
                and _is_plain_silu(getattr(module, "nonlinearity", None))
                and _is_fusable_wan_rmsnorm(
                    getattr(module, "norm1", None), rms_norm_cls
                )
                and _is_fusable_wan_rmsnorm(
                    getattr(module, "norm2", None), rms_norm_cls
                )
            ):
                module.norm1 = NpuFusedWanRMSNormSiLU(module.norm1, gate)
                module.norm2 = NpuFusedWanRMSNormSiLU(module.norm2, gate)
                module.nonlinearity = nn.Identity()
                n_norm += 2
        if _is_fusable_wan_rmsnorm(
            getattr(branch, "norm_out", None), rms_norm_cls
        ) and _is_plain_silu(getattr(branch, "nonlinearity", None)):
            branch.norm_out = NpuFusedWanRMSNormSiLU(branch.norm_out, gate)
            branch.nonlinearity = nn.Identity()
            n_norm += 1

    n_up = 0
    if upsample_cls is not None:
        for module in branch.modules():
            seq = getattr(module, "resample", None)
            if (
                isinstance(seq, nn.Sequential)
                and len(seq) >= 1
                and type(seq[0]) is upsample_cls
                and _is_nearest_2x_upsample(seq[0])
            ):
                seq[0] = NpuWanUpsample2x(seq[0], gate)
                n_up += 1

    return n_norm, n_up


def _maybe_optimize_wan_family_vae_npu(
    vae: nn.Module,
    *,
    decoder_cls: type,
    encoder_cls: type,
    residual_block_cls: tuple[type, ...],
    rms_norm_cls: type,
    upsample_cls: type,
    label: str,
) -> nn.Module:
    if not current_platform.is_npu():
        return vae
    if getattr(vae, "_sgl_npu_opt_installed", False):
        return vae
    if not _HAS_TRITON:
        logger.warning(
            "%s (Ascend NPU): Triton unavailable; skipping fast path.", label
        )
        return vae

    decoder = getattr(vae, "decoder", None)
    encoder = getattr(vae, "encoder", None)
    opt_dec = type(decoder) is decoder_cls
    opt_enc = type(encoder) is encoder_cls
    if not opt_dec and not opt_enc:
        return vae

    gate = VaeFastPathGate()
    n_norm = n_up = 0
    if opt_dec:
        dn, du = _install_wan_branch_npu(
            decoder,
            gate,
            residual_block_cls=residual_block_cls,
            rms_norm_cls=rms_norm_cls,
            upsample_cls=upsample_cls,
        )
        n_norm += dn
        n_up += du
    if opt_enc:
        en, eu = _install_wan_branch_npu(
            encoder,
            gate,
            residual_block_cls=residual_block_cls,
            rms_norm_cls=rms_norm_cls,
            upsample_cls=upsample_cls,
        )
        n_norm += en
        n_up += eu

    if n_norm == 0 and n_up == 0:
        return vae

    vae._sgl_npu_opt_installed = True
    register_vae_fast_path_gate(vae, gate)
    logger.info(
        "%s (Ascend NPU): installed quality-gated fast path "
        "(%d fused 5D RMSNorm+SiLU sites, %d 950-gated 2x upsamplers).",
        label,
        n_norm,
        n_up,
    )
    return vae


def maybe_optimize_wan_vae_npu(vae: nn.Module) -> nn.Module:
    """Install quality-gated Ascend NPU fast paths on ``AutoencoderKLWan``."""
    from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
        AutoencoderKLWan,
        WanDecoder3d,
        WanDistResidualBlock,
        WanEncoder3d,
        WanResidualBlock,
        WanRMS_norm,
        WanUpsample,
    )

    if not isinstance(vae, AutoencoderKLWan):
        return vae
    return _maybe_optimize_wan_family_vae_npu(
        vae,
        decoder_cls=WanDecoder3d,
        encoder_cls=WanEncoder3d,
        residual_block_cls=(WanResidualBlock, WanDistResidualBlock),
        rms_norm_cls=WanRMS_norm,
        upsample_cls=WanUpsample,
        label="Wan VAE",
    )


def maybe_optimize_qwen_image_vae_npu(vae: nn.Module) -> nn.Module:
    """Install quality-gated Ascend NPU fast paths on ``AutoencoderKLQwenImage``."""
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage import (
        AutoencoderKLQwenImage,
        QwenImageDecoder3d,
        QwenImageEncoder3d,
        QwenImageResidualBlock,
        QwenImageRMS_norm,
        QwenImageUpsample,
    )

    if not isinstance(vae, AutoencoderKLQwenImage):
        return vae
    return _maybe_optimize_wan_family_vae_npu(
        vae,
        decoder_cls=QwenImageDecoder3d,
        encoder_cls=QwenImageEncoder3d,
        residual_block_cls=(QwenImageResidualBlock,),
        rms_norm_cls=QwenImageRMS_norm,
        upsample_cls=QwenImageUpsample,
        label="Qwen-Image VAE",
    )


__all__ = [
    "NpuFusedWanRMSNormSiLU",
    "NpuWanUpsample2x",
    "maybe_optimize_qwen_image_vae_npu",
    "maybe_optimize_wan_vae_npu",
]
