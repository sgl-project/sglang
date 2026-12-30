# SPDX-License-Identifier: Apache-2.0
"""Quality-gated Ascend NPU fast-path wiring for ``AutoencoderDC`` (SANA / SANA 1.5).

Under ``quality="lossless"`` (the default) or ``"high"``, installs:
- Fused Triton NCHW ``RMSNorm`` (+ optional SiLU/ReLU + residual add) on
  ``ResBlock``, ``GLUMBConv``, and ``Decoder.norm_out + conv_act``, removing
  the ``movedim(1, -1) -> RMSNorm -> movedim(-1, 1)`` full-tensor layout copies.
- Fused Triton NCHW ``chunk(2, dim=1) + SiLU * val`` inside ``GLUMBConv``.
- Ascend-950-gated 6D-expand nearest-2x upsample in ``DCUpBlock2d`` (keeping
  ``Conv2d`` rather than ``ConvTranspose2d``, and keeping native
  ``F.interpolate`` on Ascend 910B where it is faster).

Under ``quality="exact"``, every hook falls back to the original diffusers
module path bit-for-bit. Parameter names and ``state_dict`` layout are
unchanged.
"""

from __future__ import annotations

import importlib.util
from types import MethodType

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
        autoencoder_dc_glu_silu_mul_npu,
        autoencoder_dc_rmsnorm_npu,
        can_use_autoencoder_dc_glu_silu_mul_npu,
        can_use_autoencoder_dc_rmsnorm_npu,
        is_ascend_950_device,
    )
else:
    autoencoder_dc_glu_silu_mul_npu = None
    autoencoder_dc_rmsnorm_npu = None
    can_use_autoencoder_dc_glu_silu_mul_npu = None
    can_use_autoencoder_dc_rmsnorm_npu = None
    is_ascend_950_device = None


def _has_hooks(module: nn.Module) -> bool:
    return bool(module._forward_hooks or module._forward_pre_hooks)


def _is_valid_rmsnorm(norm: object) -> bool:
    if not isinstance(norm, nn.Module):
        return False
    eps = getattr(norm, "eps", None)
    if not isinstance(eps, (int, float)):
        return False
    weight = getattr(norm, "weight", None)
    bias = getattr(norm, "bias", None)
    if weight is not None and (
        not isinstance(weight, torch.Tensor) or weight.ndim != 1
    ):
        return False
    if bias is not None and (not isinstance(bias, torch.Tensor) or bias.ndim != 1):
        return False
    return True


def _conv_act_type(act: object) -> int:
    if isinstance(act, nn.Identity):
        return 0
    if isinstance(act, nn.SiLU):
        return 1
    if isinstance(act, nn.ReLU):
        return 2
    return -1


def _can_wrap_resblock(module: nn.Module) -> bool:
    return (
        type(module.conv1) is nn.Conv2d
        and type(module.conv2) is nn.Conv2d
        and module.conv1.in_channels == module.conv2.out_channels
        and getattr(module, "norm_type", None) == "rms_norm"
        and _is_valid_rmsnorm(getattr(module, "norm", None))
    )


def _can_wrap_glumbconv(module: nn.Module) -> bool:
    return (
        type(module.conv_inverted) is nn.Conv2d
        and type(module.conv_depth) is nn.Conv2d
        and type(module.conv_point) is nn.Conv2d
        and module.conv_depth.out_channels % 2 == 0
        and getattr(module, "norm_type", None) == "rms_norm"
        and _is_valid_rmsnorm(getattr(module, "norm", None))
        and isinstance(getattr(module, "nonlinearity", None), nn.SiLU)
    )


def _can_wrap_dc_up(module: nn.Module) -> bool:
    return (
        bool(getattr(module, "interpolate", False))
        and getattr(module, "interpolation_mode", None) == "nearest"
        and getattr(module, "factor", None) == 2
        and type(getattr(module, "conv", None)) is nn.Conv2d
    )


def _resblock_npu_fast_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if (
        not self._sgl_gate.enabled
        or autoencoder_dc_rmsnorm_npu is None
        or _has_hooks(self.conv1)
        or _has_hooks(self.conv2)
        or _has_hooks(self.norm)
        or _has_hooks(self.nonlinearity)
    ):
        return type(self).forward(self, hidden_states)

    norm = self.norm
    weight = getattr(norm, "weight", None)
    bias = getattr(norm, "bias", None)
    if not can_use_autoencoder_dc_rmsnorm_npu(
        hidden_states, weight, bias, hidden_states
    ):
        return type(self).forward(self, hidden_states)

    residual = hidden_states
    x = self.conv1(hidden_states)
    x = self.nonlinearity(x)
    x = self.conv2(x)
    if can_use_autoencoder_dc_rmsnorm_npu(x, weight, bias, residual):
        return autoencoder_dc_rmsnorm_npu(
            x,
            weight,
            bias,
            eps=norm.eps,
            residual=residual,
            act_type=0,
            inplace=True,
        )
    x = norm(x.movedim(1, -1)).movedim(-1, 1)
    return x + residual


def _glumbconv_npu_fast_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if (
        not self._sgl_gate.enabled
        or autoencoder_dc_rmsnorm_npu is None
        or autoencoder_dc_glu_silu_mul_npu is None
        or _has_hooks(self.conv_inverted)
        or _has_hooks(self.conv_depth)
        or _has_hooks(self.conv_point)
        or _has_hooks(self.norm)
        or _has_hooks(self.nonlinearity)
    ):
        return type(self).forward(self, hidden_states)

    residual = hidden_states if self.residual_connection else None
    norm = self.norm
    weight = getattr(norm, "weight", None)
    bias = getattr(norm, "bias", None)
    if not can_use_autoencoder_dc_rmsnorm_npu(hidden_states, weight, bias, residual):
        return type(self).forward(self, hidden_states)

    x = self.conv_inverted(hidden_states)
    x = self.nonlinearity(x)
    x = self.conv_depth(x)
    if can_use_autoencoder_dc_glu_silu_mul_npu(x):
        x = autoencoder_dc_glu_silu_mul_npu(x)
    else:
        x, gate = torch.chunk(x, 2, dim=1)
        x = x * self.nonlinearity(gate)
    x = self.conv_point(x)
    if can_use_autoencoder_dc_rmsnorm_npu(x, weight, bias, residual):
        return autoencoder_dc_rmsnorm_npu(
            x,
            weight,
            bias,
            eps=norm.eps,
            residual=residual,
            act_type=0,
            inplace=True,
        )
    x = norm(x.movedim(1, -1)).movedim(-1, 1)
    if residual is not None:
        x = x + residual
    return x


def _dc_up_npu_fast_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if (
        not self._sgl_gate.enabled
        or is_ascend_950_device is None
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or hidden_states.ndim != 4
        or hidden_states.device.type != "npu"
        or _has_hooks(self.conv)
        or not is_ascend_950_device(hidden_states.device)
    ):
        return type(self).forward(self, hidden_states)

    b, c, h, w = hidden_states.shape
    up = (
        hidden_states.unsqueeze(3)
        .unsqueeze(5)
        .expand(b, c, h, 2, w, 2)
        .reshape(b, c, h * 2, w * 2)
    )
    out = self.conv(up)
    del up
    if self.shortcut:
        shortcut = hidden_states.repeat_interleave(
            self.repeats, dim=1, output_size=c * self.repeats
        )
        shortcut = F.pixel_shuffle(shortcut, 2)
        out.add_(shortcut)
        del shortcut
    return out


def _decoder_npu_fast_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if (
        not self._sgl_gate.enabled
        or autoencoder_dc_rmsnorm_npu is None
        or not self._sgl_norm_out_ok
        or hidden_states.device.type != "npu"
        or hidden_states.ndim != 4
        or _has_hooks(self.norm_out)
        or _has_hooks(self.conv_act)
    ):
        return type(self).forward(self, hidden_states)

    if self.in_shortcut:
        x = hidden_states.repeat_interleave(
            self.in_shortcut_repeats,
            dim=1,
            output_size=hidden_states.shape[1] * self.in_shortcut_repeats,
        )
        hidden_states = self.conv_in(hidden_states) + x
    else:
        hidden_states = self.conv_in(hidden_states)

    for up_block in reversed(self.up_blocks):
        hidden_states = up_block(hidden_states)

    norm_out = self.norm_out
    weight = getattr(norm_out, "weight", None)
    bias = getattr(norm_out, "bias", None)
    act_type = self._sgl_conv_act_type
    if can_use_autoencoder_dc_rmsnorm_npu(hidden_states, weight, bias):
        if act_type >= 0:
            hidden_states = autoencoder_dc_rmsnorm_npu(
                hidden_states,
                weight,
                bias,
                eps=norm_out.eps,
                act_type=act_type,
                inplace=True,
            )
        else:
            hidden_states = autoencoder_dc_rmsnorm_npu(
                hidden_states,
                weight,
                bias,
                eps=norm_out.eps,
                act_type=0,
                inplace=True,
            )
            hidden_states = self.conv_act(hidden_states)
    else:
        hidden_states = norm_out(hidden_states.movedim(1, -1)).movedim(-1, 1)
        hidden_states = self.conv_act(hidden_states)

    return self.conv_out(hidden_states)


def _install_dc_blocks(
    root: nn.Module,
    gate: VaeFastPathGate,
    diffusers_dc,
    *,
    wrap_up: bool,
) -> tuple[int, int, int]:
    n_res = n_glu = n_up = 0
    for module in root.modules():
        if type(module) is diffusers_dc.ResBlock and _can_wrap_resblock(module):
            module._sgl_gate = gate
            module.forward = MethodType(_resblock_npu_fast_forward, module)
            n_res += 1
        elif type(module) is diffusers_dc.GLUMBConv and _can_wrap_glumbconv(module):
            module._sgl_gate = gate
            module.forward = MethodType(_glumbconv_npu_fast_forward, module)
            n_glu += 1
        elif (
            wrap_up
            and type(module) is diffusers_dc.DCUpBlock2d
            and _can_wrap_dc_up(module)
        ):
            module._sgl_gate = gate
            module.forward = MethodType(_dc_up_npu_fast_forward, module)
            n_up += 1
    return n_res, n_glu, n_up


def maybe_optimize_autoencoder_dc_npu(vae: nn.Module) -> nn.Module:
    """Install quality-gated Ascend NPU fast paths on ``AutoencoderDC``."""
    from diffusers.models.autoencoders import autoencoder_dc as diffusers_dc

    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_dc import (
        AutoencoderDC,
    )

    if not current_platform.is_npu():
        return vae

    if isinstance(vae, AutoencoderDC):
        if vae._inner_model is None:
            if not vae._loaded_state_dict:
                return vae
            vae._ensure_inner_model()
        inner = vae._inner_model
        if getattr(vae, "_spatial_parallel_decode_enabled", False):
            logger.info(
                "AutoencoderDC (Ascend NPU): spatial-parallel decode enabled; "
                "skipping decoder fast paths."
            )
            return vae
    elif isinstance(vae, diffusers_dc.AutoencoderDC):
        inner = vae
    else:
        return vae

    decoder = getattr(inner, "decoder", None)
    if type(decoder) is not diffusers_dc.Decoder:
        return vae
    if getattr(decoder, "_sgl_npu_opt_installed", False):
        return vae
    if not _HAS_TRITON:
        logger.warning(
            "AutoencoderDC (Ascend NPU): Triton unavailable; skipping fast paths."
        )
        return vae

    gate = VaeFastPathGate()
    decoder._sgl_gate = gate
    decoder._sgl_norm_out_ok = _is_valid_rmsnorm(getattr(decoder, "norm_out", None))
    decoder._sgl_conv_act_type = _conv_act_type(getattr(decoder, "conv_act", None))
    decoder.forward = MethodType(_decoder_npu_fast_forward, decoder)

    n_res, n_glu, n_up = _install_dc_blocks(decoder, gate, diffusers_dc, wrap_up=True)

    encoder = getattr(inner, "encoder", None)
    if type(encoder) is diffusers_dc.Encoder:
        e_res, e_glu, _ = _install_dc_blocks(encoder, gate, diffusers_dc, wrap_up=False)
        n_res += e_res
        n_glu += e_glu

    decoder._sgl_npu_opt_installed = True
    register_vae_fast_path_gate(vae, gate)
    if inner is not vae:
        register_vae_fast_path_gate(inner, gate)

    logger.info(
        "AutoencoderDC (Ascend NPU): installed quality-gated fast paths "
        "(%d ResBlocks, %d GLUMBConvs, %d 950-gated upsamplers, norm_out=%s).",
        n_res,
        n_glu,
        n_up,
        decoder._sgl_norm_out_ok,
    )
    return vae


__all__ = [
    "maybe_optimize_autoencoder_dc_npu",
]
