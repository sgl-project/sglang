# SPDX-License-Identifier: Apache-2.0
"""Quality-gated Ascend NPU fast-path wiring for FLUX.2 and KL VAEs.

Covers ``AutoencoderKLFlux2`` (FLUX.2) and ``AutoencoderKL`` (FLUX.1 / Z-Image
/ SD3 / SDXL), both built on the diffusers ``Decoder`` / ``Encoder`` module
family (``ResnetBlock2D``, ``Upsample2D``, single-head mid-block ``Attention``).

Under ``quality="lossless"`` (the default) or ``"high"``, installs:
- Two-stage parallel-split 2D-tiled NCHW ``GroupNorm(+SiLU)`` Triton fusion
  (from ``sglang.kernels.ops.diffusion.norm.group_norm_silu_npu_triton``) with
  per-generation split count & size gating (``S=8, H*W >= 256^2`` on Ascend
  950; ``S=16, H*W >= 512^2`` on Ascend 910B), plus in-place ``norm2`` /
  ``conv_norm_out`` and in-place residual add inside ``ResnetBlock2D`` to bound
  peak activation memory.
- Ascend-950-gated 6D-expand nearest-2x upsample in ``Upsample2D`` (keeping
  ``Conv2d`` rather than ``ConvTranspose2d``, freeing the expanded tensor
  immediately after conv, and preserving native ``F.interpolate`` on Ascend
  910B where it is faster).
- Single-head mid-block ``Attention`` V/proj weight fold via ``folded_vproj``.

Under ``quality="exact"``, ``torch.compiler.is_compiling()``, autograd, NPU
autocast, or forward hooks, every wrapper falls back bit-for-bit to the
unmodified diffusers path. Parameter names and ``state_dict`` layout are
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
from sglang.multimodal_gen.runtime.models.vaes.weight_fold import (
    folded_vproj,
    register_weight_fold,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_HAS_TRITON = importlib.util.find_spec("triton") is not None

if _HAS_TRITON and current_platform.is_npu():
    from sglang.kernels.ops.diffusion import (
        can_use_group_norm_silu_npu,
        group_norm_silu_npu,
        kl_npu_is_ascend_950,
    )
else:
    can_use_group_norm_silu_npu = None
    group_norm_silu_npu = None
    kl_npu_is_ascend_950 = None


def _has_hooks(module: nn.Module) -> bool:
    return bool(module._forward_hooks or module._forward_pre_hooks)


def _is_fusable_group_norm(norm: object) -> bool:
    return (
        type(norm) is nn.GroupNorm
        and norm.affine
        and norm.weight is not None
        and norm.bias is not None
    )


class NpuFusedGroupNormSiLU(nn.Module):
    """Quality-gated two-stage NCHW ``GroupNorm + SiLU`` wrapper for Ascend NPU."""

    def __init__(self, norm: nn.GroupNorm, gate: VaeFastPathGate) -> None:
        super().__init__()
        self.num_groups = norm.num_groups
        self.num_channels = norm.num_channels
        self.eps = norm.eps
        self.affine = norm.affine
        self.weight = norm.weight
        self.bias = norm.bias
        self._sgl_gate = gate

    def forward(self, x: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
        if (
            self._sgl_gate.enabled
            and group_norm_silu_npu is not None
            and can_use_group_norm_silu_npu(x, self.weight, self.bias, self.num_groups)
        ):
            return group_norm_silu_npu(
                x,
                self.weight,
                self.bias,
                self.num_groups,
                self.eps,
                apply_silu=True,
                inplace=inplace,
            )
        return F.silu(
            F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        )


def _resnet_npu_fast_forward(self, input_tensor, temb=None, *args, **kwargs):
    if (
        not self._sgl_gate.enabled
        or temb is not None
        or args
        or kwargs
        or self.training
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or input_tensor.ndim != 4
        or input_tensor.device.type != "npu"
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or _has_hooks(self.norm1)
        or _has_hooks(self.norm2)
        or _has_hooks(self.conv1)
        or _has_hooks(self.conv2)
        or _has_hooks(self.nonlinearity)
        or (self.conv_shortcut is not None and _has_hooks(self.conv_shortcut))
    ):
        return type(self).forward(self, input_tensor, temb, *args, **kwargs)

    # norm1 must stay out-of-place because input_tensor is needed for the shortcut.
    hidden_states = self.norm1(input_tensor)
    hidden_states = self.conv1(hidden_states)
    # conv1 freshly allocates hidden_states, so in-place norm2 is race-free.
    hidden_states = self.norm2(hidden_states, inplace=True)
    hidden_states = self.dropout(hidden_states)
    hidden_states = self.conv2(hidden_states)

    shortcut = (
        self.conv_shortcut(input_tensor)
        if self.conv_shortcut is not None
        else input_tensor
    )
    hidden_states.add_(shortcut)
    if self.output_scale_factor != 1.0:
        hidden_states.div_(self.output_scale_factor)
    return hidden_states


class NpuExpandUpsample2D(nn.Module):
    """Ascend-950-gated 6D-expand nearest-2x upsample for diffusers ``Upsample2D``.

    Keeps ``Conv2d`` (faster than ``ConvTranspose2d`` on Ascend CANN), frees the
    expanded activation immediately after conv, and preserves native
    ``F.interpolate`` on Ascend 910B and under ``quality="exact"``.
    """

    def __init__(self, upsample: nn.Module, gate: VaeFastPathGate) -> None:
        super().__init__()
        object.__setattr__(self, "_orig", upsample)
        self.conv = upsample.conv
        self.channels = upsample.channels
        self._sgl_gate = gate

    def forward(self, hidden_states, output_size=None, *args, **kwargs):
        if (
            not self._sgl_gate.enabled
            or kl_npu_is_ascend_950 is None
            or output_size is not None
            or args
            or kwargs
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or hidden_states.ndim != 4
            or hidden_states.shape[1] != self.channels
            or hidden_states.device.type != "npu"
            or _has_hooks(self.conv)
            or not kl_npu_is_ascend_950(hidden_states.device)
        ):
            return self._orig(hidden_states, output_size=output_size, *args, **kwargs)

        b, c, h, w = hidden_states.shape
        up = (
            hidden_states.unsqueeze(3)
            .unsqueeze(5)
            .expand(b, c, h, 2, w, 2)
            .reshape(b, c, h * 2, w * 2)
        )
        out = self.conv(up)
        del up
        return out


def _attn_npu_fast_compatible(
    m: nn.Module, attn_cls: type, processor_cls: type
) -> bool:
    return (
        type(m) is attn_cls
        and isinstance(m.processor, processor_cls)
        and m.heads == 1
        and m.scale_qk
        and m.spatial_norm is None
        and not m.norm_cross
        and getattr(m, "norm_q", None) is None
        and getattr(m, "norm_k", None) is None
        and getattr(m, "add_k_proj", None) is None
        and type(m.to_q) is nn.Linear
        and type(m.to_k) is nn.Linear
        and type(m.to_v) is nn.Linear
        and type(m.to_out[0]) is nn.Linear
        and isinstance(m.to_out[1], nn.Dropout)
        and m.to_v.bias is not None
        and m.to_out[0].bias is not None
    )


def _attn_npu_fast_forward(
    self,
    hidden_states,
    encoder_hidden_states=None,
    attention_mask=None,
    temb=None,
    **cross_attention_kwargs,
):
    if (
        not self._sgl_gate.enabled
        or encoder_hidden_states is not None
        or attention_mask is not None
        or temb is not None
        or cross_attention_kwargs
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("npu")
        or hidden_states.ndim != 4
        or hidden_states.device.type != "npu"
        or _has_hooks(self.to_q)
        or _has_hooks(self.to_k)
        or _has_hooks(self.to_v)
        or _has_hooks(self.to_out[0])
    ):
        return type(self).forward(
            self,
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            temb=temb,
            **cross_attention_kwargs,
        )

    residual = hidden_states
    b, c, h, w = hidden_states.shape
    hs = hidden_states
    if self.group_norm is not None:
        hs = self.group_norm(hs)
    hs = hs.view(b, c, h * w).transpose(1, 2)

    query = self.to_q(hs)
    key = self.to_k(hs)
    value = F.linear(hs, *folded_vproj(self))

    out = F.scaled_dot_product_attention(
        query.unsqueeze(1), key.unsqueeze(1), value.unsqueeze(1)
    ).squeeze(1)
    out = out.to(query.dtype)
    out = self.to_out[1](out)
    out = out.transpose(1, 2).reshape(b, c, h, w)
    if self.residual_connection:
        out = out + residual
    return out / self.rescale_output_factor


def _install_kl_branch_npu(
    branch: nn.Module,
    gate: VaeFastPathGate,
    resnet_cls: type,
    upsample_cls: type,
    attn_cls: type,
    processor_cls: type,
    *,
    wrap_upsample: bool,
) -> tuple[int, int, int]:
    n_norm = 0
    if _HAS_TRITON:
        for m in branch.modules():
            if (
                type(m) is resnet_cls
                and m.time_emb_proj is None
                and m.time_embedding_norm in ("default", "group")
                and m.upsample is None
                and m.downsample is None
                and isinstance(m.nonlinearity, nn.SiLU)
                and not m.nonlinearity.inplace
                and not _has_hooks(m.norm1)
                and not _has_hooks(m.norm2)
                and not _has_hooks(m.nonlinearity)
                and _is_fusable_group_norm(m.norm1)
                and _is_fusable_group_norm(m.norm2)
            ):
                m.norm1 = NpuFusedGroupNormSiLU(m.norm1, gate)
                m.norm2 = NpuFusedGroupNormSiLU(m.norm2, gate)
                m.nonlinearity = nn.Identity()
                if "forward" not in vars(m):
                    m._sgl_gate = gate
                    m.forward = MethodType(_resnet_npu_fast_forward, m)
                n_norm += 2
        if (
            _is_fusable_group_norm(branch.conv_norm_out)
            and isinstance(branch.conv_act, nn.SiLU)
            and not branch.conv_act.inplace
            and not _has_hooks(branch.conv_norm_out)
            and not _has_hooks(branch.conv_act)
        ):
            branch.conv_norm_out = NpuFusedGroupNormSiLU(branch.conv_norm_out, gate)
            branch.conv_act = nn.Identity()
            n_norm += 1

    n_up = 0
    if wrap_upsample:
        for blk in branch.up_blocks:
            if not blk.upsamplers:
                continue
            for i, up in enumerate(blk.upsamplers):
                if (
                    type(up) is upsample_cls
                    and up.use_conv
                    and not up.use_conv_transpose
                    and up.interpolate
                    and up.norm is None
                    and up.name == "conv"
                    and type(up.conv) is nn.Conv2d
                ):
                    blk.upsamplers[i] = NpuExpandUpsample2D(up, gate)
                    n_up += 1

    n_attn = 0
    for m in branch.modules():
        if _attn_npu_fast_compatible(m, attn_cls, processor_cls):
            m._sgl_gate = gate
            register_weight_fold(m)
            m.forward = MethodType(_attn_npu_fast_forward, m)
            n_attn += 1

    return n_norm, n_up, n_attn


def _install_kl_vae_npu(vae: nn.Module, label: str) -> nn.Module:
    from diffusers.models.attention_processor import Attention, AttnProcessor2_0
    from diffusers.models.autoencoders.vae import Decoder, Encoder
    from diffusers.models.resnet import ResnetBlock2D
    from diffusers.models.upsampling import Upsample2D

    if not current_platform.is_npu():
        return vae
    if getattr(vae, "_spatial_parallel_decode_enabled", False):
        logger.info(
            "%s (Ascend NPU): spatial-parallel decode enabled; skipping fast paths.",
            label,
        )
        return vae
    if "_sgl_npu_opt_installed" in vae.__dict__:
        return vae
    if not _HAS_TRITON:
        logger.warning(
            "%s (Ascend NPU): Triton unavailable; skipping fast paths.", label
        )
        return vae

    decoder = vae.decoder
    encoder = vae.encoder
    opt_dec = type(decoder) is Decoder
    opt_enc = type(encoder) is Encoder
    if not opt_dec and not opt_enc:
        return vae

    dec_gate = VaeFastPathGate()
    enc_gate = VaeFastPathGate()
    n_norm = n_up = n_attn = 0
    enc_ops = 0
    if opt_dec:
        dn, du, da = _install_kl_branch_npu(
            decoder,
            dec_gate,
            ResnetBlock2D,
            Upsample2D,
            Attention,
            AttnProcessor2_0,
            wrap_upsample=True,
        )
        n_norm += dn
        n_up += du
        n_attn += da
    if opt_enc:
        en, _, ea = _install_kl_branch_npu(
            encoder,
            enc_gate,
            ResnetBlock2D,
            Upsample2D,
            Attention,
            AttnProcessor2_0,
            wrap_upsample=False,
        )
        n_norm += en
        n_attn += ea
        enc_ops = en + ea

    if n_norm == 0 and n_up == 0 and n_attn == 0:
        return vae

    vae._sgl_npu_opt_installed = True
    register_vae_fast_path_gate(vae, dec_gate)
    if enc_ops > 0:
        register_vae_fast_path_gate(encoder, enc_gate)
        vae.supports_fast_encode = True
    logger.info(
        "%s (Ascend NPU): installed quality-gated fast paths "
        "(%d fused GroupNorm+SiLU sites, %d 950-gated upsamplers, "
        "%d V/proj-folded attention blocks).",
        label,
        n_norm,
        n_up,
        n_attn,
    )
    return vae


def maybe_optimize_flux2_vae_npu(vae: nn.Module) -> nn.Module:
    """Install quality-gated Ascend NPU fast paths on ``AutoencoderKLFlux2``."""
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_flux2 import (
        AutoencoderKLFlux2,
    )

    if not isinstance(vae, AutoencoderKLFlux2):
        return vae
    return _install_kl_vae_npu(vae, "FLUX.2 VAE")


def maybe_optimize_autoencoder_kl_npu(vae: nn.Module) -> nn.Module:
    """Install quality-gated Ascend NPU fast paths on ``AutoencoderKL``."""
    from diffusers import AutoencoderKL as DiffusersAutoencoderKL

    from sglang.multimodal_gen.runtime.models.vaes.autoencoder import AutoencoderKL

    if not isinstance(vae, (AutoencoderKL, DiffusersAutoencoderKL)):
        return vae
    return _install_kl_vae_npu(vae, "AutoencoderKL VAE")


__all__ = [
    "NpuExpandUpsample2D",
    "NpuFusedGroupNormSiLU",
    "maybe_optimize_autoencoder_kl_npu",
    "maybe_optimize_flux2_vae_npu",
]
