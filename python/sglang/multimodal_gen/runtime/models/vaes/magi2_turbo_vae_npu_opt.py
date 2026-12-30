# SPDX-License-Identifier: Apache-2.0
"""Quality-gated Ascend NPU fast paths for ``Magi2TurboVAE``.

Installs thin module wrappers on ``Magi2TurboVAE`` when loaded on Ascend NPU:
- ``NpuMagi2TurboResnetBlock``: fuses per-channel RMSNorm + SiLU/ReLU +
  temporal replicate padding via ``magi2_rmsnorm_act_pad_ncdhw_npu`` before
  each ``Conv3d`` and performs in-place residual addition on the freshly
  allocated convolution output.
- ``NpuMagi2TurboUpsample``: replaces ``einops.rearrange`` copies with pure
  view/permute reshapes and uses exact 6D-expand nearest-2x upsampling on
  Ascend 950 (keeping native ``F.interpolate`` on Ascend 910B4).
- ``NpuMagi2TurboDecoderHead`` (via decoder wrapper): fuses the final
  ``rms_norm_channels`` + ``SiLU`` + temporal replicate pad before ``conv_out``.

Honors the existing ``VaeFastPathGate`` registered on ``Magi2TurboVAE``:
``quality="exact"`` runs the unmodified reference path bit-for-bit, while
``quality="lossless"`` and ``quality="high"`` enable the NPU fast path.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    can_use_magi2_rmsnorm_act_pad_npu,
    magi2_rmsnorm_act_pad_ncdhw_npu,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.models.vaes.magi2_turbo_vae import (
    RESNET_INNER_NORM_EPS,
    Magi2TurboConv3d,
    Magi2TurboDecoder3d,
    Magi2TurboResnetBlock,
    Magi2TurboUpsample,
    Magi2TurboVAE,
    pixels_to_uint8_thwc,
    unpatchify,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import WanUpsample

try:
    import torch_npu
except ImportError:
    torch_npu = None


@lru_cache(maxsize=16)
def _is_ascend_950(device_index: int) -> bool:
    if torch_npu is None or not torch.npu.is_available():
        return False
    return "950" in torch.npu.get_device_name(device_index)


def _fast_path_active(gate: VaeFastPathGate | None) -> bool:
    return gate is None or gate.enabled


def _is_standard_conv3d(module: nn.Module) -> bool:
    return (
        isinstance(module, Magi2TurboConv3d)
        and isinstance(module.conv, nn.Conv3d)
        and module.kernel_t in (1, 3, 5)
    )


class NpuMagi2TurboResnetBlock(nn.Module):
    """Quality-gated Ascend NPU fast path for ``Magi2TurboResnetBlock``."""

    def __init__(self, inner: Magi2TurboResnetBlock, gate: VaeFastPathGate) -> None:
        super().__init__()
        self.inner = inner
        self._npu_fast_gate = gate
        self._act1 = 2 if inner.after_upsample else 1
        self._pad1 = (inner.conv1.kernel_t - 1) // 2
        self._pad2 = (inner.conv2.kernel_t - 1) // 2
        self._sc_is_conv3d = inner.conv_shortcut is not None and _is_standard_conv3d(
            inner.conv_shortcut
        )
        self._sc_pad = (
            (inner.conv_shortcut.kernel_t - 1) // 2 if self._sc_is_conv3d else 0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not (
            _fast_path_active(self._npu_fast_gate)
            and can_use_magi2_rmsnorm_act_pad_npu(x, pad_t=self._pad1)
        ):
            return self.inner(x)

        inner = self.inner
        c1 = inner.conv1.conv
        h = magi2_rmsnorm_act_pad_ncdhw_npu(
            x,
            eps=RESNET_INNER_NORM_EPS,
            act_mode=self._act1,
            pad_t=self._pad1,
        )
        h = F.conv3d(
            h, c1.weight, c1.bias, c1.stride, c1.padding, c1.dilation, c1.groups
        )

        if not can_use_magi2_rmsnorm_act_pad_npu(h, pad_t=self._pad2):
            return self.inner(x)

        c2 = inner.conv2.conv
        h_in = magi2_rmsnorm_act_pad_ncdhw_npu(
            h,
            eps=RESNET_INNER_NORM_EPS,
            act_mode=1,
            pad_t=self._pad2,
        )
        del h
        h = F.conv3d(
            h_in, c2.weight, c2.bias, c2.stride, c2.padding, c2.dilation, c2.groups
        )
        del h_in

        if inner.conv_shortcut is not None:
            if self._sc_is_conv3d and can_use_magi2_rmsnorm_act_pad_npu(
                x, pad_t=self._sc_pad
            ):
                sc = inner.conv_shortcut.conv
                xn = magi2_rmsnorm_act_pad_ncdhw_npu(
                    x,
                    eps=inner.norm_eps,
                    act_mode=0,
                    pad_t=self._sc_pad,
                )
                shortcut = F.conv3d(
                    xn,
                    sc.weight,
                    sc.bias,
                    sc.stride,
                    sc.padding,
                    sc.dilation,
                    sc.groups,
                )
                del xn
            else:
                shortcut = inner.conv_shortcut(
                    magi2_rmsnorm_act_pad_ncdhw_npu(x, eps=inner.norm_eps, act_mode=0)
                )
            h.add_(shortcut)
            del shortcut
            return h

        h.add_(x)
        return h


class NpuMagi2TurboUpsample(nn.Module):
    """Quality-gated Ascend NPU fast path for ``Magi2TurboUpsample``."""

    def __init__(self, inner: Magi2TurboUpsample, gate: VaeFastPathGate) -> None:
        super().__init__()
        self.inner = inner
        self._npu_fast_gate = gate

    def forward(self, x: torch.Tensor, *, is_first_chunk: bool) -> torch.Tensor:
        if not (
            _fast_path_active(self._npu_fast_gate)
            and x.device.type == "npu"
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            return self.inner(x, is_first_chunk=is_first_chunk)

        inner = self.inner
        if inner.temporal:
            xt = inner.time_conv(x)
            b, c2, t, hh, ww = xt.shape
            c = c2 // 2
            x = (
                xt.view(b, 2, c, t, hh, ww)
                .permute(0, 2, 3, 1, 4, 5)
                .reshape(b, c, t * 2, hh, ww)
            )
            del xt
            if is_first_chunk:
                x = x[:, :, 1:].contiguous()

        b, c, t, hh, ww = x.shape
        x4 = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, hh, ww)
        dev_idx = x.device.index if x.device.index is not None else 0
        if _is_ascend_950(dev_idx):
            up = (
                x4.unsqueeze(3)
                .unsqueeze(5)
                .expand(b * t, c, hh, 2, ww, 2)
                .reshape(b * t, c, hh * 2, ww * 2)
            )
            del x4
            out4 = inner.resample[1](up)
            del up
        else:
            out4 = inner.resample(x4)
            del x4
        _, c_out, h2, w2 = out4.shape
        return out4.view(b, t, c_out, h2, w2).permute(0, 2, 1, 3, 4).contiguous()


class NpuMagi2TurboDecoder3d(nn.Module):
    """Thin wrapper fusing the final ``norm + silu + pad + conv_out`` on NPU."""

    def __init__(self, inner: Magi2TurboDecoder3d, gate: VaeFastPathGate) -> None:
        super().__init__()
        self.inner = inner
        self._npu_fast_gate = gate
        self._pad_out = (inner.conv_out.kernel_t - 1) // 2

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def forward(
        self,
        x: torch.Tensor,
        *,
        is_first_chunk: bool,
        uint8_thwc_trim: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        if not (
            _fast_path_active(self._npu_fast_gate)
            and x.device.type == "npu"
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            return self.inner(
                x,
                is_first_chunk=is_first_chunk,
                uint8_thwc_trim=uint8_thwc_trim,
            )

        inner = self.inner
        h = inner.conv_in(x)
        h = inner.mid_block(h)
        for up_block in inner.up_blocks:
            h = up_block(h, is_first_chunk=is_first_chunk)

        if can_use_magi2_rmsnorm_act_pad_npu(h, pad_t=self._pad_out):
            c_out = inner.conv_out.conv
            h_in = magi2_rmsnorm_act_pad_ncdhw_npu(
                h,
                eps=RESNET_INNER_NORM_EPS,
                act_mode=1,
                pad_t=self._pad_out,
            )
            del h
            h = F.conv3d(
                h_in,
                c_out.weight,
                c_out.bias,
                c_out.stride,
                c_out.padding,
                c_out.dilation,
                c_out.groups,
            )
            del h_in
        else:
            from sglang.multimodal_gen.runtime.models.vaes.magi2_turbo_vae import (
                rms_norm_channels,
            )

            h = rms_norm_channels(h, eps=RESNET_INNER_NORM_EPS)
            h = inner.conv_out(inner.conv_act(h))

        out = unpatchify(h, patch_size=inner.patch_size)
        del h
        if uint8_thwc_trim is not None:
            trim_left, trim_right = uint8_thwc_trim
            t_end = out.shape[2] - trim_right
            return pixels_to_uint8_thwc(out[0, :, trim_left:t_end])
        return out


def _is_eligible_resnet(module: nn.Module) -> bool:
    return (
        isinstance(module, Magi2TurboResnetBlock)
        and not module.is_dw_conv
        and _is_standard_conv3d(module.conv1)
        and _is_standard_conv3d(module.conv2)
        and isinstance(module.nonlinearity, (nn.SiLU, nn.ReLU))
        and isinstance(module.nonlinearity2, nn.SiLU)
    )


def _is_eligible_upsample(module: nn.Module) -> bool:
    return (
        isinstance(module, Magi2TurboUpsample)
        and isinstance(module.resample, nn.Sequential)
        and len(module.resample) == 2
        and isinstance(module.resample[0], WanUpsample)
        and module.resample[0].scale_factor == (2.0, 2.0)
        and module.resample[0].mode in ("nearest", "nearest-exact")
        and isinstance(module.resample[1], nn.Conv2d)
    )


def _wrap_children(module: nn.Module, gate: VaeFastPathGate) -> int:
    wrapped = 0
    for name, child in list(module.named_children()):
        if isinstance(
            child,
            (NpuMagi2TurboResnetBlock, NpuMagi2TurboUpsample, NpuMagi2TurboDecoder3d),
        ):
            continue
        if _is_eligible_resnet(child):
            setattr(module, name, NpuMagi2TurboResnetBlock(child, gate))
            wrapped += 1
        elif _is_eligible_upsample(child):
            setattr(module, name, NpuMagi2TurboUpsample(child, gate))
            wrapped += 1
        else:
            wrapped += _wrap_children(child, gate)
    return wrapped


def maybe_optimize_magi2_turbo_vae_npu(vae: nn.Module) -> nn.Module:
    """Install quality-gated Ascend NPU fast paths on ``Magi2TurboVAE``."""
    if not isinstance(vae, Magi2TurboVAE):
        return vae
    if isinstance(vae.decoder, NpuMagi2TurboDecoder3d):
        return vae

    gate = getattr(vae, "_gpu_fast_gate", None)
    if not isinstance(gate, VaeFastPathGate):
        gate = VaeFastPathGate()
        register_vae_fast_path_gate(vae, gate)
    wrapped = _wrap_children(vae.decoder, gate)
    if (
        isinstance(vae.decoder, Magi2TurboDecoder3d)
        and _is_standard_conv3d(vae.decoder.conv_out)
        and isinstance(vae.decoder.conv_act, nn.SiLU)
    ):
        vae.decoder = NpuMagi2TurboDecoder3d(vae.decoder, gate)
        wrapped += 1

    if wrapped == 0:
        return vae
    return vae


__all__ = [
    "NpuMagi2TurboDecoder3d",
    "NpuMagi2TurboResnetBlock",
    "NpuMagi2TurboUpsample",
    "maybe_optimize_magi2_turbo_vae_npu",
]
