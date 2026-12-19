# SPDX-License-Identifier: Apache-2.0
"""Qwen-Image 2.1 VAE decoder fast paths.

Bit-exact, on at every quality tier, verified against the original module
chain on first sight and disabled on a mismatch:

- ``FusedChannelRMSNormSiLU`` keeps aten's fp32 channel L2 norm and runs the
  normalize / scale / gamma / SiLU tail as one CUDA launch wherever the decoder
  applies ``RMS_norm -> SiLU`` (residual blocks and the output head).
- ``FoldedPadConv2d`` folds the symmetric ``F.pad`` that precedes every causal
  conv into the convolution's own padding. cuDNN may pick another algorithm for
  the new descriptor, so the folded conv is compared per input signature and
  kept only where the result is identical. The comparison is decisive only on
  large outputs (two engines with different accumulation orders round to the
  same bf16 in all but ~1e-4 of the elements), so convs below
  ``_FOLD_MIN_OUTPUT_ELEMENTS`` keep the padded path, where it costs nothing.
- Each residual block's second conv runs without its bias and ``bias_residual_add``
  applies bias and residual in one pass with aten's per-op bf16 rounding, so the
  separate bias pass over the conv output disappears. The upsampler conv does the
  same through ``dup_up3d_add``'s bias input on the up block's shortcut add.

Quality-gated (``quality="lossless"`` / ``"high"``, decode-scoped through
:class:`VaeFastPathGate`; changes rounding, so never on the ``exact`` path):

- The decoder runs in ``channels_last`` so the cuDNN NHWC conv kernels no
  longer wrap every 3x3 conv in NCHW/NHWC transposes.
- ``FusedChannelRMSNormSiLU`` then reduces each pixel's channels in a lane
  group (``channel_rmsnorm_silu_nhwc``) instead of the NCHW aten reduction, and
  takes the first conv's bias as an input so that conv skips its bias pass too.
- ``ChannelsLastNearestUpsample`` re-expresses the merged-batch view with
  canonical NHWC strides and runs the bit-exact Triton nearest gather, which
  is several times faster than aten's NHWC nearest kernel.
- ``FusedUpsample2xConv`` replaces each upsampler's nearest 2x + conv3x3 with
  one ConvTranspose2d(k4, s2, p1) whose kernel is the fp32 sum of the taps each
  output phase touches: 2.25x fewer MACs and no 4x-sized intermediate.

Parameter names are preserved (``...norm1.gamma``, ``...conv1.weight``), so
checkpoint loading and weight transfer are unaffected.
"""

from __future__ import annotations

import math
from types import MethodType

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.jit.utils.compile.parallel import parallel_compile
from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    bias_residual_add,
    bias_residual_add_builder,
    can_use_bias_residual_add,
    can_use_channel_rmsnorm_finish_silu,
    can_use_channel_rmsnorm_silu_nhwc,
    can_use_nearest_upsample_nhwc,
    channel_rmsnorm_finish_silu,
    channel_rmsnorm_silu_nhwc,
    channel_rmsnorm_silu_nhwc_builders,
    dup_up3d_add,
    nearest_upsample_nhwc,
)
from sglang.multimodal_gen.runtime.models.vaes.conv_fold import (
    fold_upsample2x_conv2d_weight,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)
_BIAS_RESIDUAL_FUSION = BitExactFusionGate(
    "Qwen-Image 2.1 VAE conv bias + residual add"
)
_UPSAMPLE_BIAS_FUSION = BitExactFusionGate(
    "Qwen-Image 2.1 VAE upsampler bias + DupUp3D shortcut add"
)
# Below this many output elements a bit-exact first-sight match does not prove
# the folded conv uses the same arithmetic (seen on H100 at a 4x4 test latent:
# folds matched on the first latent and differed on the next), so the fold is
# only attempted above it. With this decoder's K >= 576, the expected number of
# differing elements between two engines is then >= 20.
_FOLD_MIN_OUTPUT_ELEMENTS = 2**18


class FusedChannelRMSNormSiLU(nn.Module):
    """``SiLU(RMS_norm(x))``: fused NHWC kernel under the quality gate, fused bit-exact tail otherwise."""

    def __init__(self, norm: nn.Module, gate: VaeFastPathGate) -> None:
        super().__init__()
        # Unregistered: it owns the exact off-path chain. ``gamma`` is re-registered
        # here so the state_dict key stays ``...norm1.gamma``.
        object.__setattr__(self, "_norm", norm)
        self.gamma = norm.gamma
        self.scale = float(norm.scale)
        self._sgl_gate = gate
        self._exact_gate = BitExactFusionGate(
            "Qwen-Image 2.1 VAE channel RMSNorm + SiLU"
        )

    def forward(
        self, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``bias`` is the preceding conv's bias when that conv ran without it."""
        norm = self._norm
        plain = norm.channel_first and isinstance(norm.bias, float) and norm.bias == 0.0
        if (
            plain
            and self._sgl_gate.enabled
            and can_use_channel_rmsnorm_silu_nhwc(x, self.gamma, bias)
        ):
            return channel_rmsnorm_silu_nhwc(x, self.gamma, self.scale, bias)
        if bias is not None:
            # the conv's own bias pass, same aten rounding
            x = x + bias
        fused = None
        if (
            plain
            and can_use_channel_rmsnorm_finish_silu(x, self.gamma)
            and self._exact_gate.can_attempt_once()
        ):
            channel_norm = x.float().norm(p=2, dim=1, keepdim=True)
            fused = channel_rmsnorm_finish_silu(x, channel_norm, self.gamma, self.scale)
            if self._exact_gate.verified:
                return fused
        out = F.silu(norm(x))
        if fused is not None:
            return self._exact_gate.accept_or_fallback(fused, out, logger=logger)
        return out


class FoldedPadConv2d(nn.Module):
    """A causal conv whose explicit symmetric ``F.pad`` is folded into ``F.conv2d``'s padding."""

    def __init__(self, conv: nn.Module) -> None:
        super().__init__()
        object.__setattr__(self, "_conv", conv)
        self.weight = conv.weight
        self.bias = conv.bias
        left, right, top, bottom = conv._padding
        self._symmetric = left == right and top == bottom
        self._padding = (top, left)
        # cuDNN's algorithm choice depends on the layout too, so NCHW and NHWC
        # inputs verify against separate gates.
        self._gates = {
            "nchw": BitExactFusionGate(
                "Qwen-Image 2.1 VAE conv padding fold (NCHW)", per_signature=True
            ),
            "nhwc": BitExactFusionGate(
                "Qwen-Image 2.1 VAE conv padding fold (NHWC)", per_signature=True
            ),
        }

    def forward(self, x: torch.Tensor, cache_x=None) -> torch.Tensor:
        return self._run(x, cache_x, with_bias=True)

    def forward_no_bias(self, x: torch.Tensor) -> torch.Tensor:
        """The conv without its bias; the caller adds the bias in a later fused op."""
        return self._run(x, None, with_bias=False)

    def _reference(self, x: torch.Tensor, cache_x, with_bias: bool) -> torch.Tensor:
        conv = self._conv
        if with_bias:
            return conv(x, cache_x)
        padded = F.pad(x.squeeze(2), list(conv._padding))
        return F.conv2d(
            padded, self.weight, None, conv.stride, 0, conv.dilation, conv.groups
        ).unsqueeze(2)

    def _run(self, x: torch.Tensor, cache_x, with_bias: bool) -> torch.Tensor:
        conv = self._conv
        if not (
            self._symmetric
            and cache_x is None
            and x.is_cuda
            and not torch.compiler.is_compiling()
        ):
            return self._reference(x, cache_x, with_bias)
        gate = self._gates["nhwc" if x.stride(1) == 1 and x.shape[1] > 1 else "nchw"]
        if gate.disabled:
            return self._reference(x, cache_x, with_bias)
        sig = (x.dtype, tuple(x.shape), tuple(x.stride()), with_bias)
        verified = gate.is_verified(sig)
        if not verified and (
            torch.cuda.is_current_stream_capturing()
            or x.numel() // x.shape[1] * self.weight.shape[0]
            < _FOLD_MIN_OUTPUT_ELEMENTS
        ):
            return self._reference(x, cache_x, with_bias)

        def folded_conv() -> torch.Tensor:
            return F.conv2d(
                x.squeeze(2),
                self.weight,
                self.bias if with_bias else None,
                conv.stride,
                self._padding,
                conv.dilation,
                conv.groups,
            ).unsqueeze(2)

        folded = folded_conv()
        if verified:
            return folded
        # First sight: cuDNN may pick an engine that is not reproducible (split-K
        # with atomics), which a single lucky match against the reference would
        # not reveal; only a kernel that repeats itself can be accepted.
        if not torch.equal(folded, folded_conv()):
            gate.disable()
            logger.warning(
                "%s: cuDNN's kernel for the folded descriptor is not reproducible "
                "on this platform; keeping the padded conv.",
                gate.name,
            )
            return self._reference(x, cache_x, with_bias)
        return gate.accept_or_fallback(
            folded, self._reference(x, cache_x, with_bias), sig=sig, logger=logger
        )


class ChannelsLastNearestUpsample(nn.Module):
    """``Resample``'s nearest 2x upsample, kept channels_last and run as the Triton NHWC gather."""

    def __init__(self, upsample: nn.Upsample, gate: VaeFastPathGate) -> None:
        super().__init__()
        self._sgl_upsample = upsample
        self._sgl_gate = gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up = self._sgl_upsample
        if torch.compiler.is_compiling() or x.dim() != 4:
            return up(x)
        _, c, h, w = x.shape
        canonical = (h * w * c, 1, w * c, c)
        # Resample merges batch and time into a size-1 dim whose stride is
        # arbitrary; re-labelling it is a pure view of the same elements.
        if (
            self._sgl_gate.enabled
            and x.stride() != canonical
            and x.is_contiguous(memory_format=torch.channels_last)
        ):
            x = x.as_strided(x.shape, canonical)
        if up.size is None and can_use_nearest_upsample_nhwc(
            x, up.scale_factor, up.mode
        ):
            return nearest_upsample_nhwc(x, up.scale_factor)
        return up(x)


class FusedUpsample2xConv(nn.Sequential):
    """``Resample.resample`` (nearest 2x, conv3x3 p1) as one ConvTranspose2d(k4, s2, p1) under the quality gate.

    The children keep their indices (``0`` upsample, ``1`` conv), so parameter
    names are unchanged. Gate off runs the original two-module chain.
    """

    def __init__(self, resample: nn.Sequential, gate: VaeFastPathGate) -> None:
        super().__init__(*resample.children())
        self._sgl_gate = gate
        # Non-persistent buffer: it moves with the module under CPU offload and
        # stays out of the state_dict; rebuilt whenever the conv weight changes.
        self.register_buffer("_sgl_folded", None, persistent=False)
        self._sgl_folded_key = None

    def _folded_weight(self, conv: nn.Conv2d, pad_output: bool = False) -> torch.Tensor:
        weight = conv.weight
        key = (
            weight.data_ptr(),
            weight._version,
            weight.dtype,
            weight.device,
            weight.is_contiguous(memory_format=torch.channels_last),
            pad_output,
        )
        if self._sgl_folded is None or self._sgl_folded_key != key:
            folded = fold_upsample2x_conv2d_weight(conv)
            if pad_output:
                folded = F.pad(folded, (0, 0, 0, 0, 0, 32)).contiguous(
                    memory_format=torch.channels_last
                )
            self._sgl_folded = folded
            self._sgl_folded_key = key
        return self._sgl_folded

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._run(x, with_bias=True)

    def forward_no_bias(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample + conv without the conv bias; the caller adds it in a later fused op."""
        return self._run(x, with_bias=False)

    def _run(self, x: torch.Tensor, with_bias: bool) -> torch.Tensor:
        conv = self[1]
        bias = conv.bias if with_bias else None
        if not self._sgl_gate.enabled or x.dim() != 4 or torch.compiler.is_compiling():
            if with_bias:
                return super().forward(x)
            return F.conv2d(
                self[0](x),
                conv.weight,
                None,
                conv.stride,
                conv.padding,
                conv.dilation,
                conv.groups,
            )
        # SM103 selects a faster cuDNN engine for 320 output channels.
        pad_output = (
            self._sgl_gate.high
            and not with_bias
            and x.shape == (1, 288, 512, 512)
            and conv.out_channels == 288
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and not torch.cuda.is_current_stream_capturing()
            and x.is_contiguous(memory_format=torch.channels_last)
            and torch.cuda.get_device_capability(x.device) == (10, 3)
        )
        folded = self._folded_weight(conv, pad_output)
        output = F.conv_transpose2d(x, folded, bias, stride=2, padding=1)
        if pad_output:
            # The shortcut reads channel strides and writes the dense result.
            return output[:, : conv.out_channels]
        return output


def _foldable_resample(module, upsample_cls) -> bool:
    chain = module.resample
    if module.mode not in ("upsample2d", "upsample3d"):
        return False
    if type(chain) is not nn.Sequential or len(chain) != 2:
        return False
    up, conv = chain[0], chain[1]
    if type(up) is ChannelsLastNearestUpsample:
        up = up._sgl_upsample
    return (
        type(up) is upsample_cls
        and up.size is None
        and up.mode == "nearest-exact"
        and tuple(up.scale_factor) == (2.0, 2.0)
        and type(conv) is nn.Conv2d
        and conv.kernel_size == (3, 3)
        and conv.stride == (1, 1)
        and conv.padding == (1, 1)
        and conv.dilation == (1, 1)
        and conv.groups == 1
        and conv.padding_mode == "zeros"
    )


def _conv_bias_residual_add(conv, x, h):
    """``conv(x) + h`` with the conv's bias applied inside the residual add when the fused kernel fits."""
    if not (
        type(conv) is FoldedPadConv2d
        and conv.bias is not None
        and _BIAS_RESIDUAL_FUSION.can_attempt_once()
    ):
        return conv(x) + h
    y = conv.forward_no_bias(x)
    if not can_use_bias_residual_add(y, conv.bias, h):
        return (y + conv.bias.view(1, -1, *([1] * (y.ndim - 2)))) + h
    fused = bias_residual_add(y, conv.bias, h)
    if _BIAS_RESIDUAL_FUSION.verified:
        return fused
    return _BIAS_RESIDUAL_FUSION.accept_or_fallback(fused, conv(x) + h, logger=logger)


def _residual_block_forward(self, x, feat_cache=None, feat_idx=None):
    """``QwenImage21ResidualBlock.forward`` with the two conv bias passes fused away."""
    h = self.conv_shortcut(x)
    y = self.nonlinearity(self.norm1(x))
    conv1, norm2 = self.conv1, self.norm2
    if (
        type(conv1) is FoldedPadConv2d
        and conv1.bias is not None
        and type(norm2) is FusedChannelRMSNormSiLU
        and norm2._sgl_gate.enabled
    ):
        y = norm2(conv1.forward_no_bias(y), conv1.bias.view(norm2.gamma.shape))
    else:
        y = norm2(conv1(y))
    y = self.dropout(self.nonlinearity(y))
    return _conv_bias_residual_add(self.conv2, y, h)


def _resample_no_bias(resample, x):
    """``QwenImage21Resample.forward`` with the conv bias left out (batch and time merged, as the original)."""
    b, c, t, h, w = x.size()
    y = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    y = resample.resample.forward_no_bias(y)
    return y.view(b, t, y.size(1), y.size(2), y.size(3)).permute(0, 2, 1, 3, 4)


def _residual_up_block_forward(
    self, x, feat_cache=None, feat_idx=None, first_chunk=False
):
    """``QwenImage21ResidualUpBlock.forward`` with the upsampler's bias folded into the shortcut add."""
    x_copy = x
    for resnet in self.resnets:
        x = resnet(x)
    upsampler, shortcut = self.upsampler, self.avg_shortcut
    if upsampler is None:
        return x
    fusable = (
        shortcut is not None
        and type(upsampler.resample) is FusedUpsample2xConv
        and upsampler.resample[1].bias is not None
        and x.is_cuda
        and not torch.compiler.is_compiling()
        and _UPSAMPLE_BIAS_FUSION.can_attempt_once()
    )
    if not fusable:
        x = upsampler(x)
        if shortcut is not None:
            fused = dup_up3d_add(
                x,
                x_copy,
                shortcut.factor_t,
                shortcut.factor_s,
                shortcut.repeats,
                first_chunk,
            )
            x = (
                fused
                if fused is not None
                else x + shortcut(x_copy, first_chunk=first_chunk)
            )
        return x
    bias = upsampler.resample[1].bias
    y = _resample_no_bias(upsampler, x)
    fused = dup_up3d_add(
        y,
        x_copy,
        shortcut.factor_t,
        shortcut.factor_s,
        shortcut.repeats,
        first_chunk,
        bias,
    )
    if fused is None:
        y = y + bias.view(1, -1, 1, 1, 1)
        return y + shortcut(x_copy, first_chunk=first_chunk)
    if _UPSAMPLE_BIAS_FUSION.verified:
        return fused
    reference = upsampler(x) + shortcut(x_copy, first_chunk=first_chunk)
    return _UPSAMPLE_BIAS_FUSION.accept_or_fallback(fused, reference, logger=logger)


def _decoder_layout_forward(self, x, *args, **kwargs):
    want_channels_last = self._sgl_gate.enabled
    if want_channels_last != self._sgl_channels_last:
        # Layout swaps permute parameter memory only; flipping back restores the
        # NCHW cuDNN kernel selection of the gate-off path exactly.
        self.to(
            memory_format=(
                torch.channels_last if want_channels_last else torch.contiguous_format
            )
        )
        self._sgl_channels_last = want_channels_last
    if want_channels_last and x.dim() == 5:
        x = x.contiguous(memory_format=torch.channels_last_3d)
    return type(self).forward(self, x, *args, **kwargs)


def _install_norm_silu(decoder, gate, residual_block_cls, rms_norm_cls) -> int:
    count = 0
    for module in decoder.modules():
        if (
            type(module) is residual_block_cls
            and type(module.nonlinearity) is nn.SiLU
            and not module.nonlinearity.inplace
            and type(module.norm1) is rms_norm_cls
            and type(module.norm2) is rms_norm_cls
        ):
            module.norm1 = FusedChannelRMSNormSiLU(module.norm1, gate)
            module.norm2 = FusedChannelRMSNormSiLU(module.norm2, gate)
            module.nonlinearity = nn.Identity()
            count += 2
    if (
        type(decoder.norm_out) is rms_norm_cls
        and type(decoder.nonlinearity) is nn.SiLU
        and not decoder.nonlinearity.inplace
    ):
        decoder.norm_out = FusedChannelRMSNormSiLU(decoder.norm_out, gate)
        decoder.nonlinearity = nn.Identity()
        count += 1
    return count


def _first_decode_jit_builders(decoder, residual_block_cls) -> list:
    """Factories of the JIT modules a decode at the default quality builds.

    Each norm width, with and without the fused conv bias, is a module of its
    own: nine ~5 s builds, one after another, inside the first decode of a
    process with a cold JIT cache.
    """
    sites = []
    for module in decoder.modules():
        if (
            type(module) is residual_block_cls
            and type(module.norm1) is FusedChannelRMSNormSiLU
        ):
            conv1 = module.conv1
            takes_bias = type(conv1) is FoldedPadConv2d and conv1.bias is not None
            sites.append((module.norm1.gamma.numel(), False))
            sites.append((module.norm2.gamma.numel(), takes_bias))
    if type(decoder.norm_out) is FusedChannelRMSNormSiLU:
        sites.append((decoder.norm_out.gamma.numel(), False))
    return [*channel_rmsnorm_silu_nhwc_builders(sites), bias_residual_add_builder(True)]


def _build_first_decode_jit_modules(decoder, residual_block_cls) -> None:
    try:
        parallel_compile(_first_decode_jit_builders(decoder, residual_block_cls))
    except Exception as e:
        # the first use builds the module again and reports the error
        logger.debug("Qwen-Image 2.1 VAE: JIT prebuild failed: %s", e)


def _replace_children(root: nn.Module, child_cls: type, make) -> int:
    targets = [
        (parent, name)
        for parent in root.modules()
        for name, child in parent.named_children()
        if type(child) is child_cls
    ]
    for parent, name in targets:
        setattr(parent, name, make(getattr(parent, name)))
    return len(targets)


def _attention_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Single-head attention as an explicit matmul + softmax on the quality gate.

    The block feeds ``[B*T, 1, S, D]`` (single head, ``S`` = H*W, ``D`` = the
    decoder's mid-block width) to SDPA. On gfx1151 there is no fused attention
    backend for that shape, so SDPA dispatches to the math kernel, which upcasts
    q/k/v to fp32; the explicit bf16 matmul is ~22x faster there (102 ms vs
    4.5 ms at 4096x1152) and stays within the same rounding tier as the other
    quality-gated paths.
    """
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage21 import (
        QwenImage21AttentionBlock,
    )

    gate = getattr(self, "_sgl_gate", None)
    if (
        gate is None
        or not gate.enabled
        or self.spatial_parallel
        or x.dim() != 5
        or x.dtype not in (torch.bfloat16, torch.float16)
        or torch.compiler.is_compiling()
    ):
        return QwenImage21AttentionBlock.forward(self, x)
    identity = x
    batch_size, channels, time, height, width = x.size()
    x = x.permute(0, 2, 1, 3, 4).reshape(batch_size * time, channels, height, width)
    x = self.norm(x)
    qkv = self.to_qkv(x).reshape(batch_size * time, 1, channels * 3, -1)
    qkv = qkv.permute(0, 1, 3, 2).contiguous()
    q, k, v = qkv.chunk(3, dim=-1)
    scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(q.shape[-1]))
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    x = (probs @ v).squeeze(1).permute(0, 2, 1)
    x = x.reshape(batch_size * time, channels, height, width)
    x = self.proj(x).view(batch_size, time, channels, height, width)
    return x.permute(0, 2, 1, 3, 4) + identity


def maybe_optimize_qwen_image21_vae(vae: nn.Module) -> nn.Module:
    """Install the Qwen-Image 2.1 decoder fast paths; other VAEs pass through."""
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage21 import (
        AutoencoderKLQwenImage21,
        QwenImage21AttentionBlock,
        QwenImage21CausalConv3d,
        QwenImage21Decoder3d,
        QwenImage21Resample,
        QwenImage21ResidualBlock,
        QwenImage21ResidualUpBlock,
        QwenImage21RMS_norm,
        QwenImage21Upsample,
    )

    if not isinstance(vae, AutoencoderKLQwenImage21):
        return vae
    if not (current_platform.is_cuda() or current_platform.is_hip()):
        return vae
    decoder = vae.decoder if vae.config.load_decoder else None
    if type(decoder) is not QwenImage21Decoder3d or vae.spatial_parallel:
        return vae
    is_hip = torch.version.hip is not None
    gate = VaeFastPathGate()
    # The RMSNorm+SiLU kernels are native CUDA; on HIP the wrapper would only
    # add the bias pass and a Python hop, so it stays off there.
    n_norm = 0
    if not is_hip:
        n_norm = _install_norm_silu(
            decoder, gate, QwenImage21ResidualBlock, QwenImage21RMS_norm
        )
    n_conv = _replace_children(decoder, QwenImage21CausalConv3d, FoldedPadConv2d)
    for module in decoder.modules():
        if type(module) is QwenImage21ResidualBlock:
            module.forward = MethodType(_residual_block_forward, module)
    if type(vae.post_quant_conv) is QwenImage21CausalConv3d:
        vae.post_quant_conv = FoldedPadConv2d(vae.post_quant_conv)
        n_conv += 1
    n_up = _replace_children(
        decoder, QwenImage21Upsample, lambda up: ChannelsLastNearestUpsample(up, gate)
    )
    n_fold = 0
    for module in decoder.modules():
        if type(module) is QwenImage21Resample and _foldable_resample(
            module, QwenImage21Upsample
        ):
            module.resample = FusedUpsample2xConv(module.resample, gate)
            n_fold += 1
    for module in decoder.modules():
        if type(module) is QwenImage21ResidualUpBlock:
            module.forward = MethodType(_residual_up_block_forward, module)
    n_attn = 0
    if is_hip:
        # No fused SDPA backend for [B*T, 1, S, D]; the math kernel upcasts to fp32.
        for module in decoder.modules():
            if type(module) is QwenImage21AttentionBlock:
                module._sgl_gate = gate
                module.forward = MethodType(_attention_forward, module)
                n_attn += 1
    decoder._sgl_gate = gate
    decoder._sgl_channels_last = False
    decoder.forward = MethodType(_decoder_layout_forward, decoder)
    register_vae_fast_path_gate(vae, gate)
    _build_first_decode_jit_modules(decoder, QwenImage21ResidualBlock)
    logger.info(
        "Qwen-Image 2.1 VAE: %d fused RMSNorm+SiLU sites, %d convs with folded padding, "
        "%d channels_last upsamplers, %d folded upsample+conv pairs, %d explicit-attention "
        "blocks (channels_last decode and the fold at quality lossless/high).",
        n_norm,
        n_conv,
        n_up,
        n_fold,
        n_attn,
    )
    return vae


__all__ = [
    "ChannelsLastNearestUpsample",
    "FoldedPadConv2d",
    "FusedUpsample2xConv",
    "FusedChannelRMSNormSiLU",
    "maybe_optimize_qwen_image21_vae",
]
