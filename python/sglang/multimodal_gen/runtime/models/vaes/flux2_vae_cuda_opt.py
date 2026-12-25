# SPDX-License-Identifier: Apache-2.0
"""CUDA fast paths for KL VAE decoders built on the diffusers ``Decoder``.

Covers the FLUX.2 VAE (``AutoencoderKLFlux2``) and the generic
``AutoencoderKL`` (FLUX.1 / Z-Image / SD3); both share the exact same
decoder module family (``ResnetBlock2D`` GroupNorm+SiLU chains,
``Upsample2D``, single-head mid-block ``Attention``).

The shared fast paths are mathematically exact re-associations of the original
operators. Wrappers are installed once at VAE load and dispatch on a
decode-scoped :class:`VaeFastPathGate`: ``quality="lossless"`` and
``quality="high"`` run the fast paths, while the ``"exact"`` default runs
the original module path bit-for-bit.

- channels_last: run the decoder in NHWC so cuDNN convs skip the transpose
  kernels; parameter layout is swapped at decode entry to match the gate.
- norm+SiLU: two-pass channels_last GroupNorm(+SiLU) Triton fusion.
- fused upsample: nearest-2x + Conv2d(3x3, p1) == ConvTranspose2d(k4, s2, p1).
- attention V/proj fold: softmax rows sum to 1, so
  ``A @ (V W_v^T + b_v) W_o^T + b_o == A @ (V W_v'^T + b')``.

On SM100+ GPUs, both decoders also replace PyTorch's SM80 fallback for the
512-wide single-head bottleneck attention (>= 4096 tokens) with a 2D L2-resident
tiled Tensor Core GEMM + FP32 online-softmax path under ``quality="lossless"``
(matching or improving upon SDPA's fp64-oracle error).

Install is all-or-nothing and fail-closed.
"""

import os
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.models.vaes.weight_fold import (
    can_fold_upsample_conv,
    folded_upsample_weight,
    folded_vproj,
    register_weight_fold,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

try:
    from sglang.kernels.ops.diffusion import (
        can_use_conv_bias_epilogue,
        can_use_group_norm_silu_4d,
        can_use_group_norm_silu_rows,
        conv_bias_epilogue,
        group_norm_silu_4d,
        group_norm_silu_rows,
    )
    from sglang.kernels.ops.diffusion.norm.group_norm_silu_twopass_triton import (
        can_use_conv_bias_epilogue_gn_stats,
        conv_bias_epilogue_gn_stats,
    )

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False


# ---------------------------------------------------------------------------
# Fuse A: two-pass GroupNorm(+SiLU) fusion (channels_last Triton kernel)
# ---------------------------------------------------------------------------


class FusedGroupNormSiLU(nn.Module):
    """GroupNorm + SiLU fused with the two-pass channels_last Triton kernel;
    falls back to the original op chain (bit-identical to norm + ``nn.SiLU``)
    for unsupported inputs and whenever the gate is off."""

    def __init__(self, norm: nn.GroupNorm, gate: VaeFastPathGate) -> None:
        super().__init__()
        # Keep the original GroupNorm state-dict layout (``weight``/``bias``)
        # so checkpoint loading and component-accuracy weight transfer do not
        # see wrapper-specific ``norm.*`` parameter names.
        self.num_groups = norm.num_groups
        self.num_channels = norm.num_channels
        self.eps = norm.eps
        self.affine = norm.affine
        self.weight = norm.weight
        self.bias = norm.bias
        self._sgl_gate = gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        precomputed = self._sgl_gate.pop_gn_stats(x)
        if (
            self._sgl_gate.enabled
            and x.dim() == 4
            and can_use_group_norm_silu_4d(x, self.weight, self.bias, self.num_groups)
        ):
            return group_norm_silu_4d(
                x,
                self.weight,
                self.bias,
                self.num_groups,
                self.eps,
                apply_silu=True,
                precomputed_stats=precomputed,
            )
        return F.silu(
            F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        )

    def forward_with_conv_bias(
        self,
        x: torch.Tensor,
        conv_bias: torch.Tensor,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        """Fused ``silu(group_norm((x + conv_bias).to(x.dtype)))``."""
        self._sgl_gate.clear_gn_stats()
        if (
            self._sgl_gate.enabled
            and x.dim() == 4
            and not self._forward_hooks
            and not self._forward_pre_hooks
            and can_use_group_norm_silu_4d(
                x, self.weight, self.bias, self.num_groups, conv_bias=conv_bias
            )
        ):
            return group_norm_silu_4d(
                x,
                self.weight,
                self.bias,
                self.num_groups,
                self.eps,
                apply_silu=True,
                conv_bias=conv_bias,
                inplace=inplace,
            )
        if can_use_conv_bias_epilogue(x, conv_bias, None):
            x = conv_bias_epilogue(x, conv_bias, None, inplace=inplace)
        else:
            x = (
                x.add_(conv_bias.to(x.dtype).view(1, -1, 1, 1))
                if inplace
                else (x + conv_bias.to(x.dtype).view(1, -1, 1, 1))
            )
        return self(x)


def _plain_biased_conv(conv: nn.Conv2d) -> bool:
    return (
        type(conv) is nn.Conv2d
        and conv.bias is not None
        and "forward" not in vars(conv)
        and not conv._forward_hooks
        and not conv._forward_pre_hooks
    )


def _conv_with_bias(
    conv,
    x,
    residual=None,
    *,
    res_bias=None,
    gate: VaeFastPathGate | None = None,
    emit_gn_stats: bool = False,
):
    # SM100+ cuDNN emits a separate non-vectorized broadcast add for channels-last
    # convs. `out` is freshly allocated by `_conv_forward`, so in-place epilogue
    # is safe. When the next op is a FusedGroupNormSiLU, also compute its Pass-1
    # partial stats (and any unfused shortcut bias) in the same pass.
    out = conv._conv_forward(x, conv.weight, None)
    if (
        emit_gn_stats
        and gate is not None
        and can_use_conv_bias_epilogue_gn_stats(out, conv.bias, residual, res_bias)
    ):
        out, stats = conv_bias_epilogue_gn_stats(
            out, conv.bias, residual, res_bias=res_bias, inplace=True
        )
        gate.set_gn_stats(out, stats)
        return out
    if res_bias is not None and residual is not None:
        if can_use_conv_bias_epilogue(residual, res_bias, None):
            residual = conv_bias_epilogue(residual, res_bias, None, inplace=True)
        else:
            residual.add_(res_bias.to(residual.dtype).view(1, -1, 1, 1))
    if can_use_conv_bias_epilogue(out, conv.bias, residual):
        return conv_bias_epilogue(out, conv.bias, residual, inplace=True)
    out.add_(conv.bias.to(out.dtype).view(1, -1, 1, 1))
    return out if residual is None else residual + out


_VECTORIZED_CONV_BIAS_DTYPES = (torch.bfloat16, torch.float32)


def _decoder_resnet_forward(self, input_tensor, temb, *args, **kwargs):
    if (
        not self._sgl_gate.enabled
        or self.output_scale_factor != 1.0
        or self.training
        or temb is not None
        or args
        or kwargs
        or torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not input_tensor.is_cuda
        or input_tensor.dtype not in _VECTORIZED_CONV_BIAS_DTYPES
        or not input_tensor.is_contiguous(memory_format=torch.channels_last)
        or (
            torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") != input_tensor.dtype
        )
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or not _plain_biased_conv(self.conv1)
        or not _plain_biased_conv(self.conv2)
    ):
        return type(self).forward(self, input_tensor, temb, *args, **kwargs)

    h1 = self.nonlinearity(self.norm1(input_tensor))
    if (
        type(self.norm2) is FusedGroupNormSiLU
        and isinstance(self.nonlinearity, nn.Identity)
        and not self.nonlinearity._forward_hooks
        and not self.nonlinearity._forward_pre_hooks
    ):
        y1 = self.conv1._conv_forward(h1, self.conv1.weight, None)
        x = self.dropout(
            self.norm2.forward_with_conv_bias(y1, self.conv1.bias, inplace=True)
        )
    else:
        x = _conv_with_bias(self.conv1, h1)
        x = self.dropout(self.nonlinearity(self.norm2(x)))
    emit_gn_stats = _gn_stats_emit_ok(self)
    shortcut = self.conv_shortcut
    res_bias = None
    if shortcut is None:
        residual = input_tensor
    elif _plain_biased_conv(shortcut):
        if emit_gn_stats:
            residual = shortcut._conv_forward(input_tensor, shortcut.weight, None)
            res_bias = shortcut.bias
        else:
            residual = _conv_with_bias(shortcut, input_tensor)
    else:
        residual = shortcut(input_tensor)
    return _conv_with_bias(
        self.conv2,
        x,
        residual,
        res_bias=res_bias,
        gate=self._sgl_gate,
        emit_gn_stats=emit_gn_stats,
    )


def _install_norm_silu(
    module, resnet_cls, gate: VaeFastPathGate, *, vectorize_conv_bias: bool = False
) -> int:
    def _fusable(norm) -> bool:
        return (
            type(norm) is nn.GroupNorm
            and norm.affine
            and norm.weight is not None
            and norm.bias is not None
        )

    count = 0
    for m in module.modules():
        if (
            type(m) is resnet_cls
            and m.time_emb_proj is None
            # "default"/"group" apply plain norm2 (+ SiLU); "scale_shift" and
            # "spatial" modify the activation between norm2 and SiLU.
            and m.time_embedding_norm in ("default", "group")
            and m.upsample is None
            and m.downsample is None
            and isinstance(m.nonlinearity, nn.SiLU)
            and _fusable(m.norm1)
            and _fusable(m.norm2)
        ):
            m.norm1 = FusedGroupNormSiLU(m.norm1, gate)
            m.norm2 = FusedGroupNormSiLU(m.norm2, gate)
            m.nonlinearity = nn.Identity()
            if vectorize_conv_bias and "forward" not in vars(m):
                m._sgl_gate = gate
                m.forward = MethodType(_decoder_resnet_forward, m)
            count += 2
    if (
        type(getattr(module, "conv_norm_out", None)) is nn.GroupNorm
        and isinstance(getattr(module, "conv_act", None), nn.SiLU)
        and _fusable(module.conv_norm_out)
    ):
        module.conv_norm_out = FusedGroupNormSiLU(module.conv_norm_out, gate)
        module.conv_act = nn.Identity()
        count += 1
    if vectorize_conv_bias:
        _mark_gn_stats_emitters(module)
    return count


def _gn_stats_emit_ok(module: nn.Module) -> bool:
    guards = getattr(module, "_sgl_gn_stats_guards", None)
    if not guards:
        return False
    if (
        nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
    ):
        return False
    return not any(m._forward_hooks or m._forward_pre_hooks for m in guards)


def _mark_gn_stats_emitters(decoder) -> None:
    """Mark ResNet / upsampler exits whose immediate consumer is FusedGroupNormSiLU."""
    up_blocks = getattr(decoder, "up_blocks", None)
    if not up_blocks:
        return
    # mid_block's last resnet feeds up_blocks[0].resnets[0].norm1
    mid_block = getattr(decoder, "mid_block", None)
    mid_resnets = getattr(mid_block, "resnets", None) if mid_block is not None else None
    first_up_resnets = getattr(up_blocks[0], "resnets", None)
    if (
        mid_resnets
        and first_up_resnets
        and type(getattr(first_up_resnets[0], "norm1", None)) is FusedGroupNormSiLU
    ):
        # Skip mid_resnets[0] if it is followed by Attention (len > 1).
        mid_resnets[-1]._sgl_gn_stats_guards = (
            mid_resnets[-1],
            mid_block,
            up_blocks[0],
            first_up_resnets[0],
            first_up_resnets[0].norm1,
        )

    out_norm = getattr(decoder, "conv_norm_out", None)
    has_fused_out_norm = type(out_norm) is FusedGroupNormSiLU
    for bi, blk in enumerate(up_blocks):
        resnets = getattr(blk, "resnets", None) or ()
        upsamplers = getattr(blk, "upsamplers", None) or ()
        for ri in range(len(resnets) - 1):
            next_r = resnets[ri + 1]
            if type(getattr(next_r, "norm1", None)) is FusedGroupNormSiLU:
                resnets[ri]._sgl_gn_stats_guards = (
                    resnets[ri],
                    next_r,
                    next_r.norm1,
                )
        if upsamplers:
            next_blk = up_blocks[bi + 1] if bi + 1 < len(up_blocks) else None
            next_resnets = (
                getattr(next_blk, "resnets", None) if next_blk is not None else None
            )
            if (
                next_resnets
                and type(getattr(next_resnets[0], "norm1", None)) is FusedGroupNormSiLU
                and isinstance(upsamplers[-1], FusedUpsample2xConv2d)
            ):
                upsamplers[-1]._sgl_gn_stats_guards = (
                    upsamplers[-1],
                    blk,
                    next_blk,
                    next_resnets[0],
                    next_resnets[0].norm1,
                )
        elif resnets:
            if bi + 1 < len(up_blocks):
                next_blk = up_blocks[bi + 1]
                next_resnets = getattr(next_blk, "resnets", None)
                if (
                    next_resnets
                    and type(getattr(next_resnets[0], "norm1", None))
                    is FusedGroupNormSiLU
                ):
                    resnets[-1]._sgl_gn_stats_guards = (
                        resnets[-1],
                        blk,
                        next_blk,
                        next_resnets[0],
                        next_resnets[0].norm1,
                    )
            elif has_fused_out_norm:
                resnets[-1]._sgl_gn_stats_guards = (
                    resnets[-1],
                    blk,
                    out_norm,
                )


# ---------------------------------------------------------------------------
# Fuse B: nearest-2x upsample + Conv2d(3x3, p1) == ConvTranspose2d(k4, s2, p1)
# ---------------------------------------------------------------------------


class FusedUpsample2xConv2d(nn.Module):
    """ConvTranspose2d(k4, s2, p1) equivalent of diffusers Upsample2D
    (nearest-2x interpolate + Conv2d(3x3, p1)); the kernel is summed lazily
    in fp32 on first use. Gate off runs the original Upsample2D bit-for-bit.
    """

    def __init__(
        self,
        upsample: nn.Module,
        gate: VaeFastPathGate,
        *,
        vectorize_conv_bias: bool = False,
    ) -> None:
        super().__init__()
        # Keep ``conv`` registered directly on the wrapper so parameter names
        # remain ``...upsamplers.N.conv.*``. The unregistered original module
        # is retained only to run its exact lossless forward implementation.
        object.__setattr__(self, "_orig", upsample)
        self.conv = upsample.conv
        self.channels = upsample.channels
        self._sgl_gate = gate
        self._vectorize_conv_bias = vectorize_conv_bias
        self._sgl_gn_stats_guards = ()
        register_weight_fold(self)

    def forward(self, hidden_states, output_size=None, *args, **kwargs):
        if (
            not self._sgl_gate.enabled
            or output_size is not None
            or hidden_states.shape[1] != self.channels
        ):
            return self._orig(hidden_states, output_size=output_size)
        conv = self.conv
        w = folded_upsample_weight(self, conv)
        if (
            self._vectorize_conv_bias
            and conv.bias is not None
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and hidden_states.is_cuda
            and hidden_states.dtype in _VECTORIZED_CONV_BIAS_DTYPES
            and not (
                torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") != hidden_states.dtype
            )
        ):
            out = F.conv_transpose2d(hidden_states, w, None, stride=2, padding=1)
            if _gn_stats_emit_ok(self) and can_use_conv_bias_epilogue_gn_stats(
                out, conv.bias, None
            ):
                out, stats = conv_bias_epilogue_gn_stats(
                    out, conv.bias, None, inplace=True
                )
                self._sgl_gate.set_gn_stats(out, stats)
                return out
            if can_use_conv_bias_epilogue(out, conv.bias, None):
                return conv_bias_epilogue(out, conv.bias, None, inplace=True)
            out.add_(conv.bias.to(out.dtype).view(1, -1, 1, 1))
            return out
        return F.conv_transpose2d(hidden_states, w, conv.bias, stride=2, padding=1)


def _install_fused_upsample(
    decoder,
    upsample_cls,
    gate: VaeFastPathGate,
    *,
    vectorize_conv_bias: bool = False,
) -> int:
    count = 0
    for blk in decoder.up_blocks:
        upsamplers = getattr(blk, "upsamplers", None)
        if not upsamplers:
            continue
        for i, up in enumerate(upsamplers):
            if type(up) is not upsample_cls:
                continue
            if (
                up.use_conv
                and not up.use_conv_transpose
                and up.interpolate
                and up.norm is None
                and up.name == "conv"
                and can_fold_upsample_conv(up.conv)
            ):
                upsamplers[i] = FusedUpsample2xConv2d(
                    up, gate, vectorize_conv_bias=vectorize_conv_bias
                )
                count += 1
    return count


# ---------------------------------------------------------------------------
# Fuse C: layout-safe single-head attention forward with the V/proj fold
# ---------------------------------------------------------------------------


def _attn_fast_forward(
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
        or hidden_states.ndim != 4
    ):
        # Lossless requests (and anything unexpected) run the stock
        # diffusers path; the decoder layout is NCHW in that case.
        return type(self).forward(
            self,
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            temb=temb,
            **cross_attention_kwargs,
        )

    residual = hidden_states
    batch_size, channels, height, width = hidden_states.shape
    # Free view: with the gate enabled the decoder runs in channels_last.
    hs = hidden_states.permute(0, 2, 3, 1).reshape(batch_size, height * width, channels)

    if self.group_norm is not None:
        gn = self.group_norm
        if can_use_group_norm_silu_rows(hs, gn.weight, gn.bias, gn.num_groups):
            hs = group_norm_silu_rows(
                hs, gn.weight, gn.bias, gn.num_groups, gn.eps, apply_silu=False
            )
        else:
            hs = gn(hs.transpose(1, 2)).transpose(1, 2)

    query = self.to_q(hs)
    key = self.to_k(hs)
    value = F.linear(hs, *folded_vproj(self))

    out = None
    if (
        self._sgl_wide_attention
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and query.ndim == 3
        and query.shape[0] >= 1
        and query.shape[1] >= 4096
        and query.shape[2] == 512
        and query.is_cuda
        and all(
            t.shape == query.shape
            and t.device == query.device
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            for t in (query, key, value)
        )
        and not torch.cuda.is_current_stream_capturing()
    ):
        from sglang.kernels.ops.diffusion.attention.flux2_vae import (
            try_flux2_vae_attention,
        )

        out = try_flux2_vae_attention(query, key, value)
    if out is None:
        out = F.scaled_dot_product_attention(
            query.unsqueeze(1), key.unsqueeze(1), value.unsqueeze(1)
        ).squeeze(1)
    out = out.to(query.dtype)
    out = self.to_out[1](out)  # dropout (identity in eval)

    # The permuted view has channels_last strides, matching the residual.
    out = out.reshape(batch_size, height, width, channels).permute(0, 3, 1, 2)
    if self.residual_connection:
        out = out + residual
    return out / self.rescale_output_factor


def _attn_fast_compatible(m, attn_cls, processor_cls) -> bool:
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
        # The V/proj fold needs both biases present.
        and m.to_v.bias is not None
        and m.to_out[0].bias is not None
    )


# ---------------------------------------------------------------------------
# channels_last layout dispatch (swapped at decode entry to match the gate)
# ---------------------------------------------------------------------------


def _decoder_layout_forward(self, *args, **kwargs):
    want_cl = self._sgl_gate.enabled
    if want_cl != self._sgl_channels_last:
        # Layout swaps are pure permutations of the parameter memory (values
        # are bit-identical), so flipping back to contiguous restores the
        # baseline NCHW cuDNN kernel selection exactly.
        self.to(
            memory_format=(torch.channels_last if want_cl else torch.contiguous_format)
        )
        self._sgl_channels_last = want_cl
        logger.debug(
            "%s: decoder switched to %s layout.",
            self._sgl_label,
            "channels_last (NHWC)" if want_cl else "contiguous (NCHW)",
        )
    return type(self).forward(self, *args, **kwargs)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _install_decoder_fast_paths(
    vae: nn.Module,
    label: str,
    *,
    vectorize_conv_bias: bool = False,
    wide_attention: bool = False,
) -> nn.Module:
    """Install the quality-gated fast paths on a diffusers ``Decoder`` VAE."""
    from diffusers.models.attention_processor import Attention, AttnProcessor2_0
    from diffusers.models.resnet import ResnetBlock2D
    from diffusers.models.upsampling import Upsample2D

    if getattr(vae, "_spatial_parallel_decode_enabled", False):
        logger.info(
            "%s: spatial-parallel decode enabled; skipping CUDA decoder fast paths.",
            label,
        )
        return vae
    if not _HAS_TRITON:
        # aten GroupNorm is ~2x slower on NHWC tensors than on NCHW, so the
        # channels_last fast path is only a net win with the Triton
        # GroupNorm+SiLU fuse (measured: 97 -> 141 ms at 1024^2 with
        # channels_last alone vs 97 -> 29 ms with both).
        logger.warning(
            "%s: Triton unavailable; skipping CUDA decoder fast paths.", label
        )
        return vae

    decoder = vae.decoder
    attn_modules = [
        m
        for m in decoder.modules()
        if _attn_fast_compatible(m, Attention, AttnProcessor2_0)
    ]
    n_attn_total = sum(1 for m in decoder.modules() if isinstance(m, Attention))
    if len(attn_modules) != n_attn_total:
        # AttnProcessor2_0 `.view`s the 4D activation, which is illegal on
        # channels_last tensors; without a layout-safe rewrite for every
        # attention block the layout switch cannot be applied (fail closed).
        logger.warning(
            "%s: %d/%d attention blocks lack a layout-safe rewrite; "
            "skipping CUDA decoder fast paths.",
            label,
            n_attn_total - len(attn_modules),
            n_attn_total,
        )
        return vae

    gate = VaeFastPathGate()
    decoder._sgl_gate = gate
    decoder._sgl_label = label
    decoder._sgl_channels_last = False
    decoder.forward = MethodType(_decoder_layout_forward, decoder)
    n_up = _install_fused_upsample(
        decoder, Upsample2D, gate, vectorize_conv_bias=vectorize_conv_bias
    )
    for m in attn_modules:
        m._sgl_gate = gate
        m._sgl_wide_attention = wide_attention
        register_weight_fold(m)
        m.forward = MethodType(_attn_fast_forward, m)
    n_norm = _install_norm_silu(
        decoder, ResnetBlock2D, gate, vectorize_conv_bias=vectorize_conv_bias
    )
    register_vae_fast_path_gate(vae, gate)
    if torch.version.hip is not None:
        # without it MIOpen returns NCHW, so every fused GroupNorm+SiLU declines
        os.environ.setdefault("PYTORCH_MIOPEN_SUGGEST_NHWC", "1")
    logger.info(
        "%s: installed quality-gated decoder fast paths "
        "(channels_last dispatch, %d fused upsamplers, %d fast attention "
        "blocks, %d GroupNorm+SiLU fusions).",
        label,
        n_up,
        len(attn_modules),
        n_norm,
    )
    return vae


def maybe_optimize_flux2_vae(vae: nn.Module) -> nn.Module:
    """Install the CUDA FLUX.2 VAE encoder and decoder fast paths."""
    from diffusers.models.autoencoders.vae import Decoder, Encoder
    from diffusers.models.resnet import ResnetBlock2D

    from sglang.kernels.arch import current_arch
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_flux2 import (
        AutoencoderKLFlux2,
    )

    if not isinstance(vae, AutoencoderKLFlux2) or type(vae.decoder) is not Decoder:
        return vae
    if _HAS_TRITON and type(vae.encoder) is Encoder and current_arch().is_sm(12, 0):
        gate = VaeFastPathGate()
        if _install_norm_silu(vae.encoder, ResnetBlock2D, gate):
            register_vae_fast_path_gate(vae.encoder, gate)
            vae.supports_fast_encode = True
    arch = current_arch()
    return _install_decoder_fast_paths(
        vae,
        "FLUX.2 VAE",
        vectorize_conv_bias=arch.is_sm_at_least(10),
        wide_attention=arch.is_sm_at_least(10),
    )


def maybe_optimize_autoencoder_kl(vae: nn.Module) -> nn.Module:
    """Install the quality-gated CUDA fast paths on the generic
    ``AutoencoderKL`` decoder (FLUX.1 / Z-Image / SD3)."""
    from diffusers.models.autoencoders.vae import Decoder

    from sglang.kernels.arch import current_arch
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder import AutoencoderKL

    if not isinstance(vae, AutoencoderKL) or type(vae.decoder) is not Decoder:
        return vae
    return _install_decoder_fast_paths(
        vae,
        "AutoencoderKL VAE",
        vectorize_conv_bias=current_arch().is_sm_at_least(10),
        wide_attention=current_arch().is_sm_at_least(10),
    )
