# SPDX-License-Identifier: Apache-2.0
"""CUDA fast path for the Wan-family VAE decoders (AutoencoderKLWan and the
Qwen-Image VAE, which is the Wan 2.1 VAE under other class names).

Fuses every decoder ``WanRMS_norm -> SiLU`` chain into one Triton kernel on
the channels_last_3d layout. Wrappers are installed once at VAE load and
dispatch on a decode-scoped :class:`VaeFastPathGate`: ``quality="lossless"``
and ``quality="high"`` run the fused kernel (not bitwise-identical to aten,
hence gated). The ``"exact"`` path preserves aten's normalization reduction
and fuses its post-ops after first-sight exactness verification. The Wan
encoder takes only that exact path: its latents seed the sampler.
Install is all-or-nothing and fail-closed, per decoder and per encoder.
"""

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
    register_weight_fold,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

try:
    from sglang.kernels.ops.diffusion import (
        BitExactFusionGate,
        can_use_conv_bias_epilogue,
        can_use_nearest_upsample_nhwc,
        can_use_wan_norm_silu_post,
        can_use_wan_rmsnorm_silu,
        conv_bias_epilogue,
        nearest_upsample_nhwc,
        wan_norm_silu_post,
        wan_rmsnorm_silu,
    )

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    bits = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    return a.dtype == b.dtype and torch.equal(a.view(bits), b.view(bits))


class FusedWanRMSNormSiLU(nn.Module):
    """Quality-gated full fusion or lossless post-op fusion.

    Unsupported inputs and ``torch.compile`` use the original op chain.
    """

    def __init__(self, norm: nn.Module, gate: VaeFastPathGate) -> None:
        super().__init__()
        # Keep the norm's parameters registered directly on the wrapper so
        # parameter names stay `...norm1.gamma` (weight transfer and
        # state_dict load match by name).
        self.gamma = norm.gamma
        self.bias = norm.bias
        self.scale = float(norm.scale)
        self._sgl_gate = gate
        self._post_gate = BitExactFusionGate(
            "Wan norm+SiLU post-ops", per_signature=True
        )

    def forward(
        self, x: torch.Tensor, conv_bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``conv_bias`` is a preceding conv's deferred bias (see
        ``WanCausalConv3d._conv_with_epilogue``): folded into the fused kernel
        when the gate is on, otherwise applied first with aten's arithmetic."""
        if self._sgl_gate.enabled and not torch.compiler.is_compiling():
            bias = self.bias if isinstance(self.bias, torch.Tensor) else None
            if can_use_wan_rmsnorm_silu(x, self.gamma, bias, conv_bias):
                return wan_rmsnorm_silu(
                    x, self.gamma, bias, rms_scale=self.scale, conv_bias=conv_bias
                )
        if conv_bias is not None:
            if not torch.compiler.is_compiling() and can_use_conv_bias_epilogue(
                x, conv_bias
            ):
                x = conv_bias_epilogue(x, conv_bias)  # bit-exact, vectorised
            else:
                x = x + conv_bias.to(x.dtype).view(1, -1, 1, 1, 1)
        if (
            not torch.compiler.is_compiling()
            and not self._post_gate.disabled
            and x.is_cuda
            and not torch.is_grad_enabled()
            and x.ndim == 5
            and x.dtype in (torch.float32, torch.bfloat16)
            and (isinstance(self.bias, torch.Tensor) or self.bias == 0.0)
        ):
            # Outside autocast a BF16 activation keeps a BF16 norm, and every
            # op of the chain rounds to BF16.
            half_chain = x.dtype == torch.bfloat16 and not torch.is_autocast_enabled(
                "cuda"
            )
            # Every element takes the same ops whatever the sizes, so exactness
            # depends only on the dtypes and on which layout the kernel runs.
            sig = (x.device, x.dtype, x.is_contiguous(), self.gamma.dtype, half_chain)
            verified = self._post_gate.is_verified(sig)
            if verified or not torch.cuda.is_current_stream_capturing():
                # Keep this outside the custom op: CUDA autocast promotes the
                # native norm to FP32, including for BF16 VAE activations.
                denominator = x.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
                bias = self.bias if isinstance(self.bias, torch.Tensor) else None
                if can_use_wan_norm_silu_post(x, denominator, self.gamma, bias):
                    try:
                        out = wan_norm_silu_post(
                            x, denominator, self.gamma, bias, scale=self.scale
                        )
                        if verified:
                            return out
                        ref = F.silu(
                            (x / denominator) * self.scale * self.gamma + self.bias
                        )
                        return self._post_gate.accept_or_fallback(
                            out,
                            ref,
                            sig=sig,
                            equal=_bits_equal,
                            logger=logger,
                        )
                    except Exception as exc:
                        self._post_gate.on_exception(exc, logger=logger)
                # Unsupported layouts/dtypes still reuse the native reduction.
                return F.silu((x / denominator) * self.scale * self.gamma + self.bias)
        # WanRMS_norm.forward (channel-first) + SiLU, same ops in the same
        # order, so the off-path stays bit-identical.
        return F.silu(F.normalize(x, dim=1) * self.scale * self.gamma + self.bias)


class GatedChannelsLastUpsample(nn.Module):
    """Wan-style ``Resample`` upsample that keeps the decoder channels_last.

    ``Resample.forward`` reaches its 2D ``Upsample -> Conv2d`` through
    ``x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)``. On a channels_last_3d
    tensor with ``b * t == 1`` that view keeps a degenerate batch stride which
    ``is_contiguous(channels_last)`` accepts but aten's
    ``suggest_memory_format`` does not, so the upsample and the conv2d run
    their NCHW kernels (cuDNN converts back and forth internally) and every
    up block starts with an NCDHW tensor that the fused RMSNorm+SiLU cannot
    take. With the gate on, re-express the same memory with canonical NHWC
    strides (a pure view) so the conv2d runs channels_last end-to-end. The
    NHWC conv2d is not guaranteed to pick the same cuDNN algorithm as the NCHW
    one, so the stride canonicalisation stays behind the quality gate; with
    the gate off the layout is left exactly as the eager module sees it.

    The upsample itself then runs the Triton ``nearest_upsample_nhwc`` gather
    (bit-exact vs ``nn.Upsample`` for integer factors) instead of aten's
    ``upsample_nearest2d_nhwc`` kernel, which is several times slower than
    its NCHW sibling on the same bytes.
    """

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
        # ``is_contiguous(channels_last)`` guarantees every dim of size > 1
        # already has its canonical stride; only size-1 dims (the merged
        # batch dim here) can carry a stray one, and their stride is never
        # used to address memory. So ``as_strided`` to the canonical strides
        # is a pure re-labelling of the same elements, for any batch size.
        if (
            self._sgl_gate.enabled
            and x.stride() != canonical
            and x.is_contiguous(memory_format=torch.channels_last)
        ):
            x = x.as_strided(x.shape, canonical)
        # The predicate admits exactly the inputs on which aten itself would
        # run its NHWC kernel and return a dense channels_last tensor, so the
        # Triton gather is a layout- and value-identical replacement: it runs
        # on the exact path too (the gate only controls the stride
        # canonicalisation above).
        if up.size is None and can_use_nearest_upsample_nhwc(
            x, up.scale_factor, up.mode
        ):
            return nearest_upsample_nhwc(x, up.scale_factor)
        return up(x)


def _install_module_gates(
    decoder: nn.Module, gate: VaeFastPathGate, module_classes: tuple[type, ...]
) -> int:
    """Hand the gate to layout-sensitive modules that consult ``_sgl_gate`` in
    their own forward: the ``Resample`` (channels_last_3d ``upsample3d`` frame
    interleave, see ``resample_forward``) and the attention block (residual
    operand order, so the sum keeps the channels_last_3d layout)."""
    count = 0
    for m in decoder.modules():
        if type(m) in module_classes:
            m._sgl_gate = gate
            count += 1
    return count


def _is_plain_silu(act: object) -> bool:
    return isinstance(act, nn.SiLU) and not act.inplace


def _norm_fusable(norm: object, wan_rms_norm_cls: type) -> bool:
    return (
        type(norm) is wan_rms_norm_cls
        and getattr(norm, "channel_first", False)
        and isinstance(getattr(norm, "gamma", None), torch.Tensor)
    )


def _install_norm_silu(
    decoder: nn.Module,
    gate: VaeFastPathGate,
    *,
    residual_block_cls: tuple[type, ...],
    rms_norm_cls: type,
    label: str,
) -> int | None:
    """Wrap every decoder ``RMS_norm -> SiLU`` chain; ``None`` = fail closed.

    ``residual_block_cls`` / ``rms_norm_cls`` name the model's own Wan-style
    residual block and channel-first RMSNorm (``WanResidualBlock`` /
    ``WanRMS_norm`` or their Qwen-Image twins).
    """
    res_blocks = [m for m in decoder.modules() if isinstance(m, residual_block_cls)]
    eligible = [
        m
        for m in res_blocks
        if type(m) in residual_block_cls
        and _is_plain_silu(m.nonlinearity)
        and _norm_fusable(m.norm1, rms_norm_cls)
        and _norm_fusable(m.norm2, rms_norm_cls)
    ]
    if len(eligible) != len(res_blocks):
        logger.warning(
            "%s: %d/%d residual blocks non-standard; skipping fast path.",
            label,
            len(res_blocks) - len(eligible),
            len(res_blocks),
        )
        return None
    if not (
        _norm_fusable(getattr(decoder, "norm_out", None), rms_norm_cls)
        and _is_plain_silu(getattr(decoder, "nonlinearity", None))
    ):
        logger.warning("%s: non-standard output head; skipping fast path.", label)
        return None

    count = 0
    for m in eligible:
        m.norm1 = FusedWanRMSNormSiLU(m.norm1, gate)
        m.norm2 = FusedWanRMSNormSiLU(m.norm2, gate)
        m.nonlinearity = nn.Identity()
        count += 2
    decoder.norm_out = FusedWanRMSNormSiLU(decoder.norm_out, gate)
    decoder.nonlinearity = nn.Identity()
    return count + 1


def _install_channels_last_upsample(
    decoder: nn.Module, gate: VaeFastPathGate, upsample_cls: type
) -> int:
    """Wrap the 2D nearest upsample of every ``Resample`` (index 0 of its
    ``resample`` Sequential, no parameters, so state_dict names are kept)."""
    count = 0
    for m in decoder.modules():
        seq = getattr(m, "resample", None)
        if (
            isinstance(seq, nn.Sequential)
            and len(seq) >= 1
            and type(seq[0]) is upsample_cls
        ):
            seq[0] = GatedChannelsLastUpsample(seq[0], gate)
            count += 1
    return count


def maybe_optimize_wan_vae(vae: nn.Module) -> nn.Module:
    """Install the CUDA Wan VAE fast paths: quality-gated decoder, exact encoder."""
    from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
        AutoencoderKLWan,
        WanAttentionBlock,
        WanCausalConv3d,
        WanDecoder3d,
        WanDistAttentionBlock,
        WanDistResample,
        WanDistResidualBlock,
        WanResample,
        WanResidualBlock,
        WanRMS_norm,
        WanUpsample,
    )

    if not isinstance(vae, AutoencoderKLWan):
        return vae
    # the spatial-parallel blocks only swap in halo-exchanging convs
    residual_block_cls = (WanResidualBlock, WanDistResidualBlock)
    # the exact post-op kernel is NVIDIA-only
    if _HAS_TRITON and vae.config.load_encoder and torch.version.hip is None:
        _install_exact_encoder_norm_silu(
            vae.encoder,
            residual_block_cls=residual_block_cls,
            rms_norm_cls=WanRMS_norm,
            label="Wan VAE encoder",
        )
    return _maybe_optimize_wan_family_vae(
        vae,
        decoder_cls=WanDecoder3d,
        residual_block_cls=residual_block_cls,
        rms_norm_cls=WanRMS_norm,
        upsample_cls=WanUpsample,
        gated_module_classes=(
            WanCausalConv3d,
            WanResample,
            WanDistResample,
            WanAttentionBlock,
            WanDistAttentionBlock,
        ),
        label="Wan VAE",
    )


def _install_exact_encoder_norm_silu(
    encoder: nn.Module,
    *,
    residual_block_cls: tuple[type, ...],
    rms_norm_cls: type,
    label: str,
) -> None:
    n_norm = _install_norm_silu(
        encoder,
        VaeFastPathGate(),
        residual_block_cls=residual_block_cls,
        rms_norm_cls=rms_norm_cls,
        label=label,
    )
    if n_norm is not None:
        logger.info(
            "%s: installed exact fast path (%d RMSNorm+SiLU fusions).", label, n_norm
        )


class FusedWanUpsample2xConv(nn.Sequential):
    """``Resample.resample`` (nearest[-exact] 2x, conv3x3 p1) as one ConvTranspose2d(k4, s2, p1) under the gate.

    Preserves child indices (``0`` upsample, ``1`` conv) so checkpoint parameter
    names remain unchanged. Falls back to the original two-module chain when
    the gate is off.
    """

    def __init__(self, resample: nn.Sequential, gate: VaeFastPathGate) -> None:
        super().__init__(*resample.children())
        self._sgl_gate = gate
        register_weight_fold(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self[1]
        if not self._sgl_gate.enabled or x.dim() != 4 or torch.compiler.is_compiling():
            return super().forward(x)
        _, c, h, w = x.shape
        canonical = (h * w * c, 1, w * c, c)
        if x.stride() != canonical and x.is_contiguous(
            memory_format=torch.channels_last
        ):
            x = x.as_strided(x.shape, canonical)
        elif not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        weight = folded_upsample_weight(self, conv)
        if not weight.is_contiguous(memory_format=torch.channels_last):
            weight = weight.contiguous(memory_format=torch.channels_last)
        bias = conv.bias
        defer_epilogue = bias is not None and _HAS_TRITON and x.dtype == torch.bfloat16
        out = F.conv_transpose2d(
            x,
            weight,
            None if defer_epilogue else bias,
            stride=2,
            padding=1,
        )
        if defer_epilogue:
            if can_use_conv_bias_epilogue(out, bias):
                return conv_bias_epilogue(out, bias)
            return out + bias.to(out.dtype).view(1, -1, 1, 1)
        return out


def _install_fused_upsample2x_conv(
    decoder: nn.Module, gate: VaeFastPathGate, upsample_cls: type
) -> int:
    count = 0
    for m in decoder.modules():
        seq = getattr(m, "resample", None)
        if (
            isinstance(seq, nn.Sequential)
            and len(seq) == 2
            and type(seq[0]) is upsample_cls
            and seq[0].size is None
            and seq[0].scale_factor in (2, 2.0, (2, 2), (2.0, 2.0))
            and seq[0].mode in ("nearest", "nearest-exact")
            and can_fold_upsample_conv(seq[1])
        ):
            seq[0] = GatedChannelsLastUpsample(seq[0], gate)
            m.resample = FusedWanUpsample2xConv(seq, gate)
            count += 1
    return count


def maybe_optimize_qwen_image_vae(vae: nn.Module) -> nn.Module:
    """Install the quality-gated CUDA Qwen-Image VAE decoder fast path.

    The Qwen-Image VAE is the Wan 2.1 VAE (same ``F.normalize``-based
    channel-first RMSNorm, same residual block layout), so it takes the same
    ``RMSNorm -> SiLU`` fusion under the same gate, plus T=1 Conv3d->Conv2d
    NHWC, fused 2x upsample conv, and tiled GEMM attention for head_dim=512.
    """
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage import (
        AutoencoderKLQwenImage,
        QwenImageAttentionBlock,
        QwenImageCausalConv3d,
        QwenImageDecoder3d,
        QwenImageResidualBlock,
        QwenImageRMS_norm,
        QwenImageUpsample,
    )

    if not isinstance(vae, AutoencoderKLQwenImage):
        return vae
    vae = _maybe_optimize_wan_family_vae(
        vae,
        decoder_cls=QwenImageDecoder3d,
        residual_block_cls=(QwenImageResidualBlock,),
        rms_norm_cls=QwenImageRMS_norm,
        upsample_cls=None,
        gated_module_classes=(QwenImageAttentionBlock,),
        label="Qwen-Image VAE",
    )
    gate = getattr(getattr(vae.decoder, "norm_out", None), "_sgl_gate", None)
    if gate is None:
        return vae
    n_conv2d = 0
    for mod in (vae.post_quant_conv, *vae.decoder.modules()):
        if type(mod) is QwenImageCausalConv3d:
            mod._sgl_gate = gate
            register_weight_fold(mod)
            n_conv2d += 1
    n_fused_up = _install_fused_upsample2x_conv(vae.decoder, gate, QwenImageUpsample)
    logger.info(
        "Qwen-Image VAE: installed T=1 fast path (%d Conv3d->Conv2d sites, "
        "%d fused 2x upsample convs).",
        n_conv2d,
        n_fused_up,
    )
    return vae


def _maybe_optimize_wan_family_vae(
    vae: nn.Module,
    *,
    decoder_cls: type,
    residual_block_cls: tuple[type, ...],
    rms_norm_cls: type,
    label: str,
    upsample_cls: type | None = None,
    gated_module_classes: tuple[type, ...] = (),
) -> nn.Module:
    decoder = getattr(vae, "decoder", None)
    if type(decoder) is not decoder_cls:
        return vae
    if not _HAS_TRITON:
        logger.warning("%s: Triton unavailable; skipping fast path.", label)
        return vae

    gate = VaeFastPathGate()
    n_norm = _install_norm_silu(
        decoder,
        gate,
        residual_block_cls=residual_block_cls,
        rms_norm_cls=rms_norm_cls,
        label=label,
    )
    if n_norm is None:
        return vae
    n_up = 0
    if upsample_cls is not None:
        n_up = _install_channels_last_upsample(decoder, gate, upsample_cls)
    if gated_module_classes:
        _install_module_gates(decoder, gate, gated_module_classes)
    register_vae_fast_path_gate(vae, gate)
    logger.info(
        "%s: installed quality-gated fast path (%d RMSNorm+SiLU fusions, "
        "%d channels_last upsamples).",
        label,
        n_norm,
        n_up,
    )
    return vae
