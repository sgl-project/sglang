import math
from collections.abc import Callable
from functools import lru_cache
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.activations import get_activation
from diffusers.models.autoencoders.vae import (
    DecoderOutput,
    DiagonalGaussianDistribution,
)
from diffusers.models.embeddings import PixArtAlphaCombinedTimestepSizeEmbeddings
from diffusers.models.modeling_outputs import AutoencoderKLOutput

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.multimodal_gen.configs.models.vaes.ltx_video import LTXVideoVAEConfig
from sglang.multimodal_gen.runtime.cache.conditioning import cached_vae_encode
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_decode_parallel_group_coordinator,
    get_decode_parallel_rank,
    get_decode_parallel_world_size,
)
from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    SpatialParallelConv3d,
    disable_spatial_parallel_decode,
    gather_and_trim_height,
    split_height_for_parallel_decode,
)
from sglang.multimodal_gen.runtime.models.vaes.common import (
    ParallelTiledVAE,
    can_install_spatial_shard_parallel_decode,
    should_run_spatial_shard_parallel_decode,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

_has_cuda_kernels = current_platform.is_cuda()
if _has_cuda_kernels:
    try:
        from sglang.kernels.ops.diffusion import (
            bias_unpatchify_ndhwc_to_ncdhw,
            can_use_conv_bias_epilogue,
            can_use_pad3d_ndhwc,
            can_use_pixel_norm_silu,
            can_use_pixel_norm_silu_pad3d_ndhwc,
            can_use_upsample3d_residual_ndhwc,
            conv_bias_epilogue,
            pad3d_ndhwc_replicate_reflect,
            pixel_norm_silu,
            pixel_norm_silu_pad3d_ndhwc,
            upsample3d_residual_ndhwc,
        )
    except ImportError:
        _has_cuda_kernels = False

if not _has_cuda_kernels:
    conv_bias_epilogue = None
    can_use_conv_bias_epilogue = None
    pixel_norm_silu = None
    can_use_pixel_norm_silu = None
    bias_unpatchify_ndhwc_to_ncdhw = None
    pad3d_ndhwc_replicate_reflect = None
    can_use_pad3d_ndhwc = None
    pixel_norm_silu_pad3d_ndhwc = None
    can_use_pixel_norm_silu_pad3d_ndhwc = None
    upsample3d_residual_ndhwc = None
    can_use_upsample3d_residual_ndhwc = None


def _lossless_gate_enabled(module: nn.Module) -> bool:
    gate = getattr(module, "_vae_fast_path_gate", None)
    return bool(gate is not None and gate.enabled)


if current_platform.is_cuda() or current_platform.is_npu():
    try:
        from sglang.kernels.ops.diffusion import (
            can_use_ltx2_pixel_norm_adaln_silu,
            ltx2_pixel_norm_adaln_silu,
        )
    except ImportError:  # pragma: no cover
        can_use_ltx2_pixel_norm_adaln_silu = None
        ltx2_pixel_norm_adaln_silu = None
else:
    can_use_ltx2_pixel_norm_adaln_silu = None
    ltx2_pixel_norm_adaln_silu = None

logger = init_logger(__name__)

# Bit-exact by construction; the gate only catches a platform whose aten
# dispatch differs from the one the kernel replays.
_NORM_SILU_FUSION = BitExactFusionGate(
    "LTX video VAE pixel norm + SiLU", per_signature=True
)


@lru_cache(maxsize=128)
def _is_channels_last_3d_stride(size: tuple[int, ...], stride: tuple[int, ...]) -> bool:
    if len(size) != 5:
        return False

    expected_stride = 1
    for dim in (1, 4, 3, 2, 0):
        if size[dim] == 0:
            return True
        if size[dim] == 1:
            continue
        if stride[dim] != expected_stride:
            return False
        expected_stride *= size[dim]
    return True


class PerChannelRMSNorm(nn.Module):
    """
    Per-pixel (per-location) RMS normalization layer.

    For each element along the chosen dimension, this layer normalizes the tensor by the root-mean-square of its values
    across that dimension:

        y = x / sqrt(mean(x^2, dim=dim, keepdim=True) + eps)
    """

    def __init__(self, channel_dim: int = 1, eps: float = 1e-8) -> None:
        """
        Args:
            channel_dim: Dimension along which to compute the RMS (typically channels).
            eps: Small constant added for numerical stability.
        """
        super().__init__()
        self.channel_dim = channel_dim
        self.eps = eps

    def forward(
        self, x: torch.Tensor, channel_dim: Optional[int] = None
    ) -> torch.Tensor:
        """
        Apply RMS normalization along the configured dimension.
        """
        if channel_dim is None:
            channel_dim = self.channel_dim
        # Compute mean of squared values along `channel_dim`, keep dimensions for
        # broadcasting. The override has to reach the reduction, not just the local.
        mean_sq = torch.mean(x**2, dim=channel_dim, keepdim=True)
        # Normalize by the root-mean-square (RMS).
        rms = torch.sqrt(mean_sq + self.eps)
        return x / rms


def _norm_chain_conv_dtype(x: torch.Tensor) -> Optional[torch.dtype]:
    """Dtype a conv reads ``silu(norm(x))`` in when the norm chain runs in fp32.

    Under autocast ``pow`` promotes ``x`` to fp32 and the conv casts the fp32
    activation to the autocast dtype. Without autocast only an fp32 ``x`` keeps
    the chain in fp32.
    """
    if torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
        return dtype if dtype in (torch.bfloat16, torch.float16) else None
    return torch.float32 if x.dtype == torch.float32 else None


# Like LTXCausalConv3d, but whether causal inference is performed can be specified at runtime
class LTX2VideoCausalConv3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int, int]] = 3,
        stride: Union[int, Tuple[int, int, int]] = 1,
        dilation: Union[int, Tuple[int, int, int]] = 1,
        groups: int = 1,
        spatial_padding_mode: str = "zeros",
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (
            kernel_size
            if isinstance(kernel_size, tuple)
            else (kernel_size, kernel_size, kernel_size)
        )

        dilation = dilation if isinstance(dilation, tuple) else (dilation, 1, 1)
        stride = stride if isinstance(stride, tuple) else (stride, stride, stride)
        height_pad = self.kernel_size[1] // 2
        width_pad = self.kernel_size[2] // 2
        padding = (0, height_pad, width_pad)

        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            self.kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            padding=padding,
            padding_mode=spatial_padding_mode,
        )

    def _weight_is_channels_last_3d(self) -> bool:
        w = self.conv.weight
        return _is_channels_last_3d_stride(tuple(w.size()), tuple(w.stride()))

    def _causal_temporal_pad_channels_last(
        self,
        x: torch.Tensor,
        left: int,
        right: int,
        left_pad: Optional[torch.Tensor] = None,
        right_pad: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Build the temporally-padded tensor directly in channels_last_3d so the
        # cuDNN NDHWC conv path is preserved. The single allocate-and-copy_ does
        # double duty (replication pad + layout fix) and avoids the expensive
        # contiguous->channels_last reconversion that repeat()+concatenate()
        # would otherwise force on the decode hot path. Numerically identical to
        # the repeat/concatenate path (replicate-edge == repeat-edge frame).
        b, c, t, h, w = x.shape
        out = torch.empty(
            (b, c, t + left + right, h, w),
            dtype=x.dtype,
            device=x.device,
            memory_format=torch.channels_last_3d,
        )
        out[:, :, left : left + t].copy_(x)
        if left:
            out[:, :, :left].copy_(x[:, :, :1] if left_pad is None else left_pad)
        if right:
            out[:, :, left + t :].copy_(
                x[:, :, -1:] if right_pad is None else right_pad
            )
        return out

    def _norm_silu_temporal_pad(
        self,
        hidden_states: torch.Tensor,
        norm: nn.Module,
        causal: bool,
        conv_cache: Optional[dict],
        cache_key: Optional[str],
    ) -> Optional[torch.Tensor]:
        """``silu(norm(hidden_states))`` written straight into this conv's
        temporally padded channels_last_3d input, in the dtype the conv reads.

        Bit-identical to the eager norm -> SiLU -> pad -> autocast cast chain:
        the fp32 activation is rounded once either way. ``None`` when the fused
        kernel does not apply.
        """
        if (
            pixel_norm_silu is None
            or type(norm) is not PerChannelRMSNorm
            or norm.channel_dim != 1
            or not hidden_states.is_cuda
        ):
            return None
        out_dtype = _norm_chain_conv_dtype(hidden_states)
        sig = (
            hidden_states.dtype,
            out_dtype,
            hidden_states.is_contiguous(memory_format=torch.channels_last_3d),
        )
        if out_dtype is None or not _NORM_SILU_FUSION.can_attempt(sig):
            return None

        time_kernel_size = self.kernel_size[0]
        if causal:
            left, right = time_kernel_size - 1, 0
        else:
            left = right = (time_kernel_size - 1) // 2
        use_cache = (
            causal and conv_cache is not None and cache_key is not None and left > 0
        )
        b, c, t, h, w = hidden_states.shape
        padded = torch.empty(
            (b, c, t + left + right, h, w),
            dtype=out_dtype,
            device=hidden_states.device,
            memory_format=torch.channels_last_3d,
        )
        body = padded[:, :, left : left + t]
        if not can_use_pixel_norm_silu(hidden_states, norm.eps, body):
            return None
        try:
            pixel_norm_silu(hidden_states, norm.eps, body)
        except Exception as exc:
            _NORM_SILU_FUSION.on_exception(exc, logger=logger)
            return None
        if not _NORM_SILU_FUSION.is_verified(sig):
            reference = F.silu(norm(hidden_states)).to(out_dtype)
            accepted = _NORM_SILU_FUSION.accept_or_fallback(
                body, reference, sig=sig, logger=logger
            )
            if accepted is not body:
                return None

        if left:
            prev = conv_cache.get(cache_key) if use_cache else None
            padded[:, :, :left].copy_(body[:, :, :1] if prev is None else prev)
        if right:
            padded[:, :, left + t :].copy_(body[:, :, -1:])
        if use_cache:
            conv_cache[cache_key] = padded[:, :, -left:].detach().clone()
        return padded

    def _norm_silu_pad3d_lossless(
        self,
        hidden_states: torch.Tensor,
        norm: nn.Module,
        causal: bool,
        conv_cache: Optional[dict],
        cache_key: Optional[str],
    ) -> Optional[tuple[torch.Tensor, bool]]:
        """Single-pass NDHWC PerChannelRMSNorm + SiLU + temporal-replicate +
        spatial-reflect pad (lossless tier). Returns ``(padded, spatially_padded)``."""
        if (
            pixel_norm_silu_pad3d_ndhwc is None
            or not _lossless_gate_enabled(self)
            or type(norm) is not PerChannelRMSNorm
            or norm.channel_dim != 1
            or type(self.conv) is not nn.Conv3d
            or not hidden_states.is_cuda
        ):
            return None
        conv = self.conv
        out_dtype = _norm_chain_conv_dtype(hidden_states)
        if out_dtype is None:
            if hidden_states.dtype in (torch.bfloat16, torch.float16) and (
                conv.weight.dtype == hidden_states.dtype
            ):
                out_dtype = hidden_states.dtype
            else:
                return None

        time_kernel_size = self.kernel_size[0]
        if causal:
            left, right = time_kernel_size - 1, 0
        else:
            left = right = (time_kernel_size - 1) // 2

        spatial_reflect = conv.padding_mode == "reflect"
        pad_h = conv.padding[1] if spatial_reflect else 0
        pad_w = conv.padding[2] if spatial_reflect else 0
        if not can_use_pixel_norm_silu_pad3d_ndhwc(
            hidden_states, norm.eps, out_dtype, left, right, pad_h, pad_w
        ):
            return None

        use_cache = (
            causal and conv_cache is not None and cache_key is not None and left > 0
        )
        prev = conv_cache.get(cache_key) if use_cache else None
        padded = pixel_norm_silu_pad3d_ndhwc(
            hidden_states,
            norm.eps,
            out_dtype,
            left,
            right,
            pad_h,
            pad_w,
            left_pad=prev,
        )
        if use_cache:
            h_end = padded.shape[3] - pad_h if pad_h else padded.shape[3]
            w_end = padded.shape[4] - pad_w if pad_w else padded.shape[4]
            conv_cache[cache_key] = (
                padded[:, :, -left:, pad_h:h_end, pad_w:w_end].detach().clone()
            )
        return padded, spatial_reflect

    def _conv_bias_residual(
        self,
        hidden_states: torch.Tensor,
        use_channels_last_pad: bool,
        residual: Optional[torch.Tensor],
        *,
        already_spatially_padded: bool = False,
    ) -> torch.Tensor:
        """``conv(hidden_states) [+ residual]`` on the temporally padded input.

        cuDNN does not fuse the bias: aten adds it with a broadcast ``add_``
        that is not vectorised on channels_last_3d outputs. Run the conv without
        bias and apply bias (and residual) in one pass with aten's arithmetic.
        """
        conv = self.conv
        if type(conv) is not nn.Conv3d:
            out = conv(hidden_states)
            return out if residual is None else out + residual

        reflect = (
            not already_spatially_padded
            and use_channels_last_pad
            and hidden_states.is_cuda
            and conv.padding_mode == "reflect"
        )
        if reflect:
            _, height_pad, width_pad = conv.padding
            if pad3d_ndhwc_replicate_reflect is not None and can_use_pad3d_ndhwc(
                hidden_states, 0, 0, height_pad, width_pad
            ):
                hidden_states = pad3d_ndhwc_replicate_reflect(
                    hidden_states, 0, 0, height_pad, width_pad
                )
            else:
                hidden_states = F.pad(
                    hidden_states.permute(0, 2, 3, 4, 1),
                    (0, 0, width_pad, width_pad, height_pad, height_pad),
                    mode="reflect",
                ).permute(0, 4, 1, 2, 3)

        zero_pad = reflect or already_spatially_padded

        def run(bias: Optional[torch.Tensor]) -> torch.Tensor:
            if zero_pad:
                return F.conv3d(
                    hidden_states,
                    conv.weight,
                    bias,
                    conv.stride,
                    0,
                    conv.dilation,
                    conv.groups,
                )
            return conv._conv_forward(hidden_states, conv.weight, bias)

        bias = conv.bias
        if (
            conv_bias_epilogue is None
            or bias is None
            or not hidden_states.is_cuda
            or not torch.backends.cudnn.enabled
            or torch.compiler.is_compiling()
        ):
            out = run(bias)
            return out if residual is None else out + residual

        # The conv output is a temporary this call owns: finish it in place,
        # like aten's bias ``add_``, instead of holding a second full output.
        out = run(None)
        if residual is not None and can_use_conv_bias_epilogue(out, bias, residual):
            return conv_bias_epilogue(out, bias, residual, inplace=True)
        if can_use_conv_bias_epilogue(out, bias):
            out = conv_bias_epilogue(out, bias, inplace=True)
        else:
            # Same ops aten runs inside conv3d: bias cast to the activation
            # dtype (autocast), fp32 add, one rounding.
            out = out.add_(bias.to(out.dtype).view(1, -1, 1, 1, 1))
        return out if residual is None else out + residual

    def forward(
        self,
        hidden_states: torch.Tensor,
        causal: bool = True,
        conv_cache: Optional[dict] = None,
        cache_key: Optional[str] = None,
        *,
        norm: Optional[nn.Module] = None,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``norm``: the conv input is ``silu(norm(hidden_states))``.
        ``residual``: added to the conv output."""
        time_kernel_size = self.kernel_size[0]
        use_channels_last_pad = (
            hidden_states.dim() == 5 and self._weight_is_channels_last_3d()
        )

        if norm is not None:
            if use_channels_last_pad and type(self.conv) is nn.Conv3d:
                fused = self._norm_silu_pad3d_lossless(
                    hidden_states, norm, causal, conv_cache, cache_key
                )
                if fused is not None:
                    padded, spatially_padded = fused
                    return self._conv_bias_residual(
                        padded,
                        use_channels_last_pad,
                        residual,
                        already_spatially_padded=spatially_padded,
                    )
                padded = self._norm_silu_temporal_pad(
                    hidden_states, norm, causal, conv_cache, cache_key
                )
                if padded is not None:
                    return self._conv_bias_residual(
                        padded, use_channels_last_pad, residual
                    )
            hidden_states = F.silu(norm(hidden_states))

        if (
            use_channels_last_pad
            and pad3d_ndhwc_replicate_reflect is not None
            and type(self.conv) is nn.Conv3d
            and self.conv.padding_mode == "reflect"
        ):
            left = time_kernel_size - 1 if causal else (time_kernel_size - 1) // 2
            right = 0 if causal else (time_kernel_size - 1) // 2
            _, pad_h, pad_w = self.conv.padding
            if can_use_pad3d_ndhwc(hidden_states, left, right, pad_h, pad_w):
                use_cache = (
                    causal
                    and conv_cache is not None
                    and cache_key is not None
                    and left > 0
                )
                prev = conv_cache.get(cache_key) if use_cache else None
                padded = pad3d_ndhwc_replicate_reflect(
                    hidden_states, left, right, pad_h, pad_w, left_pad=prev
                )
                if use_cache:
                    h_end = padded.shape[3] - pad_h if pad_h else padded.shape[3]
                    w_end = padded.shape[4] - pad_w if pad_w else padded.shape[4]
                    conv_cache[cache_key] = (
                        padded[:, :, -left:, pad_h:h_end, pad_w:w_end].detach().clone()
                    )
                return self._conv_bias_residual(
                    padded,
                    use_channels_last_pad,
                    residual,
                    already_spatially_padded=True,
                )

        if causal:
            left, right = time_kernel_size - 1, 0
            if conv_cache is not None and cache_key is not None and left:
                # Streaming: prepend the previous chunk's last (k-1) frames of the
                # PADDED conv input (first chunk: replicate frame 0, the "sink"),
                # then store the last (k-1) frames of THIS padded input for the next
                # chunk. Storing the padded tail (not the raw input) keeps exactly
                # k-1 frames even for short chunks. Left-pad k-1 with temporal pad 0 /
                # stride 1 keeps the output T invariant.
                prev = conv_cache.get(cache_key)
                if prev is None:
                    if use_channels_last_pad:
                        hidden_states = self._causal_temporal_pad_channels_last(
                            hidden_states, left, right
                        )
                    else:
                        pad_left = hidden_states[:, :, :1, :, :].repeat(
                            (1, 1, left, 1, 1)
                        )
                        hidden_states = torch.concatenate(
                            [pad_left, hidden_states], dim=2
                        )
                else:
                    pad_left = prev.to(
                        device=hidden_states.device, dtype=hidden_states.dtype
                    )
                    if use_channels_last_pad:
                        hidden_states = self._causal_temporal_pad_channels_last(
                            hidden_states, left, right, left_pad=pad_left
                        )
                    else:
                        hidden_states = torch.concatenate(
                            [pad_left, hidden_states], dim=2
                        )
                conv_cache[cache_key] = (
                    hidden_states[:, :, -left:, :, :].detach().clone()
                )
            else:
                if use_channels_last_pad:
                    hidden_states = self._causal_temporal_pad_channels_last(
                        hidden_states, left, right
                    )
                else:
                    pad_left = hidden_states[:, :, :1, :, :].repeat((1, 1, left, 1, 1))
                    hidden_states = torch.concatenate([pad_left, hidden_states], dim=2)
        else:
            left = right = (time_kernel_size - 1) // 2

            if use_channels_last_pad:
                hidden_states = self._causal_temporal_pad_channels_last(
                    hidden_states, left, right
                )
            else:
                pad_left = hidden_states[:, :, :1, :, :].repeat((1, 1, left, 1, 1))
                parts = [pad_left, hidden_states]
                if right:
                    parts.append(
                        hidden_states[:, :, -1:, :, :].repeat((1, 1, right, 1, 1))
                    )
                hidden_states = torch.concatenate(parts, dim=2)

        return self._conv_bias_residual(hidden_states, use_channels_last_pad, residual)


def _make_spatial_parallel_conv3d(conv: nn.Conv3d) -> SpatialParallelConv3d:
    spatial_conv = SpatialParallelConv3d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    )
    spatial_conv.weight = conv.weight
    spatial_conv.bias = conv.bias
    return spatial_conv


def _enable_ltx_decoder_spatial_parallel(decoder: nn.Module) -> None:
    for module in decoder.modules():
        if isinstance(module, LTX2VideoCausalConv3d) and type(module.conv) is nn.Conv3d:
            module.conv = _make_spatial_parallel_conv3d(module.conv)


# Like LTXVideoResnetBlock3d, but uses new causal Conv3d, normal Conv3d for the conv_shortcut, and the spatial padding
# mode is configurable
class LTX2VideoResnetBlock3d(nn.Module):
    r"""
    A 3D ResNet block used in the LTX 2.0 audiovisual model.

    Args:
        in_channels (`int`):
            Number of input channels.
        out_channels (`int`, *optional*):
            Number of output channels. If None, defaults to `in_channels`.
        dropout (`float`, defaults to `0.0`):
            Dropout rate.
        eps (`float`, defaults to `1e-6`):
            Epsilon value for normalization layers.
        elementwise_affine (`bool`, defaults to `False`):
            Whether to enable elementwise affinity in the normalization layers.
        non_linearity (`str`, defaults to `"swish"`):
            Activation function to use.
        conv_shortcut (bool, defaults to `False`):
            Whether or not to use a convolution shortcut.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        dropout: float = 0.0,
        eps: float = 1e-6,
        elementwise_affine: bool = False,
        non_linearity: str = "swish",
        inject_noise: bool = False,
        timestep_conditioning: bool = False,
        spatial_padding_mode: str = "zeros",
    ) -> None:
        super().__init__()

        out_channels = out_channels or in_channels

        self.nonlinearity = get_activation(non_linearity)

        self.norm1 = PerChannelRMSNorm()
        self.conv1 = LTX2VideoCausalConv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            spatial_padding_mode=spatial_padding_mode,
        )

        self.norm2 = PerChannelRMSNorm()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = LTX2VideoCausalConv3d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            spatial_padding_mode=spatial_padding_mode,
        )

        self.norm3 = None
        self.conv_shortcut = None
        if in_channels != out_channels:
            self.norm3 = nn.LayerNorm(
                in_channels, eps=eps, elementwise_affine=True, bias=True
            )
            # LTX 2.0 uses a normal nn.Conv3d here rather than LTXVideoCausalConv3d
            self.conv_shortcut = nn.Conv3d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=1,
            )

        self.per_channel_scale1 = None
        self.per_channel_scale2 = None
        if inject_noise:
            self.per_channel_scale1 = nn.Parameter(torch.zeros(in_channels, 1, 1))
            self.per_channel_scale2 = nn.Parameter(torch.zeros(in_channels, 1, 1))

        self.scale_shift_table = None
        if timestep_conditioning:
            self.scale_shift_table = nn.Parameter(
                torch.randn(4, in_channels) / in_channels**0.5
            )

    def forward(
        self,
        inputs: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        causal: bool = True,
        conv_cache: Optional[dict] = None,
        cache_key: Optional[str] = None,
    ) -> torch.Tensor:
        hidden_states = inputs
        # Without timestep conditioning each conv reads ``silu(norm(x))``
        # directly, so the conv can take the pair as a fused prologue.
        norm_in_conv = (
            pixel_norm_silu is not None
            and self.scale_shift_table is None
            and type(self.nonlinearity) is nn.SiLU
            and (self.dropout.p == 0.0 or not self.training)
        )

        shift_1 = scale_1 = shift_2 = scale_2 = None
        use_triton_norm = False
        if not norm_in_conv:
            gate = getattr(self, "_sgl_gate", None)
            use_triton_norm = (
                ltx2_pixel_norm_adaln_silu is not None
                and gate is not None
                and gate.enabled
                and (self.dropout.p == 0.0 or not self.training)
            )
            if self.scale_shift_table is not None:
                temb = (
                    temb.unflatten(1, (4, -1))
                    + self.scale_shift_table[None, ..., None, None, None]
                )
                shift_1, scale_1, shift_2, scale_2 = temb.unbind(dim=1)

            if use_triton_norm and can_use_ltx2_pixel_norm_adaln_silu(
                hidden_states, scale_1
            ):
                hidden_states = ltx2_pixel_norm_adaln_silu(
                    hidden_states, self.norm1.eps, scale_1, shift_1
                )
            else:
                hidden_states = self.norm1(hidden_states)
                if scale_1 is not None:
                    hidden_states = hidden_states * (1 + scale_1) + shift_1
                hidden_states = self.nonlinearity(hidden_states)
        hidden_states = self.conv1(
            hidden_states,
            causal=causal,
            conv_cache=conv_cache,
            cache_key=None if cache_key is None else f"{cache_key}.conv1",
            norm=self.norm1 if norm_in_conv else None,
        )

        if self.per_channel_scale1 is not None:
            spatial_shape = hidden_states.shape[-2:]
            spatial_noise = torch.randn(
                spatial_shape,
                generator=generator,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )[None]
            hidden_states = (
                hidden_states
                + (spatial_noise * self.per_channel_scale1)[None, :, None, ...]
            )

        if not norm_in_conv:
            if use_triton_norm and can_use_ltx2_pixel_norm_adaln_silu(
                hidden_states, scale_2
            ):
                hidden_states = ltx2_pixel_norm_adaln_silu(
                    hidden_states, self.norm2.eps, scale_2, shift_2
                )
            else:
                hidden_states = self.norm2(hidden_states)

                if self.scale_shift_table is not None:
                    hidden_states = hidden_states * (1 + scale_2) + shift_2

                hidden_states = self.nonlinearity(hidden_states)
                hidden_states = self.dropout(hidden_states)

        if self.norm3 is not None:
            inputs = self.norm3(inputs.movedim(1, -1)).movedim(-1, 1)

        if self.conv_shortcut is not None:
            inputs = self.conv_shortcut(inputs)

        # conv2 folds its bias and the residual add into one pass, unless noise
        # is injected in between.
        hidden_states = self.conv2(
            hidden_states,
            causal=causal,
            conv_cache=conv_cache,
            cache_key=None if cache_key is None else f"{cache_key}.conv2",
            norm=self.norm2 if norm_in_conv else None,
            residual=inputs if self.per_channel_scale2 is None else None,
        )

        if self.per_channel_scale2 is not None:
            spatial_shape = hidden_states.shape[-2:]
            spatial_noise = torch.randn(
                spatial_shape,
                generator=generator,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )[None]
            hidden_states = (
                hidden_states
                + (spatial_noise * self.per_channel_scale2)[None, :, None, ...]
            )
            hidden_states = hidden_states + inputs

        return hidden_states


# Like LTX 1.0 LTXVideoDownsampler3d, but uses new causal Conv3d
class LTXVideoDownsampler3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: Union[int, Tuple[int, int, int]] = 1,
        spatial_padding_mode: str = "zeros",
    ) -> None:
        super().__init__()

        self.stride = stride if isinstance(stride, tuple) else (stride, stride, stride)
        self.group_size = (
            in_channels * stride[0] * stride[1] * stride[2]
        ) // out_channels

        out_channels = out_channels // (
            self.stride[0] * self.stride[1] * self.stride[2]
        )

        self.conv = LTX2VideoCausalConv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=spatial_padding_mode,
        )

    def forward(self, hidden_states: torch.Tensor, causal: bool = True) -> torch.Tensor:
        hidden_states = torch.cat(
            [hidden_states[:, :, : self.stride[0] - 1], hidden_states], dim=2
        )

        residual = (
            hidden_states.unflatten(4, (-1, self.stride[2]))
            .unflatten(3, (-1, self.stride[1]))
            .unflatten(2, (-1, self.stride[0]))
        )
        residual = residual.permute(0, 1, 3, 5, 7, 2, 4, 6).flatten(1, 4)
        residual = residual.unflatten(1, (-1, self.group_size))
        residual = residual.mean(dim=2)

        hidden_states = self.conv(hidden_states, causal=causal)
        hidden_states = (
            hidden_states.unflatten(4, (-1, self.stride[2]))
            .unflatten(3, (-1, self.stride[1]))
            .unflatten(2, (-1, self.stride[0]))
        )
        hidden_states = hidden_states.permute(0, 1, 3, 5, 7, 2, 4, 6).flatten(1, 4)
        hidden_states = hidden_states + residual

        return hidden_states


# Like LTX 1.0 LTXVideoUpsampler3d, but uses new causal Conv3d
class LTXVideoUpsampler3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        stride: Union[int, Tuple[int, int, int]] = 1,
        residual: bool = False,
        upscale_factor: int = 1,
        spatial_padding_mode: str = "zeros",
    ) -> None:
        super().__init__()

        self.stride = stride if isinstance(stride, tuple) else (stride, stride, stride)
        self.residual = residual
        self.upscale_factor = upscale_factor

        out_channels = (
            in_channels * stride[0] * stride[1] * stride[2]
        ) // upscale_factor

        self.conv = LTX2VideoCausalConv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=spatial_padding_mode,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        causal: bool = True,
        conv_cache: Optional[dict] = None,
        cache_key: Optional[str] = None,
    ) -> torch.Tensor:
        batch_size, num_channels, num_frames, height, width = hidden_states.shape

        # The temporal pixel-shuffle expands 1 latent frame -> stride[0] sample
        # frames, then drops the first (stride[0]-1) frames as the causal "anchor".
        # Under chunking that drop must happen ONLY at the true clip start, else a
        # frame is lost at every chunk boundary. trim_start is read once and applied
        # to BOTH the residual and shuffle branches (mirrors the reference).
        trim_start = self.stride[0] - 1
        if conv_cache is not None and cache_key is not None:
            if conv_cache.get(f"{cache_key}.trim_applied", False):
                trim_start = 0
            else:
                conv_cache[f"{cache_key}.trim_applied"] = True

        conv_out = self.conv(
            hidden_states, causal=causal, conv_cache=conv_cache, cache_key=cache_key
        )
        residual_input = hidden_states if self.residual else None
        if (
            upsample3d_residual_ndhwc is not None
            and _lossless_gate_enabled(self)
            and can_use_upsample3d_residual_ndhwc(
                conv_out, residual_input, self.stride, self.upscale_factor, trim_start
            )
        ):
            return upsample3d_residual_ndhwc(
                conv_out, residual_input, self.stride, self.upscale_factor, trim_start
            )

        hidden_states = conv_out.reshape(
            batch_size,
            -1,
            self.stride[0],
            self.stride[1],
            self.stride[2],
            num_frames,
            height,
            width,
        )
        hidden_states = (
            hidden_states.permute(0, 1, 5, 2, 6, 3, 7, 4)
            .flatten(6, 7)
            .flatten(4, 5)
            .flatten(2, 3)
        )
        hidden_states = hidden_states[:, :, trim_start:]

        if residual_input is not None:
            residual = residual_input.reshape(
                batch_size,
                -1,
                self.stride[0],
                self.stride[1],
                self.stride[2],
                num_frames,
                height,
                width,
            )
            residual = (
                residual.permute(0, 1, 5, 2, 6, 3, 7, 4)
                .flatten(6, 7)
                .flatten(4, 5)
                .flatten(2, 3)
            )
            repeats = (
                self.stride[0] * self.stride[1] * self.stride[2]
            ) // self.upscale_factor
            residual = residual.repeat(1, repeats, 1, 1, 1)
            residual = residual[:, :, trim_start:]
            is_dense = hidden_states.is_contiguous() or hidden_states.is_contiguous(
                memory_format=torch.channels_last_3d
            )
            if (
                not torch.is_grad_enabled()
                and is_dense
                and hidden_states.dtype == residual.dtype
            ):
                hidden_states = hidden_states.add_(residual)
            else:
                hidden_states = hidden_states + residual

        return hidden_states


class LTX23PerChannelStatistics(nn.Module):
    def __init__(self, latent_channels: int) -> None:
        super().__init__()
        self.register_buffer("mean_of_means", torch.empty(latent_channels))
        self.register_buffer("std_of_means", torch.empty(latent_channels))

    def un_normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean = self.mean_of_means.view(1, -1, 1, 1, 1).to(x)
        std = self.std_of_means.view(1, -1, 1, 1, 1).to(x)
        return x * std + mean


# Like LTX 1.0 LTXVideo095DownBlock3D, but with the updated LTX2VideoResnetBlock3d
class LTX2VideoDownBlock3D(nn.Module):
    r"""
    Down block used in the LTXVideo model.

    Args:
        in_channels (`int`):
            Number of input channels.
        out_channels (`int`, *optional*):
            Number of output channels. If None, defaults to `in_channels`.
        num_layers (`int`, defaults to `1`):
            Number of resnet layers.
        dropout (`float`, defaults to `0.0`):
            Dropout rate.
        resnet_eps (`float`, defaults to `1e-6`):
            Epsilon value for normalization layers.
        resnet_act_fn (`str`, defaults to `"swish"`):
            Activation function to use.
        spatio_temporal_scale (`bool`, defaults to `True`):
            Whether or not to use a downsampling layer. If not used, output dimension would be same as input dimension.
            Whether or not to downsample across temporal dimension.
        is_causal (`bool`, defaults to `True`):
            Whether this layer behaves causally (future frames depend only on past frames) or not.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        num_layers: int = 1,
        dropout: float = 0.0,
        resnet_eps: float = 1e-6,
        resnet_act_fn: str = "swish",
        spatio_temporal_scale: bool = True,
        downsample_type: str = "conv",
        spatial_padding_mode: str = "zeros",
    ):
        super().__init__()

        out_channels = out_channels or in_channels

        resnets = []
        for _ in range(num_layers):
            resnets.append(
                LTX2VideoResnetBlock3d(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    dropout=dropout,
                    eps=resnet_eps,
                    non_linearity=resnet_act_fn,
                    spatial_padding_mode=spatial_padding_mode,
                )
            )
        self.resnets = nn.ModuleList(resnets)

        self.downsamplers = None
        if spatio_temporal_scale:
            self.downsamplers = nn.ModuleList()

            if downsample_type == "conv":
                self.downsamplers.append(
                    LTX2VideoCausalConv3d(
                        in_channels=in_channels,
                        out_channels=in_channels,
                        kernel_size=3,
                        stride=(2, 2, 2),
                        spatial_padding_mode=spatial_padding_mode,
                    )
                )
            elif downsample_type == "spatial":
                self.downsamplers.append(
                    LTXVideoDownsampler3d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        stride=(1, 2, 2),
                        spatial_padding_mode=spatial_padding_mode,
                    )
                )
            elif downsample_type == "temporal":
                self.downsamplers.append(
                    LTXVideoDownsampler3d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        stride=(2, 1, 1),
                        spatial_padding_mode=spatial_padding_mode,
                    )
                )
            elif downsample_type == "spatiotemporal":
                self.downsamplers.append(
                    LTXVideoDownsampler3d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        stride=(2, 2, 2),
                        spatial_padding_mode=spatial_padding_mode,
                    )
                )

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        causal: bool = True,
    ) -> torch.Tensor:
        r"""Forward method of the `LTXDownBlock3D` class."""

        for i, resnet in enumerate(self.resnets):
            hidden_states = resnet(hidden_states, temb, generator, causal=causal)

        if self.downsamplers is not None:
            for downsampler in self.downsamplers:
                hidden_states = downsampler(hidden_states, causal=causal)

        return hidden_states


# Adapted from diffusers.models.autoencoders.autoencoder_kl_cogvideox.CogVideoMidBlock3d
# Like LTX 1.0 LTXVideoMidBlock3d, but with the updated LTX2VideoResnetBlock3d
class LTX2VideoMidBlock3d(nn.Module):
    r"""
    A middle block used in the LTXVideo model.

    Args:
        in_channels (`int`):
            Number of input channels.
        num_layers (`int`, defaults to `1`):
            Number of resnet layers.
        dropout (`float`, defaults to `0.0`):
            Dropout rate.
        resnet_eps (`float`, defaults to `1e-6`):
            Epsilon value for normalization layers.
        resnet_act_fn (`str`, defaults to `"swish"`):
            Activation function to use.
        is_causal (`bool`, defaults to `True`):
            Whether this layer behaves causally (future frames depend only on past frames) or not.
    """

    def __init__(
        self,
        in_channels: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        resnet_eps: float = 1e-6,
        resnet_act_fn: str = "swish",
        inject_noise: bool = False,
        timestep_conditioning: bool = False,
        spatial_padding_mode: str = "zeros",
    ) -> None:
        super().__init__()

        self.time_embedder = None
        if timestep_conditioning:
            self.time_embedder = PixArtAlphaCombinedTimestepSizeEmbeddings(
                in_channels * 4, 0
            )

        resnets = []
        for _ in range(num_layers):
            resnets.append(
                LTX2VideoResnetBlock3d(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    dropout=dropout,
                    eps=resnet_eps,
                    non_linearity=resnet_act_fn,
                    inject_noise=inject_noise,
                    timestep_conditioning=timestep_conditioning,
                    spatial_padding_mode=spatial_padding_mode,
                )
            )
        self.resnets = nn.ModuleList(resnets)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        causal: bool = True,
        conv_cache: Optional[dict] = None,
        cache_key: Optional[str] = None,
    ) -> torch.Tensor:
        r"""Forward method of the `LTXMidBlock3D` class."""

        if self.time_embedder is not None:
            temb = self.time_embedder(
                timestep=temb.flatten(),
                resolution=None,
                aspect_ratio=None,
                batch_size=hidden_states.size(0),
                hidden_dtype=hidden_states.dtype,
            )
            temb = temb.view(hidden_states.size(0), -1, 1, 1, 1)

        for i, resnet in enumerate(self.resnets):
            hidden_states = resnet(
                hidden_states,
                temb,
                generator,
                causal=causal,
                conv_cache=conv_cache,
                cache_key=None if cache_key is None else f"{cache_key}.resnets.{i}",
            )

        return hidden_states


class LTX23VideoMidBlock3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        resnet_eps: float = 1e-6,
        resnet_act_fn: str = "swish",
        inject_noise: bool = False,
        timestep_conditioning: bool = False,
        spatial_padding_mode: str = "zeros",
    ) -> None:
        super().__init__()

        self.time_embedder = None
        if timestep_conditioning:
            self.time_embedder = PixArtAlphaCombinedTimestepSizeEmbeddings(
                in_channels * 4, 0
            )

        self.res_blocks = nn.ModuleList(
            [
                LTX2VideoResnetBlock3d(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    dropout=dropout,
                    eps=resnet_eps,
                    non_linearity=resnet_act_fn,
                    inject_noise=inject_noise,
                    timestep_conditioning=timestep_conditioning,
                    spatial_padding_mode=spatial_padding_mode,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
        causal: bool = True,
    ) -> torch.Tensor:
        if self.time_embedder is not None:
            temb = self.time_embedder(
                timestep=temb.flatten(),
                resolution=None,
                aspect_ratio=None,
                batch_size=hidden_states.size(0),
                hidden_dtype=hidden_states.dtype,
            )
            temb = temb.view(hidden_states.size(0), -1, 1, 1, 1)

        for res_block in self.res_blocks:
            hidden_states = res_block(hidden_states, temb, causal=causal)

        return hidden_states


# Like LTXVideoUpBlock3d but with no conv_in and the updated LTX2VideoResnetBlock3d
# Per-stage upsampling strides, selected by the decoder's `upsample_type`.
# LTX-2 upsamples every stage in 3D; LTX-2.5 mixes spatial- and temporal-only.
_UPSAMPLE_STRIDES: dict[str, tuple[int, int, int]] = {
    "spatial": (1, 2, 2),
    "temporal": (2, 1, 1),
    "spatiotemporal": (2, 2, 2),
}


class LTX2VideoUpBlock3d(nn.Module):
    r"""
    Up block used in the LTXVideo model.

    Args:
        in_channels (`int`):
            Number of input channels.
        out_channels (`int`, *optional*):
            Number of output channels. If None, defaults to `in_channels`.
        num_layers (`int`, defaults to `1`):
            Number of resnet layers.
        dropout (`float`, defaults to `0.0`):
            Dropout rate.
        resnet_eps (`float`, defaults to `1e-6`):
            Epsilon value for normalization layers.
        resnet_act_fn (`str`, defaults to `"swish"`):
            Activation function to use.
        spatio_temporal_scale (`bool`, defaults to `True`):
            Whether or not to use a downsampling layer. If not used, output dimension would be same as input dimension.
            Whether or not to downsample across temporal dimension.
        is_causal (`bool`, defaults to `True`):
            Whether this layer behaves causally (future frames depend only on past frames) or not.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        num_layers: int = 1,
        dropout: float = 0.0,
        resnet_eps: float = 1e-6,
        resnet_act_fn: str = "swish",
        spatio_temporal_scale: bool = True,
        upsample_type: str = "spatiotemporal",
        inject_noise: bool = False,
        timestep_conditioning: bool = False,
        upsample_residual: bool = False,
        upscale_factor: int = 1,
        spatial_padding_mode: str = "zeros",
    ):
        super().__init__()

        out_channels = out_channels or in_channels

        self.time_embedder = None
        if timestep_conditioning:
            self.time_embedder = PixArtAlphaCombinedTimestepSizeEmbeddings(
                in_channels * 4, 0
            )

        self.conv_in = None
        if in_channels != out_channels:
            self.conv_in = LTX2VideoResnetBlock3d(
                in_channels=in_channels,
                out_channels=out_channels,
                dropout=dropout,
                eps=resnet_eps,
                non_linearity=resnet_act_fn,
                inject_noise=inject_noise,
                timestep_conditioning=timestep_conditioning,
                spatial_padding_mode=spatial_padding_mode,
            )

        self.upsamplers = None
        if spatio_temporal_scale:
            self.upsamplers = nn.ModuleList(
                [
                    LTXVideoUpsampler3d(
                        out_channels * upscale_factor,
                        stride=_UPSAMPLE_STRIDES[upsample_type],
                        residual=upsample_residual,
                        upscale_factor=upscale_factor,
                        spatial_padding_mode=spatial_padding_mode,
                    )
                ]
            )

        resnets = []
        for _ in range(num_layers):
            resnets.append(
                LTX2VideoResnetBlock3d(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    dropout=dropout,
                    eps=resnet_eps,
                    non_linearity=resnet_act_fn,
                    inject_noise=inject_noise,
                    timestep_conditioning=timestep_conditioning,
                    spatial_padding_mode=spatial_padding_mode,
                )
            )
        self.resnets = nn.ModuleList(resnets)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        causal: bool = True,
        conv_cache: Optional[dict] = None,
        cache_key: Optional[str] = None,
    ) -> torch.Tensor:
        if self.conv_in is not None:
            hidden_states = self.conv_in(
                hidden_states,
                temb,
                generator,
                causal=causal,
                conv_cache=conv_cache,
                cache_key=None if cache_key is None else f"{cache_key}.conv_in",
            )

        if self.time_embedder is not None:
            temb = self.time_embedder(
                timestep=temb.flatten(),
                resolution=None,
                aspect_ratio=None,
                batch_size=hidden_states.size(0),
                hidden_dtype=hidden_states.dtype,
            )
            temb = temb.view(hidden_states.size(0), -1, 1, 1, 1)

        if self.upsamplers is not None:
            for j, upsampler in enumerate(self.upsamplers):
                hidden_states = upsampler(
                    hidden_states,
                    causal=causal,
                    conv_cache=conv_cache,
                    cache_key=(
                        None if cache_key is None else f"{cache_key}.upsamplers.{j}"
                    ),
                )

        for i, resnet in enumerate(self.resnets):
            hidden_states = resnet(
                hidden_states,
                temb,
                generator,
                causal=causal,
                conv_cache=conv_cache,
                cache_key=None if cache_key is None else f"{cache_key}.resnets.{i}",
            )

        return hidden_states


# Like LTX 1.0 LTXVideoEncoder3d but with different default args - the spatiotemporal downsampling pattern is
# different, as is the layers_per_block (the 2.0 VAE is bigger)
class LTX2VideoEncoder3d(nn.Module):
    r"""
    The `LTXVideoEncoder3d` layer of a variational autoencoder that encodes input video samples to its latent
    representation.

    Args:
        in_channels (`int`, defaults to 3):
            Number of input channels.
        out_channels (`int`, defaults to 128):
            Number of latent channels.
        block_out_channels (`Tuple[int, ...]`, defaults to `(256, 512, 1024, 2048)`):
            The number of output channels for each block.
        spatio_temporal_scaling (`Tuple[bool, ...], defaults to `(True, True, True, True)`:
            Whether a block should contain spatio-temporal downscaling layers or not.
        layers_per_block (`Tuple[int, ...]`, defaults to `(4, 6, 6, 2, 2)`):
            The number of layers per block.
        downsample_type (`Tuple[str, ...]`, defaults to `("spatial", "temporal", "spatiotemporal", "spatiotemporal")`):
            The spatiotemporal downsampling pattern per block. Per-layer values can be
                - `"spatial"` (downsample spatial dims by 2x)
                - `"temporal"` (downsample temporal dim by 2x)
                - `"spatiotemporal"` (downsample both spatial and temporal dims by 2x)
        patch_size (`int`, defaults to `4`):
            The size of spatial patches.
        patch_size_t (`int`, defaults to `1`):
            The size of temporal patches.
        resnet_norm_eps (`float`, defaults to `1e-6`):
            Epsilon value for ResNet normalization layers.
        is_causal (`bool`, defaults to `True`):
            Whether this layer behaves causally (future frames depend only on past frames) or not.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 128,
        block_out_channels: Tuple[int, ...] = (256, 512, 1024, 2048),
        down_block_types: Tuple[str, ...] = (
            "LTX2VideoDownBlock3D",
            "LTX2VideoDownBlock3D",
            "LTX2VideoDownBlock3D",
            "LTX2VideoDownBlock3D",
        ),
        spatio_temporal_scaling: Tuple[bool, ...] = (True, True, True, True),
        layers_per_block: Tuple[int, ...] = (4, 6, 6, 2, 2),
        downsample_type: Tuple[str, ...] = (
            "spatial",
            "temporal",
            "spatiotemporal",
            "spatiotemporal",
        ),
        patch_size: int = 4,
        patch_size_t: int = 1,
        resnet_norm_eps: float = 1e-6,
        is_causal: bool = True,
        spatial_padding_mode: str = "zeros",
    ):
        super().__init__()

        self.patch_size = patch_size
        self.patch_size_t = patch_size_t
        self.in_channels = in_channels * patch_size**2
        self.is_causal = is_causal

        output_channel = out_channels

        self.conv_in = LTX2VideoCausalConv3d(
            in_channels=self.in_channels,
            out_channels=output_channel,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=spatial_padding_mode,
        )

        # down blocks
        num_block_out_channels = len(block_out_channels)
        self.down_blocks = nn.ModuleList([])
        for i in range(num_block_out_channels):
            input_channel = output_channel
            output_channel = block_out_channels[i]

            if down_block_types[i] == "LTX2VideoDownBlock3D":
                down_block = LTX2VideoDownBlock3D(
                    in_channels=input_channel,
                    out_channels=output_channel,
                    num_layers=layers_per_block[i],
                    resnet_eps=resnet_norm_eps,
                    spatio_temporal_scale=spatio_temporal_scaling[i],
                    downsample_type=downsample_type[i],
                    spatial_padding_mode=spatial_padding_mode,
                )
            else:
                raise ValueError(f"Unknown down block type: {down_block_types[i]}")

            self.down_blocks.append(down_block)

        # mid block
        self.mid_block = LTX2VideoMidBlock3d(
            in_channels=output_channel,
            num_layers=layers_per_block[-1],
            resnet_eps=resnet_norm_eps,
            spatial_padding_mode=spatial_padding_mode,
        )

        # out
        self.norm_out = PerChannelRMSNorm()
        self.conv_act = nn.SiLU()
        self.conv_out = LTX2VideoCausalConv3d(
            in_channels=output_channel,
            out_channels=out_channels + 1,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=spatial_padding_mode,
        )

    def forward(
        self, hidden_states: torch.Tensor, causal: Optional[bool] = None
    ) -> torch.Tensor:
        r"""The forward method of the `LTXVideoEncoder3d` class."""

        p = self.patch_size
        p_t = self.patch_size_t

        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p
        post_patch_width = width // p
        causal = causal or self.is_causal

        hidden_states = hidden_states.reshape(
            batch_size,
            num_channels,
            post_patch_num_frames,
            p_t,
            post_patch_height,
            p,
            post_patch_width,
            p,
        )
        # Thanks for driving me insane with the weird patching order :(
        hidden_states = hidden_states.permute(0, 1, 3, 7, 5, 2, 4, 6).flatten(1, 4)
        hidden_states = self.conv_in(hidden_states, causal=causal)

        for down_block in self.down_blocks:
            hidden_states = down_block(hidden_states, causal=causal)

        hidden_states = self.mid_block(hidden_states, causal=causal)

        hidden_states = self.norm_out(hidden_states)
        hidden_states = self.conv_act(hidden_states)
        hidden_states = self.conv_out(hidden_states, causal=causal)

        last_channel = hidden_states[:, -1:]
        last_channel = last_channel.repeat(1, hidden_states.size(1) - 2, 1, 1, 1)
        hidden_states = torch.cat([hidden_states, last_channel], dim=1)

        return hidden_states


# Like LTX 1.0 LTXVideoDecoder3d, but has only 3 symmetric up blocks which are causal and residual with upsample_factor 2
def _apply_decoder_norm_out(
    hidden_states: torch.Tensor,
    norm_out: nn.Module,
    conv_act: nn.Module,
    time_embedder: Optional[nn.Module],
    scale_shift_table: Optional[nn.Parameter],
    temb: Optional[torch.Tensor],
    gate: Optional[object],
) -> torch.Tensor:
    shift = scale = None
    if time_embedder is not None:
        # Under autocast, eager norm_out promotes hidden_states to fp32 before
        # time_embedder runs; pass the matching hidden_dtype once for both paths.
        embed_dtype = (
            torch.float32
            if torch.is_autocast_enabled(hidden_states.device.type)
            else hidden_states.dtype
        )
        temb_out = time_embedder(
            timestep=temb.flatten(),
            resolution=None,
            aspect_ratio=None,
            batch_size=hidden_states.size(0),
            hidden_dtype=embed_dtype,
        )
        temb_out = temb_out.view(hidden_states.size(0), -1, 1, 1, 1).unflatten(
            1, (2, -1)
        )
        temb_out = temb_out + scale_shift_table[None, ..., None, None, None]
        shift, scale = temb_out.unbind(dim=1)

    if (
        ltx2_pixel_norm_adaln_silu is not None
        and gate is not None
        and gate.enabled
        and can_use_ltx2_pixel_norm_adaln_silu(hidden_states, scale)
    ):
        return ltx2_pixel_norm_adaln_silu(hidden_states, norm_out.eps, scale, shift)

    hidden_states = norm_out(hidden_states)
    if scale is not None:
        hidden_states = hidden_states * (1 + scale) + shift
    return conv_act(hidden_states)


class LTX2VideoDecoder3d(nn.Module):
    r"""
    The `LTXVideoDecoder3d` layer of a variational autoencoder that decodes its latent representation into an output
    sample.

    Args:
        in_channels (`int`, defaults to 128):
            Number of latent channels.
        out_channels (`int`, defaults to 3):
            Number of output channels.
        block_out_channels (`Tuple[int, ...]`, defaults to `(128, 256, 512, 512)`):
            The number of output channels for each block.
        spatio_temporal_scaling (`Tuple[bool, ...], defaults to `(True, True, True, False)`:
            Whether a block should contain spatio-temporal upscaling layers or not.
        layers_per_block (`Tuple[int, ...]`, defaults to `(4, 3, 3, 3, 4)`):
            The number of layers per block.
        patch_size (`int`, defaults to `4`):
            The size of spatial patches.
        patch_size_t (`int`, defaults to `1`):
            The size of temporal patches.
        resnet_norm_eps (`float`, defaults to `1e-6`):
            Epsilon value for ResNet normalization layers.
        is_causal (`bool`, defaults to `False`):
            Whether this layer behaves causally (future frames depend only on past frames) or not.
        timestep_conditioning (`bool`, defaults to `False`):
            Whether to condition the model on timesteps.
    """

    def __init__(
        self,
        in_channels: int = 128,
        out_channels: int = 3,
        block_out_channels: Tuple[int, ...] = (256, 512, 1024),
        spatio_temporal_scaling: Tuple[bool, ...] = (True, True, True),
        layers_per_block: Tuple[int, ...] = (5, 5, 5, 5),
        patch_size: int = 4,
        patch_size_t: int = 1,
        resnet_norm_eps: float = 1e-6,
        is_causal: bool = False,
        inject_noise: Tuple[bool, ...] = (False, False, False),
        timestep_conditioning: bool = False,
        upsample_residual: Tuple[bool, ...] = (True, True, True),
        upsample_factor: Tuple[bool, ...] = (2, 2, 2),
        upsample_type: Tuple[str, ...] | None = None,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__()

        self.patch_size = patch_size
        self.patch_size_t = patch_size_t
        self.out_channels = out_channels * patch_size**2
        self.is_causal = is_causal

        if upsample_type is None:
            upsample_type = ("spatiotemporal",) * len(block_out_channels)

        block_out_channels = tuple(reversed(block_out_channels))
        spatio_temporal_scaling = tuple(reversed(spatio_temporal_scaling))
        layers_per_block = tuple(reversed(layers_per_block))
        inject_noise = tuple(reversed(inject_noise))
        upsample_residual = tuple(reversed(upsample_residual))
        upsample_factor = tuple(reversed(upsample_factor))
        # Deliberately not reversed: upstream indexes `upsample_type` in
        # decoder order, the sibling lists in encoder order.
        output_channel = block_out_channels[0]

        self.conv_in = LTX2VideoCausalConv3d(
            in_channels=in_channels,
            out_channels=output_channel,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=spatial_padding_mode,
        )

        self.mid_block = LTX2VideoMidBlock3d(
            in_channels=output_channel,
            num_layers=layers_per_block[0],
            resnet_eps=resnet_norm_eps,
            inject_noise=inject_noise[0],
            timestep_conditioning=timestep_conditioning,
            spatial_padding_mode=spatial_padding_mode,
        )

        # up blocks
        num_block_out_channels = len(block_out_channels)
        self.up_blocks = nn.ModuleList([])
        for i in range(num_block_out_channels):
            input_channel = output_channel // upsample_factor[i]
            output_channel = block_out_channels[i] // upsample_factor[i]

            up_block = LTX2VideoUpBlock3d(
                in_channels=input_channel,
                out_channels=output_channel,
                num_layers=layers_per_block[i + 1],
                resnet_eps=resnet_norm_eps,
                spatio_temporal_scale=spatio_temporal_scaling[i],
                upsample_type=upsample_type[i],
                inject_noise=inject_noise[i + 1],
                timestep_conditioning=timestep_conditioning,
                upsample_residual=upsample_residual[i],
                upscale_factor=upsample_factor[i],
                spatial_padding_mode=spatial_padding_mode,
            )

            self.up_blocks.append(up_block)

        # out
        self.norm_out = PerChannelRMSNorm()
        self.conv_act = nn.SiLU()
        self.conv_out = LTX2VideoCausalConv3d(
            in_channels=output_channel,
            out_channels=self.out_channels,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=spatial_padding_mode,
        )

        # timestep embedding
        self.time_embedder = None
        self.scale_shift_table = None
        self.timestep_scale_multiplier = None
        if timestep_conditioning:
            self.timestep_scale_multiplier = nn.Parameter(
                torch.tensor(1000.0, dtype=torch.float32)
            )
            self.time_embedder = PixArtAlphaCombinedTimestepSizeEmbeddings(
                output_channel * 2, 0
            )
            self.scale_shift_table = nn.Parameter(
                torch.randn(2, output_channel) / output_channel**0.5
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
        causal: Optional[bool] = None,
        conv_cache: Optional[dict] = None,
    ) -> torch.Tensor:
        causal = causal or self.is_causal
        _ck = (lambda k: k) if conv_cache is not None else (lambda k: None)

        hidden_states = self.conv_in(
            hidden_states,
            causal=causal,
            conv_cache=conv_cache,
            cache_key=_ck("conv_in"),
        )

        if self.timestep_scale_multiplier is not None:
            temb = temb * self.timestep_scale_multiplier

        hidden_states = self.mid_block(
            hidden_states,
            temb,
            causal=causal,
            conv_cache=conv_cache,
            cache_key=_ck("mid_block"),
        )

        for i, up_block in enumerate(self.up_blocks):
            hidden_states = up_block(
                hidden_states,
                temb,
                causal=causal,
                conv_cache=conv_cache,
                cache_key=_ck(f"up_blocks.{i}"),
            )

        norm_in_conv = (
            pixel_norm_silu is not None
            and self.time_embedder is None
            and type(self.conv_act) is nn.SiLU
        )
        if not norm_in_conv:
            hidden_states = _apply_decoder_norm_out(
                hidden_states,
                self.norm_out,
                self.conv_act,
                self.time_embedder,
                self.scale_shift_table,
                temb,
                getattr(self, "_sgl_gate", None),
            )

        p = self.patch_size
        p_t = self.patch_size_t

        # Pad the 48 output channels to 64 to keep SM90 cuDNN on WGMMA.
        conv_out_mod = self.conv_out.conv
        can_pad_conv_out = (
            norm_in_conv
            and bias_unpatchify_ndhwc_to_ncdhw is not None
            and _lossless_gate_enabled(self)
            and type(conv_out_mod) is nn.Conv3d
            and hidden_states.is_cuda
            and hidden_states.dim() == 5
            and current_arch().is_sm(9, 0)
            and conv_out_mod.out_channels % 64 != 0
            and conv_out_mod.out_channels % (p_t * p * p) == 0
            and conv_out_mod.padding_mode == "reflect"
            and self.conv_out._weight_is_channels_last_3d()
            and not torch.compiler.is_compiling()
            and not (torch.is_grad_enabled() and hidden_states.requires_grad)
        )
        if can_pad_conv_out:
            fused = self.conv_out._norm_silu_pad3d_lossless(
                hidden_states, self.norm_out, causal, conv_cache, _ck("conv_out")
            )
            if fused is not None:
                padded, spatially_padded = fused
                if spatially_padded:
                    w = conv_out_mod.weight
                    c_out_orig = w.shape[0]
                    c_out_pad = ((c_out_orig + 63) // 64) * 64
                    w_pad = torch.empty(
                        (c_out_pad, *w.shape[1:]),
                        dtype=w.dtype,
                        device=w.device,
                        memory_format=torch.channels_last_3d,
                    )
                    w_pad[c_out_orig:].zero_()
                    w_pad[:c_out_orig].copy_(w)
                    raw_out = F.conv3d(
                        padded,
                        w_pad,
                        None,
                        conv_out_mod.stride,
                        0,
                        conv_out_mod.dilation,
                        conv_out_mod.groups,
                    )
                    return bias_unpatchify_ndhwc_to_ncdhw(
                        raw_out,
                        conv_out_mod.bias,
                        out_channels=c_out_orig // (p_t * p * p),
                        patch_size_t=p_t,
                        patch_size=p,
                    )
        hidden_states = self.conv_out(
            hidden_states,
            causal=causal,
            conv_cache=conv_cache,
            cache_key=_ck("conv_out"),
            norm=self.norm_out if norm_in_conv else None,
        )

        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        hidden_states = hidden_states.reshape(
            batch_size, -1, p_t, p, p, num_frames, height, width
        )
        hidden_states = (
            hidden_states.permute(0, 1, 5, 2, 6, 4, 7, 3)
            .flatten(6, 7)
            .flatten(4, 5)
            .flatten(2, 3)
        )

        return hidden_states


def _make_ltx23_decoder_block(
    block_name: str,
    block_config: dict,
    in_channels: int,
    resnet_norm_eps: float,
    timestep_conditioning: bool,
    spatial_padding_mode: str,
) -> tuple[nn.Module, int]:
    out_channels = in_channels
    if block_name == "res_x":
        block = LTX23VideoMidBlock3d(
            in_channels=in_channels,
            num_layers=int(block_config["num_layers"]),
            resnet_eps=resnet_norm_eps,
            timestep_conditioning=timestep_conditioning,
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "res_x_y":
        out_channels = in_channels // int(block_config.get("multiplier", 2))
        block = LTX2VideoResnetBlock3d(
            in_channels=in_channels,
            out_channels=out_channels,
            eps=resnet_norm_eps,
            timestep_conditioning=False,
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "compress_time":
        out_channels = in_channels // int(block_config.get("multiplier", 1))
        block = LTXVideoUpsampler3d(
            in_channels=in_channels,
            stride=(2, 1, 1),
            residual=False,
            upscale_factor=int(block_config.get("multiplier", 1)),
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "compress_space":
        out_channels = in_channels // int(block_config.get("multiplier", 1))
        block = LTXVideoUpsampler3d(
            in_channels=in_channels,
            stride=(1, 2, 2),
            residual=False,
            upscale_factor=int(block_config.get("multiplier", 1)),
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "compress_all":
        out_channels = in_channels // int(block_config.get("multiplier", 1))
        block = LTXVideoUpsampler3d(
            in_channels=in_channels,
            stride=(2, 2, 2),
            residual=bool(block_config.get("residual", False)),
            upscale_factor=int(block_config.get("multiplier", 1)),
            spatial_padding_mode=spatial_padding_mode,
        )
    else:
        raise ValueError(f"Unsupported LTX-2.3 decoder block: {block_name}")

    return block, out_channels


class LTX23VideoDecoder3d(nn.Module):
    def __init__(
        self,
        in_channels: int = 128,
        out_channels: int = 3,
        decoder_blocks: tuple[tuple[str, dict], ...] = (),
        patch_size: int = 4,
        patch_size_t: int = 1,
        resnet_norm_eps: float = 1e-6,
        is_causal: bool = False,
        timestep_conditioning: bool = False,
        base_channels: int = 128,
        spatial_padding_mode: str = "zeros",
    ) -> None:
        super().__init__()

        self.patch_size = patch_size
        self.patch_size_t = patch_size_t
        self.out_channels = out_channels * patch_size**2
        self.is_causal = is_causal
        self.per_channel_statistics = LTX23PerChannelStatistics(in_channels)

        feature_channels = base_channels * 8
        self.conv_in = LTX2VideoCausalConv3d(
            in_channels=in_channels,
            out_channels=feature_channels,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=spatial_padding_mode,
        )

        self.up_blocks = nn.ModuleList([])
        for block_name, block_params in reversed(tuple(decoder_blocks)):
            block_config = (
                {"num_layers": block_params}
                if isinstance(block_params, int)
                else dict(block_params)
            )
            block, feature_channels = _make_ltx23_decoder_block(
                block_name=block_name,
                block_config=block_config,
                in_channels=feature_channels,
                resnet_norm_eps=resnet_norm_eps,
                timestep_conditioning=timestep_conditioning,
                spatial_padding_mode=spatial_padding_mode,
            )
            self.up_blocks.append(block)

        self.norm_out = PerChannelRMSNorm()
        self.conv_act = nn.SiLU()
        self.conv_out = LTX2VideoCausalConv3d(
            in_channels=feature_channels,
            out_channels=self.out_channels,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=spatial_padding_mode,
        )

        self.time_embedder = None
        self.scale_shift_table = None
        self.timestep_scale_multiplier = None
        if timestep_conditioning:
            self.timestep_scale_multiplier = nn.Parameter(
                torch.tensor(1000.0, dtype=torch.float32)
            )
            self.time_embedder = PixArtAlphaCombinedTimestepSizeEmbeddings(
                feature_channels * 2, 0
            )
            self.scale_shift_table = nn.Parameter(
                torch.randn(2, feature_channels) / feature_channels**0.5
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
        causal: Optional[bool] = None,
    ) -> torch.Tensor:
        causal = self.is_causal if causal is None else causal

        hidden_states = self.per_channel_statistics.un_normalize(hidden_states)
        hidden_states = self.conv_in(hidden_states, causal=causal)

        if self.timestep_scale_multiplier is not None and temb is not None:
            temb = temb * self.timestep_scale_multiplier

        for up_block in self.up_blocks:
            if isinstance(up_block, LTX23VideoMidBlock3d):
                hidden_states = up_block(hidden_states, temb, causal=causal)
            elif isinstance(up_block, LTX2VideoResnetBlock3d):
                hidden_states = up_block(hidden_states, None, causal=causal)
            else:
                hidden_states = up_block(hidden_states, causal=causal)

        norm_in_conv = (
            pixel_norm_silu is not None
            and (self.time_embedder is None or temb is None)
            and type(self.conv_act) is nn.SiLU
        )
        if not norm_in_conv:
            hidden_states = _apply_decoder_norm_out(
                hidden_states,
                self.norm_out,
                self.conv_act,
                self.time_embedder if temb is not None else None,
                self.scale_shift_table,
                temb,
                getattr(self, "_sgl_gate", None),
            )
        hidden_states = self.conv_out(
            hidden_states,
            causal=causal,
            norm=self.norm_out if norm_in_conv else None,
        )

        p = self.patch_size
        p_t = self.patch_size_t
        batch_size, _, num_frames, height, width = hidden_states.shape
        hidden_states = hidden_states.reshape(
            batch_size, -1, p_t, p, p, num_frames, height, width
        )
        hidden_states = (
            hidden_states.permute(0, 1, 5, 2, 6, 4, 7, 3)
            .flatten(6, 7)
            .flatten(4, 5)
            .flatten(2, 3)
        )
        return hidden_states


class AutoencoderKLLTX2Video(ParallelTiledVAE):
    r"""
    A VAE model with KL loss for encoding videos into latents and decoding latent representations into videos.

    This model inherits from [`ModelMixin`]. Check the superclass documentation for it's generic methods implemented
    for all models (such as downloading or saving).
    """

    supports_decode_on_frames = True

    def __init__(self, config: LTXVideoVAEConfig):
        super().__init__(config=config)
        in_channels = config.arch_config.in_channels
        latent_channels = config.arch_config.latent_channels
        out_channels = config.arch_config.out_channels
        block_out_channels = config.arch_config.block_out_channels
        down_block_types = config.arch_config.down_block_types
        spatio_temporal_scaling = config.arch_config.spatio_temporal_scaling
        layers_per_block = config.arch_config.layers_per_block
        downsample_type = config.arch_config.downsample_type
        patch_size = config.arch_config.patch_size
        patch_size_t = config.arch_config.patch_size_t
        resnet_norm_eps = config.arch_config.resnet_norm_eps
        encoder_causal = config.arch_config.encoder_causal
        encoder_spatial_padding_mode = config.arch_config.encoder_spatial_padding_mode

        decoder_block_out_channels = config.arch_config.decoder_block_out_channels
        decoder_spatio_temporal_scaling = (
            config.arch_config.decoder_spatio_temporal_scaling
        )
        decoder_layers_per_block = config.arch_config.decoder_layers_per_block
        decoder_inject_noise = config.arch_config.decoder_inject_noise
        if isinstance(decoder_inject_noise, bool):
            decoder_inject_noise = (decoder_inject_noise,) * 4
        else:
            decoder_inject_noise = tuple(decoder_inject_noise)
        upsample_residual = config.arch_config.upsample_residual
        if isinstance(upsample_residual, bool):
            upsample_residual = (upsample_residual,) * 3
        else:
            upsample_residual = tuple(upsample_residual)
        upsample_factor = config.arch_config.upsample_factor
        if isinstance(upsample_factor, int):
            upsample_factor = (upsample_factor,) * 3
        else:
            upsample_factor = tuple(upsample_factor)
        upsample_type = config.arch_config.upsample_type
        if upsample_type is not None:
            upsample_type = tuple(upsample_type)
        timestep_conditioning = config.arch_config.timestep_conditioning
        use_ltx23_video_decoder = (
            str(config.arch_config.video_decoder_variant) == "ltx_2_3"
        )
        use_ltx23_condition_encoder = (
            str(config.arch_config.video_encoder_variant) == "ltx_2_3_condition"
        )
        self._use_ltx23_condition_encoder = use_ltx23_condition_encoder
        decoder_causal = config.arch_config.decoder_causal
        decoder_spatial_padding_mode = config.arch_config.decoder_spatial_padding_mode

        if use_ltx23_condition_encoder:
            from sglang.multimodal_gen.runtime.models.vaes.ltx_2_3_condition_encoder import (
                LTX23VideoConditionEncoder,
            )

            video_encoder_config = dict(
                config.arch_config.video_encoder_config
                or config.arch_config.video_decoder_config
            )
            if not video_encoder_config:
                raise ValueError(
                    "LTX-2.3 condition video encoder requires video_encoder_config "
                    "or video_decoder_config."
                )
            self.encoder = LTX23VideoConditionEncoder(video_encoder_config)
        else:
            self.encoder = LTX2VideoEncoder3d(
                in_channels,
                latent_channels,
                block_out_channels,
                down_block_types,
                spatio_temporal_scaling,
                layers_per_block,
                downsample_type,
                patch_size,
                patch_size_t,
                resnet_norm_eps,
                encoder_causal,
                encoder_spatial_padding_mode,
            )

        if use_ltx23_video_decoder:
            video_decoder_config = dict(config.arch_config.video_decoder_config)
            if not video_decoder_config:
                raise ValueError(
                    "LTX-2.3 native video decoder requires video_decoder_config."
                )
            self.decoder = LTX23VideoDecoder3d(
                in_channels=latent_channels,
                out_channels=out_channels,
                decoder_blocks=tuple(video_decoder_config["decoder_blocks"]),
                patch_size=int(video_decoder_config.get("patch_size", patch_size)),
                patch_size_t=patch_size_t,
                resnet_norm_eps=resnet_norm_eps,
                is_causal=bool(
                    video_decoder_config.get("causal_decoder", decoder_causal)
                ),
                timestep_conditioning=bool(
                    video_decoder_config.get(
                        "timestep_conditioning", timestep_conditioning
                    )
                ),
                base_channels=int(
                    video_decoder_config.get("decoder_base_channels", 128)
                ),
                spatial_padding_mode=str(
                    video_decoder_config.get(
                        "spatial_padding_mode", decoder_spatial_padding_mode
                    )
                ),
            )
        else:
            self.decoder = LTX2VideoDecoder3d(
                in_channels=latent_channels,
                out_channels=out_channels,
                block_out_channels=decoder_block_out_channels,
                spatio_temporal_scaling=decoder_spatio_temporal_scaling,
                layers_per_block=decoder_layers_per_block,
                patch_size=patch_size,
                patch_size_t=patch_size_t,
                resnet_norm_eps=resnet_norm_eps,
                is_causal=decoder_causal,
                inject_noise=decoder_inject_noise,
                timestep_conditioning=timestep_conditioning,
                upsample_residual=upsample_residual,
                upsample_factor=upsample_factor,
                upsample_type=upsample_type,
                spatial_padding_mode=decoder_spatial_padding_mode,
            )

        latents_mean = torch.zeros((latent_channels,), requires_grad=False)
        latents_std = torch.ones((latent_channels,), requires_grad=False)
        self.register_buffer("latents_mean", latents_mean, persistent=True)
        self.register_buffer("latents_std", latents_std, persistent=True)
        self._spatial_parallel_decode_enabled = False
        if can_install_spatial_shard_parallel_decode(self.config):
            _enable_ltx_decoder_spatial_parallel(self.decoder)
            self._spatial_parallel_decode_enabled = True

        self._fast_path_gate = VaeFastPathGate()
        register_vae_fast_path_gate(self, self._fast_path_gate)
        for mod in self.decoder.modules():
            if isinstance(
                mod,
                (
                    LTX2VideoCausalConv3d,
                    LTXVideoUpsampler3d,
                    LTX2VideoDecoder3d,
                    LTX23VideoDecoder3d,
                ),
            ):
                mod._vae_fast_path_gate = self._fast_path_gate

        # When decoding a batch of video latents at a time, one can save memory by slicing across the batch dimension
        # to perform decoding of a single video latent at a time.
        self.use_slicing = False

        # When decoding spatially large video latents, the memory requirement is very high. By breaking the video latent
        # frames spatially into smaller tiles and performing multiple forward passes for decoding, and then blending the
        # intermediate tiles together, the memory requirement can be lowered.
        self.use_tiling = False

        # Temporal tiling bounds memory when encoding or decoding long videos.
        self.use_framewise_encoding = False
        self.use_framewise_decoding = False

        # The minimal tile height and width for spatial tiling to be used
        self.tile_sample_min_height = 512
        self.tile_sample_min_width = 512
        self.tile_sample_min_num_frames = 16

        # The minimal distance between two spatial tiles
        self.tile_sample_stride_height = 448
        self.tile_sample_stride_width = 448
        self.tile_sample_stride_num_frames = 8

    def _should_use_spatial_parallel_decode(self, z: torch.Tensor) -> bool:
        return (
            self._spatial_parallel_decode_enabled
            and should_run_spatial_shard_parallel_decode(self.config, z)
        )

    def enable_tiling(
        self,
        tile_sample_min_height: Optional[int] = None,
        tile_sample_min_width: Optional[int] = None,
        tile_sample_min_num_frames: Optional[int] = None,
        tile_sample_stride_height: Optional[float] = None,
        tile_sample_stride_width: Optional[float] = None,
        tile_sample_stride_num_frames: Optional[float] = None,
    ) -> None:
        r"""
        Enable tiled VAE decoding. When this option is enabled, the VAE will split the input tensor into tiles to
        compute decoding and encoding in several steps. This is useful for saving a large amount of memory and to allow
        processing larger images.

        Args:
            tile_sample_min_height (`int`, *optional*):
                The minimum height required for a sample to be separated into tiles across the height dimension.
            tile_sample_min_width (`int`, *optional*):
                The minimum width required for a sample to be separated into tiles across the width dimension.
            tile_sample_stride_height (`int`, *optional*):
                The minimum amount of overlap between two consecutive vertical tiles. This is to ensure that there are
                no tiling artifacts produced across the height dimension.
            tile_sample_stride_width (`int`, *optional*):
                The stride between two consecutive horizontal tiles. This is to ensure that there are no tiling
                artifacts produced across the width dimension.
        """
        self.use_tiling = True
        self.tile_sample_min_height = (
            tile_sample_min_height or self.tile_sample_min_height
        )
        self.tile_sample_min_width = tile_sample_min_width or self.tile_sample_min_width
        self.tile_sample_min_num_frames = (
            tile_sample_min_num_frames or self.tile_sample_min_num_frames
        )
        self.tile_sample_stride_height = (
            tile_sample_stride_height or self.tile_sample_stride_height
        )
        self.tile_sample_stride_width = (
            tile_sample_stride_width or self.tile_sample_stride_width
        )
        self.tile_sample_stride_num_frames = (
            tile_sample_stride_num_frames or self.tile_sample_stride_num_frames
        )

    def _encode(self, x: torch.Tensor, causal: Optional[bool] = None) -> torch.Tensor:
        if self._use_ltx23_condition_encoder:
            return self.encoder(x)

        batch_size, num_channels, num_frames, height, width = x.shape

        if self.use_framewise_encoding and num_frames > self.tile_sample_min_num_frames:
            return self._temporal_tiled_encode(x, causal=causal)

        if self.use_tiling and (
            width > self.tile_sample_min_width or height > self.tile_sample_min_height
        ):
            return self.tiled_encode(x, causal=causal)

        enc = self.encoder(x, causal=causal)

        return enc

    @cached_vae_encode
    def encode(
        self, x: torch.Tensor, causal: Optional[bool] = None, return_dict: bool = True
    ) -> Union[AutoencoderKLOutput, Tuple[DiagonalGaussianDistribution]]:
        """
        Encode a batch of images into latents.

        Args:
            x (`torch.Tensor`): Input batch of images.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`~models.autoencoder_kl.AutoencoderKLOutput`] instead of a plain tuple.

        Returns:
                The latent representations of the encoded videos. If `return_dict` is True, a
                [`~models.autoencoder_kl.AutoencoderKLOutput`] is returned, otherwise a plain `tuple` is returned.
        """
        if self._use_ltx23_condition_encoder:
            if self.use_slicing and x.shape[0] > 1:
                encoded_slices = [
                    self._encode(x_slice, causal=causal) for x_slice in x.split(1)
                ]
                h = torch.cat(encoded_slices)
            else:
                h = self._encode(x, causal=causal)
            if not return_dict:
                return (h,)
            return DecoderOutput(sample=h)

        if self.use_slicing and x.shape[0] > 1:
            encoded_slices = [
                self._encode(x_slice, causal=causal) for x_slice in x.split(1)
            ]
            h = torch.cat(encoded_slices)
        else:
            h = self._encode(x, causal=causal)
        posterior = DiagonalGaussianDistribution(h)

        if not return_dict:
            return (posterior,)
        return AutoencoderKLOutput(latent_dist=posterior)

    def _decode(
        self,
        z: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
        causal: Optional[bool] = None,
        return_dict: bool = True,
        on_frames: Callable[[torch.Tensor], None] | None = None,
    ) -> Union[DecoderOutput, torch.Tensor]:
        num_frames = z.shape[2]
        tile_latent_min_num_frames = (
            self.tile_sample_min_num_frames // self.temporal_compression_ratio
        )

        if self.use_framewise_decoding and num_frames > tile_latent_min_num_frames:
            return self._temporal_tiled_decode(
                z, temb, causal=causal, return_dict=return_dict, on_frames=on_frames
            )

        dec = self._decode_spatial(z, temb, causal=causal)

        if not return_dict:
            return (dec,)

        return DecoderOutput(sample=dec)

    def _decode_spatial(
        self,
        z: torch.Tensor,
        temb: Optional[torch.Tensor],
        causal: Optional[bool] = None,
    ) -> torch.Tensor:
        tile_latent_min_height = (
            self.tile_sample_min_height // self.spatial_compression_ratio
        )
        tile_latent_min_width = (
            self.tile_sample_min_width // self.spatial_compression_ratio
        )
        use_tiles = self.use_tiling and (
            z.shape[-1] > tile_latent_min_width or z.shape[-2] > tile_latent_min_height
        )
        # tiling caps a rank at one tile's area at a time, so the height split
        # replaces it only when each rank's rows fit in one tile
        if self._should_use_spatial_parallel_decode(z) and (
            not use_tiles
            or math.ceil(z.shape[-2] / get_decode_parallel_world_size()) * z.shape[-1]
            <= tile_latent_min_height * tile_latent_min_width
        ):
            expected_height = (
                z.shape[-2] * self.config.arch_config.spatial_compression_ratio
            )
            z, expected_height = split_height_for_parallel_decode(
                z,
                expected_height=expected_height,
                world_size=get_decode_parallel_world_size(),
                rank=get_decode_parallel_rank(),
            )
            return gather_and_trim_height(
                self.decoder(z, temb, causal=causal), expected_height
            )
        # sharded convs exchange halo rows with the neighbour rank, so an unsplit
        # tensor must bypass them
        with disable_spatial_parallel_decode():
            if use_tiles:
                return self.tiled_decode(z, temb, causal=causal).sample
            return self.decoder(z, temb, causal=causal)

    def decode(
        self,
        z: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
        causal: Optional[bool] = None,
        return_dict: bool = True,
        on_frames: Callable[[torch.Tensor], None] | None = None,
    ) -> Union[DecoderOutput, torch.Tensor]:
        """
        Decode a batch of images.

        Args:
            z (`torch.Tensor`): Input batch of latent vectors.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`~models.vae.DecoderOutput`] instead of a plain tuple.

        Returns:
            [`~models.vae.DecoderOutput`] or `tuple`:
                If return_dict is True, a [`~models.vae.DecoderOutput`] is returned, otherwise a plain `tuple` is
                returned.
        """
        if self.use_slicing and z.shape[0] > 1:
            if temb is not None:
                if temb.ndim == 0 or temb.shape[0] == 1:
                    decoded_slices = [
                        self._decode(z_slice, temb, causal=causal).sample
                        for z_slice in z.split(1)
                    ]
                else:
                    decoded_slices = [
                        self._decode(z_slice, t_slice, causal=causal).sample
                        for z_slice, t_slice in zip(
                            z.split(1), temb.split(1), strict=True
                        )
                    ]
            else:
                decoded_slices = [
                    self._decode(z_slice, causal=causal).sample
                    for z_slice in z.split(1)
                ]
            decoded = torch.cat(decoded_slices)
        else:
            decoded = self._decode(z, temb, causal=causal, on_frames=on_frames).sample

        tile_latent_frames = (
            self.tile_sample_min_num_frames // self.temporal_compression_ratio
        )
        if on_frames is not None and not (
            self.use_framewise_decoding
            and z.shape[2] > tile_latent_frames
            and z.shape[0] == 1
        ):
            on_frames(decoded)

        if not return_dict:
            return (decoded,)

        return DecoderOutput(sample=decoded)

    def tiled_encode(
        self, x: torch.Tensor, causal: Optional[bool] = None
    ) -> torch.Tensor:
        r"""Encode a batch of images using a tiled encoder.

        Args:
            x (`torch.Tensor`): Input batch of videos.

        Returns:
            `torch.Tensor`:
                The latent representation of the encoded videos.
        """
        batch_size, num_channels, num_frames, height, width = x.shape
        latent_height = height // self.spatial_compression_ratio
        latent_width = width // self.spatial_compression_ratio

        tile_latent_min_height = (
            self.tile_sample_min_height // self.spatial_compression_ratio
        )
        tile_latent_min_width = (
            self.tile_sample_min_width // self.spatial_compression_ratio
        )
        tile_latent_stride_height = (
            self.tile_sample_stride_height // self.spatial_compression_ratio
        )
        tile_latent_stride_width = (
            self.tile_sample_stride_width // self.spatial_compression_ratio
        )

        blend_height = tile_latent_min_height - tile_latent_stride_height
        blend_width = tile_latent_min_width - tile_latent_stride_width

        # Split x into overlapping tiles and encode them separately.
        # The tiles have an overlap to avoid seams between tiles.
        rows = []
        for i in range(0, height, self.tile_sample_stride_height):
            row = []
            for j in range(0, width, self.tile_sample_stride_width):
                time = self.encoder(
                    x[
                        :,
                        :,
                        :,
                        i : i + self.tile_sample_min_height,
                        j : j + self.tile_sample_min_width,
                    ],
                    causal=causal,
                )

                row.append(time)
            rows.append(row)

        enc = self._merge_spatial_tiles(
            rows,
            blend_height,
            blend_width,
            tile_latent_stride_height,
            tile_latent_stride_width,
        )[:, :, :, :latent_height, :latent_width]
        return enc

    def tiled_decode(
        self,
        z: torch.Tensor,
        temb: Optional[torch.Tensor],
        causal: Optional[bool] = None,
        return_dict: bool = True,
    ) -> Union[DecoderOutput, torch.Tensor]:
        r"""
        Decode a batch of images using a tiled decoder.

        Args:
            z (`torch.Tensor`): Input batch of latent vectors.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~models.vae.DecoderOutput`] instead of a plain tuple.

        Returns:
            [`~models.vae.DecoderOutput`] or `tuple`:
                If return_dict is True, a [`~models.vae.DecoderOutput`] is returned, otherwise a plain `tuple` is
                returned.
        """

        batch_size, num_channels, num_frames, height, width = z.shape
        sample_height = height * self.spatial_compression_ratio
        sample_width = width * self.spatial_compression_ratio

        tile_latent_min_height = (
            self.tile_sample_min_height // self.spatial_compression_ratio
        )
        tile_latent_min_width = (
            self.tile_sample_min_width // self.spatial_compression_ratio
        )
        tile_latent_stride_height = (
            self.tile_sample_stride_height // self.spatial_compression_ratio
        )
        tile_latent_stride_width = (
            self.tile_sample_stride_width // self.spatial_compression_ratio
        )

        blend_height = self.tile_sample_min_height - self.tile_sample_stride_height
        blend_width = self.tile_sample_min_width - self.tile_sample_stride_width

        # Split z into overlapping tiles and decode them separately.
        # The tiles have an overlap to avoid seams between tiles.
        row_starts = range(0, height, tile_latent_stride_height)
        col_starts = range(0, width, tile_latent_stride_width)
        starts = [(i, j) for i in row_starts for j in col_starts]
        rank, world_size = self._tile_shard(len(starts))
        # rank r decodes tiles r, r + world_size, ...; each tile is decoded alone,
        # so the gathered set equals the one a single rank would decode
        tiles = [
            self.decoder(
                z[
                    :,
                    :,
                    :,
                    i : i + tile_latent_min_height,
                    j : j + tile_latent_min_width,
                ],
                temb,
                causal=causal,
            )
            for i, j in starts[rank::world_size]
        ]
        if world_size > 1:
            tiles = self._gather_tiles(
                tiles,
                [
                    (
                        min(tile_latent_min_height, height - i)
                        * self.spatial_compression_ratio,
                        min(tile_latent_min_width, width - j)
                        * self.spatial_compression_ratio,
                    )
                    for i, j in starts
                ],
                world_size,
            )
        rows = [
            tiles[r * len(col_starts) : (r + 1) * len(col_starts)]
            for r in range(len(row_starts))
        ]

        dec = self._merge_spatial_tiles(
            rows,
            blend_height,
            blend_width,
            self.tile_sample_stride_height,
            self.tile_sample_stride_width,
        )[:, :, :, :sample_height, :sample_width]

        if not return_dict:
            return (dec,)

        return DecoderOutput(sample=dec)

    def _tile_shard(self, num_tiles: int) -> tuple[int, int]:
        """`(rank, world_size)` the spatial tiles are split over, or `(0, 1)`.

        Every decode-parallel rank runs the decode once spatial parallel decode
        is installed, so without the split each of them decodes every tile.
        """
        if not self._spatial_parallel_decode_enabled:
            return 0, 1
        world_size = get_decode_parallel_world_size()
        if num_tiles < world_size:
            return 0, 1
        return get_decode_parallel_rank(), world_size

    @staticmethod
    def _gather_tiles(
        local: list[torch.Tensor],
        sizes: list[tuple[int, int]],
        world_size: int,
    ) -> list[torch.Tensor]:
        """All-gather the round-robin tile shards back into tile order.

        `sizes` holds every tile's (height, width); shards are padded to the
        largest so one all-gather moves them, then cropped back.
        """
        per_rank = -(-len(sizes) // world_size)
        height = max(h for h, _ in sizes)
        width = max(w for _, w in sizes)
        send = local[0].new_zeros((per_rank, *local[0].shape[:3], height, width))
        for k, tile in enumerate(local):
            send[k, ..., : tile.shape[-2], : tile.shape[-1]] = tile
        recv = get_decode_parallel_group_coordinator().all_gather(send, dim=0)
        return [
            recv[(idx % world_size) * per_rank + idx // world_size][..., :h, :w]
            for idx, (h, w) in enumerate(sizes)
        ]

    def _temporal_tiled_encode(
        self, x: torch.Tensor, causal: Optional[bool] = None
    ) -> AutoencoderKLOutput:
        batch_size, num_channels, num_frames, height, width = x.shape
        latent_num_frames = (num_frames - 1) // self.temporal_compression_ratio + 1

        tile_latent_min_num_frames = (
            self.tile_sample_min_num_frames // self.temporal_compression_ratio
        )
        tile_latent_stride_num_frames = (
            self.tile_sample_stride_num_frames // self.temporal_compression_ratio
        )
        blend_num_frames = tile_latent_min_num_frames - tile_latent_stride_num_frames

        row = []
        for i in range(0, num_frames, self.tile_sample_stride_num_frames):
            tile = x[:, :, i : i + self.tile_sample_min_num_frames + 1, :, :]
            if self.use_tiling and (
                height > self.tile_sample_min_height
                or width > self.tile_sample_min_width
            ):
                tile = self.tiled_encode(tile, causal=causal)
            else:
                tile = self.encoder(tile, causal=causal)
            if i > 0:
                tile = tile[:, :, 1:, :, :]
            row.append(tile)

        result_row = []
        for i, tile in enumerate(row):
            if i > 0:
                tile = self.blend_t(row[i - 1], tile, blend_num_frames)
                result_row.append(tile[:, :, :tile_latent_stride_num_frames, :, :])
            else:
                result_row.append(tile[:, :, : tile_latent_stride_num_frames + 1, :, :])

        enc = torch.cat(result_row, dim=2)[:, :, :latent_num_frames]
        return enc

    def _temporal_tiled_decode(
        self,
        z: torch.Tensor,
        temb: Optional[torch.Tensor],
        causal: Optional[bool] = None,
        return_dict: bool = True,
        on_frames: Callable[[torch.Tensor], None] | None = None,
    ) -> Union[DecoderOutput, torch.Tensor]:
        batch_size, num_channels, num_frames, height, width = z.shape
        num_sample_frames = (num_frames - 1) * self.temporal_compression_ratio + 1

        tile_latent_min_num_frames = (
            self.tile_sample_min_num_frames // self.temporal_compression_ratio
        )
        tile_latent_stride_num_frames = (
            self.tile_sample_stride_num_frames // self.temporal_compression_ratio
        )
        blend_num_frames = (
            self.tile_sample_min_num_frames - self.tile_sample_stride_num_frames
        )

        result_row = []
        previous = None
        emitted = 0
        for i in range(0, num_frames, tile_latent_stride_num_frames):
            tile = z[:, :, i : i + tile_latent_min_num_frames + 1, :, :]
            decoded = self._decode_spatial(tile, temb, causal=causal)
            if i > 0:
                decoded = decoded[:, :, :-1, :, :]
                decoded = self.blend_t(previous, decoded, blend_num_frames)
            previous = decoded
            kept = decoded[:, :, : self.tile_sample_stride_num_frames + (i == 0)]
            result_row.append(kept)
            # only the kept prefix is final; the tail is still needed to blend the next tile
            if on_frames is not None and batch_size == 1:
                frames = kept[:, :, : max(0, num_sample_frames - emitted)]
                if frames.shape[2]:
                    on_frames(frames)
                    emitted += frames.shape[2]

        dec = torch.cat(result_row, dim=2)[:, :, :num_sample_frames]

        if not return_dict:
            return (dec,)
        return DecoderOutput(sample=dec)

    def forward(
        self,
        sample: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
        sample_posterior: bool = False,
        encoder_causal: Optional[bool] = None,
        decoder_causal: Optional[bool] = None,
        return_dict: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> Union[torch.Tensor, torch.Tensor]:
        x = sample
        posterior = self.encode(x, causal=encoder_causal).latent_dist
        if sample_posterior:
            z = posterior.sample(generator=generator)
        else:
            z = posterior.mode()
        dec = self.decode(z, temb, causal=decoder_causal)
        if not return_dict:
            return (dec.sample,)
        return dec


class AutoencoderKLCausalLTX2Video(AutoencoderKLLTX2Video):
    """Streaming causal LTX-2 VAE.

    Same weights / architecture as ``AutoencoderKLLTX2Video`` but loaded with
    ``decoder_causal=True`` (the checkpoint config.json flips it automatically),
    plus a chunk-by-chunk ``decode_chunk`` that threads a per-conv ``conv_cache``
    across chunks so frames decode causally as the streaming denoise produces
    them -- the ``decode_per_frame_with_cache`` equivalent at chunk granularity.
    The streaming VAE config.json's ``_class_name`` is
    ``AutoencoderKLCausalLTX2Video``, so this name must be registered.
    """

    @staticmethod
    def reset_decoder_cache() -> dict:
        """Fresh decoder cache (per-conv feat tails + upsampler trim flags)."""
        return {}

    def decode_chunk(
        self,
        z_chunk: torch.Tensor,
        conv_cache: dict,
        *,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Causally decode one chunk of latents, carrying ``conv_cache`` across calls.

        ``z_chunk`` is ``(B, C_latent, T_chunk, h, w)`` and must already be
        de-normalized (the stage applies the latents scale/shift). Returns the
        pixel chunk ``(B, 3, T_out, h*sf, w*sf)`` and mutates ``conv_cache`` in
        place. Bypasses the tiled/framewise ``decode`` dispatch on purpose.
        """
        # every rank decodes the whole chunk, so sharded convs must not exchange halos
        with disable_spatial_parallel_decode():
            return self.decoder(z_chunk, temb, causal=True, conv_cache=conv_cache)


EntryClass = [AutoencoderKLLTX2Video, AutoencoderKLCausalLTX2Video]
