# SPDX-License-Identifier: Apache-2.0
"""Causal Kandinsky 6 SR KVAE: spatial x16 and temporal x4.

Encode/decode segments preserve causal-convolution caches; segmentation affects
numerics. Pixels normalize as x/128-1, encode returns an unscaled posterior mean,
and decode returns normalized pixels. encoder.* and decoder.* match the checkpoint."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.autoencoders.vae import DecoderOutput

from sglang.kernels.ops.diffusion import (
    k6_ndhwc_pixel_shuffle_2x,
    k6_ndhwc_residual_bias_add_,
    k6_ndhwc_spatial_norm_silu_causal_pad,
    k6_ndhwc_temporal_repeat_causal_pad,
)
from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate
from sglang.multimodal_gen.configs.models.vaes.kandinsky6_sr import (
    Kandinsky6SRVAEArchConfig,
    Kandinsky6SRVAEConfig,
)
from sglang.multimodal_gen.runtime.distributed import (
    get_decode_parallel_rank,
    get_decode_parallel_world_size,
)
from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    SpatialParallelConv3d,
    disable_spatial_parallel_decode,
    gather_and_trim_height,
    split_height_for_parallel_decode,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.vaes.common import (
    can_install_spatial_shard_parallel_decode,
    should_run_spatial_shard_parallel_decode,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import WanRMS_norm
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)
_K6_CHANNEL_NORM = BitExactFusionGate(
    "Kandinsky 6 VSR channel norm", per_signature=True
)

# pixel frames per segment after the extra causal first frame
_SEGMENT_FRAMES = 16
# temporal chunks bound workspace and avoid int32 indexing overflow at 4x decode
_MAX_CONV_NUMEL = 2 * 10**9


def _segment_sizes(frames: int, stride: int) -> list[int]:
    """The first causal segment has one extra frame; the final segment may be short."""
    return [min(frames, stride + 1)] + [
        min(stride, frames - start) for start in range(stride + 1, frames, stride)
    ]


class _SegmentCache:
    """Causal state carried from one temporal segment to the next during a single encode / decode call."""

    def __init__(self) -> None:
        self.first = True
        self.padding: dict[nn.Module, torch.Tensor] = {}


def _silu(x: torch.Tensor) -> torch.Tensor:
    # output norms require this form; F.silu in resblocks rounds differently in bf16
    return x * torch.sigmoid(x)


class _K6RMSNorm(WanRMS_norm):
    """Wan RMS norm with the reference's unconditional fp32 reduction."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.is_cuda
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and self.channel_first
            and isinstance(self.bias, (int, float))
            and self.bias == 0
        ):
            from sglang.kernels.ops.diffusion.norm.channel_rmsnorm_preserve_reduction import (
                can_use_channel_rmsnorm,
                channel_rmsnorm_preserve_reduction,
            )

            if can_use_channel_rmsnorm(x, self.gamma):
                return _K6_CHANNEL_NORM.run(
                    lambda: channel_rmsnorm_preserve_reduction(
                        x, self.gamma, self.scale, propagate_nan=True
                    ),
                    lambda: self._reference(x),
                    sig=(x.device, x.dtype),
                    equal=lambda fused, eager: torch.equal(
                        fused.view(torch.int16), eager.view(torch.int16)
                    ),
                    logger=logger,
                )

        return self._reference(x)

    def _reference(self, x: torch.Tensor) -> torch.Tensor:
        normed = F.normalize(x.float(), dim=1).to(x.dtype)
        return normed * self.scale * self.gamma + self.bias


class _ChunkedConv3d(nn.Conv3d):
    """``nn.Conv3d`` that convolves inputs larger than ``_MAX_CONV_NUMEL`` in overlapping
    temporal chunks (plain ``F.conv3d`` silently corrupts most elements once the input exceeds
    ~2**31 elements: it appears to do 32-bit index arithmetic internally)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        num_parts = math.ceil(x.numel() / _MAX_CONV_NUMEL)
        if num_parts <= 1:
            return super().forward(x)
        k, frames = self.kernel_size[0], x.size(2)
        if self.padding[0] != 0:
            raise ValueError(
                f"temporal chunking needs an unpadded time axis, got kernel {self.kernel_size}, "
                f"padding {self.padding}"
            )
        if self.stride[0] != 1:
            # strided outputs may cross chunk boundaries: use one kernel window per output
            stride = self.stride[0]
            window_numel = x.shape[0] * x.shape[1] * k * x.shape[3] * x.shape[4]
            if window_numel >= _MAX_CONV_NUMEL:
                raise ValueError(
                    f"frames are too big for Conv3d even one stride-{stride} window at a time "
                    f"({window_numel} elements per window)"
                )
            window_outputs = []
            for i in range(0, frames - k + 1, stride):
                window_outputs.append(super().forward(x[:, :, i : i + k]))
            return torch.cat(window_outputs, dim=2)
        step = math.ceil(frames / num_parts)
        last = frames - step * (math.ceil(frames / step) - 1)
        if k > 1 and min(step, last) < k:
            # A chunk would be shorter than the kernel: convolve one output frame at a time instead.
            windows = [(i, i + k) for i in range(frames - k + 1)]
        else:
            # Each input chunk [start, end) is prefixed with the previous chunk's last k - 1 frames.
            windows = [
                (max(start - k + 1, 0), min(start + step, frames))
                for start in range(0, frames, step)
            ]
        out: torch.Tensor | None = None
        for lo, hi in windows:
            y = super().forward(x[:, :, lo:hi])
            if out is None:
                out = y.new_empty((*y.shape[:2], frames - k + 1, *y.shape[3:]))
            out[:, :, lo : lo + y.size(2)] = y
        assert out is not None
        return out

    def forward_with_spatial_pad(
        self, x: torch.Tensor, pad_h: int, pad_w: int, *, use_bias: bool = True
    ) -> torch.Tensor:
        """Run Conv3d with native cuDNN spatial zero-padding (no explicit F.pad copy)."""
        bias = self.bias if use_bias else None
        padding = (self.padding[0], pad_h, pad_w)
        num_parts = math.ceil(x.numel() / _MAX_CONV_NUMEL)
        if num_parts <= 1:
            return F.conv3d(
                x, self.weight, bias, self.stride, padding, self.dilation, self.groups
            )
        k, frames = self.kernel_size[0], x.size(2)
        if padding[0] != 0 or self.stride[0] != 1:
            padded = (
                F.pad(x, (pad_w, pad_w, pad_h, pad_h, 0, 0)) if (pad_h or pad_w) else x
            )
            return self.forward(padded)
        step = math.ceil(frames / num_parts)
        last = frames - step * (math.ceil(frames / step) - 1)
        if k > 1 and min(step, last) < k:
            windows = [(i, i + k) for i in range(frames - k + 1)]
        else:
            windows = [
                (max(start - k + 1, 0), min(start + step, frames))
                for start in range(0, frames, step)
            ]
        out: torch.Tensor | None = None
        for lo, hi in windows:
            y = F.conv3d(
                x[:, :, lo:hi],
                self.weight,
                bias,
                self.stride,
                padding,
                self.dilation,
                self.groups,
            )
            if out is None:
                out = torch.empty(
                    (*y.shape[:2], frames - k + 1, *y.shape[3:]),
                    dtype=y.dtype,
                    device=y.device,
                    memory_format=torch.channels_last_3d,
                )
            out[:, :, lo : lo + y.size(2)] = y
        assert out is not None
        return out


class _SpatialChunkedConv3d(SpatialParallelConv3d, _ChunkedConv3d):
    # exchange halos once before temporal chunking; uneven height shards may need
    # different chunk counts, so collectives must stay outside that loop
    @classmethod
    def from_conv(cls, conv: _ChunkedConv3d, height_padding=None):
        with torch.device("meta"):
            parallel = cls(
                conv.in_channels,
                conv.out_channels,
                conv.kernel_size,
                stride=conv.stride,
                padding=conv.padding,
                dilation=conv.dilation,
                groups=conv.groups,
                bias=conv.bias is not None,
                height_padding=height_padding,
            )
        parallel.weight, parallel.bias = conv.weight, conv.bias
        return parallel

    def _direct_forward(self, x):
        x = F.pad(x, (0, 0, self.height_pad_top, self.height_pad_bottom, 0, 0))
        return _ChunkedConv3d.forward(self, x)


class _CausalConv3d(nn.Module):
    """Conv3d that is causal in time: the first segment is left-padded with copies of its
    first frame, later segments with the tail of the previous one; height / width are zero
    padded."""

    def __init__(
        self,
        chan_in: int,
        chan_out: int,
        kernel_size: int | tuple[int, int, int],
        stride: tuple[int, int, int] = (1, 1, 1),
    ) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size,) * 3
        time_kernel, height_kernel, width_kernel = kernel_size
        self.height_pad = height_kernel // 2
        self.width_pad = width_kernel // 2
        self.time_pad = time_kernel - 1
        self.time_kernel = time_kernel
        self.time_stride = stride[0]
        self.conv = _ChunkedConv3d(chan_in, chan_out, kernel_size, stride=stride)

    def forward(self, x: torch.Tensor, cache: _SegmentCache) -> torch.Tensor:
        s, k = self.time_stride, self.time_kernel
        batch, _, frames, height, width = x.shape
        x = F.pad(
            x, (self.width_pad, self.width_pad, self.height_pad, self.height_pad, 0, 0)
        )
        if cache.first:
            first_frame = x[:, :, :1]
            padding = first_frame.expand(-1, -1, self.time_pad, -1, -1)
        else:
            padding = cache.padding[self]

        # conv(cat([padding, x])) without materializing the concatenation of the whole segment:
        # only the outputs whose window overlaps ``padding`` are computed on a small
        # concatenated head.
        out_frames = frames if s == 1 else (frames + 1) // 2
        output = x.new_empty((batch, self.conv.out_channels, out_frames, height, width))
        head_out = math.ceil(padding.size(2) / s)
        head_in = head_out * s - padding.size(2)
        if head_out > 0:
            output[:, :, :head_out] = self.conv(
                torch.cat([padding, x[:, :, : head_in + k - s]], dim=2)
            )
        if head_out < out_frames:
            output[:, :, head_out:] = self.conv(x[:, :, head_in:])

        # Keep exactly the input frames the next segment's first output window needs.
        pad_offset = head_in + s * math.trunc((frames - head_in - k) / s) + s
        if pad_offset < 0:  # segment shorter than the kernel
            cache.padding[self] = torch.cat([padding[:, :, pad_offset:], x], dim=2)
        else:
            cache.padding[self] = x[:, :, pad_offset:].clone()
        return output

    def forward_ndhwc_from_padded(
        self, padded_t: torch.Tensor, cache: _SegmentCache, *, use_bias: bool = True
    ) -> torch.Tensor:
        """Run stride-1 causal Conv3d on NDHWC input already temporally padded."""
        if self.time_pad > 0:
            cache.padding[self] = padded_t[:, :, -self.time_pad :].clone()
        return self.conv.forward_with_spatial_pad(
            padded_t, self.height_pad, self.width_pad, use_bias=use_bias
        )

    def forward_ndhwc(
        self, x: torch.Tensor, cache: _SegmentCache, *, use_bias: bool = True
    ) -> torch.Tensor:
        """Run stride-1 causal Conv3d in NDHWC with native cuDNN spatial zero-padding."""
        if self.time_pad == 0:
            return self.conv.forward_with_spatial_pad(
                x, self.height_pad, self.width_pad, use_bias=use_bias
            )
        b, c, frames, height, width = x.shape
        buf = torch.empty(
            (b, c, frames + self.time_pad, height, width),
            dtype=x.dtype,
            device=x.device,
            memory_format=torch.channels_last_3d,
        )
        if cache.first:
            buf[:, :, : self.time_pad].copy_(
                x[:, :, :1].expand(-1, -1, self.time_pad, -1, -1)
            )
        else:
            buf[:, :, : self.time_pad].copy_(cache.padding[self])
        buf[:, :, self.time_pad :].copy_(x)
        return self.forward_ndhwc_from_padded(buf, cache, use_bias=use_bias)


class _ResnetBlock3D(nn.Module):
    """norm -> SiLU -> causal conv, twice, plus a 1x1 shortcut when the width changes. Decoder
    blocks use the latent-conditioned ``_SpatialNorm3D`` (``zq_channels`` set)."""

    def __init__(
        self, in_channels: int, out_channels: int, zq_channels: int | None = None
    ) -> None:
        super().__init__()
        if zq_channels is None:
            self.norm1: nn.Module = _K6RMSNorm(in_channels, images=False)
            self.norm2: nn.Module = _K6RMSNorm(out_channels, images=False)
        else:
            self.norm1 = _SpatialNorm3D(in_channels, zq_channels)
            self.norm2 = _SpatialNorm3D(out_channels, zq_channels)
        self.conv1 = _CausalConv3d(in_channels, out_channels, kernel_size=3)
        self.conv2 = _CausalConv3d(out_channels, out_channels, kernel_size=3)
        if in_channels != out_channels:
            self.nin_shortcut = _ChunkedConv3d(in_channels, out_channels, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        cache: _SegmentCache,
        conditioning: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x) if conditioning is None else self.norm1(x, conditioning)
        h = F.silu(h, inplace=True)
        h = self.conv1(h, cache)
        h = self.norm2(h) if conditioning is None else self.norm2(h, conditioning)
        h = F.silu(h, inplace=True)
        h = self.conv2(h, cache)
        if hasattr(self, "nin_shortcut"):
            x = self.nin_shortcut(x)
        return x + h

    def forward_ndhwc(
        self,
        x: torch.Tensor,
        cache: _SegmentCache,
        z_flat: torch.Tensor,
        *,
        pending_skip: torch.Tensor | None = None,
        pending_bias: torch.Tensor | None = None,
        defer_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        y1, b1 = self.norm1.project_latent(z_flat)
        prev1 = None if cache.first else cache.padding[self.conv1]
        buf1 = k6_ndhwc_spatial_norm_silu_causal_pad(
            x,
            self.norm1.norm_layer.gamma.reshape(-1),
            self.norm1.norm_layer.scale,
            y1,
            b1,
            cache_first=cache.first,
            time_pad=self.conv1.time_pad,
            prev_pad=prev1,
            in_bias=pending_bias,
            skip=pending_skip,
            write_back_x=True,
        )
        # x now holds the bias/residual-updated input in-place.
        h = self.conv1.forward_ndhwc_from_padded(buf1, cache, use_bias=False)
        del buf1

        y2, b2 = self.norm2.project_latent(z_flat)
        prev2 = None if cache.first else cache.padding[self.conv2]
        buf2 = k6_ndhwc_spatial_norm_silu_causal_pad(
            h,
            self.norm2.norm_layer.gamma.reshape(-1),
            self.norm2.norm_layer.scale,
            y2,
            b2,
            cache_first=cache.first,
            time_pad=self.conv2.time_pad,
            prev_pad=prev2,
            in_bias=self.conv1.conv.bias,
        )
        del h
        h = self.conv2.forward_ndhwc_from_padded(buf2, cache, use_bias=False)
        del buf2

        b_sum = self.conv2.conv.bias
        if hasattr(self, "nin_shortcut"):
            skip = self.nin_shortcut.forward_with_spatial_pad(x, 0, 0, use_bias=False)
            sb = self.nin_shortcut.bias
            if sb is not None:
                b_sum = sb if b_sum is None else (b_sum + sb)
        else:
            skip = x
        if defer_residual:
            return h, skip, b_sum
        k6_ndhwc_residual_bias_add_(h, skip, b_sum)
        return h


def _chunked_interpolate_nearest(
    x: torch.Tensor, size: tuple[int, int, int], channels: int = 32
) -> torch.Tensor:
    """Nearest interpolation in channel chunks, bounding memory and int32 indexing."""
    if x.shape[1] <= channels:
        return F.interpolate(x, size=size, mode="nearest")
    return torch.cat(
        [
            F.interpolate(chunk, size=size, mode="nearest")
            for chunk in torch.split(x, channels, dim=1)
        ],
        dim=1,
    )


def _resize_decoder_condition(
    zq: torch.Tensor, size: tuple[int, int, int], first: bool
) -> torch.Tensor:
    """Resize the current temporal segment's latent for one decoder resolution."""
    if not first:
        return _chunked_interpolate_nearest(zq, size)
    frames, height, width = size
    # The causal first latent frame maps to exactly one pixel frame.
    first_frame = _chunked_interpolate_nearest(zq[:, :, :1], (1, height, width))
    if zq.size(2) == 1:
        return first_frame
    remaining = _chunked_interpolate_nearest(zq[:, :, 1:], (frames - 1, height, width))
    return torch.cat([first_frame, remaining], dim=2)


class _SpatialNorm3D(nn.Module):
    """RMS norm modulated by the segment latent at the current decoder resolution."""

    def __init__(self, f_channels: int, zq_channels: int) -> None:
        super().__init__()
        self.norm_layer = _K6RMSNorm(f_channels, images=False)
        self.conv_y = _ChunkedConv3d(zq_channels, f_channels, kernel_size=1)
        self.conv_b = _ChunkedConv3d(zq_channels, f_channels, kernel_size=1)

    def forward(self, f: torch.Tensor, zq: torch.Tensor) -> torch.Tensor:
        norm_f = self.norm_layer(f)
        if _can_tile_spatial_modulation(norm_f):
            from sglang.kernels.ops.diffusion.modulate.k6_spatial_affine_triton import (
                spatial_affine_,
            )

            # Consume each projection before allocating the next full-size field.
            spatial_affine_(norm_f, self.conv_y(zq), add=False)
            spatial_affine_(norm_f, self.conv_b(zq), add=True)
            return norm_f
        norm_f.mul_(self.conv_y(zq))
        norm_f.add_(self.conv_b(zq))
        return norm_f

    def project_latent(self, z_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply 1x1x1 conv_y and conv_b once at latent resolution [B, Tz, Hz, Wz, ZC]."""
        out_c = self.conv_y.out_channels
        in_c = self.conv_y.in_channels
        wy = self.conv_y.weight.reshape(out_c, in_c)
        wb = self.conv_b.weight.reshape(out_c, in_c)
        y_lat = F.linear(z_flat, wy, self.conv_y.bias)
        b_lat = F.linear(z_flat, wb, self.conv_b.bias)
        return y_lat, b_lat


class _PXSDownsample(nn.Module):
    """x2 spatial (strided conv + channel-averaged pixel-unshuffle) and optional x2 causal
    temporal (two causal convs + average pooling) downsample; doubles the channels."""

    def __init__(self, in_channels: int, compress_time: bool) -> None:
        super().__init__()
        out_channels = 2 * in_channels
        self.spatial_conv = _ChunkedConv3d(
            in_channels,
            out_channels,
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
        )
        self.compress_time = compress_time
        if compress_time:
            self.temporal_conv = nn.Sequential(
                _CausalConv3d(out_channels, out_channels, kernel_size=(2, 1, 1)),
                _CausalConv3d(
                    out_channels, out_channels, kernel_size=(2, 1, 1), stride=(2, 1, 1)
                ),
            )
        self.linear = _ChunkedConv3d(out_channels, out_channels, kernel_size=1)

    def _spatial(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        pxs = F.pixel_unshuffle(x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w), 2)
        pxs = pxs.view(b * t, 2 * c, 2, h // 2, w // 2).mean(dim=2)
        pxs = pxs.reshape(b, t, 2 * c, h // 2, w // 2).permute(0, 2, 1, 3, 4)
        return self.spatial_conv(x) + pxs

    def _temporal(self, x: torch.Tensor, cache: _SegmentCache) -> torch.Tensor:
        b, c, t, h, w = x.shape
        pooled = x.permute(0, 3, 4, 1, 2).reshape(b * h * w, c, t)
        if cache.first:  # the causal first frame is kept as is
            first, rest = pooled[..., :1], pooled[..., 1:]
            pooled = (
                torch.cat([first, F.avg_pool1d(rest, kernel_size=2, stride=2)], dim=-1)
                if t > 1
                else first
            )
        else:
            pooled = F.avg_pool1d(pooled, kernel_size=2, stride=2)
        pooled = pooled.reshape(b, h, w, c, -1).permute(0, 3, 4, 1, 2)
        conv = self.temporal_conv[1](self.temporal_conv[0](x, cache), cache)
        return conv + pooled

    def forward(self, x: torch.Tensor, cache: _SegmentCache) -> torch.Tensor:
        out = self._spatial(x)
        if self.compress_time:
            out = self._temporal(out, cache)
        return self.linear(out)


class _PXSUpsample(nn.Module):
    """Optional x2 causal temporal (frame repeat + causal conv residual) then x2 spatial
    (nearest + conv residual) upsample."""

    def __init__(self, in_channels: int, compress_time: bool) -> None:
        super().__init__()
        self.spatial_conv = _ChunkedConv3d(
            in_channels, in_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1)
        )
        self.compress_time = compress_time
        if compress_time:
            self.temporal_conv = _CausalConv3d(
                in_channels, in_channels, kernel_size=(3, 1, 1)
            )
        self.linear = _ChunkedConv3d(in_channels, in_channels, kernel_size=1)
        self._folded_cache_key: tuple | None = None
        self._folded_w3_2d: torch.Tensor | None = None
        self._folded_b3: torch.Tensor | None = None

    def _get_folded_2x_weights(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Exact algebraic fold of linear(nearest2x(x) + spatial_conv(nearest2x(x))) into a
        single [4*C, C, 3, 3] conv2d on pre-upsampled x followed by 2x pixel-shuffle."""
        if (
            type(self.spatial_conv) is not _ChunkedConv3d
            or type(self.linear) is not _ChunkedConv3d
            or self.spatial_conv.kernel_size != (1, 3, 3)
            or self.spatial_conv.stride != (1, 1, 1)
            or self.spatial_conv.padding != (0, 1, 1)
            or self.spatial_conv.groups != 1
            or self.linear.kernel_size != (1, 1, 1)
            or self.linear.groups != 1
        ):
            return None
        sw = self.spatial_conv.weight
        sb = self.spatial_conv.bias
        lw = self.linear.weight
        lb = self.linear.bias
        key = (
            sw.data_ptr(),
            sw._version,
            sb.data_ptr() if sb is not None else 0,
            sb._version if sb is not None else 0,
            lw.data_ptr(),
            lw._version,
            lb.data_ptr() if lb is not None else 0,
            lb._version if lb is not None else 0,
            sw.device,
            sw.dtype,
        )
        if (
            self._folded_cache_key == key
            and self._folded_w3_2d is not None
            and self._folded_b3 is not None
        ):
            return self._folded_w3_2d, self._folded_b3

        c = sw.shape[0]
        ws = sw.detach().to(torch.float64)[:, :, 0]  # [C, C, 3, 3]
        wl = lw.detach().to(torch.float64).reshape(c, c)
        eye = torch.eye(c, device=sw.device, dtype=torch.float64)

        # For nearest-neighbor 2x upsampling, each of the 4 output subpixels (ph, pw)
        # depends on a 2x2 neighborhood of the input with zero boundary discrepancy.
        k00 = torch.stack(
            [
                torch.stack([ws[:, :, 0, 0], ws[:, :, 0, 1] + ws[:, :, 0, 2]], dim=-1),
                torch.stack(
                    [
                        ws[:, :, 1, 0] + ws[:, :, 2, 0],
                        ws[:, :, 1, 1]
                        + ws[:, :, 1, 2]
                        + ws[:, :, 2, 1]
                        + ws[:, :, 2, 2]
                        + eye,
                    ],
                    dim=-1,
                ),
            ],
            dim=-2,
        )
        k01 = torch.stack(
            [
                torch.stack([ws[:, :, 0, 0] + ws[:, :, 0, 1], ws[:, :, 0, 2]], dim=-1),
                torch.stack(
                    [
                        ws[:, :, 1, 0]
                        + ws[:, :, 1, 1]
                        + ws[:, :, 2, 0]
                        + ws[:, :, 2, 1]
                        + eye,
                        ws[:, :, 1, 2] + ws[:, :, 2, 2],
                    ],
                    dim=-1,
                ),
            ],
            dim=-2,
        )
        k10 = torch.stack(
            [
                torch.stack(
                    [
                        ws[:, :, 0, 0] + ws[:, :, 1, 0],
                        ws[:, :, 0, 1]
                        + ws[:, :, 0, 2]
                        + ws[:, :, 1, 1]
                        + ws[:, :, 1, 2]
                        + eye,
                    ],
                    dim=-1,
                ),
                torch.stack([ws[:, :, 2, 0], ws[:, :, 2, 1] + ws[:, :, 2, 2]], dim=-1),
            ],
            dim=-2,
        )
        k11 = torch.stack(
            [
                torch.stack(
                    [
                        ws[:, :, 0, 0]
                        + ws[:, :, 0, 1]
                        + ws[:, :, 1, 0]
                        + ws[:, :, 1, 1]
                        + eye,
                        ws[:, :, 0, 2] + ws[:, :, 1, 2],
                    ],
                    dim=-1,
                ),
                torch.stack([ws[:, :, 2, 0] + ws[:, :, 2, 1], ws[:, :, 2, 2]], dim=-1),
            ],
            dim=-2,
        )
        w3 = torch.zeros(4, c, c, 3, 3, device=sw.device, dtype=torch.float64)
        w3[0, :, :, 0:2, 0:2] = torch.einsum("oc,cijk->oijk", wl, k00)
        w3[1, :, :, 0:2, 1:3] = torch.einsum("oc,cijk->oijk", wl, k01)
        w3[2, :, :, 1:3, 0:2] = torch.einsum("oc,cijk->oijk", wl, k10)
        w3[3, :, :, 1:3, 1:3] = torch.einsum("oc,cijk->oijk", wl, k11)
        w3_2d = (
            w3.reshape(4 * c, c, 3, 3)
            .to(sw.dtype)
            .contiguous(memory_format=torch.channels_last)
        )
        b_eff = torch.zeros(c, device=sw.device, dtype=torch.float64)
        if sb is not None:
            b_eff = b_eff + wl @ sb.detach().to(torch.float64)
        if lb is not None:
            b_eff = b_eff + lb.detach().to(torch.float64)
        b_eff_typed = b_eff.to(sw.dtype)

        self._folded_cache_key = key
        self._folded_w3_2d = w3_2d
        self._folded_b3 = b_eff_typed
        return w3_2d, b_eff_typed

    def forward(self, x: torch.Tensor, cache: _SegmentCache) -> torch.Tensor:
        if self.compress_time:
            x = x.repeat_interleave(2, dim=2)
            if cache.first:  # the causal first frame is not duplicated
                x = x[:, :, 1:]
            x = self.temporal_conv(x, cache) + x
        frames, height, width = x.shape[-3:]
        x = _chunked_interpolate_nearest(x, (frames, height * 2, width * 2))
        x.add_(self.spatial_conv(x))
        return self.linear(x)

    def forward_ndhwc(self, x: torch.Tensor, cache: _SegmentCache) -> torch.Tensor:
        if self.compress_time:
            prev_pad = None if cache.first else cache.padding[self.temporal_conv]
            buf = k6_ndhwc_temporal_repeat_causal_pad(
                x,
                cache_first=cache.first,
                time_pad=self.temporal_conv.time_pad,
                prev_pad=prev_pad,
            )
            conv_out = self.temporal_conv.forward_ndhwc_from_padded(
                buf, cache, use_bias=False
            )
            k6_ndhwc_residual_bias_add_(
                conv_out,
                buf[:, :, self.temporal_conv.time_pad :],
                self.temporal_conv.conv.bias,
            )
            del buf
            x = conv_out

        folded = self._get_folded_2x_weights()
        if folded is None:
            frames, height, width = x.shape[-3:]
            x = _chunked_interpolate_nearest(
                x.contiguous(), (frames, height * 2, width * 2)
            ).contiguous(memory_format=torch.channels_last_3d)
            x.add_(self.spatial_conv(x))
            return self.linear(x)

        w3_2d, b_eff = folded
        b, c, frames, height, width = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * frames, c, height, width)
        if not x2d.is_contiguous(memory_format=torch.channels_last):
            x2d = x2d.contiguous(memory_format=torch.channels_last)
        out_numel = b * frames * 4 * c * height * width
        if max(x2d.numel(), out_numel) <= _MAX_CONV_NUMEL:
            y2d = F.conv2d(x2d, w3_2d, None, padding=1)
            y5d = y2d.view(b, frames, 4 * c, height, width).permute(0, 2, 1, 3, 4)
            return k6_ndhwc_pixel_shuffle_2x(y5d, c, bias=b_eff)

        # Bound conv2d workspace for extreme resolutions (>2B elements).
        out = torch.empty(
            (b, c, frames, height * 2, width * 2),
            dtype=x.dtype,
            device=x.device,
            memory_format=torch.channels_last_3d,
        )
        per_frame = 4 * c * height * width
        step = max(1, _MAX_CONV_NUMEL // per_frame)
        for lo in range(0, frames, step):
            hi = min(lo + step, frames)
            chunk_2d = (
                x[:, :, lo:hi]
                .permute(0, 2, 1, 3, 4)
                .reshape(b * (hi - lo), c, height, width)
            )
            if not chunk_2d.is_contiguous(memory_format=torch.channels_last):
                chunk_2d = chunk_2d.contiguous(memory_format=torch.channels_last)
            y2d = F.conv2d(chunk_2d, w3_2d, None, padding=1)
            y5d = y2d.view(b, hi - lo, 4 * c, height, width).permute(0, 2, 1, 3, 4)
            out[:, :, lo:hi].copy_(k6_ndhwc_pixel_shuffle_2x(y5d, c, bias=b_eff))
        return out


def _can_tile_spatial_modulation(residual: torch.Tensor) -> bool:
    if (
        not residual.is_cuda
        or torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or residual.dtype != torch.bfloat16
        or residual.shape[0] != 1
        or not residual.is_contiguous()
        or residual.numel() == 0
    ):
        return False
    from sglang.kernels.arch import current_arch

    return current_arch().is_sm(10, 0) and (
        not torch.distributed.is_initialized()
        or torch.distributed.get_world_size() == 1
    )


def _level_module(**children: nn.Module) -> nn.Module:
    module = nn.Module()
    for name, child in children.items():
        setattr(module, name, child)
    return module


class _Encoder3D(nn.Module):
    def __init__(
        self,
        *,
        ch: int,
        ch_mult: list[float],
        num_res_blocks: int,
        in_channels: int,
        z_channels: int,
        temporal_compress_times: int,
        temporal_compress_start_level: int,
    ) -> None:
        super().__init__()
        time_levels = range(
            temporal_compress_start_level,
            temporal_compress_start_level + int(math.log2(temporal_compress_times)),
        )
        self.conv_in = _CausalConv3d(in_channels, round(ch * ch_mult[0]), kernel_size=3)
        self.down = nn.ModuleList()
        block_in = round(ch * ch_mult[0])
        for level, mult in enumerate(ch_mult):
            block_out = round(ch * mult)
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(_ResnetBlock3D(block_in, block_out))
                block_in = block_out
            down = _level_module(block=blocks)
            if level != len(ch_mult) - 1:
                down.downsample = _PXSDownsample(
                    block_in, compress_time=level in time_levels
                )
                block_in *= 2
            self.down.append(down)
        self.mid = _level_module(
            block_1=_ResnetBlock3D(block_in, block_in),
            block_2=_ResnetBlock3D(block_in, block_in),
        )
        self.norm_out = _K6RMSNorm(block_in, images=False)
        self.conv_out = _CausalConv3d(block_in, 2 * z_channels, kernel_size=3)

    def forward(self, x: torch.Tensor, cache: _SegmentCache) -> torch.Tensor:
        h = self.conv_in(x, cache)
        for down in self.down:
            for block in down.block:
                h = block(h, cache)
            if hasattr(down, "downsample"):
                h = down.downsample(h, cache)
        h = self.mid.block_2(self.mid.block_1(h, cache), cache)
        return self.conv_out(_silu(self.norm_out(h)), cache)


class _Decoder3D(nn.Module):
    def __init__(
        self,
        *,
        ch: int,
        ch_mult: list[float],
        num_res_blocks: int,
        out_ch: int,
        z_channels: int,
        temporal_compress_times: int,
        temporal_compress_start_level: int,
    ) -> None:
        super().__init__()
        num_levels = len(ch_mult)
        # Mirror of the encoder's temporally compressing levels.
        time_levels = range(
            num_levels
            - temporal_compress_start_level
            - int(math.log2(temporal_compress_times)),
            num_levels - temporal_compress_start_level,
        )
        block_in = round(ch * ch_mult[-1])
        self.conv_in = _CausalConv3d(z_channels, block_in, kernel_size=3)
        self.mid = _level_module(
            block_1=_ResnetBlock3D(block_in, block_in, z_channels),
            block_2=_ResnetBlock3D(block_in, block_in, z_channels),
        )
        up_levels: list[nn.Module] = []
        for level in reversed(range(num_levels)):
            block_out = round(ch * ch_mult[level])
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks + 1):
                blocks.append(_ResnetBlock3D(block_in, block_out, z_channels))
                block_in = block_out
            up = _level_module(block=blocks)
            if level != 0:
                up.upsample = _PXSUpsample(block_in, compress_time=level in time_levels)
            up_levels.insert(0, up)
        self.up = nn.ModuleList(up_levels)
        self.norm_out = _SpatialNorm3D(block_in, z_channels)
        self.conv_out = _CausalConv3d(block_in, out_ch, kernel_size=3)
        self._use_ndhwc = False

    def forward(self, z: torch.Tensor, cache: _SegmentCache) -> torch.Tensor:
        if self._use_ndhwc:
            return self.forward_ndhwc(z, cache)
        h = self.conv_in(z, cache)
        conditioning = _resize_decoder_condition(z, h.shape[-3:], cache.first)
        h = self.mid.block_1(h, cache, conditioning)
        h = self.mid.block_2(h, cache, conditioning)
        for up in reversed(self.up):
            for block in up.block:
                h = block(h, cache, conditioning)
            if hasattr(up, "upsample"):
                # Do not retain the previous size while the upsampler allocates its output.
                del conditioning
                h = up.upsample(h, cache)
                conditioning = _resize_decoder_condition(z, h.shape[-3:], cache.first)
        return self.conv_out(_silu(self.norm_out(h, conditioning)), cache)

    def forward_ndhwc(self, z: torch.Tensor, cache: _SegmentCache) -> torch.Tensor:
        z_cl3d = z.contiguous(memory_format=torch.channels_last_3d)
        # [B, Tz, Hz, Wz, ZC] contiguous for latent-resolution 1x1x1 conditioning projections.
        z_flat = z_cl3d.permute(0, 2, 3, 4, 1).contiguous()
        h = self.conv_in.forward_ndhwc(z_cl3d, cache, use_bias=False)
        pending_skip: torch.Tensor | None = None
        pending_bias: torch.Tensor | None = self.conv_in.conv.bias

        h, pending_skip, pending_bias = self.mid.block_1.forward_ndhwc(
            h,
            cache,
            z_flat,
            pending_skip=pending_skip,
            pending_bias=pending_bias,
            defer_residual=True,
        )
        h, pending_skip, pending_bias = self.mid.block_2.forward_ndhwc(
            h,
            cache,
            z_flat,
            pending_skip=pending_skip,
            pending_bias=pending_bias,
            defer_residual=True,
        )
        for up in reversed(self.up):
            has_upsample = hasattr(up, "upsample")
            num_blocks = len(up.block)
            for b_idx, block in enumerate(up.block):
                defer = (b_idx + 1 < num_blocks) or (not has_upsample)
                res = block.forward_ndhwc(
                    h,
                    cache,
                    z_flat,
                    pending_skip=pending_skip,
                    pending_bias=pending_bias,
                    defer_residual=defer,
                )
                if defer:
                    h, pending_skip, pending_bias = res
                else:
                    h = res
                    pending_skip = None
                    pending_bias = None
            if has_upsample:
                h = up.upsample.forward_ndhwc(h, cache)

        y_out, b_out = self.norm_out.project_latent(z_flat)
        prev_out = None if cache.first else cache.padding[self.conv_out]
        buf_out = k6_ndhwc_spatial_norm_silu_causal_pad(
            h,
            self.norm_out.norm_layer.gamma.reshape(-1),
            self.norm_out.norm_layer.scale,
            y_out,
            b_out,
            cache_first=cache.first,
            time_pad=self.conv_out.time_pad,
            prev_pad=prev_out,
            in_bias=pending_bias,
            skip=pending_skip,
        )
        del h, pending_skip
        out = self.conv_out.forward_ndhwc_from_padded(buf_out, cache, use_bias=False)
        del buf_out
        if self.conv_out.conv.bias is not None:
            k6_ndhwc_residual_bias_add_(out, None, self.conv_out.conv.bias)
        return out


# constructor fields; resolution and training-only metadata do not affect the architecture
_ARCH_KEYS = (
    "ch",
    "ch_mult",
    "num_res_blocks",
    "z_channels",
    "temporal_compress_times",
)


def _arch_kwargs(conf: dict[str, Any], extra: str, which: str) -> dict[str, Any]:
    # never silently substitute RMSNorm for an unsupported group-norm checkpoint
    norm_type = conf.get("norm_type", "rms_norm")
    if norm_type != "rms_norm":
        raise ValueError(
            f"Kandinsky6SRVAE supports only {which}_config['norm_type'] == 'rms_norm' "
            f"(group-norm KVAEs are not implemented by this port), got {norm_type!r}"
        )
    missing = [key for key in (*_ARCH_KEYS, extra) if key not in conf]
    if missing:
        raise ValueError(f"Kandinsky6SRVAE {which}_config is missing {missing}")
    kwargs = {key: conf[key] for key in (*_ARCH_KEYS, extra)}
    kwargs["temporal_compress_start_level"] = conf.get(
        "temporal_compress_start_level", 0
    )
    return kwargs


class Kandinsky6SRVAE(nn.Module, LayerwiseOffloadableModuleMixin):
    """Segment-cached causal video KVAE used by the SR pipeline."""

    layerwise_offload_dit_group_enabled = False

    def __init__(self, config: Kandinsky6SRVAEConfig) -> None:
        super().__init__()
        self.config = config
        arch = config.arch_config
        assert isinstance(arch, Kandinsky6SRVAEArchConfig)
        if not arch.encoder_config or not arch.decoder_config:
            raise ValueError(
                "Kandinsky6SRVAE needs `encoder_config` and `decoder_config` (KVAE "
                "architecture) in the component config.json."
            )
        enc = _arch_kwargs(dict(arch.encoder_config), "in_channels", "encoder")
        dec = _arch_kwargs(dict(arch.decoder_config), "out_ch", "decoder")
        self.temporal_compression = enc["temporal_compress_times"]
        self.encoder = _Encoder3D(**enc)
        self.decoder = _Decoder3D(**dec)
        self._spatial_parallel_decode_enabled = (
            can_install_spatial_shard_parallel_decode(config)
        )
        if self._spatial_parallel_decode_enabled:
            for module in self.decoder.modules():
                if isinstance(module, _CausalConv3d) and module.height_pad:
                    module.conv = _SpatialChunkedConv3d.from_conv(
                        module.conv, (module.height_pad, module.height_pad)
                    )
                    module.height_pad = 0
                elif isinstance(module, _PXSUpsample):
                    module.spatial_conv = _SpatialChunkedConv3d.from_conv(
                        module.spatial_conv
                    )
        # encode/decode invoke each block, not the surrounding level container
        self.layer_names = [
            f"{path}.{index}.block"
            for path, levels in (
                ("encoder.down", self.encoder.down),
                ("decoder.up", self.decoder.up),
            )
            for index in range(len(levels))
        ]
        self._fast_path_gate = VaeFastPathGate()
        register_vae_fast_path_gate(self, self._fast_path_gate)
        self._decoder_cl3d_weights = False
        self._install_decoder_cl3d_hooks()

    def _install_decoder_cl3d_hooks(self) -> None:
        """Keep streamed layerwise-offloaded decoder blocks in the active weight layout."""
        gate = self._fast_path_gate

        def _sync_block_weights(module: nn.Module, _inputs: tuple) -> None:
            want_cl3d = bool(gate.enabled)
            target_fmt = (
                torch.channels_last_3d if want_cl3d else torch.contiguous_format
            )
            for sub in module.modules():
                if (
                    isinstance(sub, nn.Conv3d)
                    and sub.weight.ndim == 5
                    and sub.weight.is_cuda
                ):
                    if not sub.weight.is_contiguous(memory_format=target_fmt):
                        sub.weight.data = sub.weight.data.contiguous(
                            memory_format=target_fmt
                        )

        for up in self.decoder.up:
            for block in up.block:
                block.register_forward_pre_hook(_sync_block_weights)

    def _sync_decoder_weight_layout(self, want_cl3d: bool) -> None:
        if self._decoder_cl3d_weights == want_cl3d:
            return
        target_fmt = torch.channels_last_3d if want_cl3d else torch.contiguous_format
        for sub in self.decoder.modules():
            if (
                isinstance(sub, nn.Conv3d)
                and sub.weight.ndim == 5
                and sub.weight.is_cuda
            ):
                if not sub.weight.is_contiguous(memory_format=target_fmt):
                    sub.weight.data = sub.weight.data.contiguous(
                        memory_format=target_fmt
                    )
        self._decoder_cl3d_weights = want_cl3d

    def _can_use_ndhwc_decode(self, z: torch.Tensor) -> bool:
        if (
            not self._fast_path_gate.enabled
            or not z.is_cuda
            or torch.version.hip is not None
            or z.dtype not in (torch.bfloat16, torch.float16)
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or self._spatial_parallel_decode_enabled
        ):
            return False
        w_dtype = self.decoder.conv_in.conv.weight.dtype
        if w_dtype != z.dtype:
            return False
        return True

    @property
    def scaling_factor(self) -> float:
        return float(self.config.arch_config.scaling_factor)

    @property
    def spatial_factor(self) -> int:
        return int(self.config.arch_config.spatial_factor)

    @property
    def temporal_factor(self) -> int:
        return int(self.config.arch_config.temporal_factor)

    @staticmethod
    def normalize_data(data: torch.Tensor) -> torch.Tensor:
        return data / 128 - 1.0

    @staticmethod
    def denormalize_data(data: torch.Tensor) -> torch.Tensor:
        return (data + 1) * 128

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
        """``[B, C, T, H, W]`` normalized pixels -> ``(raw latent mean, pixel-frame segment sizes)``."""
        split_list = _segment_sizes(x.size(2), _SEGMENT_FRAMES)
        cache = _SegmentCache()
        latents = []
        for segment in torch.split(x, split_list, dim=2):
            moments = self.encoder(segment, cache)
            cache.first = False
            latents.append(
                moments.chunk(2, dim=1)[0]
            )  # deterministic posterior: the mean
        return torch.cat(latents, dim=2), split_list

    def decode(self, z: torch.Tensor) -> DecoderOutput:
        """``[B, C, T', h, w]`` raw latent -> ``.sample`` ``[B, 3, T, H, W]`` in the normalized pixel range."""
        if self._spatial_parallel_decode_enabled:
            world_size = get_decode_parallel_world_size()
            if (
                should_run_spatial_shard_parallel_decode(self.config, z)
                and z.shape[-2] >= world_size
            ):
                z, height = split_height_for_parallel_decode(
                    z,
                    expected_height=z.shape[-2] * self.spatial_factor,
                    world_size=world_size,
                    rank=get_decode_parallel_rank(),
                )
                return DecoderOutput(
                    sample=gather_and_trim_height(self._decode(z), height)
                )
            with disable_spatial_parallel_decode():
                return DecoderOutput(sample=self._decode(z))
        return DecoderOutput(sample=self._decode(z))

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        use_fast = self._can_use_ndhwc_decode(z)
        self._sync_decoder_weight_layout(use_fast)
        split_list = _segment_sizes(
            z.size(2), _SEGMENT_FRAMES // self.temporal_compression
        )
        cache = _SegmentCache()
        samples = []
        prev_ndhwc = self.decoder._use_ndhwc
        self.decoder._use_ndhwc = use_fast
        try:
            for chunk in torch.split(z, split_list, dim=2):
                samples.append(self.decoder(chunk, cache))
                cache.first = False
        finally:
            self.decoder._use_ndhwc = prev_ndhwc
        out = torch.cat(samples, dim=2)
        return out.contiguous() if use_fast else out


EntryClass = Kandinsky6SRVAE

__all__ = ["Kandinsky6SRVAE"]
