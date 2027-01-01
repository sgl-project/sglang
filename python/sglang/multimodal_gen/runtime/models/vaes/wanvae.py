# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0

# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextvars
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from functools import partial

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.distributed.tensor import DTensor

from sglang.multimodal_gen.configs.models.vaes import WanVAEConfig
from sglang.multimodal_gen.configs.models.vaes.base import (
    is_auto_parallel_decode_mode,
    should_use_spatial_shard_parallel_decode,
)
from sglang.multimodal_gen.runtime.cache.conditioning import cached_vae_encode
from sglang.multimodal_gen.runtime.distributed.group_coordinator import GroupCoordinator
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_decode_parallel_rank,
    get_decode_parallel_world_size,
    get_sp_group,
    get_sp_parallel_rank,
    get_sp_world_size,
)
from sglang.multimodal_gen.runtime.layers.activation import get_act_fn
from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    SpatialParallelCausalConv3d,
    SpatialParallelConv2d,
    SpatialParallelZeroPad2d,
    causal_conv3d_cat_pad,
    disable_spatial_parallel_decode,
    gather_and_trim_height,
    gather_height_for_global_op,
    spatial_parallel_decode_disabled,
    split_for_parallel_decode,
)
from sglang.multimodal_gen.runtime.models.vaes.common import (
    DiagonalGaussianDistribution,
    ParallelTiledVAE,
    should_run_spatial_shard_parallel_decode,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    approximate_decode_enabled,
)
from sglang.multimodal_gen.runtime.models.vaes.resample import AvgDown3D
from sglang.multimodal_gen.runtime.models.vaes.resample import DupUp3D as DupUp3DBase
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.srt.utils import is_gfx1250_supported

if (
    current_platform.is_cuda()
    or current_platform.is_xpu()
    or (current_platform.is_rocm() and is_gfx1250_supported())
):
    try:
        from sglang.kernels.ops.diffusion import (
            can_use_conv_bias_epilogue,
            cat_pad_channels_last_3d,
            conv_bias_epilogue,
            dup_up3d_add,
        )
    except ImportError:  # pragma: no cover
        cat_pad_channels_last_3d = None
        dup_up3d_add = None
        conv_bias_epilogue = None
        can_use_conv_bias_epilogue = None
else:
    cat_pad_channels_last_3d = None
    dup_up3d_add = None
    conv_bias_epilogue = None
    can_use_conv_bias_epilogue = None

CACHE_T = 2

is_first_frame = contextvars.ContextVar("is_first_frame", default=False)
feat_cache = contextvars.ContextVar("feat_cache", default=None)
feat_idx = contextvars.ContextVar("feat_idx", default=0)
first_chunk = contextvars.ContextVar("first_chunk", default=None)
_fast_encode = contextvars.ContextVar("wan_fast_encode", default=None)


def _channels_last_3d_supported_by_platform() -> bool:
    return (
        current_platform.is_cuda()
        or current_platform.is_rocm()
        or current_platform.is_cpu()
        or current_platform.is_xpu()
    )


def _conv3d_weight_is_channels_last_3d(weight: torch.Tensor) -> bool:
    return (
        weight.dim() == 5
        and _channels_last_3d_supported_by_platform()
        and weight.is_contiguous(memory_format=torch.channels_last_3d)
    )


def match_conv3d_input_format(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if x.dim() == 5 and _conv3d_weight_is_channels_last_3d(weight):
        return x.contiguous(memory_format=torch.channels_last_3d)
    return x


def _cache_payload(cache) -> torch.Tensor | None:
    """Tensor payload of a feature-cache entry (``None`` for empty slots and
    for the ``"Rep"`` marker)."""
    return cache if isinstance(cache, torch.Tensor) else None


def _split_native_spatial_padding(
    conv: nn.Module,
) -> tuple[tuple[int, ...], tuple[int, int, int]] | None:
    """Split symmetric spatial zero-padding out of ``conv._padding`` for CUDA.

    Returns ``(temporal_padding, (0, pad_h, pad_w))`` when the decoder's
    quality gate is enabled and the spatial padding can be passed directly to
    ``F.conv3d``. Keeping ``(H, W)`` unpadded preserves spatial alignment so
    cuDNN selects shared-memory TF32 Conv3d engines instead of falling back to
    ``wo_smem`` kernels on misaligned ``(H + 2, W + 2)`` inputs (3.5x faster
    on Blackwell SM120), while ``quality="exact"`` keeps the gate off and stays
    bitwise identical.
    """
    gate = getattr(conv, "_sgl_gate", None)
    if (
        gate is None
        or not gate.enabled
        or torch.version.hip is not None
        or type(conv) is not WanCausalConv3d
    ):
        return None
    p = conv._padding
    if (
        len(p) == 6
        and p[0] == p[1]
        and p[2] == p[3]
        and (p[0] > 0 or p[2] > 0)
        and conv.padding == (0, 0, 0)
        and conv.padding_mode == "zeros"
    ):
        return (0, 0, 0, 0, p[4], p[5]), (0, p[2], p[0])
    return None


def _fused_conv_cache_supported(conv: nn.Module, x: torch.Tensor) -> bool:
    return (
        cat_pad_channels_last_3d is not None
        and type(conv) is WanCausalConv3d
        # ROCm's batched-Conv2D replacement patches ``forward``; the fused
        # path would call the unpatched conv epilogue instead.
        and not hasattr(conv, "_weight_2d")
        and x.dim() == 5
        and x.device.type in ("cuda", "xpu")
        and current_platform.is_amp_supported()
        and _conv3d_weight_is_channels_last_3d(conv.weight)
        and not torch.compiler.is_compiling()
    )


def _run_cached_causal_conv(
    conv: nn.Module,
    x: torch.Tensor,
    cache_list: list,
    idx: int,
    residual: torch.Tensor | None = None,
    skip_bias: bool = False,
) -> torch.Tensor:
    """Run one causal conv, consuming and refreshing its feature-cache slot.

    ``residual`` / ``skip_bias`` are forwarded to the conv epilogue (see
    ``WanCausalConv3d.forward``).

    Fast path (bit-exact with the aten chain, pure data movement plus zero
    fill): build the conv input (cache frames + hidden state + padding)
    directly in channels_last_3d with one kernel, and take the next cache
    entry as one compact copy of that input's unpadded tail instead of the
    per-chunk clone/cat bookkeeping (the compact copy holds exactly the
    reference cache values, so fused and fallback chunks can interleave).
    Falls back to the original op chain whenever the fused kernel does not
    support the request.
    """
    cache = cache_list[idx]
    is_rep = isinstance(cache, str)  # "Rep" marker from WanResample
    payload = None if is_rep else _cache_payload(cache)
    if _fused_conv_cache_supported(conv, x) and (
        payload is None or (payload.device == x.device and payload.dtype == x.dtype)
    ):
        # The Winograd transform can read the two-frame cache and supply
        # spatial padding directly. Unsupported layouts take the path below.
        if conv._padding == (1, 1, 1, 1, 2, 0) and (
            skip_bias or conv.bias is None or conv_bias_epilogue is not None
        ):
            weights = conv._winograd_cache()
            if weights is not None:
                from sglang.kernels.ops.diffusion import try_winograd_conv3d

                pair = try_winograd_conv3d(
                    x, conv.weight, weights, fuse_cache=True, history=payload
                )
                if pair is not None:
                    out, cache_list[idx] = pair
                    return conv._apply_bias_residual(out, residual, skip_bias)
        # When the quality gate is active on NVIDIA CUDA, delegate symmetric
        # spatial zero-padding to cuDNN's native F.conv3d(padding=(0, ph, pw))
        # so inputs keep aligned (H, W) dimensions and avoid unaligned wo_smem
        # TF32 fallback engines while also skipping spatial border zero-fills.
        split = _split_native_spatial_padding(conv)
        pad_arg, spatial_padding = split if split is not None else (conv._padding, None)
        # The same kernel pass emits the conv input and the compact
        # next-chunk cache (so the conv-input buffer is freed after the conv
        # instead of being pinned until the next chunk).
        pair = cat_pad_channels_last_3d(x, payload, pad_arg, keep_cache_t=CACHE_T)
        if pair is not None:
            inp, cache_list[idx] = pair
            return conv._conv_with_epilogue(
                inp, residual, skip_bias, spatial_padding=spatial_padding
            )
    # Original aten path (bit-identical bookkeeping).
    cache_x = x[:, :, -CACHE_T:, :, :].clone()
    if cache_x.shape[2] < 2 and payload is not None:
        # cache last frame of last two chunk
        cache_x = torch.cat(
            [payload[:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x],
            dim=2,
        )
    elif cache_x.shape[2] < 2 and is_rep:
        cache_x = torch.cat(
            [torch.zeros_like(cache_x).to(cache_x.device), cache_x],
            dim=2,
        )
    if isinstance(conv, WanCausalConv3d):
        out = conv(x, payload, residual=residual, skip_bias=skip_bias)
    else:
        out = conv(x, payload)
        if residual is not None:
            out = out + residual
    cache_list[idx] = cache_x
    return out


class DupUp3D(DupUp3DBase):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _first_chunk = first_chunk.get() if first_chunk is not None else None
        return super().forward(x, first_chunk=_first_chunk)

    def can_fuse_add(
        self, x_main: torch.Tensor, x: torch.Tensor, first_chunk: bool
    ) -> bool:
        """Return whether `add_into_` can replace `x_main + self(x)`."""
        if x.ndim != 5 or x_main.ndim != 5:
            return False
        if torch.is_grad_enabled() and (x.requires_grad or x_main.requires_grad):
            return False
        if self.repeats <= 0 or self.factor % self.repeats != 0:
            return False
        if x.shape[1] != self.in_channels:
            return False

        batch, _, frames, height, width = x.shape
        output_frames = frames * self.factor_t
        if first_chunk:
            output_frames -= self.factor_t - 1

        return (
            x_main.dtype == x.dtype
            and x_main.device == x.device
            and tuple(x_main.shape)
            == (
                batch,
                self.out_channels,
                output_frames,
                height * self.factor_s,
                width * self.factor_s,
            )
        )

    def add_into_(
        self, x_main: torch.Tensor, x: torch.Tensor, first_chunk: bool = False
    ) -> torch.Tensor:
        """Add the duplicated shortcut directly into `x_main`.

        `forward` only copies input values into an expanded tensor. This
        method adds those values to their strided destinations instead, avoiding
        the expanded shortcut allocation and its layout conversion.
        """
        temporal_factor = self.factor_t
        spatial_factor = self.factor_s
        input_channel_stride = self.factor // self.repeats
        dropped_frames = temporal_factor - 1 if first_chunk else 0

        for temporal_offset in range(temporal_factor):
            input_frame_start = 1 if temporal_offset < dropped_frames else 0
            output_frame_start = (
                input_frame_start * temporal_factor + temporal_offset - dropped_frames
            )
            for height_offset in range(spatial_factor):
                for width_offset in range(spatial_factor):
                    flattened_offset = (
                        temporal_offset * spatial_factor + height_offset
                    ) * spatial_factor + width_offset
                    input_channel_start = flattened_offset // self.repeats
                    x_main[
                        :,
                        :,
                        output_frame_start::temporal_factor,
                        height_offset::spatial_factor,
                        width_offset::spatial_factor,
                    ].add_(
                        x[
                            :,
                            input_channel_start::input_channel_stride,
                            input_frame_start:,
                        ]
                    )
        return x_main


class WanCausalConv3d(nn.Conv3d):
    r"""
    A custom 3D causal convolution layer with feature caching support.

    This layer extends the standard Conv3D layer by ensuring causality in the time dimension and handling feature
    caching for efficient inference.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.padding: tuple[int, int, int]
        # Set up causal padding
        self._padding: tuple[int, ...] = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            2 * self.padding[0],
            0,
        )
        self.padding = (0, 0, 0)
        self._use_winograd = False

    def _apply(self, fn, recurse=True):
        getattr(self.weight, "_winograd_weights", {}).clear()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        getattr(self.weight, "_winograd_weights", {}).clear()
        return super()._load_from_state_dict(*args, **kwargs)

    @staticmethod
    def _load_winograd_weight(loader, param, loaded_weight, *args, **kwargs):
        # An in-place refit of an inference tensor can preserve its address and
        # has no version counter. Invalidate before even a partial write.
        getattr(param, "_winograd_weights", {}).clear()
        if callable(loader):
            return loader(param, loaded_weight, *args, **kwargs)
        if param.shape != loaded_weight.shape:
            raise ValueError(
                f"Shape mismatch for weight: model={param.shape}, loaded={loaded_weight.shape}"
            )
        param.data.copy_(loaded_weight)

    def _winograd_cache(self):
        weight = self.weight
        if (
            self._use_winograd
            and approximate_decode_enabled()
            and not getattr(weight, "_sglang_layerwise_offloaded", False)
            and torch.version.cuda is not None
            and weight.is_cuda
            and weight.dtype == torch.bfloat16
            and not isinstance(weight, DTensor)
            and self.stride == self.dilation == (1, 1, 1)
            and self.groups == 1
            and self.padding == (0, 0, 0)
            and not torch.is_grad_enabled()
        ):
            if not hasattr(weight, "_winograd_weights"):
                weight.weight_loader = partial(
                    self._load_winograd_weight,
                    getattr(weight, "weight_loader", None),
                )
                weight._winograd_weights = {}
            return weight._winograd_weights
        return None

    def _conv_forward(
        self,
        x,
        weight,
        bias,
        spatial_padding: tuple[int, int, int] | None = None,
    ):
        if spatial_padding is not None:
            return F.conv3d(
                x,
                weight,
                bias,
                self.stride,
                spatial_padding,
                self.dilation,
                self.groups,
            )
        if bias is None and not torch.compiler.is_compiling():
            cache = self._winograd_cache()
            if cache is not None:
                from sglang.kernels.ops.diffusion import try_winograd_conv3d

                out = try_winograd_conv3d(x, weight, cache)
                if out is not None:
                    return out
        return super()._conv_forward(x, weight, bias)

    def _apply_bias_residual(self, out, residual, skip_bias):
        bias = self.bias
        if not skip_bias and bias is not None:
            if can_use_conv_bias_epilogue(out, bias, residual):
                return conv_bias_epilogue(out, bias, residual)
            out = out.add_(bias.to(out.dtype).view(1, -1, 1, 1, 1))
        return out if residual is None else out + residual

    def _conv_with_epilogue(
        self,
        inp,
        residual=None,
        skip_bias=False,
        spatial_padding: tuple[int, int, int] | None = None,
    ):
        """Convolution plus its bias epilogue.

        PyTorch's cuDNN conv adds the bias as a separate broadcast ``add_``
        kernel after ``cudnn_convolution``; on channels_last_3d outputs that
        add is unvectorised and, in this decoder, costs about as much as the
        residual add that usually follows. So run the conv without bias and
        apply the bias in one fused Triton pass that reproduces aten's
        arithmetic exactly (fp32 add, one rounding), optionally together with
        the residual (``x.dtype(x.dtype(conv + bias) + residual)``, the two
        roundings of the eager ``conv(x) + h`` chain). ``skip_bias`` returns
        the raw conv output so a following fused norm can absorb the bias.
        Falls back to the aten ops with identical arithmetic.
        """
        bias = self.bias
        if skip_bias or bias is None:
            out = self._conv_forward(
                inp,
                self.weight,
                None if skip_bias else bias,
                spatial_padding=spatial_padding,
            )
            return out if residual is None else out + residual
        if (
            conv_bias_epilogue is not None
            and not torch.compiler.is_compiling()
            and inp.is_cuda
        ):
            out = self._conv_forward(
                inp, self.weight, None, spatial_padding=spatial_padding
            )
            return self._apply_bias_residual(out, residual, skip_bias)
        else:
            out = self._conv_forward(
                inp, self.weight, bias, spatial_padding=spatial_padding
            )
        return out if residual is None else out + residual

    def forward(self, x, cache_x=None, *, residual=None, skip_bias=False):
        padding = list(self._padding)
        if (
            any(padding)
            and _fused_conv_cache_supported(self, x)
            and (
                cache_x is None
                or (cache_x.device == x.device and cache_x.dtype == x.dtype)
            )
        ):
            split = (
                _split_native_spatial_padding(self)
                if self._winograd_cache() is None
                else None
            )
            if split is not None:
                t_pad, spatial_padding = split
                if any(t_pad) or cache_x is not None:
                    inp = cat_pad_channels_last_3d(x, cache_x, t_pad)
                else:
                    inp = x.contiguous(memory_format=torch.channels_last_3d)
                if inp is not None:
                    return self._conv_with_epilogue(
                        inp, residual, skip_bias, spatial_padding=spatial_padding
                    )
            inp = cat_pad_channels_last_3d(x, cache_x, padding)
            if inp is not None:
                return self._conv_with_epilogue(inp, residual, skip_bias)
        x = causal_conv3d_cat_pad(x, cache_x, padding)
        x = (
            x if current_platform.is_amp_supported() else x.to(self.weight.dtype)
        )  # casting needed if amp isn't supported
        x = match_conv3d_input_format(x, self.weight)
        return self._conv_with_epilogue(x, residual, skip_bias)


class WanRMS_norm(nn.Module):
    r"""
    A custom RMS normalization layer.
    """

    def __init__(
        self,
        dim: int,
        channel_first: bool = True,
        images: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x, conv_bias=None):
        if conv_bias is not None:
            # A preceding conv deferred its bias here (see
            # ``WanCausalConv3d._conv_with_epilogue``); same aten add.
            x = x + conv_bias.to(x.dtype).view(1, -1, 1, 1, 1)
        return (
            F.normalize(x, dim=(1 if self.channel_first else -1))
            * self.scale
            * self.gamma
            + self.bias
        )


class WanUpsample(nn.Upsample):
    r"""
    Perform upsampling while ensuring the output tensor has the same data type as the input.
    """

    def forward(self, x):
        if current_platform.is_amp_supported():
            return super().forward(x)
        return super().forward(x.float()).type_as(x)


def _interleave_time_pairs(self, x, b, c, t, h, w):
    """``time_conv`` doubles the channels; split them into two frame halves
    and interleave along time: ``[B, 2C, T, H, W] -> [B, C, 2T, H, W]``.

    The eager ``reshape / stack / reshape`` materialises the result in NCDHW,
    which sends the following 2D upsample and conv2d down their NCHW paths
    and hands every up block an NCDHW tensor (the fused RMSNorm+SiLU then
    falls back and the residual adds run strided). With the decode-scoped
    fast-path gate on and a channels_last_3d input, write the same values
    straight into a channels_last_3d buffer with one copy instead. Values are
    identical either way; the layout change is gated because the NHWC conv2d
    it enables need not pick the same cuDNN algorithm as the NCHW one.
    """
    gate = getattr(self, "_sgl_gate", None)
    if (
        gate is not None
        and gate.enabled
        and not torch.compiler.is_compiling()
        # Dense channels_last_3d (2C >= 2 channels, so this fixes stride(C) == 1
        # and the channel split below is a view).
        and x.is_contiguous(memory_format=torch.channels_last_3d)
    ):
        out = torch.empty(
            (b, c, t * 2, h, w),
            device=x.device,
            dtype=x.dtype,
            memory_format=torch.channels_last_3d,
        )
        # out viewed as [B, C, T, 2, H, W] receives x viewed as [B, 2, C, T, H, W]
        # with the pair axis moved next to time.
        out.view(b, c, t, 2, h, w).copy_(
            x.view(b, 2, c, t, h, w).permute(0, 2, 3, 1, 4, 5)
        )
        return out
    x = x.reshape(b, 2, c, t, h, w)
    x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)
    return x.reshape(b, c, t * 2, h, w)


def resample_forward(self, x):
    b, c, t, h, w = x.size()
    first_frame = is_first_frame.get()
    if first_frame:
        assert t == 1
    _feat_cache = feat_cache.get()
    _feat_idx = feat_idx.get()
    if self.mode == "upsample3d":
        if _feat_cache is not None:
            idx = _feat_idx
            initial = _feat_cache[idx] is None
            if initial and not self.upsample_first_frame:
                _feat_cache[idx] = "Rep"
            else:
                x = _run_cached_causal_conv(self.time_conv, x, _feat_cache, idx)
                x = _interleave_time_pairs(self, x, b, c, t, h, w)
                if initial:
                    x = x[:, :, 1:]
            feat_cache.set(_feat_cache)
            feat_idx.set(idx + 1)
        elif (not first_frame or self.upsample_first_frame) and hasattr(
            self, "time_conv"
        ):
            x = self.time_conv(x)
            x = _interleave_time_pairs(self, x, b, c, t, h, w)
            if first_frame:
                x = x[:, :, 1:]
    t = x.shape[2]
    x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    gate = getattr(self, "_sgl_gate", None)
    if (
        type(self) is WanResample
        and gate is not None
        and gate.high
        and self.mode in ("upsample2d", "upsample3d")
        and b == 1
        and t == 4
        # The 384-channel folded convolution uses a slower cuDNN algorithm.
        and c in (192, 512, 1024)
        and h * w >= 14400
        and t * (h + 1) * (w + 1) * 4 * c < 2**31
        and _blackwell_volume(x)
        and not self.resample._forward_pre_hooks
        and not self.resample._forward_hooks
        and not self.resample[0]._forward_pre_hooks
        and not self.resample[0]._forward_hooks
        and _can_use_polyphase(self.resample[1], x)
    ):
        x = _polyphase(x, self.resample[1])
    else:
        x = self.resample(x)
    x = x.view(b, t, x.size(1), x.size(2), x.size(3)).permute(0, 2, 1, 3, 4)

    _feat_cache = feat_cache.get()
    _feat_idx = feat_idx.get()
    if self.mode == "downsample3d":
        if _feat_cache is not None:
            idx = _feat_idx
            if _feat_cache[idx] is None:
                _feat_cache[idx] = x.clone()
                _feat_idx += 1
            else:
                cache_x = x[:, :, -1:, :, :].clone()
                x = self.time_conv(torch.cat([_feat_cache[idx][:, :, -1:, :, :], x], 2))
                _feat_cache[idx] = cache_x
                _feat_idx += 1
            feat_cache.set(_feat_cache)
            feat_idx.set(_feat_idx)
        elif not first_frame and hasattr(self, "time_conv"):
            x = self.time_conv(x)
    return x


def _blackwell_volume(x: torch.Tensor) -> bool:
    if torch.compiler.is_compiling() or torch.is_grad_enabled():
        return False
    # Video conditioning can opt in when it only uses the mean. A decode
    # quality scope must never affect a posterior used for sampling.
    encode = _fast_encode.get()
    return (
        (encode if encode is not None else approximate_decode_enabled())
        and x.is_cuda
        and torch.version.cuda is not None
        and not isinstance(x, DTensor)
        and torch.cuda.get_device_capability(x.device) in ((10, 0), (10, 3))
        and x.dtype == torch.bfloat16
    )


def _can_use_polyphase(conv, x: torch.Tensor) -> bool:
    if type(conv) is not nn.Conv2d or conv._forward_pre_hooks or conv._forward_hooks:
        return False
    weight, bias = conv.weight, conv.bias
    return (
        not isinstance(weight, DTensor)
        and not getattr(weight, "_sglang_layerwise_offloaded", False)
        and weight.dtype == x.dtype
        and bias is not None
        and bias.is_contiguous()
        and weight.device == bias.device == x.device
        and conv.out_channels <= x.shape[1]
        and conv.kernel_size == (3, 3)
        and conv.stride == conv.padding == conv.dilation == (1, 1)
        and conv.groups == 1
    )


def _polyphase(x, conv):
    from sglang.kernels.ops.diffusion import polyphase_upsample

    return polyphase_upsample(x, conv.weight, conv.bias)


def _temporal_residual(block, x):
    if (
        type(block) is not WanResidualBlock
        or x.ndim != 5
        or x.shape[0] != 1
        or x.shape[2] != 4
        # Six spatial convolutions amortize their weight transforms on
        # the large residual stages of the Wan VAEs.
        or x.shape[3] * x.shape[4] < 50000
        or x.shape[1] not in (96, 160, 192, 256, 320, 512, 1024)
        or not _blackwell_volume(x)
        or block.training
        or type(block.nonlinearity) is not nn.Identity
        or type(block.conv1) is not WanCausalConv3d
        or type(block.conv2) is not WanCausalConv3d
        or isinstance(block.conv1.weight, DTensor)
        or isinstance(block.conv2.weight, DTensor)
        or not x.is_contiguous(memory_format=torch.channels_last_3d)
    ):
        return None
    caches = feat_cache.get()
    if caches is None:
        return None
    from sglang.multimodal_gen.runtime.models.vaes.wan_vae_cuda_opt import (
        try_temporal_residual,
    )

    idx = feat_idx.get()
    result = try_temporal_residual(block, x, caches[idx], caches[idx + 1])
    if result is None:
        return None
    out, caches[idx], caches[idx + 1] = result
    feat_idx.set(idx + 2)
    return out


def residual_block_forward(self, x):
    y = _temporal_residual(self, x)
    if y is not None:
        return y
    # Apply shortcut connection
    h = self.conv_shortcut(x)

    # First normalization and activation
    x = self.norm1(x)
    x = self.nonlinearity(x)

    # conv1's bias is deferred into norm2 (fused RMSNorm+SiLU absorbs it in
    # the same pass; the eager norm adds it first with the same arithmetic).
    defer_bias = isinstance(self.conv1, WanCausalConv3d) and self.conv1.bias is not None
    _feat_cache = feat_cache.get()
    _feat_idx = feat_idx.get()
    if _feat_cache is not None:
        idx = _feat_idx
        x = _run_cached_causal_conv(
            self.conv1, x, _feat_cache, idx, skip_bias=defer_bias
        )
        _feat_idx += 1
        feat_cache.set(_feat_cache)
        feat_idx.set(_feat_idx)
    else:
        x = self.conv1(x, skip_bias=True) if defer_bias else self.conv1(x)

    # Second normalization and activation
    x = self.norm2(x, conv_bias=self.conv1.bias if defer_bias else None)
    x = self.nonlinearity(x)

    # Dropout
    x = self.dropout(x)

    # conv2's bias and the residual add are one epilogue pass (bit-exact with
    # the eager ``conv2(x) + h`` chain).
    _feat_cache = feat_cache.get()
    _feat_idx = feat_idx.get()
    if _feat_cache is not None:
        idx = _feat_idx
        x = _run_cached_causal_conv(self.conv2, x, _feat_cache, idx, residual=h)
        _feat_idx += 1
        feat_cache.set(_feat_cache)
        feat_idx.set(_feat_idx)
    else:
        if isinstance(self.conv2, WanCausalConv3d):
            x = self.conv2(x, residual=h)
        else:
            x = self.conv2(x) + h
    return x


def attention_block_forward(self, x, rows: tuple[int, int] | None = None):
    """``rows`` = (first, count) attends only those rows of the height as
    queries (keys and values keep every row) and returns just them."""
    identity = x
    batch_size, channels, num_frames, height, width = x.size()
    x = x.permute(0, 2, 1, 3, 4).reshape(
        batch_size * num_frames, channels, height, width
    )
    x = self.norm(x)

    # compute query, key, value
    qkv = self.to_qkv(x)
    qkv = qkv.reshape(batch_size * num_frames, 1, channels * 3, -1)
    qkv = qkv.permute(0, 1, 3, 2).contiguous()
    q, k, v = qkv.chunk(3, dim=-1)
    if rows is not None:
        first, height = rows
        q = q[:, :, first * width : (first + height) * width]
        identity = identity[..., first : first + height, :]

    if getattr(self, "_sgl_math_sdpa", False) and q.dtype == torch.float32:
        # The math SDPA backend's ops minus ``_safe_softmax``'s fully-masked-row
        # fixup (no mask here, so bit-identical), which on gfx1250 is a slow
        # broadcast ``where`` over the [HW, HW] scores.
        s = (q.size(-1) ** -0.5) ** 0.5
        attn = torch.matmul(q * s, k.transpose(-2, -1) * s)
        x = torch.matmul(torch.softmax(attn, dim=-1), v)
    else:
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v)

    x = (
        x.squeeze(1)
        .permute(0, 2, 1)
        .reshape(batch_size * num_frames, channels, height, width)
    )

    # output projection
    x = self.proj(x)

    # Reshape back: [(b*t), c, h, w] -> [b, c, t, h, w]
    x = x.view(batch_size, num_frames, channels, height, width)
    x = x.permute(0, 2, 1, 3, 4)

    gate = getattr(self, "_sgl_gate", None)
    if gate is not None and gate.enabled and not torch.compiler.is_compiling():
        # ``identity`` carries the decoder's channels_last_3d layout; putting
        # it first lets the sum inherit that layout so the next block's fused
        # RMSNorm+SiLU applies. The add itself is commutative, but the layout
        # changes the reduction order of the *eager* norm that follows under
        # fp32 autocast, so this is quality-gated rather than lossless.
        return identity + x
    return x + identity


def mid_block_forward(self, x):
    # First residual block
    x = self.resnets[0](x)

    # Process through attention and residual blocks
    for attn, resnet in zip(self.attentions, self.resnets[1:], strict=True):
        if attn is not None:
            x = attn(x)

        x = resnet(x)

    return x


def residual_down_block_forward(self, x):
    x_copy = x
    for resnet in self.resnets:
        x = resnet(x)
    if self.downsampler is not None:
        x = self.downsampler(x)

    return x + self.avg_shortcut(x_copy)


def residual_up_block_forward(self, x):
    if self.avg_shortcut is not None:
        x_copy = x

    for resnet in self.resnets:
        x = resnet(x)

    if self.upsampler is not None:
        x = self.upsampler(x)

    if self.avg_shortcut is not None:
        shortcut = self.avg_shortcut
        is_first_chunk = bool(first_chunk.get())
        if (
            dup_up3d_add is not None
            and type(shortcut) is DupUp3D
            and x.device.type in ("cuda", "xpu")
            and x_copy.device.type in ("cuda", "xpu")
            and x.dtype == x_copy.dtype
            and not torch.compiler.is_compiling()
        ):
            # Bit-exact single-pass ``main + DupUp3D(src)`` (data movement
            # plus one same-order fp32-accumulated add).
            fused = dup_up3d_add(
                x,
                x_copy,
                shortcut.factor_t,
                shortcut.factor_s,
                shortcut.repeats,
                is_first_chunk,
            )
            if fused is not None:
                return fused
        if shortcut.can_fuse_add(x, x_copy, is_first_chunk):
            x = shortcut.add_into_(x, x_copy, is_first_chunk)
        else:
            x = x + shortcut(x_copy)

    return x


def up_block_forward(self, x):
    for resnet in self.resnets:
        x = resnet(x)

    if self.upsamplers is not None:
        x = self.upsamplers[0](x)
    return x


def split_for_parallel_encode(
    x: torch.Tensor, downsample_count: int, world_size: int, rank: int
):
    orig_height = x.shape[-2]
    expected_height = orig_height // (2**downsample_count)
    factor = world_size * (2**downsample_count)
    pad_h = (factor - orig_height % factor) % factor
    if pad_h:
        x = F.pad(x, (0, 0, 0, pad_h, 0, 0))
    expected_local_height = (orig_height + pad_h) // (2**downsample_count) // world_size
    x = torch.chunk(x, world_size, dim=-2)[rank]
    return x, expected_height, expected_local_height


def ensure_local_height(x: torch.Tensor, expected_local_height: int | None):
    if expected_local_height is None:
        return x
    if x.shape[-2] < expected_local_height:
        pad = expected_local_height - x.shape[-2]
        return F.pad(x, (0, 0, 0, pad, 0, 0))
    if x.shape[-2] > expected_local_height:
        return x[..., :expected_local_height, :].contiguous()
    return x


@contextmanager
def forward_context(
    first_frame_arg=False,
    feat_cache_arg=None,
    feat_idx_arg=None,
    first_chunk_arg=None,
    *,
    fast_encode=None,
):
    is_first_frame_token = is_first_frame.set(first_frame_arg)
    feat_cache_token = feat_cache.set(feat_cache_arg)
    feat_idx_token = feat_idx.set(feat_idx_arg)
    first_chunk_token = first_chunk.set(first_chunk_arg)
    fast_token = _fast_encode.set(fast_encode)
    try:
        yield
    finally:
        is_first_frame.reset(is_first_frame_token)
        feat_cache.reset(feat_cache_token)
        feat_idx.reset(feat_idx_token)
        first_chunk.reset(first_chunk_token)
        _fast_encode.reset(fast_token)


class WanResample(nn.Module):
    r"""
    A custom resampling module for 2D and 3D data.

    Args:
        dim (int): The number of input/output channels.
        mode (str): The resampling mode. Must be one of:
            - 'none': No resampling (identity operation).
            - 'upsample2d': 2D upsampling with nearest-exact interpolation and convolution.
            - 'upsample3d': 3D upsampling with nearest-exact interpolation, convolution, and causal 3D convolution.
            - 'downsample2d': 2D downsampling with zero-padding and convolution.
            - 'downsample3d': 3D downsampling with zero-padding, convolution, and causal 3D convolution.
    """

    # Iris also convolves the initial frame and keeps the second temporal output.
    upsample_first_frame = False

    def __init__(
        self,
        dim: int,
        mode: str,
        upsample_out_dim: int = None,
        *,
        conv2d_cls=nn.Conv2d,
        zero_pad2d_cls=nn.ZeroPad2d,
        spatial_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.mode = mode

        # default to dim //2
        if upsample_out_dim is None:
            upsample_out_dim = dim // 2

        # layers
        if mode == "upsample2d":
            self.resample = nn.Sequential(
                WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                conv2d_cls(dim, upsample_out_dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                conv2d_cls(dim, upsample_out_dim, 3, padding=1),
            )
            self.time_conv = WanCausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))

        elif mode == "downsample2d":
            if spatial_parallel:
                self.resample = nn.Sequential(
                    zero_pad2d_cls((0, 1, 0, 0)),
                    conv2d_cls(dim, dim, 3, stride=(2, 2), height_padding=(0, 1)),
                )
            else:
                self.resample = nn.Sequential(
                    zero_pad2d_cls((0, 1, 0, 1)),
                    conv2d_cls(dim, dim, 3, stride=(2, 2)),
                )
        elif mode == "downsample3d":
            if spatial_parallel:
                self.resample = nn.Sequential(
                    zero_pad2d_cls((0, 1, 0, 0)),
                    conv2d_cls(dim, dim, 3, stride=(2, 2), height_padding=(0, 1)),
                )
            else:
                self.resample = nn.Sequential(
                    zero_pad2d_cls((0, 1, 0, 1)),
                    conv2d_cls(dim, dim, 3, stride=(2, 2)),
                )
            self.time_conv = WanCausalConv3d(
                dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0)
            )

        else:
            self.resample = nn.Identity()

    def forward(self, x):
        return resample_forward(self, x)


class WanResidualBlock(nn.Module):
    r"""
    A custom residual block module.

    Args:
        in_dim (int): Number of input channels.
        out_dim (int): Number of output channels.
        dropout (float, optional): Dropout rate for the dropout layer. Default is 0.0.
        non_linearity (str, optional): Type of non-linearity to use. Default is "silu".
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float = 0.0,
        non_linearity: str = "silu",
        *,
        causal_conv3d_cls=WanCausalConv3d,
        shortcut_conv3d_cls=WanCausalConv3d,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.nonlinearity = get_act_fn(non_linearity)

        # layers
        self.norm1 = WanRMS_norm(in_dim, images=False)
        self.conv1 = causal_conv3d_cls(in_dim, out_dim, 3, padding=1)
        self.norm2 = WanRMS_norm(out_dim, images=False)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = causal_conv3d_cls(out_dim, out_dim, 3, padding=1)
        self.conv_shortcut = (
            shortcut_conv3d_cls(in_dim, out_dim, 1)
            if in_dim != out_dim
            else nn.Identity()
        )

    def forward(self, x):
        return residual_block_forward(self, x)


class WanAttentionBlock(nn.Module):
    r"""
    Causal self-attention with a single head.

    Args:
        dim (int): The number of channels in the input tensor.
    """

    def __init__(
        self,
        dim,
        *,
        spatial_parallel: bool = False,
        parallel_group: GroupCoordinator | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.parallel_group = parallel_group
        if parallel_group is not None:
            self.world_size = parallel_group.world_size
        else:
            self.world_size = (
                get_decode_parallel_world_size() if spatial_parallel else 1
            )

        # layers
        self.norm = WanRMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        if self.world_size == 1 or spatial_parallel_decode_disabled():
            return attention_block_forward(self, x)
        x = gather_height_for_global_op(
            x, parallel_group=self.parallel_group
        ).contiguous()
        # each rank attends only its own height shard's rows (the tensor_split
        # chunk the full-frame output was cut to) over the whole frame
        rank = (
            self.parallel_group.rank_in_group
            if self.parallel_group is not None
            else get_decode_parallel_rank()
        )
        rows = torch.tensor_split(torch.arange(x.shape[-2]), self.world_size)[rank]
        first = int(rows[0]) if rows.numel() else 0
        return attention_block_forward(self, x, rows=(first, rows.numel())).contiguous()


class WanMidBlock(nn.Module):
    """
    Middle block for WanVAE encoder and decoder.

    Args:
        dim (int): Number of input/output channels.
        dropout (float): Dropout rate.
        non_linearity (str): Type of non-linearity to use.
    """

    def __init__(
        self,
        dim: int,
        dropout: float = 0.0,
        non_linearity: str = "silu",
        num_layers: int = 1,
        *,
        residual_block_cls=WanResidualBlock,
        attention_block_cls=WanAttentionBlock,
    ):
        super().__init__()
        self.dim = dim

        # Create the components
        resnets = [residual_block_cls(dim, dim, dropout, non_linearity)]
        attentions = []
        for _ in range(num_layers):
            attentions.append(attention_block_cls(dim))
            resnets.append(residual_block_cls(dim, dim, dropout, non_linearity))
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)

    def forward(self, x):
        return mid_block_forward(self, x)


class WanResidualDownBlock(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        dropout,
        num_res_blocks,
        temperal_downsample=False,
        down_flag=False,
        *,
        residual_block_cls=WanResidualBlock,
        resample_cls=WanResample,
    ):
        super().__init__()

        # Shortcut path with downsample
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )

        # Main path with residual blocks and downsample
        resnets = []
        for _ in range(num_res_blocks):
            resnets.append(residual_block_cls(in_dim, out_dim, dropout))
            in_dim = out_dim
        self.resnets = nn.ModuleList(resnets)

        # Add the final downsample block
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            self.downsampler = resample_cls(out_dim, mode=mode)
        else:
            self.downsampler = None

    def forward(self, x):
        return residual_down_block_forward(self, x)


class WanDistResample(WanResample):
    def __init__(
        self,
        dim: int,
        mode: str,
        upsample_out_dim: int = None,
        parallel_group: GroupCoordinator | None = None,
    ) -> None:
        super().__init__(
            dim,
            mode,
            upsample_out_dim=upsample_out_dim,
            conv2d_cls=partial(SpatialParallelConv2d, parallel_group=parallel_group),
            zero_pad2d_cls=partial(
                SpatialParallelZeroPad2d, parallel_group=parallel_group
            ),
            spatial_parallel=True,
        )


class WanDistResidualBlock(WanResidualBlock):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float = 0.0,
        non_linearity: str = "silu",
        parallel_group: GroupCoordinator | None = None,
    ) -> None:
        super().__init__(
            in_dim,
            out_dim,
            dropout,
            non_linearity,
            causal_conv3d_cls=partial(
                SpatialParallelCausalConv3d, parallel_group=parallel_group
            ),
        )


class WanDistAttentionBlock(WanAttentionBlock):
    def __init__(self, dim, parallel_group: GroupCoordinator | None = None) -> None:
        super().__init__(dim, spatial_parallel=True, parallel_group=parallel_group)


class WanDistMidBlock(WanMidBlock):
    def __init__(
        self,
        dim: int,
        dropout: float = 0.0,
        non_linearity: str = "silu",
        num_layers: int = 1,
        parallel_group: GroupCoordinator | None = None,
    ):
        super().__init__(
            dim,
            dropout,
            non_linearity,
            num_layers=num_layers,
            residual_block_cls=partial(
                WanDistResidualBlock, parallel_group=parallel_group
            ),
            attention_block_cls=partial(
                WanDistAttentionBlock, parallel_group=parallel_group
            ),
        )


class WanDistResidualDownBlock(WanResidualDownBlock):
    def __init__(
        self,
        in_dim,
        out_dim,
        dropout,
        num_res_blocks,
        temperal_downsample=False,
        down_flag=False,
        parallel_group: GroupCoordinator | None = None,
    ):
        super().__init__(
            in_dim,
            out_dim,
            dropout,
            num_res_blocks,
            temperal_downsample=temperal_downsample,
            down_flag=down_flag,
            residual_block_cls=partial(
                WanDistResidualBlock, parallel_group=parallel_group
            ),
            resample_cls=partial(WanDistResample, parallel_group=parallel_group),
        )


class WanEncoder3d(nn.Module):
    r"""
    A 3D encoder module.

    Args:
        dim (int): The base number of channels in the first layer.
        z_dim (int): The dimensionality of the latent space.
        dim_mult (list of int): Multipliers for the number of channels in each block.
        num_res_blocks (int): Number of residual blocks in each block.
        attn_scales (list of float): Scales at which to apply attention mechanisms.
        temperal_downsample (list of bool): Whether to downsample temporally in each block.
        dropout (float): Dropout rate for the dropout layers.
        non_linearity (str): Type of non-linearity to use.
    """

    def __init__(
        self,
        in_channels: int = 3,
        dim=128,
        z_dim=4,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        attn_scales=(),
        temperal_downsample=(True, True, False),
        dropout=0.0,
        non_linearity: str = "silu",
        is_residual: bool = False,  # wan 2.2 vae use a residual downblock
        use_parallel_encode: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        dim_mult = list(dim_mult)
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = list(attn_scales)
        self.temperal_downsample = list(temperal_downsample)
        self.nonlinearity = get_act_fn(non_linearity)
        self.use_parallel_encode = use_parallel_encode
        self.downsample_count = max(len(dim_mult) - 1, 0)

        # dimensions
        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0

        world_size = 1
        if dist.is_initialized():
            world_size = get_sp_world_size()

        if use_parallel_encode and world_size > 1:
            self.parallel_group = get_sp_group()
            CausalConv3d = partial(
                SpatialParallelCausalConv3d, parallel_group=self.parallel_group
            )
            ResidualDownBlock = partial(
                WanDistResidualDownBlock, parallel_group=self.parallel_group
            )
            ResidualBlock = partial(
                WanDistResidualBlock, parallel_group=self.parallel_group
            )
            AttentionBlock = partial(
                WanDistAttentionBlock, parallel_group=self.parallel_group
            )
            Resample = partial(WanDistResample, parallel_group=self.parallel_group)
            MidBlock = partial(WanDistMidBlock, parallel_group=self.parallel_group)
        else:
            CausalConv3d = WanCausalConv3d
            ResidualDownBlock = WanResidualDownBlock
            ResidualBlock = WanResidualBlock
            AttentionBlock = WanAttentionBlock
            Resample = WanResample
            MidBlock = WanMidBlock

        # init block
        self.conv_in = CausalConv3d(in_channels, dims[0], 3, padding=1)

        # downsample blocks
        self.down_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            # residual (+attention) blocks
            if is_residual:
                self.down_blocks.append(
                    ResidualDownBlock(
                        in_dim,
                        out_dim,
                        dropout,
                        num_res_blocks,
                        temperal_downsample=(
                            temperal_downsample[i] if i != len(dim_mult) - 1 else False
                        ),
                        down_flag=i != len(dim_mult) - 1,
                    )
                )
            else:
                for _ in range(num_res_blocks):
                    self.down_blocks.append(ResidualBlock(in_dim, out_dim, dropout))
                    if scale in attn_scales:
                        self.down_blocks.append(AttentionBlock(out_dim))
                    in_dim = out_dim

                # downsample block
                if i != len(dim_mult) - 1:
                    mode = "downsample3d" if temperal_downsample[i] else "downsample2d"
                    self.down_blocks.append(Resample(out_dim, mode=mode))
                    scale /= 2.0

        # middle blocks
        self.mid_block = MidBlock(out_dim, dropout, non_linearity, num_layers=1)

        # output blocks
        self.norm_out = WanRMS_norm(out_dim, images=False)
        self.conv_out = CausalConv3d(out_dim, z_dim, 3, padding=1)

        self.world_size = 1
        self.rank = 0
        if dist.is_initialized():
            self.world_size = get_sp_world_size()
            self.rank = get_sp_parallel_rank()

    def forward(self, x):
        expected_local_height = None
        expected_height = None
        if self.use_parallel_encode and self.world_size > 1:
            x, expected_height, expected_local_height = split_for_parallel_encode(
                x, self.downsample_count, self.world_size, self.rank
            )

        _feat_cache = feat_cache.get()
        _feat_idx = feat_idx.get()
        if _feat_cache is not None:
            idx = _feat_idx
            x = _run_cached_causal_conv(self.conv_in, x, _feat_cache, idx)
            _feat_idx += 1
            feat_cache.set(_feat_cache)
            feat_idx.set(_feat_idx)
        else:
            x = self.conv_in(x)

        ## downsamples
        for layer in self.down_blocks:
            x = layer(x)

        ## middle
        if self.use_parallel_encode and self.world_size > 1:
            x = ensure_local_height(x, expected_local_height)
        x = self.mid_block(x)

        ## head
        x = self.norm_out(x)
        x = self.nonlinearity(x)

        _feat_cache = feat_cache.get()
        _feat_idx = feat_idx.get()
        if _feat_cache is not None:
            idx = _feat_idx
            x = _run_cached_causal_conv(self.conv_out, x, _feat_cache, idx)
            _feat_idx += 1
            feat_cache.set(_feat_cache)
            feat_idx.set(_feat_idx)
        else:
            x = self.conv_out(x)

        if self.use_parallel_encode and self.world_size > 1:
            x = gather_and_trim_height(
                x, expected_height, parallel_group=self.parallel_group
            )
        return x


# adapted from: https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/autoencoders/autoencoder_kl_wan.py
class WanResidualUpBlock(nn.Module):
    """
    A block that handles upsampling for the WanVAE decoder.
    Args:
        in_dim (int): Input dimension
        out_dim (int): Output dimension
        num_res_blocks (int): Number of residual blocks
        dropout (float): Dropout rate
        temperal_upsample (bool): Whether to upsample on temporal dimension
        up_flag (bool): Whether to upsample or not
        non_linearity (str): Type of non-linearity to use
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        dropout: float = 0.0,
        temperal_upsample: bool = False,
        up_flag: bool = False,
        non_linearity: str = "silu",
        *,
        residual_block_cls=WanResidualBlock,
        resample_cls=WanResample,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2,
            )
        else:
            self.avg_shortcut = None

        # create residual blocks
        resnets = []
        current_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(
                residual_block_cls(current_dim, out_dim, dropout, non_linearity)
            )
            current_dim = out_dim

        self.resnets = nn.ModuleList(resnets)

        # Add upsampling layer if needed
        if up_flag:
            upsample_mode = "upsample3d" if temperal_upsample else "upsample2d"
            self.upsampler = resample_cls(
                out_dim, mode=upsample_mode, upsample_out_dim=out_dim
            )
        else:
            self.upsampler = None

    def forward(self, x):
        return residual_up_block_forward(self, x)


class WanUpBlock(nn.Module):
    """
    A block that handles upsampling for the WanVAE decoder.

    Args:
        in_dim (int): Input dimension
        out_dim (int): Output dimension
        num_res_blocks (int): Number of residual blocks
        dropout (float): Dropout rate
        upsample_mode (str, optional): Mode for upsampling ('upsample2d' or 'upsample3d')
        non_linearity (str): Type of non-linearity to use
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        dropout: float = 0.0,
        upsample_mode: str | None = None,
        non_linearity: str = "silu",
        *,
        residual_block_cls=WanResidualBlock,
        resample_cls=WanResample,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # Create layers list
        resnets = []
        # Add residual blocks and attention if needed
        current_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(
                residual_block_cls(current_dim, out_dim, dropout, non_linearity)
            )
            current_dim = out_dim

        self.resnets = nn.ModuleList(resnets)

        # Add upsampling layer if needed
        self.upsamplers = None
        if upsample_mode is not None:
            self.upsamplers = nn.ModuleList([resample_cls(out_dim, mode=upsample_mode)])

    def forward(self, x):
        return up_block_forward(self, x)


class WanDistResidualUpBlock(WanResidualUpBlock):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        dropout: float = 0.0,
        temperal_upsample: bool = False,
        up_flag: bool = False,
        non_linearity: str = "silu",
    ):
        super().__init__(
            in_dim,
            out_dim,
            num_res_blocks,
            dropout=dropout,
            temperal_upsample=temperal_upsample,
            up_flag=up_flag,
            non_linearity=non_linearity,
            residual_block_cls=WanDistResidualBlock,
            resample_cls=WanDistResample,
        )


class WanDistUpBlock(WanUpBlock):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        dropout: float = 0.0,
        upsample_mode: str | None = None,
        non_linearity: str = "silu",
    ):
        super().__init__(
            in_dim,
            out_dim,
            num_res_blocks,
            dropout=dropout,
            upsample_mode=upsample_mode,
            non_linearity=non_linearity,
            residual_block_cls=WanDistResidualBlock,
            resample_cls=WanDistResample,
        )


class WanDecoder3d(nn.Module):
    r"""
    A 3D decoder module.

    Args:
        dim (int): The base number of channels in the first layer.
        z_dim (int): The dimensionality of the latent space.
        dim_mult (list of int): Multipliers for the number of channels in each block.
        num_res_blocks (int): Number of residual blocks in each block.
        attn_scales (list of float): Scales at which to apply attention mechanisms.
        temperal_upsample (list of bool): Whether to upsample temporally in each block.
        dropout (float): Dropout rate for the dropout layers.
        non_linearity (str): Type of non-linearity to use.
    """

    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        attn_scales=(),
        temperal_upsample=(False, True, True),
        dropout=0.0,
        non_linearity: str = "silu",
        out_channels: int = 3,
        is_residual: bool = False,
        use_parallel_decode: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        dim_mult = list(dim_mult)
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = list(attn_scales)
        self.temperal_upsample = list(temperal_upsample)

        self.nonlinearity = get_act_fn(non_linearity)
        self.use_parallel_decode = use_parallel_decode
        self.upsample_count = 0

        # dimensions
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]

        world_size = 1
        if dist.is_initialized():
            world_size = get_decode_parallel_world_size()

        if use_parallel_decode and world_size > 1:
            CausalConv3d = SpatialParallelCausalConv3d
            MidBlock = WanDistMidBlock
            ResidualUpBlock = WanDistResidualUpBlock
            UpBlock = WanDistUpBlock
        else:
            CausalConv3d = WanCausalConv3d
            MidBlock = WanMidBlock
            ResidualUpBlock = WanResidualUpBlock
            UpBlock = WanUpBlock

        # init block
        self.conv_in = CausalConv3d(z_dim, dims[0], 3, padding=1)

        # middle blocks
        self.mid_block = MidBlock(dims[0], dropout, non_linearity, num_layers=1)

        # upsample blocks
        self.upsample_count = 0
        self.up_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            # residual (+attention) blocks
            if i > 0 and not is_residual:
                # wan vae 2.1
                in_dim = in_dim // 2

            # determine if we need upsampling
            up_flag = i != len(dim_mult) - 1
            # determine upsampling mode, if not upsampling, set to None
            upsample_mode = None
            if up_flag and temperal_upsample[i]:
                upsample_mode = "upsample3d"
            elif up_flag:
                upsample_mode = "upsample2d"

            # Create and add the upsampling block
            if is_residual:
                up_block = ResidualUpBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=num_res_blocks,
                    dropout=dropout,
                    temperal_upsample=temperal_upsample[i] if up_flag else False,
                    up_flag=up_flag,
                    non_linearity=non_linearity,
                )
            else:
                up_block = UpBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=num_res_blocks,
                    dropout=dropout,
                    upsample_mode=upsample_mode,
                    non_linearity=non_linearity,
                )
            self.up_blocks.append(up_block)
            if up_flag:
                self.upsample_count += 1

        # output blocks
        self.norm_out = WanRMS_norm(out_dim, images=False)
        self.conv_out = CausalConv3d(out_dim, out_channels, 3, padding=1)

        self.world_size = 1
        self.rank = 0
        if dist.is_initialized():
            self.world_size = get_decode_parallel_world_size()
            self.rank = get_decode_parallel_rank()

    def forward(self, x):
        expected_height = None
        if self.use_parallel_decode and self.world_size > 1:
            x, expected_height = split_for_parallel_decode(
                x, self.upsample_count, self.world_size, self.rank
            )

        ## conv1
        _feat_cache = feat_cache.get()
        _feat_idx = feat_idx.get()
        if _feat_cache is not None:
            idx = _feat_idx
            x = _run_cached_causal_conv(self.conv_in, x, _feat_cache, idx)
            _feat_idx += 1
            feat_cache.set(_feat_cache)
            feat_idx.set(_feat_idx)
        else:
            x = self.conv_in(x)

        ## middle
        x = self.mid_block(x)

        ## upsamples
        for up_block in self.up_blocks:
            x = up_block(x)

        ## head
        x = self.norm_out(x)
        x = self.nonlinearity(x)
        _feat_cache = feat_cache.get()
        _feat_idx = feat_idx.get()
        if _feat_cache is not None:
            idx = _feat_idx
            x = _run_cached_causal_conv(self.conv_out, x, _feat_cache, idx)
            _feat_idx += 1
            feat_cache.set(_feat_cache)
            feat_idx.set(_feat_idx)
        else:
            x = self.conv_out(x)

        if self.use_parallel_decode and self.world_size > 1:
            x = gather_and_trim_height(x, expected_height)
        return x


def patchify(x, patch_size):
    if patch_size == 1:
        return x

    if x.dim() == 4:
        x = rearrange(x, "b c (h q) (w r) -> b (c r q) h w", q=patch_size, r=patch_size)
    elif x.dim() == 5:
        x = rearrange(
            x,
            "b c f (h q) (w r) -> b (c r q) f h w",
            q=patch_size,
            r=patch_size,
        )
    else:
        raise ValueError(f"Invalid input shape: {x.shape}")

    return x


def unpatchify(x, patch_size):
    if patch_size == 1:
        return x

    if x.dim() == 4:
        x = rearrange(x, "b (c r q) h w -> b c (h q) (w r)", q=patch_size, r=patch_size)
    elif x.dim() == 5:
        x = rearrange(
            x,
            "b (c r q) f h w -> b c f (h q) (w r)",
            q=patch_size,
            r=patch_size,
        )

    return x


# Official Wan2.1_VAE.pth key -> module key; module-layout keys pass through.
def remap_official_wan_vae_state_key(key: str) -> str:
    if key == "encoder.conv1.weight":
        return "encoder.conv_in.weight"
    if key == "encoder.conv1.bias":
        return "encoder.conv_in.bias"
    if key == "decoder.conv1.weight":
        return "decoder.conv_in.weight"
    if key == "decoder.conv1.bias":
        return "decoder.conv_in.bias"
    if key == "conv1.weight":
        return "quant_conv.weight"
    if key == "conv1.bias":
        return "quant_conv.bias"
    if key == "conv2.weight":
        return "post_quant_conv.weight"
    if key == "conv2.bias":
        return "post_quant_conv.bias"

    if key.startswith("encoder.downsamples."):
        key = key.replace("encoder.downsamples.", "encoder.down_blocks.", 1)
        key = key.replace(".residual.0.gamma", ".norm1.gamma")
        key = key.replace(".residual.2.", ".conv1.")
        key = key.replace(".residual.3.gamma", ".norm2.gamma")
        key = key.replace(".residual.6.", ".conv2.")
        key = key.replace(".shortcut.", ".conv_shortcut.")
        return key

    if key.startswith("encoder.middle.0."):
        key = key.replace("encoder.middle.0.", "encoder.mid_block.resnets.0.", 1)
        key = key.replace(".residual.0.gamma", ".norm1.gamma")
        key = key.replace(".residual.2.", ".conv1.")
        key = key.replace(".residual.3.gamma", ".norm2.gamma")
        key = key.replace(".residual.6.", ".conv2.")
        return key

    if key.startswith("encoder.middle.1."):
        return key.replace("encoder.middle.1.", "encoder.mid_block.attentions.0.", 1)

    if key.startswith("encoder.middle.2."):
        key = key.replace("encoder.middle.2.", "encoder.mid_block.resnets.1.", 1)
        key = key.replace(".residual.0.gamma", ".norm1.gamma")
        key = key.replace(".residual.2.", ".conv1.")
        key = key.replace(".residual.3.gamma", ".norm2.gamma")
        key = key.replace(".residual.6.", ".conv2.")
        return key

    if key.startswith("encoder.head.0.gamma"):
        return key.replace("encoder.head.0.gamma", "encoder.norm_out.gamma", 1)
    if key.startswith("encoder.head.2."):
        return key.replace("encoder.head.2.", "encoder.conv_out.", 1)

    if key.startswith("decoder.middle.0."):
        key = key.replace("decoder.middle.0.", "decoder.mid_block.resnets.0.", 1)
        key = key.replace(".residual.0.gamma", ".norm1.gamma")
        key = key.replace(".residual.2.", ".conv1.")
        key = key.replace(".residual.3.gamma", ".norm2.gamma")
        key = key.replace(".residual.6.", ".conv2.")
        return key

    if key.startswith("decoder.middle.1."):
        return key.replace("decoder.middle.1.", "decoder.mid_block.attentions.0.", 1)

    if key.startswith("decoder.middle.2."):
        key = key.replace("decoder.middle.2.", "decoder.mid_block.resnets.1.", 1)
        key = key.replace(".residual.0.gamma", ".norm1.gamma")
        key = key.replace(".residual.2.", ".conv1.")
        key = key.replace(".residual.3.gamma", ".norm2.gamma")
        key = key.replace(".residual.6.", ".conv2.")
        return key

    if key.startswith("decoder.upsamples."):
        parts = key.split(".")
        flat_idx = int(parts[2])
        block_idx = flat_idx // 4
        block_offset = flat_idx % 4
        if block_idx == 3:
            block_offset = flat_idx - 12
        prefix = f"decoder.up_blocks.{block_idx}."
        suffix = ".".join(parts[3:])
        if block_idx < 3 and block_offset == 3:
            return prefix + "upsamplers.0." + suffix
        res_idx = block_offset
        key = prefix + f"resnets.{res_idx}." + suffix
        key = key.replace(".residual.0.gamma", ".norm1.gamma")
        key = key.replace(".residual.2.", ".conv1.")
        key = key.replace(".residual.3.gamma", ".norm2.gamma")
        key = key.replace(".residual.6.", ".conv2.")
        key = key.replace(".shortcut.", ".conv_shortcut.")
        return key

    if key.startswith("decoder.head.0.gamma"):
        return key.replace("decoder.head.0.gamma", "decoder.norm_out.gamma", 1)
    if key.startswith("decoder.head.2."):
        return key.replace("decoder.head.2.", "decoder.conv_out.", 1)

    return key


class AutoencoderKLWan(ParallelTiledVAE):
    r"""
    A VAE model with KL loss for encoding videos into latents and decoding latent representations into videos.
    Introduced in [Wan 2.1].
    """

    supports_decode_on_frames = True

    # No caller here; the Wan2.2-S2V overlay's _overlay/materialize.py uses it
    # to convert the official VAE file.
    _remap_official_state_key = staticmethod(remap_official_wan_vae_state_key)

    def __init__(
        self,
        config: WanVAEConfig,
    ) -> None:
        nn.Module.__init__(self)
        ParallelTiledVAE.__init__(self, config)

        self.z_dim = config.z_dim
        self.temperal_downsample = list(config.temperal_downsample)
        self.temperal_upsample = list(config.temperal_downsample)[::-1]

        if config.decoder_base_dim is None:
            decoder_base_dim = config.base_dim
        else:
            decoder_base_dim = config.decoder_base_dim

        self.latents_mean = list(config.latents_mean)
        self.latents_std = list(config.latents_std)
        self.shift_factor = config.shift_factor
        self.use_parallel_encode = getattr(config, "use_parallel_encode", False)
        # When auto declines spatial-shard (gfx1250), decode is single-rank and
        # DecodingStage runs it on the main rank alone under cfg-parallel.
        self.use_parallel_decode = config.use_parallel_decode and (
            not is_auto_parallel_decode_mode(config.parallel_decode_mode)
            or should_use_spatial_shard_parallel_decode(config)
        )

        if config.load_encoder:
            self.encoder = WanEncoder3d(
                in_channels=config.in_channels,
                dim=config.base_dim,
                z_dim=self.z_dim * 2,
                dim_mult=config.dim_mult,
                num_res_blocks=config.num_res_blocks,
                attn_scales=config.attn_scales,
                temperal_downsample=self.temperal_downsample,
                dropout=config.dropout,
                is_residual=config.is_residual,
                use_parallel_encode=self.use_parallel_encode,
            )
        self.quant_conv = WanCausalConv3d(self.z_dim * 2, self.z_dim * 2, 1)
        self.post_quant_conv = WanCausalConv3d(self.z_dim, self.z_dim, 1)

        if config.load_decoder:
            self.decoder = WanDecoder3d(
                dim=decoder_base_dim,
                z_dim=self.z_dim,
                dim_mult=config.dim_mult,
                num_res_blocks=config.num_res_blocks,
                attn_scales=config.attn_scales,
                temperal_upsample=self.temperal_upsample,
                dropout=config.dropout,
                out_channels=config.out_channels,
                is_residual=config.is_residual,
                use_parallel_decode=should_use_spatial_shard_parallel_decode(config),
            )

        self.use_feature_cache = config.use_feature_cache
        self._causal_decode_initialized = False

    def enable_conv3d_winograd(self) -> None:
        if not self.config.load_decoder or not self.config.is_residual:
            return
        for block in self.decoder.modules():
            if isinstance(block, WanResidualBlock):
                for conv in (block.conv1, block.conv2):
                    if isinstance(conv, WanCausalConv3d):
                        conv._use_winograd = True

    def _should_use_spatial_parallel_decode(self, z: torch.Tensor) -> bool:
        return should_run_spatial_shard_parallel_decode(self.config, z)

    @property
    def checkpoint_key_filter(self) -> Callable[[str], bool] | None:
        # Both quant convolutions are constructed even for a partial VAE.
        skipped = tuple(
            prefix
            for prefix, enabled in (
                ("encoder.", self.config.load_encoder),
                ("decoder.", self.config.load_decoder),
            )
            if not enabled
        )
        return (lambda name: not name.startswith(skipped)) if skipped else None

    def clear_cache(self) -> None:
        def _count_conv3d(model) -> int:
            count = 0
            for m in model.modules():
                if isinstance(m, (WanCausalConv3d, SpatialParallelCausalConv3d)):
                    count += 1
            return count

        if self.config.load_decoder:
            self._conv_num = _count_conv3d(self.decoder)
            self._conv_idx = 0
            self._feat_map = [None] * self._conv_num
        # cache encode
        if self.config.load_encoder:
            self._enc_conv_num = _count_conv3d(self.encoder)
            self._enc_conv_idx = 0
            self._enc_feat_map = [None] * self._enc_conv_num

    def reset_causal_decode_state(self) -> None:
        """Reset decoder feature cache before a new causal video session."""
        self._causal_decode_initialized = False
        if self.use_feature_cache:
            self.clear_cache()

    @contextmanager
    def _fresh_feature_cache(self) -> Iterator[None]:
        """Run on empty causal caches and empty them again, also on error.

        They hold the last frames of every causal conv, 8 GiB for a 720p decode.
        """
        self.clear_cache()
        try:
            yield
        finally:
            self.clear_cache()

    def causal_decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latents while preserving decoder feature cache across chunks."""
        if not self.use_feature_cache:
            return self.decode(z)

        is_first_chunk = not self._causal_decode_initialized
        if is_first_chunk:
            self.clear_cache()

        iter_ = z.shape[2]
        outs = []
        spatial_context = (
            nullcontext()
            if self._should_use_spatial_parallel_decode(z)
            else disable_spatial_parallel_decode()
        )
        try:
            x = self.post_quant_conv(z)
            with spatial_context:
                with forward_context(
                    feat_cache_arg=self._feat_map, feat_idx_arg=self._conv_idx
                ):
                    for i in range(iter_):
                        feat_idx.set(0)
                        first_chunk.set(is_first_chunk and i == 0)
                        outs.append(self.decoder(x[:, :, i : i + 1, :, :]))
        except BaseException:
            # a partial cache cannot continue the session; do not keep it
            self.reset_causal_decode_state()
            raise
        out = torch.cat(outs, 2)

        if self.config.patch_size is not None:
            out = unpatchify(out, patch_size=self.config.patch_size)

        out = out.float()
        out = torch.clamp(out, min=-1.0, max=1.0)
        self._causal_decode_initialized = True
        return out

    @staticmethod
    def causal_prefix_frames(latent_frames: int) -> int:
        return 1 + 4 * (latent_frames - 1)

    @cached_vae_encode
    def encode(self, x: torch.Tensor, latent_frames: int | None = None) -> torch.Tensor:
        """``latent_frames`` zero-pads the latent to that length, for a clip cut to a causal prefix.

        Padding before ``quant_conv`` keeps its input shape, and with it the conv
        algorithm, the same as for the full clip.
        """
        if self.use_feature_cache:
            with self._fresh_feature_cache():
                if self.config.patch_size is not None:
                    x = patchify(x, patch_size=self.config.patch_size)
                iter_ = 1 + (x.shape[2] - 1) // 4
                out = self._encode_causal_groups(
                    x[:, :, :1] if i == 0 else x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i]
                    for i in range(iter_)
                )
                if latent_frames is not None and latent_frames > out.shape[2]:
                    tail = out.new_zeros(
                        (*out.shape[:2], latent_frames - out.shape[2], *out.shape[3:])
                    )
                    if out.is_contiguous(memory_format=torch.channels_last_3d):
                        tail = tail.contiguous(memory_format=torch.channels_last_3d)
                    out = torch.cat([out, tail], 2)
                enc = self._posterior(out)
        else:
            if latent_frames is not None:
                raise ValueError(
                    "AutoencoderKLWan.encode(latent_frames=...) needs the cached causal encode."
                )
            for block in self.encoder.down_blocks:
                if isinstance(block, WanResample) and block.mode == "downsample3d":
                    _padding = list(block.time_conv._padding)
                    _padding[4] = 2
                    block.time_conv._padding = tuple(_padding)
            enc = ParallelTiledVAE.encode(self, x)

        return enc

    def encode_causal_groups(
        self, groups: Iterable[torch.Tensor]
    ) -> DiagonalGaussianDistribution:
        """:meth:`encode` of a clip handed over in its causal groups.

        ``groups`` yields ``[B, C, t, H, W]`` pixels, frame 0 and then four frames
        at a time. One group is pulled per encoder call, so a producer may block
        until its next frames exist. Not cached: a clip that is still arriving has
        no digest to look up.
        """
        if not self.use_feature_cache:
            raise ValueError(
                "AutoencoderKLWan.encode_causal_groups needs the cached causal encode."
            )
        patch_size = self.config.patch_size
        with self._fresh_feature_cache():
            out = self._encode_causal_groups(
                group if patch_size is None else patchify(group, patch_size=patch_size)
                for group in groups
            )
            if out is None:
                raise ValueError("AutoencoderKLWan.encode_causal_groups got no frames.")
            return self._posterior(out)

    def _encode_causal_groups(
        self, groups: Iterable[torch.Tensor], *, use_fast_path: bool = False
    ) -> torch.Tensor | None:
        out = None
        with forward_context(
            feat_cache_arg=self._enc_feat_map,
            feat_idx_arg=self._enc_conv_idx,
            fast_encode=use_fast_path,
        ):
            for group in groups:
                feat_idx.set(0)
                features = self.encoder(group)
                out = features if out is None else torch.cat([out, features], 2)
        return out

    def _posterior(self, features: torch.Tensor) -> DiagonalGaussianDistribution:
        enc = self.quant_conv(features)
        mu, logvar = enc[:, : self.z_dim, :, :, :], enc[:, self.z_dim :, :, :, :]
        return DiagonalGaussianDistribution(torch.cat([mu, logvar], dim=1))

    def encode_video(
        self, x: torch.Tensor, *, use_fast_path: bool = False
    ) -> torch.Tensor:
        """Return only the mean. High-quality video conditioning can opt into Winograd."""
        with self._fresh_feature_cache():
            if self.config.patch_size is not None:
                x = patchify(x, patch_size=self.config.patch_size)
            iter_ = 1 + (x.shape[2] - 1) // 4
            out = self._encode_causal_groups(
                (
                    x[:, :, :1] if i == 0 else x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i]
                    for i in range(iter_)
                ),
                use_fast_path=use_fast_path,
            )
            enc = self.quant_conv(out)
        return enc[:, : self.z_dim]

    def _encode(self, x: torch.Tensor, first_frame=False) -> torch.Tensor:
        with forward_context(first_frame_arg=first_frame, fast_encode=False):
            out = self.encoder(x)
        enc = self.quant_conv(out)
        mu, logvar = enc[:, : self.z_dim, :, :, :], enc[:, self.z_dim :, :, :, :]
        enc = torch.cat([mu, logvar], dim=1)
        return enc

    def tiled_encode(self, x: torch.Tensor) -> torch.Tensor:
        first_frame = x[:, :, 0, :, :].unsqueeze(2)
        first_frame = self._encode(first_frame, first_frame=True)

        enc = ParallelTiledVAE.tiled_encode(self, x)
        enc = enc[:, :, 1:]
        enc = torch.cat([first_frame, enc], dim=2)
        return enc

    def spatial_tiled_encode(self, x: torch.Tensor) -> torch.Tensor:
        first_frame = x[:, :, 0, :, :].unsqueeze(2)
        first_frame = self._encode(first_frame, first_frame=True)

        enc = ParallelTiledVAE.spatial_tiled_encode(self, x)
        enc = enc[:, :, 1:]
        enc = torch.cat([first_frame, enc], dim=2)
        return enc

    def _decode_causal_spatial_tiled(
        self, z: torch.Tensor, on_frames=None
    ) -> torch.Tensor:
        """Spatial-tiled causal decode bounding per-tile feature cache memory."""
        (
            tile_latent_min_h,
            tile_latent_min_w,
            tile_latent_stride_h,
            tile_latent_stride_w,
        ) = self._spatial_tile_geometry()
        blend_h = self.tile_sample_min_height - self.tile_sample_stride_height
        blend_w = self.tile_sample_min_width - self.tile_sample_stride_width
        _, _, iter_, height, width = z.shape

        x = self.post_quant_conv(z)
        rows = []
        with disable_spatial_parallel_decode():
            for row_start in range(0, height, tile_latent_stride_h):
                row = []
                for col_start in range(0, width, tile_latent_stride_w):
                    tile_x = x[
                        :,
                        :,
                        :,
                        row_start : row_start + tile_latent_min_h,
                        col_start : col_start + tile_latent_min_w,
                    ]
                    with self._fresh_feature_cache():
                        with forward_context(
                            feat_cache_arg=self._feat_map, feat_idx_arg=self._conv_idx
                        ):
                            tile_chunks = []
                            for i in range(iter_):
                                feat_idx.set(0)
                                first_chunk.set(i == 0)
                                tile_chunks.append(
                                    self.decoder(tile_x[:, :, i : i + 1, :, :])
                                )
                            tile_out = (
                                torch.cat(tile_chunks, 2)
                                if len(tile_chunks) > 1
                                else tile_chunks[0]
                            )
                    if self.config.patch_size is not None:
                        tile_out = unpatchify(
                            tile_out, patch_size=self.config.patch_size
                        )
                    row.append(tile_out)
                rows.append(row)

        out = self._merge_spatial_tiles(
            rows,
            blend_h,
            blend_w,
            self.tile_sample_stride_height,
            self.tile_sample_stride_width,
        )
        out = out.float()
        out.clamp_(min=-1.0, max=1.0)
        if on_frames is not None:
            t_frames = out.shape[2]
            step = self.temporal_compression_ratio
            on_frames(out[:, :, :1])
            for start in range(1, t_frames, step):
                on_frames(out[:, :, start : start + step])
        return out

    def _decode_temporal_tiled_with_callback(
        self, z: torch.Tensor, on_frames=None
    ) -> torch.Tensor:
        """Temporal-tiled decode that emits each finalized chunk to ``on_frames``."""
        _, _, num_frames, _, _ = z.shape
        tile_latent_min_h = (
            self.tile_sample_min_height // self.spatial_compression_ratio
        )
        tile_latent_min_w = self.tile_sample_min_width // self.spatial_compression_ratio
        tile_latent_min_num_frames = (
            self.tile_sample_min_num_frames // self.temporal_compression_ratio
        )
        tile_latent_stride_num_frames = (
            self.tile_sample_stride_num_frames // self.temporal_compression_ratio
        )
        num_sample_frames = (num_frames - 1) * self.temporal_compression_ratio + 1
        start_frame_idx = self.temporal_compression_ratio - 1
        blend_num_frames = self.blend_num_frames * 2

        result_slices = []
        emitted = 0
        prev_decoded = None
        for idx, start in enumerate(
            range(0, num_frames, tile_latent_stride_num_frames)
        ):
            tile = z[:, :, start : start + tile_latent_min_num_frames + 1, :, :]
            if self.use_tiling and (
                tile.shape[-1] > tile_latent_min_w or tile.shape[-2] > tile_latent_min_h
            ):
                decoded = self.spatial_tiled_decode(tile)
            else:
                decoded = self._decode(tile)
            if idx > 0:
                decoded = decoded[:, :, 1:, :, :]
                decoded = self.blend_t(prev_decoded, decoded, blend_num_frames)
                finalized = decoded[:, :, : self.tile_sample_stride_num_frames, :, :]
            else:
                finalized = decoded[
                    :, :, : self.tile_sample_stride_num_frames + 1, :, :
                ]
            prev_decoded = decoded
            if idx == 0:
                finalized = finalized[:, :, start_frame_idx:, :, :]
            remaining = num_sample_frames - emitted
            if remaining <= 0:
                break
            if finalized.shape[2] > remaining:
                finalized = finalized[:, :, :remaining, :, :]
            result_slices.append(finalized)
            emitted += finalized.shape[2]
            if on_frames is not None:
                on_frames(finalized)
        return (
            torch.cat(result_slices, dim=2)
            if len(result_slices) > 1
            else result_slices[0]
        )

    def decode(self, z: torch.Tensor, on_frames=None) -> torch.Tensor:
        """``on_frames`` receives every returned frame once, in order, as soon as it is final."""
        if self.use_feature_cache:
            (
                tile_latent_min_h,
                tile_latent_min_w,
                _,
                _,
            ) = self._spatial_tile_geometry()
            if self.use_tiling and (
                z.shape[-2] > tile_latent_min_h or z.shape[-1] > tile_latent_min_w
            ):
                return self._decode_causal_spatial_tiled(z, on_frames=on_frames)
            with self._fresh_feature_cache():
                iter_ = z.shape[2]
                x = self.post_quant_conv(z)
                spatial_context = (
                    nullcontext()
                    if self._should_use_spatial_parallel_decode(z)
                    else disable_spatial_parallel_decode()
                )
                with spatial_context:
                    with forward_context(
                        feat_cache_arg=self._feat_map, feat_idx_arg=self._conv_idx
                    ):
                        out_chunks = []
                        for i in range(iter_):
                            feat_idx.set(0)
                            first_chunk.set(i == 0)
                            out_chunks.append(self.decoder(x[:, :, i : i + 1, :, :]))
                            # with the causal cache these frames are final, and full
                            # height even under spatial-parallel decode
                            if on_frames is not None:
                                on_frames(self._output_frames(out_chunks[-1]))
                        out = (
                            torch.cat(out_chunks, 2)
                            if len(out_chunks) > 1
                            else out_chunks[0]
                        )

                if self.config.patch_size is not None:
                    out = unpatchify(out, patch_size=self.config.patch_size)

                out = out.float()
                out.clamp_(min=-1.0, max=1.0)
        else:
            tile_latent_min_num_frames = (
                self.tile_sample_min_num_frames // self.temporal_compression_ratio
            )
            if (
                on_frames is not None
                and self.use_tiling
                and self.use_temporal_tiling
                and not (
                    self.parallel_decode_mode == "tiled"
                    and self.use_parallel_tiling
                    and get_sp_world_size() > 1
                )
                and not self._should_use_spatial_parallel_decode(z)
                and z.shape[2] > tile_latent_min_num_frames
            ):
                return self._decode_temporal_tiled_with_callback(z, on_frames=on_frames)
            out = ParallelTiledVAE.decode(self, z)
            # whole-clip decodes only finish frames at the end
            if on_frames is not None:
                on_frames(out)

        return out

    def _output_frames(self, out: torch.Tensor) -> torch.Tensor:
        """What ``decode`` returns for decoder output ``out``, leaving ``out`` intact."""
        if self.config.patch_size is not None:
            out = unpatchify(out, patch_size=self.config.patch_size)
        return out.float().clamp(min=-1.0, max=1.0)

    def _decode(self, z: torch.Tensor, first_frame=False) -> torch.Tensor:
        x = self.post_quant_conv(z)
        spatial_context = (
            nullcontext()
            if self._should_use_spatial_parallel_decode(z)
            else disable_spatial_parallel_decode()
        )
        with spatial_context:
            with forward_context(first_frame_arg=first_frame):
                out = self.decoder(x)

        out = torch.clamp(out, min=-1.0, max=1.0)

        return out

    def tiled_decode(self, z: torch.Tensor) -> torch.Tensor:
        orig_blend = self.blend_num_frames
        self.blend_num_frames = orig_blend * 2
        try:
            dec = ParallelTiledVAE.tiled_decode(self, z)
        finally:
            self.blend_num_frames = orig_blend
        start_frame_idx = self.temporal_compression_ratio - 1
        dec = dec[:, :, start_frame_idx:]
        return dec

    def spatial_tiled_decode(self, z: torch.Tensor) -> torch.Tensor:
        dec = ParallelTiledVAE.spatial_tiled_decode(self, z)
        start_frame_idx = self.temporal_compression_ratio - 1
        dec = dec[:, :, start_frame_idx:]
        return dec

    def parallel_tiled_decode(self, z: torch.FloatTensor) -> torch.FloatTensor:
        self.blend_num_frames *= 2
        dec = ParallelTiledVAE.parallel_tiled_decode(self, z)
        start_frame_idx = self.temporal_compression_ratio - 1
        dec = dec[:, :, start_frame_idx:]
        return dec


EntryClass = AutoencoderKLWan
