# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Adapted from diffusers

# Copyright 2024 The Hunyuan Team, The HuggingFace Team and The sglang-diffusion Team. All rights reserved.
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import BitExactFusionGate, apply_group_norm_silu
from sglang.multimodal_gen.configs.models.vaes import (
    HunyuanVAEConfig,
    HunyuanVideo15VAEConfig,
)
from sglang.multimodal_gen.runtime.cache.conditioning import cached_vae_encode
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_decode_parallel_rank,
    get_decode_parallel_world_size,
)
from sglang.multimodal_gen.runtime.layers.activation import get_act_fn
from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    SpatialParallelConv3d,
    chunk_height_by_sizes,
    disable_spatial_parallel_decode,
    gather_and_trim_height,
    gather_variable_height,
    spatial_parallel_decode_disabled,
    split_height_for_parallel_decode,
)
from sglang.multimodal_gen.runtime.models.vaes.common import (
    DiagonalGaussianDistribution,
    ParallelTiledVAE,
    can_install_spatial_shard_parallel_decode,
    should_run_spatial_shard_parallel_decode,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import WanRMS_norm
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if current_platform.is_cuda():
    try:
        from sglang.kernels.ops.diffusion import (
            can_use_rmsnorm_silu_causal_pad,
            rmsnorm_silu_causal_pad,
        )
    except ImportError:  # pragma: no cover
        can_use_rmsnorm_silu_causal_pad = None
        rmsnorm_silu_causal_pad = None
else:
    can_use_rmsnorm_silu_causal_pad = None
    rmsnorm_silu_causal_pad = None

logger = init_logger(__name__)


def prepare_causal_attention_mask(
    num_frames: int,
    height_width: int,
    dtype: torch.dtype,
    device: torch.device,
    batch_size: int | None = None,
) -> torch.Tensor:
    indices = torch.arange(1, num_frames + 1, dtype=torch.int32, device=device)
    indices_blocks = indices.repeat_interleave(height_width)
    x, y = torch.meshgrid(indices_blocks, indices_blocks, indexing="xy")
    mask = torch.where(x <= y, 0, -float("inf")).to(dtype=dtype)

    if batch_size is not None:
        mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
    return mask


def _make_spatial_parallel_conv3d(
    conv: nn.Conv3d,
    *,
    height_pad: int,
    width_pad: int,
    padding_mode: str,
) -> SpatialParallelConv3d:
    spatial_conv = SpatialParallelConv3d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=(0, height_pad, width_pad),
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=padding_mode,
    )
    spatial_conv.weight = conv.weight
    spatial_conv.bias = conv.bias
    return spatial_conv


def _group_norm_silu(
    hidden_states: torch.Tensor,
    norm: nn.GroupNorm,
    nonlinearity: nn.Module,
    decode_gate: VaeFastPathGate | None,
) -> torch.Tensor:
    # The fused kernel is not bit-identical to the eager chain, so a decoder
    # site runs it only while its decode-scoped gate is on (not quality="exact").
    if decode_gate is None or decode_gate.enabled:
        return apply_group_norm_silu(hidden_states, norm, nonlinearity)
    return nonlinearity(norm(hidden_states))


def _apply_group_norm_silu(
    hidden_states: torch.Tensor,
    norm: nn.GroupNorm,
    nonlinearity: nn.Module,
    spatial_parallel: bool,
    decode_gate: VaeFastPathGate | None,
) -> torch.Tensor:
    if not spatial_parallel:
        return _group_norm_silu(hidden_states, norm, nonlinearity, decode_gate)
    hidden_states, heights = gather_variable_height(hidden_states)
    hidden_states = _group_norm_silu(
        hidden_states.contiguous(), norm, nonlinearity, decode_gate
    )
    return chunk_height_by_sizes(hidden_states, heights)


class HunyuanVAEAttention(nn.Module):
    def __init__(
        self, in_channels, heads, dim_head, eps, norm_num_groups, bias
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.heads = heads
        self.dim_head = dim_head
        self.eps = eps
        self.norm_num_groups = norm_num_groups
        self.bias = bias

        inner_dim = heads * dim_head

        # Define the projection layers
        self.to_q = nn.Linear(in_channels, inner_dim, bias=bias)
        self.to_k = nn.Linear(in_channels, inner_dim, bias=bias)
        self.to_v = nn.Linear(in_channels, inner_dim, bias=bias)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, in_channels, bias=bias))

        # Optional normalization layers
        self.group_norm = nn.GroupNorm(
            norm_num_groups, in_channels, eps=eps, affine=True
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        num_frames: int | None = None,
    ) -> torch.Tensor:
        residual = hidden_states

        batch_size, sequence_length, _ = hidden_states.shape

        hidden_states = self.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        # Project to query, key, value
        query = self.to_q(hidden_states)
        key = self.to_k(hidden_states)
        value = self.to_v(hidden_states)

        # Reshape for multi-head attention
        head_dim = self.dim_head

        query = query.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)

        if num_frames is None:
            hidden_states = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
            )
        else:
            # each frame sees all spatial tokens in itself and earlier frames
            # slicing the key prefix avoids a quadratic whole-video mask
            tokens_per_frame = sequence_length // num_frames
            hidden_states = torch.cat(
                [
                    F.scaled_dot_product_attention(
                        query[:, :, start : start + tokens_per_frame],
                        key[:, :, : start + tokens_per_frame],
                        value[:, :, : start + tokens_per_frame],
                    )
                    for start in range(0, sequence_length, tokens_per_frame)
                ],
                dim=2,
            )

        # Reshape back
        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch_size, -1, self.heads * head_dim
        )
        hidden_states = hidden_states.to(query.dtype)

        # Linear projection
        hidden_states = self.to_out(hidden_states)

        # Residual connection and rescale
        hidden_states = hidden_states + residual

        return hidden_states


class HunyuanVideoCausalConv3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] = 3,
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
        dilation: int | tuple[int, int, int] = 1,
        bias: bool = True,
        pad_mode: str = "replicate",
    ) -> None:
        super().__init__()

        kernel_size = (
            (kernel_size, kernel_size, kernel_size)
            if isinstance(kernel_size, int)
            else kernel_size
        )

        self.pad_mode = pad_mode
        self.time_causal_padding = (
            kernel_size[0] // 2,
            kernel_size[0] // 2,
            kernel_size[1] // 2,
            kernel_size[1] // 2,
            kernel_size[2] - 1,
            0,
        )
        self.spatial_parallel_time_padding = (
            0,
            0,
            0,
            0,
            kernel_size[2] - 1,
            0,
        )
        self.spatial_parallel = False

        self.conv = nn.Conv3d(
            in_channels, out_channels, kernel_size, stride, padding, dilation, bias=bias
        )

    def enable_spatial_parallel(self) -> None:
        if isinstance(self.conv, SpatialParallelConv3d):
            self.spatial_parallel = True
            return
        if self.conv.kernel_size == (1, 1, 1):
            self.spatial_parallel = True
            return
        self.conv = _make_spatial_parallel_conv3d(
            self.conv,
            height_pad=self.time_causal_padding[2],
            width_pad=self.time_causal_padding[0],
            padding_mode=self.pad_mode,
        )
        self.spatial_parallel = True

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        padding = (
            self.spatial_parallel_time_padding
            if self.spatial_parallel
            else self.time_causal_padding
        )
        if any(padding):
            hidden_states = F.pad(hidden_states, padding, mode=self.pad_mode)
        return self.conv(hidden_states)


class HunyuanVideoUpsampleCausal3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        kernel_size: int = 3,
        stride: int = 1,
        bias: bool = True,
        upsample_factor: tuple[int, ...] = (2, 2, 2),
    ) -> None:
        super().__init__()

        out_channels = out_channels or in_channels
        self.upsample_factor = upsample_factor

        self.conv = HunyuanVideoCausalConv3d(
            in_channels, out_channels, kernel_size, stride, bias=bias
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_frames = hidden_states.size(2)

        first_frame, other_frames = hidden_states.split((1, num_frames - 1), dim=2)
        first_frame = F.interpolate(
            first_frame.squeeze(2),
            scale_factor=self.upsample_factor[1:],
            mode="nearest",
        ).unsqueeze(2)

        if num_frames > 1:
            # See: https://github.com/pytorch/pytorch/issues/81665
            # Unless you have a version of pytorch where non-contiguous implementation of F.interpolate
            # is fixed, this will raise either a runtime error, or fail silently with bad outputs.
            # If you are encountering an error here, make sure to try running encoding/decoding with
            # `vae.enable_tiling()` first. If that doesn't work, open an issue at:
            # https://github.com/huggingface/diffusers/issues
            other_frames = other_frames.contiguous()
            other_frames = F.interpolate(
                other_frames, scale_factor=self.upsample_factor, mode="nearest"
            )
            hidden_states = torch.cat((first_frame, other_frames), dim=2)
        else:
            hidden_states = first_frame

        # release interpolation buffers before allocating convolution workspace
        del first_frame, other_frames
        hidden_states = self.conv(hidden_states)
        return hidden_states


class HunyuanVideoDownsampleCausal3D(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: int | None = None,
        padding: int = 1,
        kernel_size: int = 3,
        bias: bool = True,
        stride=2,
    ) -> None:
        super().__init__()
        out_channels = out_channels or channels

        self.conv = HunyuanVideoCausalConv3d(
            channels, out_channels, kernel_size, stride, padding, bias=bias
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.conv(hidden_states)
        return hidden_states


class HunyuanVideoResnetBlockCausal3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        dropout: float = 0.0,
        groups: int = 32,
        eps: float = 1e-6,
        non_linearity: str = "silu",
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels

        self.nonlinearity = get_act_fn(non_linearity)

        self.norm1 = nn.GroupNorm(groups, in_channels, eps=eps, affine=True)
        self.conv1 = HunyuanVideoCausalConv3d(in_channels, out_channels, 3, 1, 0)

        self.norm2 = nn.GroupNorm(groups, out_channels, eps=eps, affine=True)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = HunyuanVideoCausalConv3d(out_channels, out_channels, 3, 1, 0)

        self.conv_shortcut = None
        if in_channels != out_channels:
            self.conv_shortcut = HunyuanVideoCausalConv3d(
                in_channels, out_channels, 1, 1, 0
            )
        self.spatial_parallel = False
        # set on the decoder's blocks; the encoder's blocks carry no gate
        self.decode_fast_path_gate: VaeFastPathGate | None = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.contiguous()
        residual = hidden_states

        hidden_states = _apply_group_norm_silu(
            hidden_states,
            self.norm1,
            self.nonlinearity,
            self.spatial_parallel,
            self.decode_fast_path_gate,
        )
        hidden_states = self.conv1(hidden_states)

        hidden_states = _apply_group_norm_silu(
            hidden_states,
            self.norm2,
            self.nonlinearity,
            self.spatial_parallel,
            self.decode_fast_path_gate,
        )
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.conv2(hidden_states)

        if self.conv_shortcut is not None:
            residual = self.conv_shortcut(residual)

        hidden_states = hidden_states + residual
        return hidden_states


class HunyuanVideoMidBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        dropout: float = 0.0,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_act_fn: str = "silu",
        resnet_groups: int = 32,
        add_attention: bool = True,
        attention_head_dim: int = 1,
    ) -> None:
        super().__init__()
        resnet_groups = (
            resnet_groups if resnet_groups is not None else min(in_channels // 4, 32)
        )
        self.add_attention = add_attention

        # There is always at least one resnet
        resnets = [
            HunyuanVideoResnetBlockCausal3D(
                in_channels=in_channels,
                out_channels=in_channels,
                eps=resnet_eps,
                groups=resnet_groups,
                dropout=dropout,
                non_linearity=resnet_act_fn,
            )
        ]
        attentions: list[HunyuanVAEAttention | None] = []

        for _ in range(num_layers):
            if self.add_attention:
                attentions.append(
                    HunyuanVAEAttention(
                        in_channels,
                        heads=in_channels // attention_head_dim,
                        dim_head=attention_head_dim,
                        eps=resnet_eps,
                        norm_num_groups=resnet_groups,
                        bias=True,
                    )
                )
            else:
                attentions.append(None)

            resnets.append(
                HunyuanVideoResnetBlockCausal3D(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    non_linearity=resnet_act_fn,
                )
            )

        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)

        self.spatial_parallel = False

    def _run_attention(
        self, attn: HunyuanVAEAttention, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        heights = None
        spatial_parallel = (
            self.spatial_parallel and not spatial_parallel_decode_disabled()
        )
        if spatial_parallel:
            hidden_states, heights = gather_variable_height(hidden_states)

        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        hidden_states = hidden_states.permute(0, 2, 3, 4, 1).flatten(1, 3)
        if spatial_parallel:
            hidden_states = attn(hidden_states, num_frames=num_frames)
        else:
            attention_mask = prepare_causal_attention_mask(
                num_frames,
                height * width,
                hidden_states.dtype,
                hidden_states.device,
                batch_size=batch_size,
            )
            hidden_states = attn(hidden_states, attention_mask=attention_mask)
        hidden_states = hidden_states.unflatten(1, (num_frames, height, width)).permute(
            0, 4, 1, 2, 3
        )
        if heights is not None:
            hidden_states = chunk_height_by_sizes(hidden_states, heights)
        return hidden_states

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.resnets[0](hidden_states)

        for attn, resnet in zip(self.attentions, self.resnets[1:], strict=True):
            if attn is not None:
                hidden_states = self._run_attention(attn, hidden_states)

            hidden_states = resnet(hidden_states)

        return hidden_states


class HunyuanVideoDownBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_act_fn: str = "silu",
        resnet_groups: int = 32,
        add_downsample: bool = True,
        downsample_stride: tuple[int, ...] | int = 2,
        downsample_padding: int = 1,
    ) -> None:
        super().__init__()
        resnets = []

        for i in range(num_layers):
            in_channels = in_channels if i == 0 else out_channels
            resnets.append(
                HunyuanVideoResnetBlockCausal3D(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    non_linearity=resnet_act_fn,
                )
            )

        self.resnets = nn.ModuleList(resnets)

        if add_downsample:
            self.downsamplers = nn.ModuleList(
                [
                    HunyuanVideoDownsampleCausal3D(
                        out_channels,
                        out_channels=out_channels,
                        padding=downsample_padding,
                        stride=downsample_stride,
                    )
                ]
            )
        else:
            self.downsamplers = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states)

        if self.downsamplers is not None:
            for downsampler in self.downsamplers:
                hidden_states = downsampler(hidden_states)

        return hidden_states


class HunyuanVideoUpBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_act_fn: str = "silu",
        resnet_groups: int = 32,
        add_upsample: bool = True,
        upsample_scale_factor: tuple[int, ...] = (2, 2, 2),
    ) -> None:
        super().__init__()
        resnets = []

        for i in range(num_layers):
            input_channels = in_channels if i == 0 else out_channels

            resnets.append(
                HunyuanVideoResnetBlockCausal3D(
                    in_channels=input_channels,
                    out_channels=out_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    non_linearity=resnet_act_fn,
                )
            )

        self.resnets = nn.ModuleList(resnets)

        if add_upsample:
            self.upsamplers = nn.ModuleList(
                [
                    HunyuanVideoUpsampleCausal3D(
                        out_channels,
                        out_channels=out_channels,
                        upsample_factor=upsample_scale_factor,
                    )
                ]
            )
        else:
            self.upsamplers = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states)

        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                hidden_states = upsampler(hidden_states)

        return hidden_states


class HunyuanVideoEncoder3D(nn.Module):
    r"""
    Causal encoder for 3D video-like data introduced in [Hunyuan Video](https://huggingface.co/papers/2412.03603).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        down_block_types: tuple[str, ...] = (
            "HunyuanVideoDownBlock3D",
            "HunyuanVideoDownBlock3D",
            "HunyuanVideoDownBlock3D",
            "HunyuanVideoDownBlock3D",
        ),
        block_out_channels: tuple[int, ...] = (128, 256, 512, 512),
        layers_per_block: int = 2,
        norm_num_groups: int = 32,
        act_fn: str = "silu",
        double_z: bool = True,
        mid_block_add_attention=True,
        temporal_compression_ratio: int = 4,
        spatial_compression_ratio: int = 8,
    ) -> None:
        super().__init__()

        self.conv_in = HunyuanVideoCausalConv3d(
            in_channels, block_out_channels[0], kernel_size=3, stride=1
        )
        self.mid_block: HunyuanVideoMidBlock3D | None = None
        self.down_blocks = nn.ModuleList([])

        output_channel = block_out_channels[0]
        for i, down_block_type in enumerate(down_block_types):
            if down_block_type != "HunyuanVideoDownBlock3D":
                raise ValueError(f"Unsupported down_block_type: {down_block_type}")

            input_channel = output_channel
            output_channel = block_out_channels[i]
            is_final_block = i == len(block_out_channels) - 1
            num_spatial_downsample_layers = int(np.log2(spatial_compression_ratio))
            num_time_downsample_layers = int(np.log2(temporal_compression_ratio))

            if temporal_compression_ratio == 4:
                add_spatial_downsample = bool(i < num_spatial_downsample_layers)
                add_time_downsample = bool(
                    i >= (len(block_out_channels) - 1 - num_time_downsample_layers)
                    and not is_final_block
                )
            elif temporal_compression_ratio == 8:
                add_spatial_downsample = bool(i < num_spatial_downsample_layers)
                add_time_downsample = bool(i < num_time_downsample_layers)
            else:
                raise ValueError(
                    f"Unsupported time_compression_ratio: {temporal_compression_ratio}"
                )

            downsample_stride_HW = (2, 2) if add_spatial_downsample else (1, 1)
            downsample_stride_T = (2,) if add_time_downsample else (1,)
            downsample_stride = tuple(downsample_stride_T + downsample_stride_HW)

            down_block = HunyuanVideoDownBlock3D(
                num_layers=layers_per_block,
                in_channels=input_channel,
                out_channels=output_channel,
                add_downsample=bool(add_spatial_downsample or add_time_downsample),
                resnet_eps=1e-6,
                resnet_act_fn=act_fn,
                resnet_groups=norm_num_groups,
                downsample_stride=downsample_stride,
                downsample_padding=0,
            )

            self.down_blocks.append(down_block)

        self.mid_block = HunyuanVideoMidBlock3D(
            in_channels=block_out_channels[-1],
            resnet_eps=1e-6,
            resnet_act_fn=act_fn,
            attention_head_dim=block_out_channels[-1],
            resnet_groups=norm_num_groups,
            add_attention=mid_block_add_attention,
        )

        self.conv_norm_out = nn.GroupNorm(
            num_channels=block_out_channels[-1], num_groups=norm_num_groups, eps=1e-6
        )
        self.conv_act = nn.SiLU()

        conv_out_channels = 2 * out_channels if double_z else out_channels
        self.conv_out = HunyuanVideoCausalConv3d(
            block_out_channels[-1], conv_out_channels, kernel_size=3
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.conv_in(hidden_states)

        for down_block in self.down_blocks:
            hidden_states = down_block(hidden_states)
        assert self.mid_block is not None
        hidden_states = self.mid_block(hidden_states)

        hidden_states = apply_group_norm_silu(
            hidden_states, self.conv_norm_out, self.conv_act
        )
        hidden_states = self.conv_out(hidden_states)

        return hidden_states


class HunyuanVideoDecoder3D(nn.Module):
    r"""
    Causal decoder for 3D video-like data introduced in [Hunyuan Video](https://huggingface.co/papers/2412.03603).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        up_block_types: tuple[str, ...] = (
            "HunyuanVideoUpBlock3D",
            "HunyuanVideoUpBlock3D",
            "HunyuanVideoUpBlock3D",
            "HunyuanVideoUpBlock3D",
        ),
        block_out_channels: tuple[int, ...] = (128, 256, 512, 512),
        layers_per_block: int = 2,
        norm_num_groups: int = 32,
        act_fn: str = "silu",
        mid_block_add_attention=True,
        time_compression_ratio: int = 4,
        spatial_compression_ratio: int = 8,
    ):
        super().__init__()
        self.layers_per_block = layers_per_block

        self.conv_in = HunyuanVideoCausalConv3d(
            in_channels, block_out_channels[-1], kernel_size=3, stride=1
        )
        self.up_blocks = nn.ModuleList([])

        # mid
        self.mid_block = HunyuanVideoMidBlock3D(
            in_channels=block_out_channels[-1],
            resnet_eps=1e-6,
            resnet_act_fn=act_fn,
            attention_head_dim=block_out_channels[-1],
            resnet_groups=norm_num_groups,
            add_attention=mid_block_add_attention,
        )

        # up
        reversed_block_out_channels = list(reversed(block_out_channels))
        output_channel = reversed_block_out_channels[0]
        for i, up_block_type in enumerate(up_block_types):
            if up_block_type != "HunyuanVideoUpBlock3D":
                raise ValueError(f"Unsupported up_block_type: {up_block_type}")

            prev_output_channel = output_channel
            output_channel = reversed_block_out_channels[i]
            is_final_block = i == len(block_out_channels) - 1
            num_spatial_upsample_layers = int(np.log2(spatial_compression_ratio))
            num_time_upsample_layers = int(np.log2(time_compression_ratio))

            if time_compression_ratio == 4:
                add_spatial_upsample = bool(i < num_spatial_upsample_layers)
                add_time_upsample = bool(
                    i >= len(block_out_channels) - 1 - num_time_upsample_layers
                    and not is_final_block
                )
            else:
                raise ValueError(
                    f"Unsupported time_compression_ratio: {time_compression_ratio}"
                )

            upsample_scale_factor_HW = (2, 2) if add_spatial_upsample else (1, 1)
            upsample_scale_factor_T = (2,) if add_time_upsample else (1,)
            upsample_scale_factor = tuple(
                upsample_scale_factor_T + upsample_scale_factor_HW
            )

            up_block = HunyuanVideoUpBlock3D(
                num_layers=self.layers_per_block + 1,
                in_channels=prev_output_channel,
                out_channels=output_channel,
                add_upsample=bool(add_spatial_upsample or add_time_upsample),
                upsample_scale_factor=upsample_scale_factor,
                resnet_eps=1e-6,
                resnet_act_fn=act_fn,
                resnet_groups=norm_num_groups,
            )

            self.up_blocks.append(up_block)
            prev_output_channel = output_channel

        # out
        self.conv_norm_out = nn.GroupNorm(
            num_channels=block_out_channels[0], num_groups=norm_num_groups, eps=1e-6
        )
        self.conv_act = nn.SiLU()
        self.conv_out = HunyuanVideoCausalConv3d(
            block_out_channels[0], out_channels, kernel_size=3
        )

        self.spatial_parallel = False
        self.decode_fast_path_gate: VaeFastPathGate | None = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.conv_in(hidden_states)

        hidden_states = self.mid_block(hidden_states)

        for up_block in self.up_blocks:
            hidden_states = up_block(hidden_states)

        # post-process
        hidden_states = _apply_group_norm_silu(
            hidden_states,
            self.conv_norm_out,
            self.conv_act,
            self.spatial_parallel,
            self.decode_fast_path_gate,
        )
        hidden_states = self.conv_out(hidden_states)

        return hidden_states


def _enable_hunyuan_decoder_spatial_parallel(decoder: nn.Module) -> None:
    for module in decoder.modules():
        if isinstance(module, HunyuanVideoCausalConv3d):
            module.enable_spatial_parallel()
        elif isinstance(module, HunyuanVideoResnetBlockCausal3D):
            module.spatial_parallel = True
        elif isinstance(module, HunyuanVideoMidBlock3D):
            module.spatial_parallel = True
        elif isinstance(module, HunyuanVideoDecoder3D):
            module.spatial_parallel = True


class AutoencoderKLHunyuanVideo(ParallelTiledVAE):
    r"""
    A VAE model with KL loss for encoding videos into latents and decoding latent representations into videos.
    Introduced in [HunyuanVideo](https://huggingface.co/papers/2412.03603).

    This model inherits from [`ModelMixin`]. Check the superclass documentation for it's generic methods implemented
    for all models (such as downloading or saving).
    """

    def __init__(
        self,
        config: HunyuanVAEConfig,
    ) -> None:
        nn.Module.__init__(self)
        ParallelTiledVAE.__init__(self, config)

        # TODO(will): only pass in config. We do this by manually defining a
        # config for hunyuan vae
        self.block_out_channels = config.block_out_channels

        if config.load_encoder:
            self.encoder = HunyuanVideoEncoder3D(
                in_channels=config.in_channels,
                out_channels=config.latent_channels,
                down_block_types=config.down_block_types,
                block_out_channels=config.block_out_channels,
                layers_per_block=config.layers_per_block,
                norm_num_groups=config.norm_num_groups,
                act_fn=config.act_fn,
                double_z=True,
                mid_block_add_attention=config.mid_block_add_attention,
                temporal_compression_ratio=config.temporal_compression_ratio,
                spatial_compression_ratio=config.spatial_compression_ratio,
            )
            self.quant_conv = nn.Conv3d(
                2 * config.latent_channels, 2 * config.latent_channels, kernel_size=1
            )

        if config.load_decoder:
            self.decoder = HunyuanVideoDecoder3D(
                in_channels=config.latent_channels,
                out_channels=config.out_channels,
                up_block_types=config.up_block_types,
                block_out_channels=config.block_out_channels,
                layers_per_block=config.layers_per_block,
                norm_num_groups=config.norm_num_groups,
                act_fn=config.act_fn,
                time_compression_ratio=config.temporal_compression_ratio,
                spatial_compression_ratio=config.spatial_compression_ratio,
                mid_block_add_attention=config.mid_block_add_attention,
            )
            self.post_quant_conv = nn.Conv3d(
                config.latent_channels, config.latent_channels, kernel_size=1
            )
            self._spatial_parallel_decode_enabled = False
            if can_install_spatial_shard_parallel_decode(self.config):
                _enable_hunyuan_decoder_spatial_parallel(self.decoder)
                self._spatial_parallel_decode_enabled = True
            decode_gate = VaeFastPathGate()
            for module in self.decoder.modules():
                if isinstance(
                    module, (HunyuanVideoResnetBlockCausal3D, HunyuanVideoDecoder3D)
                ):
                    module.decode_fast_path_gate = decode_gate
            register_vae_fast_path_gate(self, decode_gate)

    def _should_use_spatial_parallel_decode(self, z: torch.Tensor) -> bool:
        return (
            self._spatial_parallel_decode_enabled
            and should_run_spatial_shard_parallel_decode(self.config, z)
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        enc = self.quant_conv(x)
        return enc

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        z = self.post_quant_conv(z)
        if self._should_use_spatial_parallel_decode(z):
            expected_height = (
                z.shape[-2] * self.config.arch_config.spatial_compression_ratio
            )
            z, expected_height = split_height_for_parallel_decode(
                z,
                expected_height=expected_height,
                world_size=get_decode_parallel_world_size(),
                rank=get_decode_parallel_rank(),
            )
            dec = gather_and_trim_height(self.decoder(z), expected_height)
        elif self._spatial_parallel_decode_enabled:
            with disable_spatial_parallel_decode():
                dec = self.decoder(z)
        else:
            dec = self.decoder(z)
        return dec


def _dcae_pack(x: torch.Tensor, r1: int) -> torch.Tensor:
    """(b, c, r1*f, 2h, 2w) -> (b, r1*2*2*c, f, h, w)."""
    b, c, f, h, w = x.shape
    x = x.view(b, c, f // r1, r1, h // 2, 2, w // 2, 2)
    return x.permute(0, 3, 5, 7, 1, 2, 4, 6).reshape(
        b, r1 * 4 * c, f // r1, h // 2, w // 2
    )


def _dcae_unpack(x: torch.Tensor, r1: int) -> torch.Tensor:
    """(b, r1*2*2*c, f, h, w) -> (b, c, r1*f, 2h, 2w)."""
    b, packed_c, f, h, w = x.shape
    c = packed_c // (r1 * 4)
    x = x.view(b, r1, 2, 2, c, f, h, w)
    return x.permute(0, 4, 5, 1, 6, 2, 7, 3).reshape(b, c, f * r1, h * 2, w * 2)


_CAUSAL_CONV_PAD_3X3 = (1, 1, 1, 1, 2, 0)
# Bit-exact by construction; the gate only catches a platform whose
# aten dispatch differs from the one the kernel replays.
_RMSNORM_SILU_PAD_FUSION = BitExactFusionGate(
    "HunyuanVideo-1.5 VAE RMSNorm + SiLU + causal pad", per_signature=True
)


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    bits = torch.int16 if a.element_size() == 2 else torch.int32
    return a.dtype == b.dtype and torch.equal(a.view(bits), b.view(bits))


def _norm_chain_conv_dtype(x: torch.Tensor) -> torch.dtype | None:
    """Dtype the Conv3d reads ``silu(norm(x))`` in when the norm chain is fp32.

    Under autocast the norm promotes ``x`` to fp32 and the Conv3d casts the
    fp32 activation to the autocast dtype. Without autocast only an fp32 ``x``
    keeps the chain in fp32.
    """
    if torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
        return dtype if dtype in (torch.bfloat16, torch.float16) else None
    return torch.float32 if x.dtype == torch.float32 else None


def _norm_silu_causal_conv(
    norm: WanRMS_norm, conv: HunyuanVideoCausalConv3d, x: torch.Tensor
) -> torch.Tensor | None:
    """``conv(F.silu(norm(x)))`` with the norm chain, SiLU, the causal
    replicate pad and the conv's autocast cast fused into one pass.

    Bit-identical to the eager chain: the activation is fp32 either way and
    is rounded once to ``_norm_chain_conv_dtype(x)`` -- the dtype the conv
    reads it in, so a half ``x`` under a different autocast dtype still gets
    the single rounding the eager conv cast applies. ``None`` when the exact
    fast path does not apply; the caller then runs the original ops.
    """
    if (
        rmsnorm_silu_causal_pad is None
        or type(norm) is not WanRMS_norm
        or not norm.channel_first
        or isinstance(norm.bias, torch.Tensor)
        or type(conv) is not HunyuanVideoCausalConv3d
        or type(conv.conv) is not nn.Conv3d
        or conv.spatial_parallel
        or conv.pad_mode != "replicate"
        or conv.time_causal_padding != _CAUSAL_CONV_PAD_3X3
        or not x.is_cuda
        or torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or x.ndim != 5
    ):
        return None
    out_dtype = _norm_chain_conv_dtype(x)
    if out_dtype is None:
        return None
    # Keep aten's L2 reduction outside the kernel: its order is the reference's.
    # CUDA autocast promotes it to fp32; a half denominator is the half chain
    # outside autocast, which this kernel does not replay.
    denominator = x.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
    if denominator.dtype != torch.float32:
        return None
    sig = (x.device, x.dtype, out_dtype, denominator.dtype, norm.gamma.dtype)
    if not _RMSNORM_SILU_PAD_FUSION.can_attempt(sig):
        return None
    padded = torch.empty(
        (x.shape[0], x.shape[1], x.shape[2] + 2, x.shape[3] + 2, x.shape[4] + 2),
        dtype=out_dtype,
        device=x.device,
    )
    if not can_use_rmsnorm_silu_causal_pad(x, denominator, norm.gamma, padded):
        return None
    try:
        rmsnorm_silu_causal_pad(x, denominator, norm.gamma, float(norm.scale), padded)
        out = conv.conv(padded)
    except Exception as exc:
        _RMSNORM_SILU_PAD_FUSION.on_exception(exc, logger=logger)
        return None
    if _RMSNORM_SILU_PAD_FUSION.is_verified(sig):
        return out
    reference = conv(F.silu(norm(x)))
    return _RMSNORM_SILU_PAD_FUSION.accept_or_fallback(
        out, reference, sig=sig, equal=_bits_equal, logger=logger
    )


class HunyuanVideo15ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.norm1 = WanRMS_norm(in_channels, images=False)
        self.conv1 = HunyuanVideoCausalConv3d(in_channels, out_channels, kernel_size=3)
        self.norm2 = WanRMS_norm(out_channels, images=False)
        self.conv2 = HunyuanVideoCausalConv3d(out_channels, out_channels, kernel_size=3)
        self.conv_shortcut = (
            nn.Conv3d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fused = _norm_silu_causal_conv(self.norm1, self.conv1, x)
        h = self.conv1(F.silu(self.norm1(x))) if fused is None else fused
        fused = _norm_silu_causal_conv(self.norm2, self.conv2, h)
        h = self.conv2(F.silu(self.norm2(h))) if fused is None else fused
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        return x + h


class HunyuanVideo15AttnBlock(nn.Module):
    """Single-head attention in which every frame sees itself and earlier frames."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = WanRMS_norm(channels, images=False)
        self.to_q = nn.Conv3d(channels, channels, kernel_size=1)
        self.to_k = nn.Conv3d(channels, channels, kernel_size=1)
        self.to_v = nn.Conv3d(channels, channels, kernel_size=1)
        self.proj_out = nn.Conv3d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        b, c, f, height, width = h.shape
        q, k, v = (
            proj(h).flatten(2).transpose(1, 2).unsqueeze(1)
            for proj in (self.to_q, self.to_k, self.to_v)
        )
        # slicing the key prefix per frame avoids a quadratic whole-clip mask
        tokens_per_frame = height * width
        out = torch.cat(
            [
                F.scaled_dot_product_attention(
                    q[:, :, start : start + tokens_per_frame],
                    k[:, :, : start + tokens_per_frame],
                    v[:, :, : start + tokens_per_frame],
                )
                for start in range(0, f * tokens_per_frame, tokens_per_frame)
            ],
            dim=2,
        )
        out = out.squeeze(1).transpose(1, 2).reshape(b, c, f, height, width)
        return x + self.proj_out(out)


class HunyuanVideo15Downsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, temporal: bool) -> None:
        super().__init__()
        factor = 8 if temporal else 4
        self.conv = HunyuanVideoCausalConv3d(
            in_channels, out_channels // factor, kernel_size=3
        )
        self.temporal = temporal
        self.group_size = factor * in_channels // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        if not self.temporal:
            shortcut = _dcae_pack(x, r1=1)
            shortcut = shortcut.unflatten(1, (h.shape[1] * 4, self.group_size))
            return _dcae_pack(h, r1=1) + shortcut.mean(dim=2)
        # the first frame has no temporal partner and is packed alone
        h_first = _dcae_pack(h[:, :, :1], r1=1)
        h = torch.cat(
            [torch.cat([h_first, h_first], dim=1), _dcae_pack(h[:, :, 1:], r1=2)],
            dim=2,
        )
        x_first = _dcae_pack(x[:, :, :1], r1=1)
        x_first = x_first.unflatten(1, (h.shape[1], self.group_size // 2)).mean(dim=2)
        x_next = _dcae_pack(x[:, :, 1:], r1=2)
        x_next = x_next.unflatten(1, (h.shape[1], self.group_size)).mean(dim=2)
        return h + torch.cat([x_first, x_next], dim=2)


class HunyuanVideo15Upsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, temporal: bool) -> None:
        super().__init__()
        factor = 8 if temporal else 4
        self.conv = HunyuanVideoCausalConv3d(
            in_channels, out_channels * factor, kernel_size=3
        )
        self.temporal = temporal
        self.repeats = factor * out_channels // in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        if not self.temporal:
            shortcut = x.repeat_interleave(repeats=self.repeats, dim=1)
            return _dcae_unpack(h, r1=1) + _dcae_unpack(shortcut, r1=1)
        # the first frame expands spatially only
        h_first = _dcae_unpack(h[:, :, :1], r1=1)
        h = torch.cat(
            [h_first[:, : h_first.shape[1] // 2], _dcae_unpack(h[:, :, 1:], r1=2)],
            dim=2,
        )
        x_first = _dcae_unpack(x[:, :, :1], r1=1).repeat_interleave(
            repeats=self.repeats // 2, dim=1
        )
        x_next = _dcae_unpack(x[:, :, 1:], r1=2).repeat_interleave(
            repeats=self.repeats, dim=1
        )
        return h + torch.cat([x_first, x_next], dim=2)


class HunyuanVideo15MidBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                HunyuanVideo15ResnetBlock(channels, channels),
                HunyuanVideo15ResnetBlock(channels, channels),
            ]
        )
        self.attentions = nn.ModuleList([HunyuanVideo15AttnBlock(channels)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        return self.resnets[1](self.attentions[0](x))


class HunyuanVideo15Block3D(nn.Module):
    """A stage of resnets followed by an optional DCAE down- or upsampler."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int,
        resampler_name: str,
        resampler: nn.Module | None,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                HunyuanVideo15ResnetBlock(
                    in_channels if i == 0 else out_channels, out_channels
                )
                for i in range(num_layers)
            ]
        )
        # checkpoint names: "downsamplers" in the encoder, "upsamplers" in the decoder
        self.resampler_name = resampler_name
        setattr(
            self,
            resampler_name,
            nn.ModuleList([resampler]) if resampler is not None else None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x)
        resamplers = getattr(self, self.resampler_name)
        if resamplers is not None:
            x = resamplers[0](x)
        return x


class HunyuanVideo15Encoder3D(nn.Module):
    def __init__(self, arch) -> None:
        super().__init__()
        channels = arch.block_out_channels
        num_spatial = int(np.log2(arch.spatial_compression_ratio))
        first_temporal = int(
            np.log2(arch.spatial_compression_ratio // arch.temporal_compression_ratio)
        )
        self.conv_in = HunyuanVideoCausalConv3d(
            arch.in_channels, channels[0], kernel_size=3
        )
        self.down_blocks = nn.ModuleList()
        in_ch = channels[0]
        for i, ch in enumerate(channels):
            down = i < num_spatial
            out_ch = channels[i + 1] if down and arch.downsample_match_channel else ch
            self.down_blocks.append(
                HunyuanVideo15Block3D(
                    in_ch,
                    ch,
                    arch.layers_per_block,
                    "downsamplers",
                    (
                        HunyuanVideo15Downsample(ch, out_ch, i >= first_temporal)
                        if down
                        else None
                    ),
                )
            )
            in_ch = out_ch if down else ch
        self.mid_block = HunyuanVideo15MidBlock(channels[-1])
        self.norm_out = WanRMS_norm(channels[-1], images=False)
        self.conv_out = HunyuanVideoCausalConv3d(
            channels[-1], 2 * arch.latent_channels, kernel_size=3
        )
        self.group_size = channels[-1] // (2 * arch.latent_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x)
        x = self.mid_block(x)
        shortcut = x.unflatten(1, (-1, self.group_size)).mean(dim=2)
        out = _norm_silu_causal_conv(self.norm_out, self.conv_out, x)
        if out is None:
            out = self.conv_out(F.silu(self.norm_out(x)))
        return out + shortcut


class HunyuanVideo15Decoder3D(nn.Module):
    def __init__(self, arch) -> None:
        super().__init__()
        channels = tuple(reversed(arch.block_out_channels))
        num_spatial = int(np.log2(arch.spatial_compression_ratio))
        num_temporal = int(np.log2(arch.temporal_compression_ratio))
        self.repeat = channels[0] // arch.latent_channels
        self.conv_in = HunyuanVideoCausalConv3d(
            arch.latent_channels, channels[0], kernel_size=3
        )
        self.mid_block = HunyuanVideo15MidBlock(channels[0])
        self.up_blocks = nn.ModuleList()
        in_ch = channels[0]
        for i, ch in enumerate(channels):
            up = i < num_spatial or i < num_temporal
            out_ch = channels[i + 1] if up and arch.upsample_match_channel else ch
            self.up_blocks.append(
                HunyuanVideo15Block3D(
                    in_ch,
                    ch,
                    arch.layers_per_block + 1,
                    "upsamplers",
                    (
                        HunyuanVideo15Upsample(ch, out_ch, i < num_temporal)
                        if up
                        else None
                    ),
                )
            )
            in_ch = out_ch if up else ch
        self.norm_out = WanRMS_norm(channels[-1], images=False)
        self.conv_out = HunyuanVideoCausalConv3d(
            channels[-1], arch.out_channels, kernel_size=3
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(z) + z.repeat_interleave(repeats=self.repeat, dim=1)
        x = self.mid_block(x)
        for block in self.up_blocks:
            x = block(x)
        out = _norm_silu_causal_conv(self.norm_out, self.conv_out, x)
        if out is None:
            out = self.conv_out(F.silu(self.norm_out(x)))
        return out


class AutoencoderKLHunyuanVideo15(ParallelTiledVAE):
    """HunyuanVideo-1.5 causal 3D VAE: 32 latent channels, 16x space, 4x time."""

    def __init__(self, config: HunyuanVideo15VAEConfig) -> None:
        nn.Module.__init__(self)
        ParallelTiledVAE.__init__(self, config)
        arch = config.arch_config
        if config.load_encoder:
            self.encoder = HunyuanVideo15Encoder3D(arch)
        if config.load_decoder:
            self.decoder = HunyuanVideo15Decoder3D(arch)

    @cached_vae_encode
    def encode(self, x: torch.Tensor) -> DiagonalGaussianDistribution:
        # the reference encodes the condition image whole, without tiles
        latent_frames = (x.shape[2] - 1) // self.temporal_compression_ratio + 1
        return DiagonalGaussianDistribution(self._encode(x)[:, :, :latent_frames])

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


EntryClass = [AutoencoderKLHunyuanVideo, AutoencoderKLHunyuanVideo15]
