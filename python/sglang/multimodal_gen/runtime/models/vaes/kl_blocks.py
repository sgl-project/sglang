# SPDX-License-Identifier: Apache-2.0
# Adapted from diffusers:
# https://github.com/huggingface/diffusers/blob/v0.37.0/src/diffusers/models/autoencoders/vae.py
# https://github.com/huggingface/diffusers/blob/v0.37.0/src/diffusers/models/unets/unet_2d_blocks.py
"""Encoder and decoder of the 2D KL VAEs, with the module names of diffusers.

The autoencoders and unets packages of diffusers import every model it has, and
transformers with them. Only block types without a definition here load them.
"""

import torch
from diffusers.models.attention_processor import Attention
from diffusers.models.resnet import Downsample2D, ResnetBlock2D, Upsample2D
from torch import nn


def _resnets(
    num_layers: int, in_channels: int, out_channels: int, act_fn: str, groups: int
) -> nn.ModuleList:
    return nn.ModuleList(
        ResnetBlock2D(
            in_channels=in_channels if i == 0 else out_channels,
            out_channels=out_channels,
            temb_channels=None,
            eps=1e-6,
            groups=groups,
            non_linearity=act_fn,
        )
        for i in range(num_layers)
    )


class DownEncoderBlock2D(nn.Module):
    def __init__(
        self,
        num_layers: int,
        in_channels: int,
        out_channels: int,
        add_downsample: bool,
        act_fn: str,
        norm_num_groups: int,
    ):
        super().__init__()
        self.resnets = _resnets(
            num_layers, in_channels, out_channels, act_fn, norm_num_groups
        )
        self.downsamplers = (
            nn.ModuleList(
                [
                    Downsample2D(
                        out_channels,
                        use_conv=True,
                        out_channels=out_channels,
                        padding=0,
                        name="op",
                    )
                ]
            )
            if add_downsample
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states, temb=None)
        if self.downsamplers is not None:
            for downsampler in self.downsamplers:
                hidden_states = downsampler(hidden_states)
        return hidden_states


class UpDecoderBlock2D(nn.Module):
    def __init__(
        self,
        num_layers: int,
        in_channels: int,
        out_channels: int,
        add_upsample: bool,
        act_fn: str,
        norm_num_groups: int,
    ):
        super().__init__()
        self.resnets = _resnets(
            num_layers, in_channels, out_channels, act_fn, norm_num_groups
        )
        self.upsamplers = (
            nn.ModuleList(
                [Upsample2D(out_channels, use_conv=True, out_channels=out_channels)]
            )
            if add_upsample
            else None
        )

    def forward(
        self, hidden_states: torch.Tensor, temb: torch.Tensor | None = None
    ) -> torch.Tensor:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states, temb=temb)
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                hidden_states = upsampler(hidden_states)
        return hidden_states


class MidBlock2D(nn.Module):
    def __init__(
        self, channels: int, act_fn: str, norm_num_groups: int, add_attention: bool
    ):
        super().__init__()
        self.attentions = nn.ModuleList(
            [
                (
                    Attention(
                        channels,
                        heads=1,
                        dim_head=channels,
                        rescale_output_factor=1,
                        eps=1e-6,
                        norm_num_groups=norm_num_groups,
                        residual_connection=True,
                        bias=True,
                        upcast_softmax=True,
                        _from_deprecated_attn_block=True,
                    )
                    if add_attention
                    else None
                )
            ]
        )
        self.resnets = _resnets(2, channels, channels, act_fn, norm_num_groups)

    def forward(
        self, hidden_states: torch.Tensor, temb: torch.Tensor | None = None
    ) -> torch.Tensor:
        hidden_states = self.resnets[0](hidden_states, temb)
        for attn, resnet in zip(self.attentions, self.resnets[1:]):
            if attn is not None:
                hidden_states = attn(hidden_states, temb=temb)
            hidden_states = resnet(hidden_states, temb)
        return hidden_states


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        down_block_types: tuple[str, ...] = ("DownEncoderBlock2D",),
        block_out_channels: tuple[int, ...] = (64,),
        layers_per_block: int = 2,
        norm_num_groups: int = 32,
        act_fn: str = "silu",
        double_z: bool = True,
        mid_block_add_attention: bool = True,
    ):
        super().__init__()
        self.layers_per_block = layers_per_block
        self.conv_in = nn.Conv2d(
            in_channels, block_out_channels[0], kernel_size=3, stride=1, padding=1
        )

        self.down_blocks = nn.ModuleList()
        output_channel = block_out_channels[0]
        for i, block_type in enumerate(down_block_types):
            input_channel = output_channel
            output_channel = block_out_channels[i]
            add_downsample = i != len(block_out_channels) - 1
            if block_type == "DownEncoderBlock2D":
                block = DownEncoderBlock2D(
                    num_layers=layers_per_block,
                    in_channels=input_channel,
                    out_channels=output_channel,
                    add_downsample=add_downsample,
                    act_fn=act_fn,
                    norm_num_groups=norm_num_groups,
                )
            else:
                from diffusers.models.unets.unet_2d_blocks import get_down_block

                block = get_down_block(
                    block_type,
                    num_layers=layers_per_block,
                    in_channels=input_channel,
                    out_channels=output_channel,
                    add_downsample=add_downsample,
                    resnet_eps=1e-6,
                    downsample_padding=0,
                    resnet_act_fn=act_fn,
                    resnet_groups=norm_num_groups,
                    attention_head_dim=output_channel,
                    temb_channels=None,
                )
            self.down_blocks.append(block)

        self.mid_block = MidBlock2D(
            block_out_channels[-1], act_fn, norm_num_groups, mid_block_add_attention
        )
        self.conv_norm_out = nn.GroupNorm(
            num_channels=block_out_channels[-1], num_groups=norm_num_groups, eps=1e-6
        )
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(
            block_out_channels[-1],
            2 * out_channels if double_z else out_channels,
            3,
            padding=1,
        )

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        sample = self.conv_in(sample)
        for block in self.down_blocks:
            sample = block(sample)
        sample = self.mid_block(sample)
        return self.conv_out(self.conv_act(self.conv_norm_out(sample)))


class Decoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        up_block_types: tuple[str, ...] = ("UpDecoderBlock2D",),
        block_out_channels: tuple[int, ...] = (64,),
        layers_per_block: int = 2,
        norm_num_groups: int = 32,
        act_fn: str = "silu",
        mid_block_add_attention: bool = True,
    ):
        super().__init__()
        self.layers_per_block = layers_per_block
        self.conv_in = nn.Conv2d(
            in_channels, block_out_channels[-1], kernel_size=3, stride=1, padding=1
        )
        self.up_blocks = nn.ModuleList()
        self.mid_block = MidBlock2D(
            block_out_channels[-1], act_fn, norm_num_groups, mid_block_add_attention
        )

        reversed_channels = list(reversed(block_out_channels))
        output_channel = reversed_channels[0]
        for i, block_type in enumerate(up_block_types):
            input_channel = output_channel
            output_channel = reversed_channels[i]
            add_upsample = i != len(block_out_channels) - 1
            if block_type == "UpDecoderBlock2D":
                block = UpDecoderBlock2D(
                    num_layers=layers_per_block + 1,
                    in_channels=input_channel,
                    out_channels=output_channel,
                    add_upsample=add_upsample,
                    act_fn=act_fn,
                    norm_num_groups=norm_num_groups,
                )
            else:
                from diffusers.models.unets.unet_2d_blocks import get_up_block

                block = get_up_block(
                    block_type,
                    num_layers=layers_per_block + 1,
                    in_channels=input_channel,
                    out_channels=output_channel,
                    prev_output_channel=input_channel,
                    add_upsample=add_upsample,
                    resnet_eps=1e-6,
                    resnet_act_fn=act_fn,
                    resnet_groups=norm_num_groups,
                    attention_head_dim=output_channel,
                    temb_channels=None,
                    resnet_time_scale_shift="group",
                )
            self.up_blocks.append(block)

        self.conv_norm_out = nn.GroupNorm(
            num_channels=block_out_channels[0], num_groups=norm_num_groups, eps=1e-6
        )
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(block_out_channels[0], out_channels, 3, padding=1)

    def forward(
        self, sample: torch.Tensor, latent_embeds: torch.Tensor | None = None
    ) -> torch.Tensor:
        sample = self.conv_in(sample)
        sample = self.mid_block(sample, latent_embeds)
        for block in self.up_blocks:
            sample = block(sample, latent_embeds)
        return self.conv_out(self.conv_act(self.conv_norm_out(sample)))
