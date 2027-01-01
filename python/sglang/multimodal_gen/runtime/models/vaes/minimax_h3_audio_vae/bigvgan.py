# SPDX-License-Identifier: MIT
# Copyright (c) 2024 NVIDIA CORPORATION.
#   Licensed under the MIT license.

# Adapted from https://github.com/jik876/hifi-gan under the MIT license.
#
# The alias-free resampling primitives (LowPassFilter1d/UpSample1d/
# DownSample1d/Activation1d) are architecture-agnostic DSP building blocks
# shared with the sibling ``kandinsky6_audio_vae/bigvgan.py`` -- both import
# ``Activation1d`` from ``runtime/models/vaes/alias_free.py`` (sibling of
# this package, alongside ``common.py``) instead of each keeping its own copy.

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv1d, ConvTranspose1d, Parameter
from torch.nn.utils.parametrizations import weight_norm

from sglang.kernels.ops.diffusion import BitExactFusionGate, conv1d_fp64acc
from sglang.multimodal_gen.runtime.layers.custom_op import CustomOp
from sglang.multimodal_gen.runtime.models.vaes.alias_free import Activation1d
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# MIOpen runs the dilated FP32 convs (dilation 3 and 5) on its FP64-accumulating
# naive solver at 4-5 ms a call; the Triton replica of its order is verified per
# shape. Undilated ones take a faster FP32 solver and stay on MIOpen.
_MIOPEN_NAIVE_CONV1D = BitExactFusionGate(
    "BigVGAN dilated conv1d in MIOpen naive order", per_signature=True
)


def _conv1d(conv: Conv1d, x: torch.Tensor) -> torch.Tensor:
    if not (
        current_platform.is_rocm()
        and x.is_cuda
        and x.dtype == torch.float32
        and conv.dilation[0] > 1
    ):
        return conv(x)
    sig = (tuple(x.shape), tuple(conv.weight.shape), conv.padding, conv.dilation)
    if not _MIOPEN_NAIVE_CONV1D.can_attempt(sig):
        return conv(x)

    def fused():
        out = conv1d_fp64acc(
            x,
            conv.weight,
            stride=conv.stride[0],
            padding=conv.padding[0],
            dilation=conv.dilation[0],
            groups=conv.groups,
        )
        return out if conv.bias is None else out + conv.bias[:, None]

    return _MIOPEN_NAIVE_CONV1D.run(fused, lambda: conv(x), sig=sig, logger=logger)


class CustomConvTranspose1d(ConvTranspose1d, CustomOp):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._forward_method = self.dispatch_forward()

    def forward(self, x, output_size=None):
        return CustomOp.forward(self, x, output_size=output_size)

    def forward_native(self, x, output_size=None):
        return super().forward(x, output_size=output_size)

    def forward_cuda(self, x, output_size=None):
        return self.forward_native(x, output_size=output_size)

    def forward_npu(self, x, output_size=None):
        if (
            x.dtype == torch.float32
            and x.ndim == 3
            and self.groups == 1
            and self.dilation == (1,)
            and self.output_padding == (0,)
            and output_size is None
        ):
            weight = self.weight
            if weight.dtype == x.dtype:
                return self._forward_polyphase(x, weight)

        return self.forward_native(x, output_size=output_size)

    def _forward_polyphase(self, x, weight):
        batch, _, length = x.shape
        kernel_size = weight.shape[-1]
        stride, padding = self.stride[0], self.padding[0]
        if kernel_size % stride:
            weight = F.pad(weight, (0, -kernel_size % stride))
        taps = weight.shape[-1] // stride
        phase_weight = (
            weight.reshape(self.in_channels, self.out_channels, taps, stride)
            .permute(1, 3, 0, 2)
            .flip(-1)
            .reshape(self.out_channels * stride, self.in_channels, taps)
        )
        out = F.conv1d(x, phase_weight, padding=taps - 1)
        out = (
            out.reshape(batch, self.out_channels, stride, -1)
            .transpose(2, 3)
            .reshape(batch, self.out_channels, -1)
        )
        output_length = (length - 1) * stride - 2 * padding + kernel_size
        out = out[..., padding : padding + output_length]
        if self.bias is not None:
            out = out + self.bias.reshape(1, -1, 1)
        return out


def get_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


# Adapted from https://github.com/EdwardDixon/snake under the MIT license.
def _snakebeta(x, alpha, beta):
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (beta + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    x = x.reshape(shape)
    return x


# torch.jit.script was removed in PyTorch 2.16.
try:
    snakebeta = torch.jit.script(_snakebeta)
except AttributeError:
    snakebeta = _snakebeta


class SnakeBeta(nn.Module):
    def __init__(
        self, in_features, alpha=1.0, alpha_trainable=True, alpha_logscale=False
    ):
        super(SnakeBeta, self).__init__()
        self.in_features = in_features

        self.alpha_logscale = alpha_logscale
        if self.alpha_logscale:
            self.alpha = Parameter(torch.zeros(in_features) * alpha)
            self.beta = Parameter(torch.zeros(in_features) * alpha)
        else:
            self.alpha = Parameter(torch.ones(in_features) * alpha)
            self.beta = Parameter(torch.ones(in_features) * alpha)

        self.alpha.requires_grad = alpha_trainable
        self.beta.requires_grad = alpha_trainable

    def forward(self, x):
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        beta = self.beta.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
            beta = torch.exp(beta)
        x = snakebeta(x, alpha, beta)
        return x


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self


class AMPBlock1(torch.nn.Module):
    """
    AMPBlock applies SnakeBeta activation functions with trainable parameters that control periodicity, defined for each layer.
    AMPBlock1 has additional self.convs2 that contains additional Conv1d layers with a fixed dilation=1 followed by each layer in self.convs1

    Args:
        h (AttrDict): Hyperparameters.
        channels (int): Number of convolution channels.
        kernel_size (int): Size of the convolution kernel. Default is 3.
        dilation (tuple): Dilation rates for the convolutions. Each dilation layer has two convolutions. Default is (1, 3, 5).
        activation (str): Activation function type. Must be 'snakebeta'.
    """

    def __init__(
        self,
        h: AttrDict,
        channels: int,
        kernel_size: int = 3,
        dilation: tuple = (1, 3, 5),
        activation: str = None,
    ):
        super().__init__()

        self.h = h

        self.convs1 = nn.ModuleList(
            [
                weight_norm(
                    Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        stride=1,
                        dilation=d,
                        padding=get_padding(kernel_size, d),
                    )
                )
                for d in dilation
            ]
        )

        self.convs2 = nn.ModuleList(
            [
                weight_norm(
                    Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        stride=1,
                        dilation=1,
                        padding=get_padding(kernel_size, 1),
                    )
                )
                for _ in range(len(dilation))
            ]
        )

        self.num_layers = len(self.convs1) + len(
            self.convs2
        )  # Total number of conv layers

        if activation == "snakebeta":
            self.activations = nn.ModuleList(
                [
                    Activation1d(
                        activation=SnakeBeta(channels, alpha_logscale=h.snake_logscale)
                    )
                    for _ in range(self.num_layers)
                ]
            )
        else:
            raise NotImplementedError(
                "activation incorrectly specified. check the config file and look for 'activation'."
            )

    def forward(self, x):
        activation_iter = iter(self.activations)
        for c1, c2 in zip(self.convs1, self.convs2):
            a1 = next(activation_iter)
            a2 = next(activation_iter)
            xt = a1(x)
            xt = _conv1d(c1, xt)
            xt = a2(xt)
            xt = _conv1d(c2, xt)
            x = xt.add_(x)

        return x


class BigVGAN(torch.nn.Module):
    """
    BigVGAN is a neural vocoder model that applies anti-aliased periodic activation for residual blocks (resblocks).

    Args:
        h (AttrDict): Hyperparameters.
    """

    def __init__(self, h: AttrDict):
        super().__init__()
        self.h = h

        self.num_kernels = len(h.resblock_kernel_sizes)
        self.num_upsamples = len(h.upsample_rates)

        # Pre-conv
        self.conv_pre = weight_norm(
            Conv1d(h.num_mels, h.upsample_initial_channel, 7, 1, padding=3)
        )

        # Define which AMPBlock to use. BigVGAN uses AMPBlock1 as default
        if h.resblock == "1":
            resblock_class = AMPBlock1
        else:
            raise ValueError(
                f"Incorrect resblock class specified in hyperparameters. Got {h.resblock}"
            )

        # Transposed conv-based upsamplers. does not apply anti-aliasing
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(h.upsample_rates, h.upsample_kernel_sizes)):
            self.ups.append(
                nn.ModuleList(
                    [
                        weight_norm(
                            CustomConvTranspose1d(
                                h.upsample_initial_channel // (2**i),
                                h.upsample_initial_channel // (2 ** (i + 1)),
                                k,
                                u,
                                padding=(k - u) // 2,
                            )
                        )
                    ]
                )
            )

        # Residual blocks using anti-aliased multi-periodicity composition modules (AMP)
        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = h.upsample_initial_channel // (2 ** (i + 1))
            for j, (k, d) in enumerate(
                zip(h.resblock_kernel_sizes, h.resblock_dilation_sizes)
            ):
                self.resblocks.append(
                    resblock_class(h, ch, k, d, activation=h.activation)
                )

        # Post-conv
        if h.activation != "snakebeta":
            raise NotImplementedError(
                "activation incorrectly specified. check the config file and look for 'activation'."
            )
        activation_post = SnakeBeta(ch, alpha_logscale=h.snake_logscale)

        self.activation_post = Activation1d(activation=activation_post)

        # Whether to use bias for the final conv_post. Default to True for backward compatibility
        self.use_bias_at_final = h.get("use_bias_at_final", True)
        self.conv_post = weight_norm(
            Conv1d(ch, 1, 7, 1, padding=3, bias=self.use_bias_at_final)
        )

        # Final tanh activation. Defaults to True for backward compatibility
        self.use_tanh_at_final = h.get("use_tanh_at_final", True)

    def forward(self, x):
        # Pre-conv
        x = self.conv_pre(x)

        for i in range(self.num_upsamples):
            # Upsampling
            for i_up in range(len(self.ups[i])):
                x = self.ups[i][i_up](x)
            # AMP blocks
            xs = None
            for j in range(self.num_kernels):
                if xs is None:
                    xs = self.resblocks[i * self.num_kernels + j](x)
                else:
                    xs += self.resblocks[i * self.num_kernels + j](x)
            x = xs.div_(self.num_kernels)

        # Post-conv
        x = self.activation_post(x)
        x = self.conv_post(x)
        # Final tanh activation
        if self.use_tanh_at_final:
            x.tanh_()
        else:
            x.clamp_(min=-1.0, max=1.0)  # Bound the output to [-1, 1]

        return x
