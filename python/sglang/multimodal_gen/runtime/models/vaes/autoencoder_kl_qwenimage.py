# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Optional, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.activations import get_activation
from diffusers.models.autoencoders.vae import (
    DecoderOutput,
    DiagonalGaussianDistribution,
)
from diffusers.models.modeling_outputs import AutoencoderKLOutput

from sglang.multimodal_gen.configs.models.vaes.qwenimage import QwenImageVAEConfig
from sglang.multimodal_gen.runtime.cache.conditioning import cached_vae_encode
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_decode_parallel_rank,
    get_decode_parallel_world_size,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    SpatialParallelCausalConv3d,
    SpatialParallelConv2d,
    SpatialParallelZeroPad2d,
    causal_conv3d_cat_pad,
    disable_spatial_parallel_decode,
    gather_and_trim_height,
    gather_variable_height,
    spatial_parallel_decode_disabled,
    split_for_parallel_decode,
)
from sglang.multimodal_gen.runtime.models.vaes.common import (
    ParallelTiledVAE,
    can_install_spatial_shard_parallel_decode,
    has_decode_parallel_world,
    should_run_spatial_shard_parallel_decode,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
    remap_official_wan_vae_state_key,
)
from sglang.multimodal_gen.runtime.models.vaes.weight_fold import _weight_key
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if current_platform.is_cuda():
    try:
        from sglang.kernels.ops.diffusion import (
            bias_residual_add,
            can_use_bias_residual_add,
            can_use_conv_bias_epilogue,
            cat_pad_channels_last_3d,
            conv_bias_epilogue,
        )
    except ImportError:  # pragma: no cover
        bias_residual_add = None
        can_use_bias_residual_add = None
        can_use_conv_bias_epilogue = None
        cat_pad_channels_last_3d = None
        conv_bias_epilogue = None
else:
    bias_residual_add = None
    can_use_bias_residual_add = None
    can_use_conv_bias_epilogue = None
    cat_pad_channels_last_3d = None
    conv_bias_epilogue = None

logger = init_logger(__name__)  # pylint: disable=invalid-name

CACHE_T = 2


def _fused_conv_cache_supported(conv: nn.Module, x: torch.Tensor) -> bool:
    """The fused cat+pad writes channels_last_3d, so it only pays off (and is
    only exercised) when the conv weights are channels_last_3d too; the kernel
    symbol being present already implies a CUDA platform."""
    return (
        cat_pad_channels_last_3d is not None
        and type(conv) is QwenImageCausalConv3d
        and x.dim() == 5
        and x.is_cuda
        and conv.weight.is_contiguous(memory_format=torch.channels_last_3d)
        and not torch.compiler.is_compiling()
    )


def _run_cached_causal_conv(
    conv: nn.Module,
    x: torch.Tensor,
    cache_list: list,
    idx: int,
) -> torch.Tensor:
    """Run one causal conv, consuming and refreshing its feature-cache slot.

    Same contract as the Wan VAE helper (this VAE is the Wan 2.1 VAE): the
    fast path builds the conv input (cache frames + hidden state + padding)
    directly in channels_last_3d with one kernel and takes the next cache
    entry as one compact copy of that input's unpadded tail, instead of the
    per-chunk ``clone``/``cat``/``F.pad``/relayout bookkeeping. The compact
    cache holds exactly the reference cache values, so fused and fallback
    chunks can interleave. Pure data movement plus zero fill, so the conv
    input is bit-identical to the aten chain. Falls back to the original op
    chain whenever the fused kernel does not support the request.
    """
    cache = cache_list[idx]
    is_rep = isinstance(cache, str)  # "Rep" marker from QwenImageResample
    payload = None if is_rep else cache
    if _fused_conv_cache_supported(conv, x) and (
        payload is None or (payload.device == x.device and payload.dtype == x.dtype)
    ):
        # Emit exactly the frames the reference bookkeeping would keep: the
        # first chunk of a clip stores only its own tail (``x[:, :, -CACHE_T:]``),
        # later chunks and the "Rep" slot always hold ``CACHE_T`` frames. This
        # keeps single-frame (image) decodes from pinning a second full-size
        # frame per conv site.
        keep_t = (
            CACHE_T if (payload is not None or is_rep) else min(CACHE_T, x.shape[2])
        )
        pair = cat_pad_channels_last_3d(x, payload, conv._padding, keep_cache_t=keep_t)
        if pair is not None:
            inp, cache_list[idx] = pair
            return nn.Conv3d.forward(conv, inp)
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
    out = conv(x) if payload is None else conv(x, payload)
    cache_list[idx] = cache_x
    return out


class QwenImageCausalConv3d(nn.Conv3d):
    r"""
    A custom 3D causal convolution layer with feature caching support.

    This layer extends the standard Conv3D layer by ensuring causality in the time dimension and handling feature
    caching for efficient inference.

    Args:
        in_channels (int): Number of channels in the input image
        out_channels (int): Number of channels produced by the convolution
        kernel_size (int or tuple): Size of the convolving kernel
        stride (int or tuple, optional): Stride of the convolution. Default: 1
        padding (int or tuple, optional): Zero-padding added to all three sides of the input. Default: 0
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int, int]],
        stride: Union[int, Tuple[int, int, int]] = 1,
        padding: Union[int, Tuple[int, int, int]] = 0,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )

        # Set up causal padding
        self._padding = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            2 * self.padding[0],
            0,
        )
        self.padding = (0, 0, 0)

    def _can_use_t1_conv2d(self, x: torch.Tensor, cache_x) -> bool:
        gate = getattr(self, "_sgl_gate", None)
        return (
            gate is not None
            and gate.enabled
            and cache_x is None
            and x.dim() == 5
            and x.shape[2] == 1
            and x.is_cuda
            and not torch.compiler.is_compiling()
            and self.stride[0] == 1
            and self.dilation[0] == 1
            and self._padding[4] == self.kernel_size[0] - 1
            and self._padding[5] == 0
            and self._padding[0] == self._padding[1]
            and self._padding[2] == self._padding[3]
        )

    def _t1_conv2d_weight(self) -> torch.Tensor:
        w = self.weight
        key = _weight_key(w)
        if self._sgl_folded is not None and self._sgl_folded_key == key:
            return self._sgl_folded
        w2d = w[:, :, -1, :, :].contiguous(memory_format=torch.channels_last)
        if not torch.cuda.is_current_stream_capturing():
            self._sgl_folded = w2d
            self._sgl_folded_key = key
        return w2d

    def _forward_t1_conv2d(
        self, x: torch.Tensor, *, with_bias: bool = True
    ) -> torch.Tensor:
        x2d = x.squeeze(2)
        if not x2d.is_contiguous(memory_format=torch.channels_last):
            x2d = x2d.contiguous(memory_format=torch.channels_last)
        w2d = self._t1_conv2d_weight()
        bias = self.bias if with_bias else None
        # Defer bias on NHWC outputs to the vectorized Triton bias epilogue
        # instead of aten's unvectorized NHWC bias add kernel.
        defer_epilogue = (
            bias is not None
            and can_use_conv_bias_epilogue is not None
            and x2d.dtype == torch.bfloat16
        )
        y2d = F.conv2d(
            x2d,
            w2d,
            None if defer_epilogue else bias,
            stride=(self.stride[1], self.stride[2]),
            padding=(self._padding[2], self._padding[0]),
            dilation=(self.dilation[1], self.dilation[2]),
            groups=self.groups,
        )
        y = y2d.unsqueeze(2)
        if defer_epilogue:
            if can_use_conv_bias_epilogue(y, bias):
                return conv_bias_epilogue(y, bias)
            return y + bias.to(y.dtype).view(1, -1, 1, 1, 1)
        return y

    def forward(self, x, cache_x=None):
        if self._can_use_t1_conv2d(x, cache_x):
            return self._forward_t1_conv2d(x, with_bias=True)
        padding = list(self._padding)
        if (
            any(padding)
            and _fused_conv_cache_supported(self, x)
            and (
                cache_x is None
                or (cache_x.device == x.device and cache_x.dtype == x.dtype)
            )
        ):
            # Bit-exact: cat + pad + channels_last_3d relayout in one pass.
            inp = cat_pad_channels_last_3d(x, cache_x, padding)
            if inp is not None:
                return super().forward(inp)
        x = causal_conv3d_cat_pad(x, cache_x, padding)
        return super().forward(x)


class QwenImageRMS_norm(nn.Module):
    r"""
    A custom RMS normalization layer.

    Args:
        dim (int): The number of dimensions to normalize over.
        channel_first (bool, optional): Whether the input tensor has channels as the first dimension.
            Default is True.
        images (bool, optional): Whether the input represents image data. Default is True.
        bias (bool, optional): Whether to include a learnable bias term. Default is False.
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

    def forward(self, x):
        return (
            F.normalize(x, dim=(1 if self.channel_first else -1))
            * self.scale
            * self.gamma
            + self.bias
        )


class QwenImageUpsample(nn.Upsample):
    r"""
    Perform upsampling while ensuring the output tensor has the same data type as the input.

    Returns:
        torch.Tensor: Upsampled tensor with the same data type as the input.
    """

    def forward(self, x):
        if current_platform.is_amp_supported():
            # nearest-exact is a pure gather, so bf16/fp16 is bit-identical to
            # the fp32 round trip; skip its three full-size copies.
            return super().forward(x)
        return super().forward(x.float()).type_as(x)


class QwenImageResample(nn.Module):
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

    def __init__(
        self,
        dim: int,
        mode: str,
        conv2d_cls: type[nn.Conv2d] = nn.Conv2d,
        causal_conv3d_cls: type[nn.Conv3d] = QwenImageCausalConv3d,
        zero_pad2d_cls: type[nn.Module] = nn.ZeroPad2d,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.mode = mode

        # layers
        if mode == "upsample2d":
            self.resample = nn.Sequential(
                QwenImageUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                conv2d_cls(dim, dim // 2, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                QwenImageUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                conv2d_cls(dim, dim // 2, 3, padding=1),
            )
            self.time_conv = causal_conv3d_cls(
                dim, dim * 2, (3, 1, 1), padding=(1, 0, 0)
            )

        elif mode == "downsample2d":
            if conv2d_cls is SpatialParallelConv2d:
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
            if conv2d_cls is SpatialParallelConv2d:
                self.resample = nn.Sequential(
                    zero_pad2d_cls((0, 1, 0, 0)),
                    conv2d_cls(dim, dim, 3, stride=(2, 2), height_padding=(0, 1)),
                )
            else:
                self.resample = nn.Sequential(
                    zero_pad2d_cls((0, 1, 0, 1)),
                    conv2d_cls(dim, dim, 3, stride=(2, 2)),
                )
            self.time_conv = causal_conv3d_cls(
                dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0)
            )

        else:
            self.resample = nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        b, c, t, h, w = x.size()
        if self.mode == "upsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = "Rep"
                    feat_idx[0] += 1
                else:
                    x = _run_cached_causal_conv(self.time_conv, x, feat_cache, idx)
                    feat_idx[0] += 1

                    x = x.reshape(b, 2, c, t, h, w)
                    x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)
                    x = x.reshape(b, c, t * 2, h, w)
        t = x.shape[2]
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.resample(x)
        x = x.view(b, t, x.size(1), x.size(2), x.size(3)).permute(0, 2, 1, 3, 4)

        if self.mode == "downsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x.clone()
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -1:, :, :].clone()
                    x = self.time_conv(
                        torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2)
                    )
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
        return x


class QwenImageResidualBlock(nn.Module):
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
        causal_conv3d_cls: type[nn.Conv3d] = QwenImageCausalConv3d,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.nonlinearity = get_activation(non_linearity)

        # layers
        self.norm1 = QwenImageRMS_norm(in_dim, images=False)
        self.conv1 = causal_conv3d_cls(in_dim, out_dim, 3, padding=1)
        self.norm2 = QwenImageRMS_norm(out_dim, images=False)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = causal_conv3d_cls(out_dim, out_dim, 3, padding=1)
        shortcut_conv3d_cls = (
            QwenImageCausalConv3d
            if causal_conv3d_cls is SpatialParallelCausalConv3d
            else causal_conv3d_cls
        )
        self.conv_shortcut = (
            shortcut_conv3d_cls(in_dim, out_dim, 1)
            if in_dim != out_dim
            else nn.Identity()
        )

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        # Apply shortcut connection
        h = self.conv_shortcut(x)

        # First normalization and activation
        x = self.norm1(x)
        x = self.nonlinearity(x)

        defer_conv1_bias = (
            feat_cache is None
            and type(self.conv1) is QwenImageCausalConv3d
            and self.conv1.bias is not None
            and self.conv1._can_use_t1_conv2d(x, None)
            and getattr(self.norm2, "_sgl_gate", None) is not None
        )
        if feat_cache is not None:
            idx = feat_idx[0]
            x = _run_cached_causal_conv(self.conv1, x, feat_cache, idx)
            feat_idx[0] += 1
        elif defer_conv1_bias:
            x = self.conv1._forward_t1_conv2d(x, with_bias=False)
        else:
            x = self.conv1(x)

        # Second normalization and activation
        if defer_conv1_bias:
            x = self.norm2(x, conv_bias=self.conv1.bias)
        else:
            x = self.norm2(x)
        x = self.nonlinearity(x)

        # Dropout
        x = self.dropout(x)

        if feat_cache is not None:
            idx = feat_idx[0]
            x = _run_cached_causal_conv(self.conv2, x, feat_cache, idx)
            feat_idx[0] += 1
        elif (
            type(self.conv2) is QwenImageCausalConv3d
            and self.conv2.bias is not None
            and self.conv2._can_use_t1_conv2d(x, None)
            and can_use_bias_residual_add is not None
        ):
            y = self.conv2._forward_t1_conv2d(x, with_bias=False)
            if can_use_bias_residual_add(y, self.conv2.bias, h):
                return bias_residual_add(y, self.conv2.bias, h)
            return y + self.conv2.bias.to(y.dtype).view(1, -1, 1, 1, 1) + h
        else:
            x = self.conv2(x)

        # Add residual connection
        return x + h


class QwenImageAttentionBlock(nn.Module):
    r"""
    Causal self-attention with a single head.

    Args:
        dim (int): The number of channels in the input tensor.
    """

    def __init__(self, dim, spatial_parallel: bool = False):
        super().__init__()
        self.dim = dim
        self.spatial_parallel = spatial_parallel

        # layers
        self.norm = QwenImageRMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x, rows: tuple[int, int] | None = None):
        spatial_parallel = (
            self.spatial_parallel
            and rows is None
            and not spatial_parallel_decode_disabled()
            and get_decode_parallel_world_size() > 1
        )
        if spatial_parallel:
            x, heights = gather_variable_height(x)
            x = x.contiguous()
            rank = get_decode_parallel_rank()
            rows = (sum(heights[:rank]), heights[rank])

        identity = x
        batch_size, channels, time, height, width = x.size()
        if rows is not None:
            first, out_height = rows
            if out_height == 0:
                mem_fmt = (
                    torch.channels_last_3d
                    if identity.stride(1) == 1
                    else torch.contiguous_format
                )
                return identity[..., first:first, :].contiguous(memory_format=mem_fmt)
        else:
            first, out_height = 0, height

        x = x.permute(0, 2, 1, 3, 4).reshape(batch_size * time, channels, height, width)
        x = self.norm(x)

        # compute query, key, value (global K/V; only local-height rows for Q)
        if rows is not None:
            identity = identity[..., first : first + out_height, :]
            qkv = self.to_qkv(x)
            del x
            q = (
                qkv[:, :channels, first : first + out_height, :]
                .reshape(batch_size * time, 1, channels, -1)
                .permute(0, 1, 3, 2)
                .contiguous()
            )
            kv = (
                qkv[:, channels:, :, :]
                .reshape(batch_size * time, 1, channels * 2, -1)
                .permute(0, 1, 3, 2)
                .contiguous()
            )
            del qkv
            k, v = kv.chunk(2, dim=-1)
            x = F.scaled_dot_product_attention(q, k, v)
            del q, kv, k, v
        else:
            qkv = self.to_qkv(x)
            qkv = qkv.reshape(batch_size * time, 1, channels * 3, -1)
            qkv = qkv.permute(0, 1, 3, 2).contiguous()
            q, k, v = qkv.chunk(3, dim=-1)
            gate = getattr(self, "_sgl_gate", None)
            seq_len = height * width
            if (
                gate is not None
                and gate.high
                and x.is_cuda
                and torch.version.hip is None
                and batch_size * time == 1
                and not torch.compiler.is_compiling()
                and channels > 256
                and seq_len >= 16384
                and q.dtype in (torch.bfloat16, torch.float16)
            ):
                # head_dim > 256 (e.g. 384/512) exceeds FlashAttention/cuDNN's max
                # head_dim=256 and falls back to an SM80 memory-efficient kernel.
                # Chunked cuBLAS GEMMs + softmax hit tensor-core throughput (~3.3x
                # faster at 2K) with >110 dB PSNR while bounding scratch <=512 MiB.
                bq = max(
                    256,
                    min(
                        4096, (512 * 1024 * 1024) // max(seq_len * q.element_size(), 1)
                    ),
                )
                qs = q * (1.0 / math.sqrt(channels))
                kt = k.contiguous().transpose(-2, -1)
                vc = v.contiguous()
                attn_out = torch.empty_like(q)
                for start in range(0, seq_len, bq):
                    end = min(start + bq, seq_len)
                    scores = torch.matmul(qs[:, :, start:end, :], kt)
                    probs = torch.softmax(scores, dim=-1)
                    attn_out[:, :, start:end, :] = torch.matmul(probs, vc)
                x = attn_out
            else:
                x = F.scaled_dot_product_attention(q, k, v)

        x = (
            x.squeeze(1)
            .permute(0, 2, 1)
            .reshape(batch_size * time, channels, out_height, width)
        )

        # output projection
        x = self.proj(x)

        # Reshape back: [(b*t), c, h, w] -> [b, c, t, h, w]
        x = x.view(batch_size, time, channels, out_height, width)
        x = x.permute(0, 2, 1, 3, 4)

        gate = getattr(self, "_sgl_gate", None)
        if gate is not None and gate.enabled and not torch.compiler.is_compiling():
            # ``identity`` carries the decoder's channels_last_3d layout;
            # putting it first makes the sum inherit that layout so the next
            # block's fused RMSNorm+SiLU applies. The add is commutative, but
            # the layout changes the reduction order of an eager norm that
            # follows under fp32 autocast, so this stays quality-gated.
            x = identity + x
        else:
            x = x + identity
        if spatial_parallel:
            mem_fmt = (
                torch.channels_last_3d
                if identity.stride(1) == 1
                else torch.contiguous_format
            )
            x = x.contiguous(memory_format=mem_fmt)
        return x


class QwenImageMidBlock(nn.Module):
    """
    Middle block for QwenImageVAE encoder and decoder.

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
        spatial_parallel: bool = False,
        causal_conv3d_cls: type[nn.Conv3d] = QwenImageCausalConv3d,
    ):
        super().__init__()
        self.dim = dim

        # Create the components
        resnets = [
            QwenImageResidualBlock(dim, dim, dropout, non_linearity, causal_conv3d_cls)
        ]
        attentions = []
        for _ in range(num_layers):
            attentions.append(QwenImageAttentionBlock(dim, spatial_parallel))
            resnets.append(
                QwenImageResidualBlock(
                    dim, dim, dropout, non_linearity, causal_conv3d_cls
                )
            )
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        # First residual block
        x = self.resnets[0](x, feat_cache, feat_idx)

        # Process through attention and residual blocks
        for attn, resnet in zip(self.attentions, self.resnets[1:]):
            if attn is not None:
                x = attn(x)

            x = resnet(x, feat_cache, feat_idx)

        return x


class QwenImageEncoder3d(nn.Module):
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
        dim=128,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[True, True, False],
        dropout=0.0,
        non_linearity: str = "silu",
        input_channels: int = 3,
    ):
        super().__init__()
        dim_mult = list(dim_mult)
        temperal_downsample = list(temperal_downsample)
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample
        self.nonlinearity = get_activation(non_linearity)

        # dimensions
        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0

        # init block
        self.conv_in = QwenImageCausalConv3d(input_channels, dims[0], 3, padding=1)

        # downsample blocks
        self.down_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # residual (+attention) blocks
            for _ in range(num_res_blocks):
                self.down_blocks.append(
                    QwenImageResidualBlock(in_dim, out_dim, dropout)
                )
                if scale in attn_scales:
                    self.down_blocks.append(QwenImageAttentionBlock(out_dim))
                in_dim = out_dim

            # downsample block
            if i != len(dim_mult) - 1:
                mode = "downsample3d" if temperal_downsample[i] else "downsample2d"
                self.down_blocks.append(QwenImageResample(out_dim, mode=mode))
                scale /= 2.0

        # middle blocks
        self.mid_block = QwenImageMidBlock(
            out_dim, dropout, non_linearity, num_layers=1
        )

        # output blocks
        self.norm_out = QwenImageRMS_norm(out_dim, images=False)
        self.conv_out = QwenImageCausalConv3d(out_dim, z_dim, 3, padding=1)

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        if feat_cache is not None:
            idx = feat_idx[0]
            x = _run_cached_causal_conv(self.conv_in, x, feat_cache, idx)
            feat_idx[0] += 1
        else:
            x = self.conv_in(x)

        ## downsamples
        for layer in self.down_blocks:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        ## middle
        x = self.mid_block(x, feat_cache, feat_idx)

        ## head
        x = self.norm_out(x)
        x = self.nonlinearity(x)
        if feat_cache is not None:
            idx = feat_idx[0]
            x = _run_cached_causal_conv(self.conv_out, x, feat_cache, idx)
            feat_idx[0] += 1
        else:
            x = self.conv_out(x)
        return x


class QwenImageUpBlock(nn.Module):
    """
    A block that handles upsampling for the QwenImageVAE decoder.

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
        upsample_mode: Optional[str] = None,
        non_linearity: str = "silu",
        conv2d_cls: type[nn.Conv2d] = nn.Conv2d,
        causal_conv3d_cls: type[nn.Conv3d] = QwenImageCausalConv3d,
        zero_pad2d_cls: type[nn.Module] = nn.ZeroPad2d,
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
                QwenImageResidualBlock(
                    current_dim,
                    out_dim,
                    dropout,
                    non_linearity,
                    causal_conv3d_cls,
                )
            )
            current_dim = out_dim

        self.resnets = nn.ModuleList(resnets)

        # Add upsampling layer if needed
        self.upsamplers = None
        if upsample_mode is not None:
            self.upsamplers = nn.ModuleList(
                [
                    QwenImageResample(
                        out_dim,
                        mode=upsample_mode,
                        conv2d_cls=conv2d_cls,
                        causal_conv3d_cls=causal_conv3d_cls,
                        zero_pad2d_cls=zero_pad2d_cls,
                    )
                ]
            )

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        """
        Forward pass through the upsampling block.

        Args:
            x (torch.Tensor): Input tensor
            feat_cache (list, optional): Feature cache for causal convolutions
            feat_idx (list, optional): Feature index for cache management

        Returns:
            torch.Tensor: Output tensor
        """
        for resnet in self.resnets:
            if feat_cache is not None:
                x = resnet(x, feat_cache, feat_idx)
            else:
                x = resnet(x)

        if self.upsamplers is not None:
            if feat_cache is not None:
                x = self.upsamplers[0](x, feat_cache, feat_idx)
            else:
                x = self.upsamplers[0](x)
        return x


class QwenImageDecoder3d(nn.Module):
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
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_upsample=[False, True, True],
        dropout=0.0,
        non_linearity: str = "silu",
        input_channels=3,
        use_parallel_decode: bool = False,
    ):
        super().__init__()
        dim_mult = list(dim_mult)
        temperal_upsample = list(temperal_upsample)
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample

        self.nonlinearity = get_activation(non_linearity)
        self.use_parallel_decode = use_parallel_decode
        self.upsample_count = 0
        self.world_size = 1
        self.rank = 0
        if dist.is_initialized() and model_parallel_is_initialized():
            self.world_size = get_decode_parallel_world_size()
            self.rank = get_decode_parallel_rank()

        if use_parallel_decode and self.world_size > 1:
            CausalConv3d = SpatialParallelCausalConv3d
            Conv2d = SpatialParallelConv2d
            ZeroPad2d = SpatialParallelZeroPad2d
            spatial_parallel = True
        else:
            CausalConv3d = QwenImageCausalConv3d
            Conv2d = nn.Conv2d
            ZeroPad2d = nn.ZeroPad2d
            spatial_parallel = False

        # dimensions
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        scale = 1.0 / 2 ** (len(dim_mult) - 2)

        # init block
        self.conv_in = CausalConv3d(z_dim, dims[0], 3, padding=1)

        # middle blocks
        self.mid_block = QwenImageMidBlock(
            dims[0],
            dropout,
            non_linearity,
            num_layers=1,
            spatial_parallel=spatial_parallel,
            causal_conv3d_cls=CausalConv3d,
        )

        # upsample blocks
        self.upsample_count = 0
        self.up_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # residual (+attention) blocks
            if i > 0:
                in_dim = in_dim // 2

            # Determine if we need upsampling
            upsample_mode = None
            if i != len(dim_mult) - 1:
                upsample_mode = "upsample3d" if temperal_upsample[i] else "upsample2d"

            # Create and add the upsampling block
            up_block = QwenImageUpBlock(
                in_dim=in_dim,
                out_dim=out_dim,
                num_res_blocks=num_res_blocks,
                dropout=dropout,
                upsample_mode=upsample_mode,
                non_linearity=non_linearity,
                conv2d_cls=Conv2d,
                causal_conv3d_cls=CausalConv3d,
                zero_pad2d_cls=ZeroPad2d,
            )
            self.up_blocks.append(up_block)
            if upsample_mode is not None:
                self.upsample_count += 1

            # Update scale for next iteration
            if upsample_mode is not None:
                scale *= 2.0

        # output blocks
        self.norm_out = QwenImageRMS_norm(out_dim, images=False)
        self.conv_out = CausalConv3d(out_dim, input_channels, 3, padding=1)

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        expected_height = None
        if self.use_parallel_decode and self.world_size > 1:
            x, expected_height = split_for_parallel_decode(
                x, self.upsample_count, self.world_size, self.rank
            )

        ## conv1
        if feat_cache is not None:
            idx = feat_idx[0]
            x = _run_cached_causal_conv(self.conv_in, x, feat_cache, idx)
            feat_idx[0] += 1
        else:
            x = self.conv_in(x)

        ## middle
        x = self.mid_block(x, feat_cache, feat_idx)

        ## upsamples
        for up_block in self.up_blocks:
            x = up_block(x, feat_cache, feat_idx)

        ## head
        x = self.norm_out(x)
        x = self.nonlinearity(x)
        if feat_cache is not None:
            idx = feat_idx[0]
            x = _run_cached_causal_conv(self.conv_out, x, feat_cache, idx)
            feat_idx[0] += 1
        else:
            x = self.conv_out(x)
        if self.use_parallel_decode and self.world_size > 1:
            x = gather_and_trim_height(x, expected_height)
        return x


class AutoencoderKLQwenImage(ParallelTiledVAE):
    r"""
    A VAE model with KL loss for encoding videos into latents and decoding latent representations into videos.

    This model inherits from [`ModelMixin`]. Check the superclass documentation for it's generic methods implemented
    for all models (such as downloading or saving).
    """

    # Single-file checkpoints (e.g. ComfyUI VAEs) keep the original Wan key layout.
    checkpoint_key_mapper = staticmethod(remap_official_wan_vae_state_key)

    # fmt: off
    def __init__(
        self,
        config: QwenImageVAEConfig,
    ) -> None:
        # fmt: on
        super().__init__(config=config)
        base_dim = config.arch_config.base_dim
        z_dim = config.arch_config.z_dim
        dim_mult = config.arch_config.dim_mult
        num_res_blocks = config.arch_config.num_res_blocks
        attn_scales = config.arch_config.attn_scales
        temperal_downsample = config.arch_config.temperal_downsample
        dropout = config.arch_config.dropout
        # non_linearity = config.arch_config.non_linearity
        self.z_dim = z_dim
        self.temperal_downsample = temperal_downsample
        self.temperal_upsample = temperal_downsample[::-1]
        self.input_channels = config.arch_config.input_channels
        self.latents_mean = config.arch_config.latents_mean
        self.vae_config = config
        self.config = config.arch_config
        self.use_parallel_decode = config.use_parallel_decode
        self._spatial_parallel_decode_enabled = (
            can_install_spatial_shard_parallel_decode(config)
        )

        self.encoder = QwenImageEncoder3d(
            base_dim, z_dim * 2, dim_mult, num_res_blocks, attn_scales, self.temperal_downsample, dropout,
            input_channels=self.input_channels
        )
        self.quant_conv = QwenImageCausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.post_quant_conv = QwenImageCausalConv3d(z_dim, z_dim, 1)

        self.decoder = QwenImageDecoder3d(
            base_dim, z_dim, dim_mult, num_res_blocks, attn_scales, self.temperal_upsample, dropout,
            input_channels=self.input_channels,
            use_parallel_decode=self._spatial_parallel_decode_enabled,
        )

        # When decoding a batch of video latents at a time, one can save memory by slicing across the batch dimension
        # to perform decoding of a single video latent at a time.
        self.use_slicing = False

        # When decoding spatially large video latents, the memory requirement is very high. By breaking the video latent
        # frames spatially into smaller tiles and performing multiple forward passes for decoding, and then blending the
        # intermediate tiles together, the memory requirement can be lowered.
        self.use_tiling = False

        # The minimal tile height and width for spatial tiling to be used
        self.tile_sample_min_height = 256
        self.tile_sample_min_width = 256

        # The minimal distance between two spatial tiles
        self.tile_sample_stride_height = 192
        self.tile_sample_stride_width = 192

        cuda_device = get_local_torch_device()
        dtype = torch.get_default_dtype()
        latent_channels = config.arch_config.z_dim

        self.shift_factor = (
            torch.tensor(
                config.arch_config.latents_mean
                if config.arch_config.latents_mean is not None
                else [config.arch_config.shift_factor or 0.0] * latent_channels
            )
            .view(1, latent_channels, 1, 1, 1)
            .to(cuda_device, dtype)
        )



    def enable_tiling(
        self,
        tile_sample_min_height: Optional[int] = None,
        tile_sample_min_width: Optional[int] = None,
        tile_sample_stride_height: Optional[float] = None,
        tile_sample_stride_width: Optional[float] = None,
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
        self.tile_sample_min_height = tile_sample_min_height or self.tile_sample_min_height
        self.tile_sample_min_width = tile_sample_min_width or self.tile_sample_min_width
        self.tile_sample_stride_height = tile_sample_stride_height or self.tile_sample_stride_height
        self.tile_sample_stride_width = tile_sample_stride_width or self.tile_sample_stride_width

    def enable_slicing(self) -> None:
        r"""
        Enable sliced VAE decoding. When this option is enabled, the VAE will split the input tensor in slices to
        compute decoding in several steps. This is useful to save some memory and allow larger batch sizes.
        """
        self.use_slicing = True

    def disable_slicing(self) -> None:
        r"""
        Disable sliced VAE decoding. If `enable_slicing` was previously enabled, this method will go back to computing
        decoding in one step.
        """
        self.use_slicing = False

    def clear_cache(self):
        def _count_conv3d(model):
            count = 0
            for m in model.modules():
                if isinstance(m, (QwenImageCausalConv3d, SpatialParallelCausalConv3d)):
                    count += 1
            return count

        self._conv_num = _count_conv3d(self.decoder)
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num
        # cache encode
        self._enc_conv_num = _count_conv3d(self.encoder)
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._enc_conv_num

    @contextmanager
    def _fresh_feature_cache(self) -> Iterator[None]:
        """Run on empty causal caches and empty them again, also on error."""
        self.clear_cache()
        try:
            yield
        finally:
            self.clear_cache()

    def _encode(self, x: torch.Tensor):
        _, _, num_frame, height, width = x.shape

        if self.use_tiling and (width > self.tile_sample_min_width or height > self.tile_sample_min_height):
            return self.tiled_encode(x)

        if num_frame == 1:
            out = self.encoder(x, feat_cache=None)
            return self.quant_conv(out)

        iter_ = 1 + (num_frame - 1) // 4
        with self._fresh_feature_cache():
            for i in range(iter_):
                self._enc_conv_idx = [0]
                if i == 0:
                    out = self.encoder(x[:, :, :1, :, :], feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx)
                else:
                    out_ = self.encoder(
                        x[:, :, 1 + 4 * (i - 1): 1 + 4 * i, :, :],
                        feat_cache=self._enc_feat_map,
                        feat_idx=self._enc_conv_idx,
                    )
                    out = torch.cat([out, out_], 2)

            enc = self.quant_conv(out)
        return enc

    @cached_vae_encode
    def encode(
        self, x: torch.Tensor, return_dict: bool = True
    ) -> DiagonalGaussianDistribution:
        r"""
        Encode a batch of images into latents.

        Args:
            x (`torch.Tensor`): Input batch of images.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`~models.autoencoder_kl.AutoencoderKLOutput`] instead of a plain tuple.

        Returns:
                The latent representations of the encoded videos. If `return_dict` is True, a
                [`~models.autoencoder_kl.AutoencoderKLOutput`] is returned, otherwise a plain `tuple` is returned.
        """
        if self.use_slicing and x.shape[0] > 1:
            encoded_slices = [self._encode(x_slice) for x_slice in x.split(1)]
            h = torch.cat(encoded_slices)
        else:
            h = self._encode(x)
        posterior = DiagonalGaussianDistribution(h)

        return posterior

    def _should_use_spatial_parallel_decode(self, z: torch.Tensor) -> bool:
        return (
            self._spatial_parallel_decode_enabled
            and should_run_spatial_shard_parallel_decode(self.vae_config, z)
        )

    def _decode_with_parallel_dispatch(self, z: torch.Tensor) -> DecoderOutput:
        if self.use_parallel_decode and has_decode_parallel_world():
            num_frame = z.shape[2]
            num_sample_frames = (num_frame - 1) * self.temporal_compression_ratio + 1
            mode = self.parallel_decode_mode

            if self._should_use_spatial_parallel_decode(z):
                decoded = self._decode(z)[:, :, :num_sample_frames]
            elif self._spatial_parallel_decode_enabled:
                with disable_spatial_parallel_decode():
                    decoded = self._decode(z)[:, :, :num_sample_frames]
            elif mode == "patch":
                decoded = super().parallel_patch_decode(z)[:, :, :num_sample_frames]
            elif mode == "tiled":
                decoded = super().parallel_tiled_decode(z)[:, :, :num_sample_frames]
            else:
                decoded = self._decode(z)[:, :, :num_sample_frames]
            return DecoderOutput(sample=decoded)

        return DecoderOutput(sample=self._decode(z))

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        _, _, num_frame, height, width = z.shape
        tile_latent_min_height = self.tile_sample_min_height // self.spatial_compression_ratio
        tile_latent_min_width = self.tile_sample_min_width // self.spatial_compression_ratio

        if self.use_tiling and (width > tile_latent_min_width or height > tile_latent_min_height):
            return self.tiled_decode(z).sample

        gate = getattr(self.decoder.norm_out, "_sgl_gate", None)
        if num_frame == 1 and gate is not None and gate.enabled:
            x = self.post_quant_conv(z)
            return self.decoder(x, feat_cache=None)

        with self._fresh_feature_cache():
            x = self.post_quant_conv(z)
            for i in range(num_frame):
                self._conv_idx = [0]
                if i == 0:
                    out = self.decoder(
                        x[:, :, i : i + 1, :, :],
                        feat_cache=self._feat_map,
                        feat_idx=self._conv_idx,
                    )
                else:
                    out_ = self.decoder(
                        x[:, :, i : i + 1, :, :],
                        feat_cache=self._feat_map,
                        feat_idx=self._conv_idx,
                    )
                    out = torch.cat([out, out_], 2)
            out = torch.clamp(out, min=-1.0, max=1.0)
        return out

    def decode(self, z: torch.Tensor, return_dict: bool = True) -> Union[DecoderOutput, torch.Tensor]:
        r"""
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
            decoded_slices = [
                self._decode_with_parallel_dispatch(z_slice).sample
                for z_slice in z.split(1)
            ]
            decoded = torch.cat(decoded_slices)
        else:
            decoded = self._decode_with_parallel_dispatch(z).sample

        return decoded

    def blend_v(
        self, a: torch.Tensor, b: torch.Tensor, blend_extent: int
    ) -> torch.Tensor:
        blend_extent = min(a.shape[-2], b.shape[-2], blend_extent)
        if blend_extent <= 0:
            return b
        weight = (
            torch.arange(blend_extent, device=b.device, dtype=b.dtype) / blend_extent
        ).view(1, 1, 1, blend_extent, 1)
        b[:, :, :, :blend_extent, :] = (
            a[:, :, :, -blend_extent:, :] * (1 - weight)
            + b[:, :, :, :blend_extent, :] * weight
        )
        return b

    def blend_h(
        self, a: torch.Tensor, b: torch.Tensor, blend_extent: int
    ) -> torch.Tensor:
        blend_extent = min(a.shape[-1], b.shape[-1], blend_extent)
        if blend_extent <= 0:
            return b
        weight = (
            torch.arange(blend_extent, device=b.device, dtype=b.dtype) / blend_extent
        ).view(1, 1, 1, 1, blend_extent)
        b[:, :, :, :, :blend_extent] = (
            a[:, :, :, :, -blend_extent:] * (1 - weight)
            + b[:, :, :, :, :blend_extent] * weight
        )
        return b

    def tiled_encode(self, x: torch.Tensor) -> AutoencoderKLOutput:
        r"""Encode a batch of images using a tiled encoder.

        Args:
            x (`torch.Tensor`): Input batch of videos.

        Returns:
            `torch.Tensor`:
                The latent representation of the encoded videos.
        """
        _, _, num_frames, height, width = x.shape
        latent_height = height // self.spatial_compression_ratio
        latent_width = width // self.spatial_compression_ratio

        tile_latent_min_height = self.tile_sample_min_height // self.spatial_compression_ratio
        tile_latent_min_width = self.tile_sample_min_width // self.spatial_compression_ratio
        tile_latent_stride_height = self.tile_sample_stride_height // self.spatial_compression_ratio
        tile_latent_stride_width = self.tile_sample_stride_width // self.spatial_compression_ratio

        blend_height = tile_latent_min_height - tile_latent_stride_height
        blend_width = tile_latent_min_width - tile_latent_stride_width

        # Split x into overlapping tiles and encode them separately.
        # The tiles have an overlap to avoid seams between tiles.
        with self._fresh_feature_cache():
            rows = []
            for i in range(0, height, self.tile_sample_stride_height):
                row = []
                for j in range(0, width, self.tile_sample_stride_width):
                    self.clear_cache()
                    time = []
                    frame_range = 1 + (num_frames - 1) // 4
                    for k in range(frame_range):
                        self._enc_conv_idx = [0]
                        if k == 0:
                            tile = x[:, :, :1, i: i + self.tile_sample_min_height, j: j + self.tile_sample_min_width]
                        else:
                            tile = x[
                                :,
                                :,
                                1 + 4 * (k - 1): 1 + 4 * k,
                                i: i + self.tile_sample_min_height,
                                j: j + self.tile_sample_min_width,
                            ]
                        tile = self.encoder(tile, feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx)
                        tile = self.quant_conv(tile)
                        time.append(tile)
                    row.append(torch.cat(time, dim=2))
                rows.append(row)

        result_rows = []
        for i, row in enumerate(rows):
            result_row = []
            for j, tile in enumerate(row):
                # blend the above tile and the left tile
                # to the current tile and add the current tile to the result row
                if i > 0:
                    tile = self.blend_v(rows[i - 1][j], tile, blend_height)
                if j > 0:
                    tile = self.blend_h(row[j - 1], tile, blend_width)
                result_row.append(tile[:, :, :, :tile_latent_stride_height, :tile_latent_stride_width])
            result_rows.append(torch.cat(result_row, dim=-1))

        enc = torch.cat(result_rows, dim=3)[:, :, :, :latent_height, :latent_width]
        return enc

    def tiled_decode(self, z: torch.Tensor, return_dict: bool = True) -> Union[DecoderOutput, torch.Tensor]:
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
        _, _, num_frames, height, width = z.shape
        sample_height = height * self.spatial_compression_ratio
        sample_width = width * self.spatial_compression_ratio

        tile_latent_min_height = self.tile_sample_min_height // self.spatial_compression_ratio
        tile_latent_min_width = self.tile_sample_min_width // self.spatial_compression_ratio
        tile_latent_stride_height = self.tile_sample_stride_height // self.spatial_compression_ratio
        tile_latent_stride_width = self.tile_sample_stride_width // self.spatial_compression_ratio

        blend_height = self.tile_sample_min_height - self.tile_sample_stride_height
        blend_width = self.tile_sample_min_width - self.tile_sample_stride_width

        # Split z into overlapping tiles and decode them separately.
        # The tiles have an overlap to avoid seams between tiles.
        with self._fresh_feature_cache():
            rows = []
            for i in range(0, height, tile_latent_stride_height):
                row = []
                for j in range(0, width, tile_latent_stride_width):
                    tile = z[..., i: i + tile_latent_min_height, j: j + tile_latent_min_width]
                    if num_frames == 1:
                        row.append(self.decoder(self.post_quant_conv(tile)))
                        continue

                    self.clear_cache()
                    time = []
                    for k in range(num_frames):
                        self._conv_idx = [0]
                        frame = self.post_quant_conv(tile[:, :, k: k + 1])
                        decoded = self.decoder(frame, feat_cache=self._feat_map, feat_idx=self._conv_idx)
                        time.append(decoded)
                    row.append(torch.cat(time, dim=2))
                rows.append(row)

        result_rows = []
        for i, row in enumerate(rows):
            result_row = []
            for j, tile in enumerate(row):
                # blend the above tile and the left tile
                # to the current tile and add the current tile to the result row
                if i > 0:
                    tile = self.blend_v(rows[i - 1][j], tile, blend_height)
                if j > 0:
                    tile = self.blend_h(row[j - 1], tile, blend_width)
                result_row.append(tile[:, :, :, : self.tile_sample_stride_height, : self.tile_sample_stride_width])
            result_rows.append(torch.cat(result_row, dim=-1))

        dec = torch.cat(result_rows, dim=3)[:, :, :, :sample_height, :sample_width]

        if not return_dict:
            return (dec,)
        return DecoderOutput(sample=dec)


EntryClass = AutoencoderKLQwenImage
