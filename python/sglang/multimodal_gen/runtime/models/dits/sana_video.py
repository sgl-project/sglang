# Copyright 2025 The HuggingFace Team and SANA-Video Team.
# SPDX-License-Identifier: Apache-2.0
"""Native SGLang implementation of the SANA-Video 3D transformer."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from diffusers.models.embeddings import PixArtAlphaTextProjection

from sglang.kernels.arch import current_arch
from sglang.kernels.numerics import round_bf16_to_fp32
from sglang.kernels.ops.diffusion import (
    SANA_VIDEO_LINEAR_ATTENTION,
    BitExactFusionGate,
    fused_depthwise_conv3x3_bias_glu,
    fused_interleaved_rope_fp64,
    fused_relu_interleaved_rope_fp64,
    tensors_equal,
    try_sana_video_linear_attention,
)
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.multimodal_gen.configs.models.dits.sana_video import SanaVideoConfig
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.layers.linear import MergedColumnParallelLinear
from sglang.multimodal_gen.runtime.layers.rotary_embedding.mrope import (
    get_1d_rotary_pos_embed,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.models.dits.sana import (
    SanaAdaLayerNormSingle,
    sana_conv_bias_glu,
    sana_conv_bias_silu,
    sana_ln_modulate,
    sana_residual_gate_add,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

_is_cuda = current_platform.is_cuda()

logger = init_logger(__name__)

_SANA_VIDEO_ROPE = BitExactFusionGate("SANA-Video fused RoPE")
_SANA_VIDEO_POSITIVE_ROPE = BitExactFusionGate(
    "SANA-Video ReLU and RoPE", per_signature=True
)
_SANA_VIDEO_DEPTHWISE_GLU = BitExactFusionGate(
    "SANA-Video fused depthwise GLU", per_signature=True
)
_SANA_VIDEO_GLUMB_INVERTED = BitExactFusionGate(
    "SANA-Video GLUMBConv inverted 1x1 GEMM epilogue", per_signature=True
)


def apply_interleaved_rotary_emb(
    hidden_states: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> torch.Tensor:
    """Apply Diffusers-compatible interleaved real RoPE to ``[B, N, H, D]``."""
    x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2].to(device=hidden_states.device)
    sin = freqs_sin[..., 1::2].to(device=hidden_states.device)
    output = torch.empty_like(hidden_states)
    output[..., 0::2] = x1 * cos - x2 * sin
    output[..., 1::2] = x1 * sin + x2 * cos
    return output


def apply_interleaved_rotary_emb_pair(
    query: torch.Tensor,
    key: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply paired interleaved RoPE, with a bit-exact eager fallback."""

    def reference():
        return (
            apply_interleaved_rotary_emb(query, freqs_cos, freqs_sin),
            apply_interleaved_rotary_emb(key, freqs_cos, freqs_sin),
        )

    if _is_cuda and query.is_cuda and query.dtype is torch.bfloat16:
        return _SANA_VIDEO_ROPE.run(
            lambda: fused_interleaved_rope_fp64(query, key, freqs_cos, freqs_sin),
            reference,
            equal=tensors_equal,
            logger=logger,
        )
    return reference()


def _positive_and_rotated_qk(
    query: torch.Tensor,
    key: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    def reference():
        positive_q, positive_k = F.relu(query), F.relu(key)
        rotated_q, rotated_k = apply_interleaved_rotary_emb_pair(
            positive_q, positive_k, freqs_cos, freqs_sin
        )
        return positive_q, positive_k, rotated_q, rotated_k

    if (
        not _is_cuda
        or not query.is_cuda
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or query.dtype is not torch.bfloat16
        or key.dtype is not query.dtype
        or freqs_cos.dtype is not torch.float64
        or freqs_sin.dtype is not torch.float64
        or query.device != key.device
        or freqs_cos.device != query.device
        or freqs_sin.device != query.device
        or not all(t.is_contiguous() for t in (query, key, freqs_cos, freqs_sin))
        or query.storage_offset() % 2
        or key.storage_offset() % 2
        or query.ndim != 4
        or query.shape != key.shape
        or query.numel() == 0
        or query.shape[-1] % 2
        or freqs_cos.shape != (1, query.shape[1], 1, query.shape[3])
        or freqs_sin.shape != freqs_cos.shape
    ):
        return reference()
    return _SANA_VIDEO_POSITIVE_ROPE.run(
        lambda: fused_relu_interleaved_rope_fp64(query, key, freqs_cos, freqs_sin),
        reference,
        sig=(query.device, query.shape),
        equal=tensors_equal,
        logger=logger,
    )


class SanaVideoRotaryPosEmbed(nn.Module):
    """3D RoPE split across temporal, height, and width head dimensions."""

    def __init__(
        self,
        attention_head_dim: int,
        patch_size: tuple[int, int, int],
        max_seq_len: int,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.attention_head_dim = attention_head_dim
        self.patch_size = patch_size
        self.max_seq_len = max_seq_len
        self.theta = theta
        self._init_freqs_buffers()

    def _init_freqs_buffers(self) -> None:
        h_dim = w_dim = 2 * (self.attention_head_dim // 6)
        t_dim = self.attention_head_dim - h_dim - w_dim
        self.split_sizes = (t_dim, h_dim, w_dim)

        freqs_cos = []
        freqs_sin = []
        for dim in self.split_sizes:
            cos, sin = get_1d_rotary_pos_embed(
                dim,
                self.max_seq_len,
                theta=self.theta,
                dtype=torch.float64,
            )
            freqs_cos.append(cos.repeat_interleave(2, dim=-1))
            freqs_sin.append(sin.repeat_interleave(2, dim=-1))
        self.register_buffer(
            "freqs_cos", torch.cat(freqs_cos, dim=-1), persistent=False
        )
        self.register_buffer(
            "freqs_sin", torch.cat(freqs_sin, dim=-1), persistent=False
        )

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, num_frames, height, width = hidden_states.shape
        patch_t, patch_h, patch_w = self.patch_size
        frames = num_frames // patch_t
        height = height // patch_h
        width = width // patch_w

        cos_t, cos_h, cos_w = self.freqs_cos.split(self.split_sizes, dim=-1)
        sin_t, sin_h, sin_w = self.freqs_sin.split(self.split_sizes, dim=-1)

        def expand_axis(table, axis):
            if axis == 0:
                return (
                    table[:frames]
                    .view(frames, 1, 1, -1)
                    .expand(frames, height, width, -1)
                )
            if axis == 1:
                return (
                    table[:height]
                    .view(1, height, 1, -1)
                    .expand(frames, height, width, -1)
                )
            return table[:width].view(1, 1, width, -1).expand(frames, height, width, -1)

        cos = torch.cat(
            [
                expand_axis(cos_t, 0),
                expand_axis(cos_h, 1),
                expand_axis(cos_w, 2),
            ],
            dim=-1,
        ).reshape(1, frames * height * width, 1, -1)
        sin = torch.cat(
            [
                expand_axis(sin_t, 0),
                expand_axis(sin_h, 1),
                expand_axis(sin_w, 2),
            ],
            dim=-1,
        ).reshape(1, frames * height * width, 1, -1)
        return cos, sin


@triton.jit
def _glumb_inverted_bias_silu_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    rows,
    out_channels,
    in_channels,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(rows, BLOCK_M)
    num_pid_n = tl.cdiv(out_channels, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < rows
    mask_n = offs_n < out_channels
    # 64-bit row offsets: the caller caps output elements below 2**31, but the
    # row stride of a large video frame still needs the wider arithmetic.
    x_ptrs = x_ptr + offs_m.to(tl.int64)[:, None] * in_channels + offs_k[None, :]
    w_ptrs = w_ptr + offs_n.to(tl.int64)[:, None] * in_channels + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, in_channels, BLOCK_K):
        mask_k = (k + offs_k) < in_channels
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        # bf16 mma with an fp32 accumulator walks K in the same 16-wide groups
        # as cuDNN's channels-last conv; the gate still verifies per signature.
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    # Keep the two BF16 rounding boundaries of the reference chain: the
    # bias-free 1x1 conv stores its fp32 accumulator as bf16 (raw), then
    # fused_bias_silu adds the bias, rounds to bf16 again and applies SiLU.
    raw = acc.to(tl.bfloat16).to(tl.float32)
    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    biased = round_bf16_to_fp32(raw + bias)
    out = biased * tl.sigmoid(biased)
    out_ptrs = out_ptr + offs_m.to(tl.int64)[:, None] * out_channels + offs_n[None, :]
    tl.store(out_ptrs, out.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


_GLUMB_INVERTED_BLOCK_M = 128
_GLUMB_INVERTED_BLOCK_N = 64
_GLUMB_INVERTED_BLOCK_K = 32
_GLUMB_INVERTED_GROUP_M = 8
_GLUMB_INVERTED_WARPS = 4


@replay_launches
def _glumb_inverted_bias_silu_gemm(
    x_rows: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    rows, in_channels = x_rows.shape
    out_channels = weight.shape[0]
    out_rows = torch.empty(
        (rows, out_channels), dtype=x_rows.dtype, device=x_rows.device
    )
    grid = (
        triton.cdiv(rows, _GLUMB_INVERTED_BLOCK_M)
        * triton.cdiv(out_channels, _GLUMB_INVERTED_BLOCK_N),
    )
    with torch.cuda.device(x_rows.device):
        _glumb_inverted_bias_silu_kernel[grid](
            x_rows,
            weight,
            bias,
            out_rows,
            rows,
            out_channels,
            in_channels,
            BLOCK_M=_GLUMB_INVERTED_BLOCK_M,
            BLOCK_N=_GLUMB_INVERTED_BLOCK_N,
            BLOCK_K=_GLUMB_INVERTED_BLOCK_K,
            GROUP_M=_GLUMB_INVERTED_GROUP_M,
            num_warps=_GLUMB_INVERTED_WARPS,
        )
    return out_rows


def _glumb_inverted_bias_silu(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """Fold the GLUMB 1x1 inversion into one BF16 GEMM with a bias-SiLU epilogue.

    On SM120 cuDNN's channels-last 1x1 conv and cuBLAS's BF16 GEMM reduce in the
    same K-chunk order, so the fused Triton GEMM reproduces the conv output
    bit-for-bit; the epilogue keeps the rounded convolution output in registers
    instead of writing the expanded tensor and reading it back for
    ``fused_bias_silu``.  First sight for each signature verifies the whole
    output with ``torch.equal`` and falls back permanently on any mismatch.
    """

    def reference():
        return sana_conv_bias_silu(conv, x, allow_eager=True)

    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not x.is_cuda
        or torch.version.hip is not None
        or x.dtype is not torch.bfloat16
        or x.ndim != 4
        or x.numel() == 0
        or not x.is_contiguous(memory_format=torch.channels_last)
        or type(conv) is not nn.Conv2d
        or conv.kernel_size != (1, 1)
        or conv.stride != (1, 1)
        or conv.padding != (0, 0)
        or conv.dilation != (1, 1)
        or conv.groups != 1
        or conv.in_channels != x.shape[1]
        or conv.padding_mode != "zeros"
        or conv.bias is None
        or conv.weight.dtype is not x.dtype
        or conv.bias.dtype is not x.dtype
        or conv.weight.device != x.device
        or conv.bias.device != x.device
        or not conv.weight.is_contiguous()
        or not conv.bias.is_contiguous()
        or not current_arch().is_sm_at_least(10)
        or not torch.backends.cudnn.enabled
    ):
        return reference()
    batch, channels, height, width = x.shape
    out_channels = conv.out_channels
    rows = batch * height * width
    if rows * out_channels >= 2**31:
        return reference()
    sig = (
        x.shape,
        x.stride(),
        x.device,
        conv.weight.shape,
        conv.weight.stride(),
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.allow_tf32,
        torch.are_deterministic_algorithms_enabled(),
    )

    def fused():
        x_rows = x.permute(0, 2, 3, 1).reshape(rows, channels)
        out_rows = _glumb_inverted_bias_silu_gemm(
            x_rows, conv.weight.view(out_channels, channels), conv.bias
        )
        return out_rows.view(batch, height, width, out_channels).permute(0, 3, 1, 2)

    return _SANA_VIDEO_GLUMB_INVERTED.run(
        fused,
        reference,
        sig=sig,
        equal=tensors_equal,
        logger=logger,
    )


class GLUMBTempConv(nn.Module):
    """SANA-Video gated spatial MLP with temporal aggregation."""

    def __init__(self, channels: int, expand_ratio: float) -> None:
        super().__init__()
        hidden_channels = int(expand_ratio * channels)
        self.conv_inverted = nn.Conv2d(channels, hidden_channels * 2, 1)
        self.conv_depth = nn.Conv2d(
            hidden_channels * 2,
            hidden_channels * 2,
            3,
            padding=1,
            groups=hidden_channels * 2,
        )
        self.conv_point = nn.Conv2d(hidden_channels, channels, 1, bias=False)
        self.conv_temp = nn.Conv2d(
            channels,
            channels,
            kernel_size=(3, 1),
            padding=(1, 0),
            bias=False,
        )

    def _depthwise_glu(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.conv_depth

        def reference():
            return sana_conv_bias_glu(conv, x, allow_eager=True)

        if (
            torch.compiler.is_compiling()
            or not _is_cuda
            or not x.is_cuda
            or torch.is_grad_enabled()
            or x.dtype is not torch.bfloat16
            or x.ndim != 4
            or x.numel() < 2**24
            or not x.is_contiguous(memory_format=torch.channels_last)
            or torch.cuda.get_device_capability(x.device) != (12, 0)
            or not torch.backends.cudnn.enabled
            or type(conv) is not nn.Conv2d
            or conv.kernel_size != (3, 3)
            or conv.stride != (1, 1)
            or conv.padding != (1, 1)
            or conv.dilation != (1, 1)
            or conv.groups != x.shape[1]
            or conv.padding_mode != "zeros"
            or conv.bias is None
        ):
            return reference()
        sig = (
            x.shape,
            x.stride(),
            x.device,
            conv.weight.stride(),
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.allow_tf32,
            torch.are_deterministic_algorithms_enabled(),
        )
        return _SANA_VIDEO_DEPTHWISE_GLU.run(
            lambda: fused_depthwise_conv3x3_bias_glu(x, conv.weight, conv.bias),
            reference,
            sig=sig,
            logger=logger,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, height, width, channels = hidden_states.shape
        hidden_states = hidden_states.reshape(
            batch_size * num_frames, height, width, channels
        ).permute(0, 3, 1, 2)
        # Video's frame-batched activations are large enough to benefit from
        # the rounded post-processing fusions in eager execution as well.
        hidden_states = _glumb_inverted_bias_silu(self.conv_inverted, hidden_states)
        hidden_states = self._depthwise_glu(hidden_states)
        hidden_states = self.conv_point(hidden_states)

        temporal = hidden_states.reshape(
            batch_size, num_frames, channels, height * width
        ).permute(0, 2, 1, 3)
        hidden_states = temporal + self.conv_temp(temporal)
        return hidden_states.permute(0, 2, 3, 1).reshape(
            batch_size, num_frames, height, width, channels
        )


def _normalize_attention_output(
    context: torch.Tensor, normalizer: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    # The reference rounds only after the FP32 product. A BF16 destination
    # preserves that rounding and the subsequent transposed projection layout.
    if dtype == torch.bfloat16 and _is_cuda:
        from sglang.kernels.ops.diffusion import try_sana_context_scale

        out = try_sana_context_scale(context, normalizer)
        if out is not None:
            return out
    if (
        context.is_cuda
        and context.dtype == torch.float32
        and normalizer.dtype == dtype == torch.bfloat16
        and context.is_contiguous()
        and context.ndim == 4
        and normalizer.shape == (*context.shape[:2], 1, context.shape[-1])
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
    ):
        return torch.mul(
            context, normalizer, out=torch.empty_like(context, dtype=dtype)
        )
    return context * normalizer


def _value_fp32(value: torch.Tensor) -> torch.Tensor:
    if _is_cuda:
        from sglang.kernels.ops.diffusion import try_unpack_sana_value

        out = try_unpack_sana_value(value)
        if out is not None:
            return out
    return value.float()


class SanaVideoLinearAttention(nn.Module):
    """Diffusers-compatible ReLU linear attention with packed QKV."""

    def __init__(
        self, query_dim: int, num_heads: int, head_dim: int, bias: bool
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.to_qkv = MergedColumnParallelLinear(
            query_dim,
            [self.inner_dim, self.inner_dim, self.inner_dim],
            bias=bias,
            gather_output=True,
        )
        self.norm_q = RMSNorm(self.inner_dim, eps=1e-5)
        self.norm_k = RMSNorm(self.inner_dim, eps=1e-5)
        self.to_out = nn.ModuleList(
            [nn.Linear(self.inner_dim, query_dim, bias=True), nn.Identity()]
        )
        SANA_VIDEO_LINEAR_ATTENTION.mark(self)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        original_dtype = hidden_states.dtype
        batch_size, sequence_length, _ = hidden_states.shape
        qkv, _ = self.to_qkv(hidden_states)
        query, key, value = qkv.split(self.inner_dim, dim=-1)
        query = self.norm_q(query).view(
            batch_size, sequence_length, self.num_heads, self.head_dim
        )
        key = self.norm_k(key).view(
            batch_size, sequence_length, self.num_heads, self.head_dim
        )
        value = value.view(batch_size, sequence_length, self.num_heads, self.head_dim)

        query, key, query_rotate, key_rotate = _positive_and_rotated_qk(
            query, key, *rotary_emb
        )

        query = query.permute(0, 2, 3, 1)
        key = key.permute(0, 2, 3, 1)
        query_rotate = query_rotate.permute(0, 2, 3, 1)
        key_rotate = key_rotate.permute(0, 2, 3, 1)
        value = value.permute(0, 2, 3, 1)

        normalizer = 1.0 / (
            key.sum(dim=-1, keepdim=True).transpose(-2, -1) @ query + 1e-15
        )
        hidden_states = try_sana_video_linear_attention(
            self, query_rotate, key_rotate, value, normalizer
        )
        if hidden_states is None:
            scores = _value_fp32(value) @ key_rotate.float().transpose(-1, -2)
            hidden_states = _normalize_attention_output(
                scores @ query_rotate.float(), normalizer, original_dtype
            )
        hidden_states = hidden_states.flatten(1, 2).transpose(1, 2)
        hidden_states = hidden_states.to(original_dtype)
        return self.to_out[0](hidden_states)


class SanaVideoCrossAttention(nn.Module):
    """Text cross-attention with packed K/V projections."""

    def __init__(
        self,
        query_dim: int,
        cross_attention_dim: int,
        num_heads: int,
        head_dim: int,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=True)
        self.to_kv = MergedColumnParallelLinear(
            cross_attention_dim,
            [self.inner_dim, self.inner_dim],
            bias=True,
            gather_output=True,
        )
        self.norm_q = RMSNorm(self.inner_dim, eps=1e-5)
        self.norm_k = RMSNorm(self.inner_dim, eps=1e-5)
        self.to_out = nn.ModuleList(
            [nn.Linear(self.inner_dim, query_dim, bias=True), nn.Identity()]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        batch_size, query_length, _ = hidden_states.shape
        key_length = encoder_hidden_states.shape[1]
        query = self.norm_q(self.to_q(hidden_states))
        key_value, _ = self.to_kv(encoder_hidden_states)
        key, value = key_value.split(self.inner_dim, dim=-1)
        key = self.norm_k(key)

        query = query.view(
            batch_size, query_length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key = key.view(batch_size, key_length, self.num_heads, self.head_dim).transpose(
            1, 2
        )
        value = value.view(
            batch_size, key_length, self.num_heads, self.head_dim
        ).transpose(1, 2)

        attention_mask = None
        if encoder_attention_mask is not None:
            attention_mask = encoder_attention_mask.to(torch.bool)[:, None, None, :]

        hidden_states = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch_size, query_length, self.inner_dim
        )
        return self.to_out[0](hidden_states)


class SanaVideoTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        num_cross_attention_heads: int,
        cross_attention_head_dim: int,
        cross_attention_dim: int,
        mlp_ratio: float,
        norm_eps: float,
        attention_bias: bool,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=norm_eps)
        self.attn1 = SanaVideoLinearAttention(
            dim, num_attention_heads, attention_head_dim, attention_bias
        )
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=norm_eps)
        self.attn2 = SanaVideoCrossAttention(
            dim,
            cross_attention_dim,
            num_cross_attention_heads,
            cross_attention_head_dim,
        )
        self.ff = GLUMBTempConv(dim, mlp_ratio)
        self.scale_shift_table = nn.Parameter(torch.randn(6, dim) / dim**0.5)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None,
        timestep: torch.Tensor,
        frames: int,
        height: int,
        width: int,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        cfg_prefix: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        batch_size = hidden_states.shape[0]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.scale_shift_table[None, None]
            + timestep.reshape(batch_size, timestep.shape[1], 6, -1)
        ).unbind(dim=2)

        if cfg_prefix:
            hidden_states = cfg_prefix.pop()
        else:
            norm_hidden_states = sana_ln_modulate(
                self.norm1, hidden_states, scale_msa, shift_msa, allow_eager=True
            )
            hidden_states = sana_residual_gate_add(
                hidden_states,
                self.attn1(norm_hidden_states.to(hidden_states.dtype), rotary_emb),
                gate_msa,
            )
            if cfg_prefix is not None:
                cfg_prefix.append(hidden_states)
        text_update = self.attn2(
            hidden_states, encoder_hidden_states, encoder_attention_mask
        )
        if _is_cuda:
            from sglang.kernels.ops.diffusion import add_transposed_residual

            hidden_states = add_transposed_residual(hidden_states, text_update)
        else:
            hidden_states = hidden_states + text_update

        norm_hidden_states = sana_ln_modulate(
            self.norm2, hidden_states, scale_mlp, shift_mlp, allow_eager=True
        )
        norm_hidden_states = norm_hidden_states.unflatten(1, (frames, height, width))
        ff_output = self.ff(norm_hidden_states).flatten(1, 3)
        return sana_residual_gate_add(hidden_states, ff_output, gate_mlp)


class SanaVideoModulatedNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        embedded_timestep: torch.Tensor,
        scale_shift_table: torch.Tensor,
    ) -> torch.Tensor:
        shift, scale = (
            scale_shift_table[None, None] + embedded_timestep[:, :, None]
        ).unbind(dim=2)
        return sana_ln_modulate(
            self.norm, hidden_states, scale, shift, allow_eager=True
        )


class SanaVideoTransformer3DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    _fsdp_shard_conditions = [
        lambda _name, module: isinstance(module, SanaVideoTransformerBlock)
    ]
    _compile_conditions = [
        lambda _name, module: isinstance(module, SanaVideoTransformerBlock)
    ]
    param_names_mapping = SanaVideoConfig().arch_config.param_names_mapping
    reverse_param_names_mapping = {}

    def __init__(self, config: SanaVideoConfig, hf_config=None, **kwargs) -> None:
        super().__init__(config, hf_config=hf_config or {}, **kwargs)
        arch = config.arch_config
        self.out_channels = arch.out_channels
        self.patch_size = tuple(arch.patch_size)
        self.inner_dim = arch.num_attention_heads * arch.attention_head_dim
        self.hidden_size = self.inner_dim
        self.num_attention_heads = arch.num_attention_heads
        self.num_channels_latents = arch.num_channels_latents
        self.caption_channels = arch.caption_channels
        self.cross_attention_dim = arch.cross_attention_dim

        self.rope = SanaVideoRotaryPosEmbed(
            arch.attention_head_dim, self.patch_size, arch.rope_max_seq_len
        )
        self.patch_embedding = nn.Conv3d(
            arch.in_channels,
            self.inner_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        if arch.guidance_embeds:
            raise NotImplementedError(
                "SANA-Video checkpoints with embedded guidance are not supported"
            )
        self.time_embed = SanaAdaLayerNormSingle(self.inner_dim)
        self.caption_projection = PixArtAlphaTextProjection(
            in_features=arch.caption_channels, hidden_size=self.inner_dim
        )
        self.caption_norm = RMSNorm(self.inner_dim, eps=1e-5)
        self.transformer_blocks = nn.ModuleList(
            [
                SanaVideoTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=arch.num_attention_heads,
                    attention_head_dim=arch.attention_head_dim,
                    num_cross_attention_heads=arch.num_cross_attention_heads,
                    cross_attention_head_dim=arch.cross_attention_head_dim,
                    cross_attention_dim=arch.cross_attention_dim,
                    mlp_ratio=arch.mlp_ratio,
                    norm_eps=arch.norm_eps,
                    attention_bias=arch.attention_bias,
                )
                for _ in range(arch.num_layers)
            ]
        )
        self.scale_shift_table = nn.Parameter(
            torch.randn(2, self.inner_dim) / self.inner_dim**0.5
        )
        self.norm_out = SanaVideoModulatedNorm(self.inner_dim, arch.norm_eps)
        self.proj_out = nn.Linear(
            self.inner_dim, math.prod(self.patch_size) * self.out_channels
        )
        self.layer_names = ["transformer_blocks"]

    def post_load_weights(self) -> None:
        if self.rope.freqs_cos.is_meta or self.rope.freqs_sin.is_meta:
            self.rope._init_freqs_buffers()

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        guidance: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        first_block_cfg_prefix: list[torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        del guidance, kwargs
        if encoder_hidden_states is None:
            raise ValueError("SANA-Video requires encoder_hidden_states")
        if isinstance(encoder_attention_mask, (list, tuple)):
            encoder_attention_mask = (
                encoder_attention_mask[0] if encoder_attention_mask else None
            )

        batch_size, _, num_frames, height, width = hidden_states.shape
        patch_t, patch_h, patch_w = self.patch_size
        post_patch_frames = num_frames // patch_t
        post_patch_height = height // patch_h
        post_patch_width = width // patch_w
        rotary_emb = self.rope(hidden_states)

        hidden_states = self.patch_embedding(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2)
        timestep, embedded_timestep = self.time_embed(
            timestep.flatten(), hidden_dtype=hidden_states.dtype
        )
        timestep = timestep.view(batch_size, -1, timestep.shape[-1])
        embedded_timestep = embedded_timestep.view(
            batch_size, -1, embedded_timestep.shape[-1]
        )

        encoder_hidden_states = self.caption_projection(encoder_hidden_states)
        encoder_hidden_states = encoder_hidden_states.view(
            batch_size, -1, hidden_states.shape[-1]
        )
        encoder_hidden_states = self.caption_norm(encoder_hidden_states)

        for block in self.transformer_blocks:
            hidden_states = block(
                hidden_states,
                encoder_hidden_states,
                encoder_attention_mask,
                timestep,
                post_patch_frames,
                post_patch_height,
                post_patch_width,
                rotary_emb,
                **(
                    {"cfg_prefix": first_block_cfg_prefix}
                    if first_block_cfg_prefix is not None
                    else {}
                ),
            )
            first_block_cfg_prefix = None

        hidden_states = self.norm_out(
            hidden_states, embedded_timestep, self.scale_shift_table
        )
        hidden_states = self.proj_out(hidden_states)
        hidden_states = hidden_states.reshape(
            batch_size,
            post_patch_frames,
            post_patch_height,
            post_patch_width,
            patch_t,
            patch_h,
            patch_w,
            self.out_channels,
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3).float()


EntryClass = SanaVideoTransformer3DModel
