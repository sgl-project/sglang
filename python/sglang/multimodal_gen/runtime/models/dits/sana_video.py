# Copyright 2025 The HuggingFace Team and SANA-Video Team.
# SPDX-License-Identifier: Apache-2.0
"""Native SGLang implementation of the SANA-Video 3D transformer."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import PixArtAlphaTextProjection

from sglang.kernels.ops.diffusion import (
    SANA_VIDEO_FUSED_OPS,
    SANA_VIDEO_LINEAR_ATTENTION,
    BitExactFusionGate,
    can_use_sana_video_linear_attn_fused,
    can_use_sana_video_res_gate_ln_modulate,
    can_use_sana_video_silu_dw3x3_glu,
    fused_depthwise_conv3x3_bias_glu,
    fused_interleaved_rope_fp64,
    fused_relu_interleaved_rope_fp64,
    sana_video_fused_linear_attention,
    sana_video_res_gate_ln_modulate,
    sana_video_silu_dw3x3_glu,
    tensors_equal,
    try_sana_video_linear_attention,
)
from sglang.multimodal_gen.configs.models.dits.sana_video import SanaVideoConfig
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.layers.linear import MergedColumnParallelLinear
from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA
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


def _safe_tensor_version(t: torch.Tensor | None) -> int | None:
    if t is None or t.is_inference():
        return None
    return t._version


_SANA_VIDEO_ROPE = BitExactFusionGate("SANA-Video fused RoPE")
_SANA_VIDEO_POSITIVE_ROPE = BitExactFusionGate(
    "SANA-Video ReLU and RoPE", per_signature=True
)
_SANA_VIDEO_DEPTHWISE_GLU = BitExactFusionGate(
    "SANA-Video fused depthwise GLU", per_signature=True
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
        self._fp32_cos_sin_cache = None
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

    def get_fp32_cos_sin(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, num_frames, height, width = hidden_states.shape
        patch_t, patch_h, patch_w = self.patch_size
        frames = num_frames // patch_t
        ph = height // patch_h
        pw = width // patch_w
        key = (
            frames,
            ph,
            pw,
            self.freqs_cos.device,
            _safe_tensor_version(self.freqs_cos),
        )
        cache = self._fp32_cos_sin_cache
        if cache is not None and cache[0] == key:
            return cache[1]
        cos, sin = self.forward(hidden_states)
        seq = frames * ph * pw
        pair = (
            cos.reshape(seq, -1).to(torch.float32).contiguous(),
            sin.reshape(seq, -1).to(torch.float32).contiguous(),
        )
        self._fp32_cos_sin_cache = (key, pair)
        return pair


class GLUMBTempConv(nn.Module):
    """SANA-Video gated spatial MLP with temporal aggregation."""

    def __init__(self, channels: int, expand_ratio: float) -> None:
        super().__init__()
        hidden_channels = int(expand_ratio * channels)
        self._conv_temp_folded_cache = None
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
        SANA_VIDEO_FUSED_OPS.mark(self)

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

    def _folded_conv_temp_weights(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.conv_temp.weight
        key = (w.data_ptr(), _safe_tensor_version(w), w.dtype, w.device)
        cache = self._conv_temp_folded_cache
        if cache is not None and cache[0] == key:
            return cache[1]
        c = w.shape[0]
        w_3 = w.squeeze(-1)  # [C, C, 3]
        w0 = w_3[:, :, 0].contiguous()
        w1 = (
            (w_3[:, :, 1].float() + torch.eye(c, device=w.device, dtype=torch.float32))
            .to(w.dtype)
            .contiguous()
        )
        w2 = w_3[:, :, 2].contiguous()
        packed = (w0, w1, w2)
        self._conv_temp_folded_cache = (key, packed)
        return packed

    def _can_use_fused_forward(self, hidden_states: torch.Tensor) -> bool:
        if not (
            SANA_VIDEO_FUSED_OPS.is_enabled(self)
            and _is_cuda
            and hidden_states.is_cuda
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
        ):
            return False

        inv, depth = self.conv_inverted, self.conv_depth
        point, temp = self.conv_point, self.conv_temp
        return (
            all(type(conv) is nn.Conv2d for conv in (inv, depth, point, temp))
            and inv.kernel_size == point.kernel_size == (1, 1)
            and inv.bias is not None
            and depth.bias is not None
            and point.bias is None
            and temp.bias is None
            and depth.kernel_size == (3, 3)
            and depth.padding == depth.stride == depth.dilation == (1, 1)
            and temp.kernel_size == (3, 1)
            and temp.padding == (1, 0)
            and temp.stride == temp.dilation == (1, 1)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, height, width, channels = hidden_states.shape
        if self._can_use_fused_forward(hidden_states):
            n_frames = batch_size * num_frames
            hw = height * width
            x_2d = hidden_states.reshape(n_frames * hw, channels)
            w_inv = self.conv_inverted.weight.view(-1, channels)
            y = F.linear(x_2d, w_inv).view(n_frames, height, width, -1)
            if can_use_sana_video_silu_dw3x3_glu(
                y,
                self.conv_inverted.bias,
                self.conv_depth.weight,
                self.conv_depth.bias,
            ):
                y = sana_video_silu_dw3x3_glu(
                    y,
                    self.conv_inverted.bias,
                    self.conv_depth.weight,
                    self.conv_depth.bias,
                )
                w_pt = self.conv_point.weight.view(channels, -1)
                y = F.linear(y.view(n_frames * hw, -1), w_pt).view(
                    batch_size, num_frames, hw, channels
                )
                w0, w1, w2 = self._folded_conv_temp_weights()
                out = F.linear(y, w1)
                if num_frames > 1:
                    if batch_size == 1:
                        out[0, 1:].view(-1, channels).addmm_(
                            y[0, :-1].view(-1, channels), w0.t()
                        )
                        out[0, :-1].view(-1, channels).addmm_(
                            y[0, 1:].view(-1, channels), w2.t()
                        )
                    else:
                        for bi in range(batch_size):
                            out[bi, 1:].view(-1, channels).addmm_(
                                y[bi, :-1].view(-1, channels), w0.t()
                            )
                            out[bi, :-1].view(-1, channels).addmm_(
                                y[bi, 1:].view(-1, channels), w2.t()
                            )
                return out.view(batch_size, num_frames, height, width, channels)

        hidden_states = hidden_states.reshape(
            batch_size * num_frames, height, width, channels
        ).permute(0, 3, 1, 2)
        # Video's frame-batched activations are large enough to benefit from
        # the rounded post-processing fusions in eager execution as well.
        hidden_states = sana_conv_bias_silu(
            self.conv_inverted, hidden_states, allow_eager=True
        )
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
        SANA_VIDEO_FUSED_OPS.mark(self)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        *,
        fp32_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        original_dtype = hidden_states.dtype
        batch_size, sequence_length, _ = hidden_states.shape
        qkv, _ = self.to_qkv(hidden_states)
        if (
            SANA_VIDEO_FUSED_OPS.is_enabled(self)
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and isinstance(self.norm_q, RMSNorm)
            and isinstance(self.norm_k, RMSNorm)
        ):
            if fp32_rotary_emb is not None:
                cos_f32, sin_f32 = fp32_rotary_emb
            else:
                cos_f32 = (
                    rotary_emb[0]
                    .reshape(sequence_length, self.head_dim)
                    .to(torch.float32)
                    .contiguous()
                )
                sin_f32 = (
                    rotary_emb[1]
                    .reshape(sequence_length, self.head_dim)
                    .to(torch.float32)
                    .contiguous()
                )
            if can_use_sana_video_linear_attn_fused(
                qkv,
                self.norm_q.weight,
                self.norm_k.weight,
                cos_f32,
                sin_f32,
                self.num_heads,
                self.head_dim,
            ):
                out = sana_video_fused_linear_attention(
                    qkv,
                    self.norm_q.weight,
                    self.norm_k.weight,
                    cos_f32,
                    sin_f32,
                    self.norm_q.variance_epsilon,
                    self.num_heads,
                    self.head_dim,
                )
                return self.to_out[0](out)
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
        SANA_VIDEO_FUSED_OPS.mark(self)

    def project_kv(
        self, encoder_hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, key_length, _ = encoder_hidden_states.shape
        key_value, _ = self.to_kv(encoder_hidden_states)
        key, value = key_value.split(self.inner_dim, dim=-1)
        key = self.norm_k(key)
        key = (
            key.view(batch_size, key_length, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        value = (
            value.view(batch_size, key_length, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        return key, value

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None,
        *,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        batch_size, query_length, _ = hidden_states.shape
        query = self.norm_q(self.to_q(hidden_states))
        query = query.view(
            batch_size, query_length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        if cached_kv is not None:
            key, value = cached_kv
        else:
            key_length = encoder_hidden_states.shape[1]
            key_value, _ = self.to_kv(encoder_hidden_states)
            key, value = key_value.split(self.inner_dim, dim=-1)
            key = self.norm_k(key)
            key = key.view(
                batch_size, key_length, self.num_heads, self.head_dim
            ).transpose(1, 2)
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
        SANA_VIDEO_FUSED_OPS.mark(self)

    def compute_modulations(
        self, timestep: torch.Tensor, batch_size: int
    ) -> tuple[torch.Tensor, ...]:
        return (
            self.scale_shift_table[None, None]
            + timestep.reshape(batch_size, timestep.shape[1], 6, -1)
        ).unbind(dim=2)

    def forward_fused(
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
        *,
        fp32_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        pre_normed_input: torch.Tensor | None = None,
        mods: tuple[torch.Tensor, ...] | None = None,
        next_scale: torch.Tensor | None = None,
        next_shift: torch.Tensor | None = None,
        next_eps: float | None = None,
        return_next_residual: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size = hidden_states.shape[0]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            mods if mods is not None else self.compute_modulations(timestep, batch_size)
        )
        if cfg_prefix:
            hidden_states = cfg_prefix.pop()
        else:
            if pre_normed_input is not None:
                norm_hidden_states = pre_normed_input
            elif can_use_sana_video_res_gate_ln_modulate(
                hidden_states, scale_msa, shift_msa
            ):
                norm_hidden_states, _ = sana_video_res_gate_ln_modulate(
                    hidden_states,
                    None,
                    None,
                    scale_msa,
                    shift_msa,
                    self.norm1.eps,
                    return_residual=False,
                )
            else:
                norm_hidden_states = sana_ln_modulate(
                    self.norm1, hidden_states, scale_msa, shift_msa, allow_eager=True
                ).to(hidden_states.dtype)
            attn1_out = self.attn1(
                norm_hidden_states, rotary_emb, fp32_rotary_emb=fp32_rotary_emb
            )
            hidden_states = sana_residual_gate_add(hidden_states, attn1_out, gate_msa)
            if cfg_prefix is not None:
                cfg_prefix.append(hidden_states)

        attn2_out = self.attn2(
            hidden_states,
            encoder_hidden_states,
            encoder_attention_mask,
            cached_kv=cached_kv,
        )
        if can_use_sana_video_res_gate_ln_modulate(hidden_states, scale_mlp, shift_mlp):
            norm_hidden_states, hidden_states = sana_video_res_gate_ln_modulate(
                hidden_states,
                attn2_out,
                None,
                scale_mlp,
                shift_mlp,
                self.norm2.eps,
                return_residual=True,
            )
        else:
            hidden_states = hidden_states + attn2_out
            norm_hidden_states = sana_ln_modulate(
                self.norm2, hidden_states, scale_mlp, shift_mlp, allow_eager=True
            )
        ff_output = self.ff(
            norm_hidden_states.unflatten(1, (frames, height, width))
        ).flatten(1, 3)
        next_norm_out: torch.Tensor | None = None
        if (
            next_scale is not None
            and next_shift is not None
            and can_use_sana_video_res_gate_ln_modulate(
                hidden_states, next_scale, next_shift
            )
        ):
            next_norm_out, res_out = sana_video_res_gate_ln_modulate(
                hidden_states,
                ff_output,
                gate_mlp,
                next_scale,
                next_shift,
                next_eps if next_eps is not None else self.norm1.eps,
                return_residual=return_next_residual,
            )
            hidden_states = res_out if res_out is not None else hidden_states
        else:
            hidden_states = sana_residual_gate_add(hidden_states, ff_output, gate_mlp)
        return hidden_states, next_norm_out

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
        SANA_VIDEO_FUSED_OPS.mark(self)
        self._text_kv_cache: list[tuple] = []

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
        use_fused = (
            SANA_VIDEO_FUSED_OPS.is_enabled(self)
            and _is_cuda
            and hidden_states.is_cuda
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
        )
        if use_fused:
            fp32_rotary_emb = self.rope.get_fp32_cos_sin(hidden_states)
            rotary_emb = fp32_rotary_emb
        else:
            fp32_rotary_emb = None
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

        if not use_fused:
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
        else:
            capturing = torch.cuda.is_current_stream_capturing()
            lora_active = any(
                isinstance(blk.attn2.to_kv, BaseLayerWithLoRA)
                and blk.attn2.to_kv.lora_active
                for blk in self.transformer_blocks
            )
            cached_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None
            effective_mask = encoder_attention_mask
            raw_enc = encoder_hidden_states
            raw_mask = encoder_attention_mask
            can_cache_text = not capturing and not lora_active and batch_size == 1
            if can_cache_text:
                enc_ver = _safe_tensor_version(raw_enc)
                mask_ver = _safe_tensor_version(raw_mask)
                for entry in self._text_kv_cache:
                    if (
                        entry[0] is raw_enc
                        and entry[1] == enc_ver
                        and entry[2] is raw_mask
                        and entry[3] == mask_ver
                    ):
                        encoder_hidden_states, effective_mask, cached_kvs = (
                            entry[4],
                            entry[5],
                            entry[6],
                        )
                        break

            if cached_kvs is None:
                enc_in = raw_enc
                if raw_mask is not None and not capturing and batch_size == 1:
                    valid_idx = (
                        raw_mask[0].to(torch.bool).nonzero(as_tuple=False).squeeze(-1)
                    )
                    num_valid = int(valid_idx.numel())
                    if 0 < num_valid < enc_in.shape[1]:
                        enc_in = enc_in.index_select(1, valid_idx)
                        effective_mask = None
                    elif num_valid == enc_in.shape[1]:
                        effective_mask = None

                encoder_hidden_states = self.caption_projection(enc_in)
                encoder_hidden_states = encoder_hidden_states.view(
                    batch_size, -1, hidden_states.shape[-1]
                )
                encoder_hidden_states = self.caption_norm(encoder_hidden_states)

                if can_cache_text:
                    cached_kvs = [
                        blk.attn2.project_kv(encoder_hidden_states)
                        for blk in self.transformer_blocks
                    ]
                    if len(self._text_kv_cache) >= 4:
                        self._text_kv_cache.pop(0)
                    self._text_kv_cache.append(
                        (
                            raw_enc,
                            _safe_tensor_version(raw_enc),
                            raw_mask,
                            _safe_tensor_version(raw_mask),
                            encoder_hidden_states,
                            effective_mask,
                            cached_kvs,
                        )
                    )

            out_shift, out_scale = (
                self.scale_shift_table[None, None] + embedded_timestep[:, :, None]
            ).unbind(dim=2)
            num_blocks = len(self.transformer_blocks)
            next_normed: torch.Tensor | None = None
            next_mods: tuple[torch.Tensor, ...] | None = None

            for idx, block in enumerate(self.transformer_blocks):
                cur_mods = (
                    next_mods
                    if next_mods is not None
                    else block.compute_modulations(timestep, batch_size)
                )
                cur_normed = next_normed
                next_mods = None
                next_normed = None

                is_last = idx == num_blocks - 1
                if not is_last:
                    next_block = self.transformer_blocks[idx + 1]
                    next_mods = next_block.compute_modulations(timestep, batch_size)
                    n_shift = next_mods[0]
                    n_scale = next_mods[1]
                    n_eps = next_block.norm1.eps
                    ret_res = True
                else:
                    n_shift = out_shift
                    n_scale = out_scale
                    n_eps = self.norm_out.norm.eps
                    ret_res = False

                hidden_states, next_normed = block.forward_fused(
                    hidden_states,
                    encoder_hidden_states,
                    effective_mask,
                    timestep,
                    post_patch_frames,
                    post_patch_height,
                    post_patch_width,
                    rotary_emb,
                    cfg_prefix=first_block_cfg_prefix,
                    fp32_rotary_emb=fp32_rotary_emb,
                    cached_kv=None if cached_kvs is None else cached_kvs[idx],
                    pre_normed_input=cur_normed,
                    mods=cur_mods,
                    next_scale=n_scale,
                    next_shift=n_shift,
                    next_eps=n_eps,
                    return_next_residual=ret_res,
                )
                first_block_cfg_prefix = None

            if next_normed is not None:
                hidden_states = next_normed
            else:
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
