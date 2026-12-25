# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""SANA-Video 2.0 inference transformer with grouped Attention Residuals."""

import math
from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional as F

from sglang.kernels.ops.diffusion import (
    SANA_VIDEO2_DIT_FUSIONS,
    SANA_VIDEO2_SOFTMAX_ATTENTION,
    get_sana_video2_cu_seqlens,
    is_sana_video2_sm90_fa3_eligible,
    sana_video2_add3,
    sana_video2_add_gated,
    sana_video2_block_attn_residual,
    sana_video2_gate_residual,
    sana_video2_linear_out_norm_gate,
    sana_video2_linear_qkv_prep,
    sana_video2_mul_sigmoid_gate,
    sana_video2_silu_mul,
    sana_video2_softmax_qkv_prep,
    try_sana_video2_cross_attention_fa3,
    try_sana_video2_softmax_attention,
)
from sglang.multimodal_gen.configs.models.dits.sana_video2 import SanaVideo2Config
from sglang.multimodal_gen.runtime.distributed.communication_op import (
    sequence_model_parallel_all_reduce,
    sequence_model_parallel_all_to_all_4D,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_sp_world_size,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import (
    build_shard_plan,
    gather_seq,
    shard_like,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.models.dits.sana_blocks.layers import (
    CaptionEmbedder,
    PatchEmbedMS3D,
    T2IFinalLayer,
    TimestepEmbedder,
    WanRotaryPosEmbed,
    _RMSNorm,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

try:
    from sgl_kernel import rmsnorm as _sgl_rmsnorm
except Exception:
    _sgl_rmsnorm = None

try:
    from sglang.kernels.ops.diffusion import (
        fused_norm_scale_shift as _fused_norm_scale_shift,
    )
except Exception:
    _fused_norm_scale_shift = None


def _apply_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    rotated = torch.view_as_complex(x.to(torch.float64).unflatten(-1, (-1, 2)))
    return torch.view_as_real(rotated * freqs).flatten(-2).type_as(x)


def _is_plain_rmsnorm(module: nn.Module) -> bool:
    return isinstance(module, _RMSNorm) and getattr(module, "scale_factor", 1.0) == 1.0


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _fused_layer_norm_modulate(
    norm: nn.LayerNorm,
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    t_ndim: int,
    groups: int,
) -> torch.Tensor:
    batch, _, channels = x.shape
    if (
        _fused_norm_scale_shift is not None
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and scale.dtype == x.dtype
        and shift.dtype == x.dtype
        and channels % 256 == 0
        and channels <= 8192
    ):
        if t_ndim == 2:
            return _fused_norm_scale_shift(
                x.contiguous(),
                None,
                None,
                scale.contiguous(),
                shift.contiguous(),
                "layer",
                norm.eps,
            )
        if x.shape[1] % groups == 0:
            x_g = x.reshape(batch * groups, -1, channels).contiguous()
            s_g = scale.reshape(batch * groups, 1, channels).contiguous()
            sh_g = shift.reshape(batch * groups, 1, channels).contiguous()
            return _fused_norm_scale_shift(
                x_g, None, None, s_g, sh_g, "layer", norm.eps
            ).reshape_as(x)
    grouped_shape = (
        (batch, -1, channels) if t_ndim == 2 else (batch, groups, -1, channels)
    )
    return (norm(x).reshape(grouped_shape) * (1 + scale) + shift).reshape_as(x)


class SanaVideo2RotaryPosEmbed(WanRotaryPosEmbed):
    def _apply(self, fn, recurse=True):
        # Keep complex128 frequencies; forward moves them to the input device.
        return self

    def forward(self, fhw, device, frame_index=None):
        if self._freqs.device != device:
            self._freqs = self._freqs.to(device)
        return super().forward(fhw, device, frame_index)


class ChannelRMSNorm(_RMSNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = (
            x.float() * (x.float().square().mean(-2, keepdim=True) + self.eps).rsqrt()
        )
        return (self.weight[None, None, :, None] * normalized).type_as(x)


class GatedLinearAttention(nn.Module):
    def __init__(self, dim, head_dim, qk_norm=True, fp32_attention=True):
        super().__init__()
        self.heads = dim // head_dim
        self.dim = head_dim
        self.fp32_attention = fp32_attention
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = _RMSNorm(dim, eps=1e-5) if qk_norm else nn.Identity()
        self.k_norm = _RMSNorm(dim, eps=1e-5) if qk_norm else nn.Identity()
        self.beta_proj = nn.Linear(dim, self.heads)
        self.output_gate = nn.Linear(dim, dim)
        self.o_norm = ChannelRMSNorm(head_dim, eps=1e-5)

    def forward(self, x, rotary_emb=None, shard=None, *, use_fused=False, cos_sin=None):
        batch, tokens, channels = x.shape
        q_is_norm = _is_plain_rmsnorm(self.q_norm)
        k_is_norm = _is_plain_rmsnorm(self.k_norm)
        if (
            use_fused
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and self.fp32_attention
            and self.dim in (16, 32, 64, 128, 256)
            and (q_is_norm or isinstance(self.q_norm, nn.Identity))
            and (k_is_norm or isinstance(self.k_norm, nn.Identity))
            and (not (q_is_norm and k_is_norm) or self.q_norm.eps == self.k_norm.eps)
            and (rotary_emb is None or cos_sin is not None)
        ):
            qkv = self.qkv(x)
            beta = self.beta_proj(x)
            q_w = self.q_norm.weight if q_is_norm else None
            k_w = self.k_norm.weight if k_is_norm else None
            eps = (
                self.q_norm.eps
                if q_is_norm
                else (self.k_norm.eps if k_is_norm else 1e-5)
            )
            cos, sin = cos_sin if rotary_emb is not None else (None, None)
            qo, ko, vo = sana_video2_linear_qkv_prep(
                qkv, q_w, k_w, beta, cos, sin, self.heads, eps=eps
            )
            if shard is None:
                kv_t = torch.bmm(
                    ko.transpose(-1, -2).flatten(0, 1),
                    vo.flatten(0, 1),
                    out_dtype=torch.float32,
                )
            else:
                real = shard.orig_len - shard.sp_rank * shard.local_len
                real = min(max(real, 0), shard.local_len)
                if real > 0:
                    kv_t = torch.bmm(
                        ko[:, :, :real].transpose(-1, -2).flatten(0, 1),
                        vo[:, :, :real].flatten(0, 1),
                        out_dtype=torch.float32,
                    )
                else:
                    kv_t = torch.zeros(
                        (batch * self.heads, self.dim, self.dim),
                        device=x.device,
                        dtype=torch.float32,
                    )
                kv_t = sequence_model_parallel_all_reduce(kv_t)
            gate = self.output_gate(x)
            out = sana_video2_linear_out_norm_gate(
                qo, kv_t, self.o_norm.weight, gate, eps=self.o_norm.eps
            )
            return self.proj(out)

        q, k, v = self.qkv(x).reshape(batch, tokens, 3, channels).unbind(2)
        dtype = q.dtype
        q = (
            self.q_norm(q)
            .transpose(-1, -2)
            .reshape(batch, self.heads, self.dim, tokens)
        )
        k = (
            self.k_norm(k)
            .transpose(-1, -2)
            .reshape(batch, self.heads, self.dim, tokens)
        )
        v = v.transpose(-1, -2).reshape(batch, self.heads, self.dim, tokens)
        if rotary_emb is not None:
            q = _apply_rope(q.transpose(-1, -2), rotary_emb).transpose(-1, -2)
            k = _apply_rope(k.transpose(-1, -2), rotary_emb).transpose(-1, -2)
        beta = self.beta_proj(x).sigmoid().transpose(1, 2).unsqueeze(2)
        k = k * beta
        if self.fp32_attention:
            q, k, v = q.float(), k.float(), v.float()
        if shard is None:
            kv = v @ k.transpose(-1, -2)
        else:
            # the token sum is the only coupling between shards; padding can
            # span several ranks, so count the real tokens from the rank's offset
            real = shard.orig_len - shard.sp_rank * shard.local_len
            real = min(max(real, 0), shard.local_len)
            kv = sequence_model_parallel_all_reduce(
                v[..., :real] @ k[..., :real].transpose(-1, -2)
            )
        out = kv @ q
        out = self.o_norm(out.to(dtype))
        out = out.reshape(batch, channels, tokens).transpose(1, 2)
        return self.proj(out * self.output_gate(x).sigmoid())


class GatedSoftmaxAttention(nn.Module):
    def __init__(self, dim, head_dim, qk_norm=True, fp32_attention=True):
        super().__init__()
        self.heads = dim // head_dim
        self.dim = head_dim
        self.fp32_attention = fp32_attention
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = _RMSNorm(dim, eps=1e-5) if qk_norm else nn.Identity()
        self.k_norm = _RMSNorm(dim, eps=1e-5) if qk_norm else nn.Identity()
        self.output_gate = nn.Linear(dim, dim)
        SANA_VIDEO2_SOFTMAX_ATTENTION.mark(self)

    def forward(self, x, rotary_emb=None, shard=None, *, use_fused=False, cos_sin=None):
        batch, tokens, channels = x.shape
        q_is_norm = _is_plain_rmsnorm(self.q_norm)
        k_is_norm = _is_plain_rmsnorm(self.k_norm)
        if (
            use_fused
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and 2 <= self.dim <= 256
            and _is_pow2(self.dim)
            and (q_is_norm or isinstance(self.q_norm, nn.Identity))
            and (k_is_norm or isinstance(self.k_norm, nn.Identity))
            and (not (q_is_norm and k_is_norm) or self.q_norm.eps == self.k_norm.eps)
            and (rotary_emb is None or cos_sin is not None)
        ):
            dtype = x.dtype
            q_w = self.q_norm.weight if q_is_norm else None
            k_w = self.k_norm.weight if k_is_norm else None
            eps = (
                self.q_norm.eps
                if q_is_norm
                else (self.k_norm.eps if k_is_norm else 1e-5)
            )
            cos, sin = cos_sin if rotary_emb is not None else (None, None)
            want_bshd = (
                SANA_VIDEO2_SOFTMAX_ATTENTION.is_enabled(self)
                and dtype == torch.bfloat16
            ) or (shard is not None)
            q, k, v = sana_video2_softmax_qkv_prep(
                self.qkv(x),
                q_w,
                k_w,
                cos,
                sin,
                self.heads,
                eps=eps,
                layout_bshd=want_bshd,
            )
            if shard is not None:
                q, k, v = (
                    sequence_model_parallel_all_to_all_4D(
                        tensor, scatter_dim=2, gather_dim=1
                    )
                    for tensor in (q, k, v)
                )
                k, v = k[:, : shard.orig_len], v[:, : shard.orig_len]
                out = try_sana_video2_softmax_attention(self, q, k, v, is_bshd=True)
                if out is None:
                    q_h = q.transpose(1, 2)
                    k_h = k.transpose(1, 2)
                    v_h = v.transpose(1, 2)
                    if self.fp32_attention:
                        q_h, k_h, v_h = q_h.float(), k_h.float(), v_h.float()
                    out = F.scaled_dot_product_attention(
                        q_h, k_h, v_h, dropout_p=0.0
                    ).transpose(1, 2)
                out = sequence_model_parallel_all_to_all_4D(
                    out.to(dtype), scatter_dim=1, gather_dim=2
                )
                out = out.reshape(batch, tokens, channels)
            elif want_bshd:
                out = try_sana_video2_softmax_attention(self, q, k, v, is_bshd=True)
                if out is None:
                    q_h = q.transpose(1, 2)
                    k_h = k.transpose(1, 2)
                    v_h = v.transpose(1, 2)
                    if self.fp32_attention:
                        q_h, k_h, v_h = q_h.float(), k_h.float(), v_h.float()
                    out = F.scaled_dot_product_attention(
                        q_h, k_h, v_h, dropout_p=0.0
                    ).transpose(1, 2)
                out = out.reshape(batch, tokens, channels).to(dtype)
            else:
                if self.fp32_attention:
                    q, k, v = q.float(), k.float(), v.float()
                out = (
                    F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
                    .transpose(1, 2)
                    .reshape(batch, tokens, channels)
                    .to(dtype)
                )
            return self.proj(sana_video2_mul_sigmoid_gate(out, self.output_gate(x)))

        q, k, v = self.qkv(x).reshape(batch, tokens, 3, channels).unbind(2)
        dtype = q.dtype
        q = self.q_norm(q).reshape(batch, tokens, self.heads, self.dim).transpose(1, 2)
        k = self.k_norm(k).reshape(batch, tokens, self.heads, self.dim).transpose(1, 2)
        v = v.reshape(batch, tokens, self.heads, self.dim).transpose(1, 2)
        if rotary_emb is not None:
            q, k = _apply_rope(q, rotary_emb), _apply_rope(k, rotary_emb)
        if shard is not None:
            # local tokens of every head -> every token of the local heads
            q, k, v = (
                sequence_model_parallel_all_to_all_4D(
                    tensor.transpose(1, 2), scatter_dim=2, gather_dim=1
                ).transpose(1, 2)
                for tensor in (q, k, v)
            )
            k, v = k[:, :, : shard.orig_len], v[:, :, : shard.orig_len]
        out = try_sana_video2_softmax_attention(self, q, k, v)
        if out is None:
            if self.fp32_attention:
                q, k, v = q.float(), k.float(), v.float()
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        out = out.transpose(1, 2)
        if shard is not None:
            out = sequence_model_parallel_all_to_all_4D(
                out.to(dtype), scatter_dim=1, gather_dim=2
            )
        out = out.reshape(batch, tokens, channels).to(dtype)
        return self.proj(out * self.output_gate(x).sigmoid())


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads, qk_norm=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_linear = nn.Linear(dim, dim)
        self.kv_linear = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = _RMSNorm(dim, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = _RMSNorm(dim, eps=1e-6) if qk_norm else nn.Identity()

    def forward(self, x, y, mask=None, *, use_fused=False, cross_attn_meta=None):
        batch, tokens, channels = x.shape
        if use_fused and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            q = self.q_linear(x)
            if _sgl_rmsnorm is not None and _is_plain_rmsnorm(self.q_norm):
                q = _sgl_rmsnorm(
                    q.reshape(-1, channels).contiguous(),
                    self.q_norm.weight,
                    self.q_norm.eps,
                ).reshape(batch, tokens, channels)
            else:
                q = self.q_norm(q)
            k, v = self.kv_linear(y).reshape(batch, -1, 2, channels).unbind(2)
            y_len = k.shape[1]
            if _sgl_rmsnorm is not None and _is_plain_rmsnorm(self.k_norm):
                k = _sgl_rmsnorm(
                    k.reshape(-1, channels).contiguous(),
                    self.k_norm.weight,
                    self.k_norm.eps,
                ).reshape(batch, y_len, channels)
            else:
                k = self.k_norm(k)
            if cross_attn_meta is not None:
                cu_q, cu_k, seqused_k = cross_attn_meta
                out = try_sana_video2_cross_attention_fa3(
                    q.reshape(batch, tokens, self.num_heads, self.head_dim),
                    k.reshape(batch, y_len, self.num_heads, self.head_dim),
                    v.reshape(batch, y_len, self.num_heads, self.head_dim),
                    cu_q,
                    cu_k,
                    seqused_k,
                )
                if out is not None:
                    return self.proj(out.reshape(batch, tokens, channels))
            q = q.reshape(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.reshape(batch, y_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.reshape(batch, y_len, self.num_heads, self.head_dim).transpose(1, 2)
            if mask is not None:
                mask = (1 - mask.to(q.dtype))[:, None, None, :] * -10000.0
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
            return self.proj(out.transpose(1, 2).reshape(batch, tokens, channels))

        q = self.q_norm(self.q_linear(x))
        k, v = self.kv_linear(y).reshape(batch, -1, 2, channels).unbind(2)
        q = q.reshape(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)
        k = (
            self.k_norm(k)
            .reshape(batch, -1, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = v.reshape(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        if mask is not None:
            mask = (1 - mask.to(q.dtype))[:, None, None, :] * -10000.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        return self.proj(out.transpose(1, 2).reshape(batch, tokens, channels))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim)
        self.up_proj = nn.Linear(dim, hidden_dim)
        self.down_proj = nn.Linear(hidden_dim, dim)

    def forward(self, x, *, use_fused=False):
        if use_fused and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            return self.down_proj(
                sana_video2_silu_mul(self.gate_proj(x), self.up_proj(x))
            )
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SanaVideo2Block(nn.Module):
    def __init__(self, config, attention):
        super().__init__()
        dim = config.hidden_size
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        attention_cls = (
            GatedSoftmaxAttention if attention == "softmax" else GatedLinearAttention
        )
        head_dim = (
            config.softmax_head_dim
            if attention == "softmax"
            else config.linear_head_dim
        )
        self.attn = attention_cls(dim, head_dim, config.qk_norm, config.fp32_attention)
        self.cross_attn = CrossAttention(dim, config.num_heads, config.cross_norm)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLU(dim, int(dim * config.mlp_ratio))
        self.scale_shift_table = nn.Parameter(torch.randn(6, dim) / dim**0.5)

    def _modulation(self, t, batch):
        if t.ndim == 2:
            return (self.scale_shift_table[None] + t.reshape(batch, 6, -1)).chunk(
                6, dim=1
            )
        groups = t.shape[2]
        return (
            self.scale_shift_table[None, None] + t.reshape(batch, groups, 6, -1)
        ).chunk(6, dim=2)

    def forward_attn_sublayer(
        self,
        x,
        y,
        t,
        mask=None,
        rotary_emb=None,
        shard=None,
        *,
        use_fused=False,
        cos_sin=None,
        cross_attn_meta=None,
        partial=None,
    ):
        batch, tokens, channels = x.shape
        shift, scale, gate, _, _, _ = self._modulation(t, batch)
        if use_fused and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            groups = 1 if t.ndim == 2 else t.shape[2]
            attn_input = _fused_layer_norm_modulate(
                self.norm1, x, shift, scale, t.ndim, groups
            )
            attn_out = self.attn(
                attn_input, rotary_emb, shard, use_fused=True, cos_sin=cos_sin
            )
            if tokens % groups == 0:
                tokens_per_group = tokens // groups
                delta, x_plus_delta = sana_video2_gate_residual(
                    x, attn_out, gate, tokens_per_group
                )
            else:
                grouped_shape = (
                    (batch, -1, channels)
                    if t.ndim == 2
                    else (batch, groups, -1, channels)
                )
                delta = (gate * attn_out.reshape(grouped_shape)).reshape_as(x)
                x_plus_delta = x + delta
            cross_out = self.cross_attn(
                x_plus_delta,
                y,
                mask,
                use_fused=True,
                cross_attn_meta=cross_attn_meta,
            )
            if partial is not None:
                return sana_video2_add3(partial, delta, cross_out)
            return delta + cross_out

        grouped_shape = (
            (batch, -1, channels) if t.ndim == 2 else (batch, t.shape[2], -1, channels)
        )
        attn_input = self.norm1(x).reshape(grouped_shape) * (1 + scale) + shift
        delta = self.attn(attn_input.reshape_as(x), rotary_emb, shard)
        delta = (gate * delta.reshape(grouped_shape)).reshape_as(x)
        sublayer = delta + self.cross_attn(x + delta, y, mask)
        return sublayer if partial is None else partial + sublayer

    def forward_mlp_sublayer(self, x, t, *, use_fused=False, residual=None):
        batch, tokens, channels = x.shape
        _, _, _, shift, scale, gate = self._modulation(t, batch)
        if use_fused and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            groups = 1 if t.ndim == 2 else t.shape[2]
            mlp_input = _fused_layer_norm_modulate(
                self.norm2, x, shift, scale, t.ndim, groups
            )
            delta = self.mlp(mlp_input, use_fused=True)
            if residual is not None and tokens % groups == 0:
                return sana_video2_add_gated(residual, delta, gate, tokens // groups)
            grouped_shape = (
                (batch, -1, channels) if t.ndim == 2 else (batch, groups, -1, channels)
            )
            gated = (gate * delta.reshape(grouped_shape)).reshape_as(x)
            return gated if residual is None else residual + gated

        grouped_shape = (
            (batch, -1, channels) if t.ndim == 2 else (batch, t.shape[2], -1, channels)
        )
        mlp_input = self.norm2(x).reshape(grouped_shape) * (1 + scale) + shift
        delta = self.mlp(mlp_input.reshape_as(x)).reshape(grouped_shape)
        gated = (gate * delta).reshape_as(x)
        return gated if residual is None else residual + gated


class DepthRMSNorm(nn.Module):
    def forward(self, x):
        return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()


class BlockAttentionResidual(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn_proj = nn.Linear(hidden_size, 1, bias=False)
        self.mlp_proj = nn.Linear(hidden_size, 1, bias=False)
        self.final_proj = nn.Linear(hidden_size, 1, bias=False)
        self.key_norm = DepthRMSNorm()
        for projection in (self.attn_proj, self.mlp_proj, self.final_proj):
            nn.init.zeros_(projection.weight)

    def attend_buffer(self, projection, values, keys, active_count, partial):
        source_count = active_count
        if partial is not None:
            values[active_count] = partial
            keys[active_count] = self.key_norm(partial.unsqueeze(0)).squeeze(0)
            source_count += 1
        if source_count == 1:
            return values[0]
        values, keys = values[:source_count], keys[:source_count]
        logits = torch.einsum("d,nbtd->nbt", projection.weight.squeeze(0), keys)
        return torch.einsum("nbt,nbtd->btd", logits.softmax(0), values)


class SanaVideo2Transformer3DModel(BaseDiT):
    _fsdp_shard_conditions: ClassVar[list] = []
    _compile_conditions: ClassVar[list] = []
    _supported_attention_backends: ClassVar[set] = {AttentionBackendEnum.TORCH_SDPA}
    param_names_mapping: ClassVar[dict] = {}
    reverse_param_names_mapping: ClassVar[dict] = {}
    lora_param_names_mapping: ClassVar[dict] = {}

    def __init__(self, config: SanaVideo2Config, hf_config=None, **kwargs):
        super().__init__(config, hf_config=hf_config or {}, **kwargs)
        c = self.config
        self.hidden_size = c.hidden_size
        self.num_attention_heads = c.num_heads
        self.num_channels_latents = c.in_channels
        self.register_buffer(
            "pos_embed", torch.zeros(1, c.input_size**2, c.hidden_size)
        )
        self.x_embedder = PatchEmbedMS3D(c.patch_size, c.in_channels, c.hidden_size)
        self.t_embedder = TimestepEmbedder(c.hidden_size)
        self.t_block = nn.Sequential(
            nn.SiLU(), nn.Linear(c.hidden_size, 6 * c.hidden_size)
        )
        self.y_embedder = CaptionEmbedder(
            c.caption_channels, c.hidden_size, c.model_max_length
        )
        if c.y_norm:
            self.attention_y_norm = _RMSNorm(
                c.hidden_size, c.y_norm_scale_factor, c.norm_eps
            )
        self.rope_linear = SanaVideo2RotaryPosEmbed(c.linear_head_dim, c.patch_size)
        self.rope_softmax = SanaVideo2RotaryPosEmbed(c.softmax_head_dim, c.patch_size)
        anchor_count = max(1, int(c.depth * c.softmax_ratio))
        self.softmax_layer_indices = [
            int((i + 1) * c.depth / anchor_count) - 1 for i in range(anchor_count)
        ]
        self.block_attention_types = [
            "softmax" if i in self.softmax_layer_indices else "linear"
            for i in range(c.depth)
        ]
        self.blocks = nn.ModuleList(
            [SanaVideo2Block(c, attention) for attention in self.block_attention_types]
        )
        self.final_layer = T2IFinalLayer(c.hidden_size, c.patch_size, c.in_channels)
        self.attn_res = BlockAttentionResidual(c.hidden_size)
        # RoPE tables for one (frames, height, width, device), built once
        self._ropes_key = None
        self._ropes = None
        self._verified_prefix_mask_shape = None
        SANA_VIDEO2_DIT_FUSIONS.mark(self)

    @property
    def dtype(self):
        return self.x_embedder.proj.weight.dtype

    def post_load_weights(self):
        for rope in (self.rope_linear, self.rope_softmax):
            if rope._freqs.is_meta:
                rope._init_freqs_buffer()

    def _get_cos_sin(self, ropes: dict, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
        cs_key = f"{kind}_cos_sin"
        cos_sin = ropes.get(cs_key)
        if cos_sin is not None:
            return cos_sin
        rope = ropes[kind]
        half_hd = rope.shape[-1]
        cos_t = rope.real.reshape(-1, half_hd).float().contiguous()
        sin_t = rope.imag.reshape(-1, half_hd).float().contiguous()
        cos_sin = (cos_t, sin_t)
        if not torch.cuda.is_current_stream_capturing():
            ropes[cs_key] = cos_sin
        return cos_sin

    def _prepare_cross_attn_meta(
        self,
        batch: int,
        tokens: int,
        y_len: int,
        mask: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
        head_dim: int,
    ):
        if not is_sana_video2_sm90_fa3_eligible(device, dtype, head_dim):
            return None
        cu_q = get_sana_video2_cu_seqlens(batch, tokens, device)
        cu_k = get_sana_video2_cu_seqlens(batch, y_len, device)
        if mask is None:
            return (cu_q, cu_k, None)

        if torch.cuda.is_current_stream_capturing():
            is_valid = self._verified_prefix_mask_shape == mask.shape
        else:
            m_bool = mask != 0
            is_binary = ((mask == 0) | (mask == 1)).all()
            lengths = m_bool.sum(dim=-1, dtype=torch.int32)
            ar = torch.arange(mask.shape[-1], device=mask.device).unsqueeze(0)
            is_prefix = (m_bool == (ar < lengths.unsqueeze(-1))).all()
            is_valid = bool((is_binary & is_prefix & (lengths > 0).all()).item())
            if is_valid:
                self._verified_prefix_mask_shape = mask.shape

        if not is_valid:
            return None
        seqused_k = mask.ne(0).sum(dim=-1, dtype=torch.int32)
        return (cu_q, cu_k, seqused_k)

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_attention_mask=None,
        **kwargs,
    ):
        c = self.config
        batch, _, frames, height, width = hidden_states.shape
        if timestep.ndim == 5:
            timestep = timestep.reshape(batch, 1, frames)
        if c.timestep_norm_scale_factor == 1.0:
            timestep = timestep.long().float()
        else:
            timestep = timestep.float() / c.timestep_norm_scale_factor
        x = self.x_embedder(hidden_states.to(self.dtype))
        shard = None
        if model_parallel_is_initialized() and get_sp_world_size() > 1:
            shard = build_shard_plan(x.shape[1])
        ropes_key = (frames, height, width, x.device)
        if ropes_key != self._ropes_key:
            self._ropes = {
                "linear": self.rope_linear((frames, height, width), x.device),
                "softmax": self.rope_softmax((frames, height, width), x.device),
            }
            if shard is not None:
                self._ropes = {
                    kind: shard_like(rope, shard, dim=2, pad_mode="repeat_last")
                    for kind, rope in self._ropes.items()
                }
            self._ropes_key = ropes_key
        ropes = self._ropes
        t = self.t_embedder(timestep.flatten())
        t0 = self.t_block(t).unflatten(0, timestep.shape)
        t = t.unflatten(0, timestep.shape)
        y = self.y_embedder(encoder_hidden_states.to(self.dtype))
        if c.y_norm:
            y = self.attention_y_norm(y)
        mask = encoder_attention_mask
        if mask is not None:
            mask = mask.reshape(batch, -1)
        if shard is not None:
            x = shard_like(x, shard)
            if timestep.ndim == 3:
                # shards cut through frames: carry the frame timestep per token
                start = shard.sp_rank * shard.local_len
                token_frames = (
                    torch.arange(start, start + shard.local_len, device=x.device)
                    // (height * width)
                ).clamp(max=frames - 1)
                t0, t = (
                    t0.index_select(2, token_frames),
                    t.index_select(2, token_frames),
                )

        use_fused = (
            SANA_VIDEO2_DIT_FUSIONS.is_enabled(self)
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        )
        cos_sin_map = (
            {
                "linear": self._get_cos_sin(ropes, "linear"),
                "softmax": self._get_cos_sin(ropes, "softmax"),
            }
            if use_fused
            else None
        )
        cross_attn_meta = (
            self._prepare_cross_attn_meta(
                batch,
                x.shape[1],
                y.shape[-2],
                mask,
                x.device,
                x.dtype,
                c.hidden_size // c.num_heads,
            )
            if use_fused
            else None
        )

        # Keep the grouped depth buffer layout stable across denoising steps.
        count = math.ceil(c.depth / c.attn_res_block_size)
        use_fused_attn_res = use_fused and (count + 2 <= 16)
        values = x.new_empty(count + 2, batch, x.shape[1], c.hidden_size)
        values[0] = x
        if use_fused_attn_res:
            keys = None
        else:
            keys = torch.empty_like(values)
            keys[0] = self.attn_res.key_norm(x.unsqueeze(0)).squeeze(0)
        active_count, partial = 1, None
        for index, block in enumerate(self.blocks):
            kind = self.block_attention_types[index]
            if use_fused_attn_res:
                hidden = sana_video2_block_attn_residual(
                    values,
                    self.attn_res.attn_proj.weight.squeeze(0),
                    active_count,
                    partial,
                )
            else:
                hidden = self.attn_res.attend_buffer(
                    self.attn_res.attn_proj, values, keys, active_count, partial
                )
            partial = block.forward_attn_sublayer(
                hidden,
                y,
                t0,
                mask,
                ropes[kind],
                shard,
                use_fused=use_fused,
                cos_sin=cos_sin_map[kind] if cos_sin_map is not None else None,
                cross_attn_meta=cross_attn_meta,
                partial=partial,
            )
            if use_fused_attn_res:
                hidden = sana_video2_block_attn_residual(
                    values,
                    self.attn_res.mlp_proj.weight.squeeze(0),
                    active_count,
                    partial,
                )
            else:
                hidden = self.attn_res.attend_buffer(
                    self.attn_res.mlp_proj, values, keys, active_count, partial
                )
            partial = block.forward_mlp_sublayer(
                hidden, t0, use_fused=use_fused, residual=partial
            )
            if (index + 1) % c.attn_res_block_size == 0 or index + 1 == c.depth:
                values[active_count] = partial
                if not use_fused_attn_res:
                    keys[active_count] = self.attn_res.key_norm(
                        partial.unsqueeze(0)
                    ).squeeze(0)
                active_count += 1
                partial = None
        if use_fused_attn_res:
            x = sana_video2_block_attn_residual(
                values,
                self.attn_res.final_proj.weight.squeeze(0),
                active_count,
                None,
            )
        else:
            x = self.attn_res.attend_buffer(
                self.attn_res.final_proj, values, keys, active_count, None
            )
        x = self.final_layer(x, t)
        if shard is not None:
            x = gather_seq(x, shard.orig_len)
        return x.transpose(1, 2).reshape(batch, c.in_channels, frames, height, width)


EntryClass = SanaVideo2Transformer3DModel
