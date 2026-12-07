# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/modules/refiner.py).
"""Refiner transformer blocks and learned latent upscaler."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from sglang.kernels.ops.attention.vidu_s3_rope import apply_rotary
from sglang.kernels.ops.diffusion import (
    VIDU_S3_FUSED_OPS,
    VIDU_S3_REFINER_SAGE_ATTENTION,
    try_vidu_s3_refiner_sage_attention,
    vidu_qkv_qk_rmsnorm_rope,
    vidu_refiner_residual_and_norm,
)
from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate
from sglang.multimodal_gen.runtime.distributed.vidu_s3 import (
    heads_to_sequence,
    sequence_counts,
    sequence_to_heads,
)
from sglang.multimodal_gen.runtime.layers.attention import LocalAttention
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

from .layers import GatedMLP
from .quantized import Int8Linear

logger = init_logger(__name__)
_REFINER_QK_NORM = BitExactFusionGate("Vidu S3 refiner Q/K RMSNorm", per_signature=True)
_REFINER_AFFINE = BitExactFusionGate("Vidu S3 refiner RMSNorm", per_signature=True)


def refiner_affine(x, scale, residual=None, *, selector=None):
    def eager():
        values = x.float()
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
        index = (
            selector.long()
            if isinstance(selector, Tensor) and selector.dtype == torch.bool
            else selector
        )
        weight = scale if index is None else scale[index]
        delta = (normalized * weight).to(x.dtype)
        return delta if residual is None else residual + delta

    if (
        x.is_cuda
        and torch.version.hip is None
        and not torch.compiler.is_compiling()
        and not (
            torch.is_grad_enabled()
            and (
                x.requires_grad
                or scale.requires_grad
                or (residual is not None and residual.requires_grad)
            )
        )
    ):
        from sglang.kernels.ops.diffusion.norm.rmsnorm_indexed_scale_bitexact import (
            can_use_rmsnorm_indexed_scale,
            rmsnorm_indexed_scale_bitexact,
        )

        if can_use_rmsnorm_indexed_scale(x, scale, selector, residual):
            return _REFINER_AFFINE.run(
                lambda: rmsnorm_indexed_scale_bitexact(x, scale, selector, residual),
                eager,
                sig=(x.device, x.shape[1], selector is not None, residual is not None),
                logger=logger,
            )
    return eager()


class RMSNorm(nn.Module):
    def __init__(self, size: int, *, affine: bool = True):
        super().__init__()
        self.weight = (
            nn.Parameter(torch.ones(size, dtype=torch.bfloat16)) if affine else None
        )

    def forward(self, x: Tensor, *, out_dtype: torch.dtype | None = None) -> Tensor:
        def eager():
            value = x.float()
            value = value * torch.rsqrt(
                value.square().mean(dim=-1, keepdim=True) + 1e-6
            )
            if self.weight is not None:
                value = value * self.weight.float()
            return value.to(out_dtype or x.dtype)

        if (
            out_dtype == torch.float32
            and x.is_cuda
            and self.weight is not None
            and not torch.compiler.is_compiling()
            and not (
                torch.is_grad_enabled()
                and (x.requires_grad or self.weight.requires_grad)
            )
        ):
            from sglang.kernels.ops.diffusion.norm.head_rmsnorm_fp32_bitexact import (
                can_use_head_rmsnorm_fp32,
                head_rmsnorm_fp32_bitexact,
            )

            if can_use_head_rmsnorm_fp32(x, self.weight):
                return _REFINER_QK_NORM.run(
                    lambda: head_rmsnorm_fp32_bitexact(x, self.weight),
                    eager,
                    sig=(x.device, x.shape, x.stride(1)),
                    logger=logger,
                )
        return eager()


class RefinerAttention(nn.Module):
    def __init__(
        self,
        hidden: int,
        heads: int,
        *,
        avatar: bool,
        quantized: bool,
        cp_group=None,
    ):
        super().__init__()
        self.cp_group = cp_group
        self.heads, self.head_dim = heads, hidden // heads
        self.attn = LocalAttention(
            self.heads,
            self.head_dim,
            compute_dtype=torch.bfloat16,
            default_attention_backend=AttentionBackendEnum.TORCH_SDPA,
        )
        linear = Int8Linear if quantized else nn.Linear
        self.x_qkv = linear(hidden, 3 * hidden, bias=False, dtype=torch.bfloat16)
        self.x_proj = linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.q_layernorm, self.k_layernorm = (
            RMSNorm(self.head_dim),
            RMSNorm(self.head_dim),
        )
        if avatar:
            self.a_qkv = linear(hidden, 3 * hidden, bias=False, dtype=torch.bfloat16)
            self.a_proj = linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.a_q_layernorm, self.a_k_layernorm = (
                RMSNorm(self.head_dim),
                RMSNorm(self.head_dim),
            )
        VIDU_S3_FUSED_OPS.mark(self)
        VIDU_S3_REFINER_SAGE_ATTENTION.mark(self)

    def _self_attention(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        if VIDU_S3_REFINER_SAGE_ATTENTION.is_enabled(self):
            out = try_vidu_s3_refiner_sage_attention(
                self,
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                self.attn.softmax_scale,
            )
            if out is not None:
                return out.transpose(1, 2)
        return self.attn(q, k, v)

    def project_qkv(
        self, value: Tensor, projection: Int8Linear | nn.Linear, counts: tuple[int, ...]
    ) -> Tensor:
        qkv = (
            projection(value)
            .unflatten(-1, (self.heads, 3, self.head_dim))
            .permute(1, 2, 0, 3, 4)
        )
        return sequence_to_heads(qkv, counts, self.cp_group)

    def project_output(
        self, value: Tensor, projection: Int8Linear | nn.Linear, counts: tuple[int, ...]
    ) -> Tensor:
        local = heads_to_sequence(value, counts, self.cp_group)
        return projection(local.permute(2, 0, 1, 3).flatten(2))

    def forward(self, video: Tensor, audio: Tensor | None, video_rope, audio_rope):
        video_counts = sequence_counts(video_rope.cos.shape[0], self.cp_group)
        if (
            self._sgl_vidu_s3_fused_ops_enabled
            and video.is_cuda
            and video.dtype == torch.bfloat16
            and video.shape[0] == 1
        ):
            t_v = sum(video_counts)
            if self.cp_group is None:
                qkv_v = self.x_qkv(video).view(t_v, self.heads, 3, self.head_dim)
            else:
                qkv_v = self.project_qkv(video, self.x_qkv, video_counts).squeeze(2)
            h_local = qkv_v.shape[1]
            if audio is not None:
                audio_counts = sequence_counts(audio_rope.cos.shape[0], self.cp_group)
                t_a = sum(audio_counts)
                if self.cp_group is None:
                    qkv_a = self.a_qkv(audio).view(t_a, self.heads, 3, self.head_dim)
                else:
                    qkv_a = self.project_qkv(audio, self.a_qkv, audio_counts).squeeze(2)
                t_total = t_v + t_a
            else:
                t_total = t_v
            q_all = torch.empty(
                (t_total, h_local, self.head_dim),
                device=video.device,
                dtype=torch.bfloat16,
            )
            k_all = torch.empty_like(q_all)
            v_all = torch.empty_like(q_all)
            vidu_qkv_qk_rmsnorm_rope(
                qkv_v,
                self.q_layernorm.weight,
                self.k_layernorm.weight,
                video_rope.cos,
                video_rope.sin,
                video_rope.widths,
                round_norm_before_rope=False,
                out_q=q_all[:t_v],
                out_k=k_all[:t_v],
                out_v=v_all[:t_v],
            )
            if audio is not None:
                vidu_qkv_qk_rmsnorm_rope(
                    qkv_a,
                    self.a_q_layernorm.weight,
                    self.a_k_layernorm.weight,
                    audio_rope.cos,
                    audio_rope.sin,
                    audio_rope.widths,
                    round_norm_before_rope=False,
                    out_q=q_all[t_v:],
                    out_k=k_all[t_v:],
                    out_v=v_all[t_v:],
                )
            out = self._self_attention(q_all[None], k_all[None], v_all[None])
            if self.cp_group is None:
                if audio is None:
                    return self.x_proj(out.flatten(2)), None
                x_out, a_out = out.split((t_v, t_a), dim=1)
                return self.x_proj(x_out.flatten(2)), self.a_proj(a_out.flatten(2))
            out_thbd = out.permute(1, 2, 0, 3)
            if audio is None:
                return self.project_output(out_thbd, self.x_proj, video_counts), None
            x_out, a_out = out_thbd.split((t_v, t_a))
            return self.project_output(
                x_out, self.x_proj, video_counts
            ), self.project_output(a_out, self.a_proj, audio_counts)

        qkv = self.project_qkv(video, self.x_qkv, video_counts)
        q, k, v = qkv.permute(2, 1, 0, 3, 4).unbind(-2)
        # Refiner keeps Q/K normalization and rotation in FP32 until this cast.
        q = apply_rotary(
            self.q_layernorm(q, out_dtype=torch.float32),
            video_rope,
            output_dtype=q.dtype,
        )
        k = apply_rotary(
            self.k_layernorm(k, out_dtype=torch.float32),
            video_rope,
            output_dtype=k.dtype,
        )
        if audio is not None:
            audio_counts = sequence_counts(audio_rope.cos.shape[0], self.cp_group)
            aqkv = self.project_qkv(audio, self.a_qkv, audio_counts)
            aq, ak, av = aqkv.permute(2, 1, 0, 3, 4).unbind(-2)
            aq = apply_rotary(
                self.a_q_layernorm(aq, out_dtype=torch.float32),
                audio_rope,
                output_dtype=aq.dtype,
            )
            ak = apply_rotary(
                self.a_k_layernorm(ak, out_dtype=torch.float32),
                audio_rope,
                output_dtype=ak.dtype,
            )
            q, k, v = (
                torch.cat((q, aq), dim=2),
                torch.cat((k, ak), dim=2),
                torch.cat((v, av), dim=2),
            )
        out = self._self_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).permute(1, 2, 0, 3)
        if audio is None:
            return self.project_output(out, self.x_proj, video_counts), None
        x_out, a_out = out.split((sum(video_counts), sum(audio_counts)))
        return self.project_output(
            x_out, self.x_proj, video_counts
        ), self.project_output(a_out, self.a_proj, audio_counts)


class AdaLN(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.modulate_proj = nn.Linear(hidden, 4 * hidden, dtype=torch.bfloat16)

    def forward(self, time: Tensor):
        scale, gate, mlp_scale, mlp_gate = self.modulate_proj(F.silu(time)).chunk(
            4, dim=-1
        )
        return scale, gate.tanh(), mlp_scale, mlp_gate.tanh()


class RefinerBlock(nn.Module):
    def __init__(
        self,
        hidden: int,
        heads: int,
        ffn: int,
        *,
        avatar: bool,
        quantized: bool,
        cp_group=None,
        tp_group=None,
    ):
        super().__init__()
        self.self_attention = RefinerAttention(
            hidden,
            heads,
            avatar=avatar,
            quantized=quantized,
            cp_group=cp_group,
        )
        self.x_mlp = GatedMLP(
            hidden, ffn, quantized=quantized, dtype=torch.bfloat16, tp_group=tp_group
        )
        self.x_adamod = AdaLN(hidden)
        self.a_adamod = AdaLN(hidden) if avatar else None
        if avatar:
            self.a_mlp = GatedMLP(
                hidden,
                ffn,
                quantized=quantized,
                dtype=torch.bfloat16,
                tp_group=tp_group,
            )
        VIDU_S3_FUSED_OPS.mark(self)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        # Keep tanh in BF16, then add one to the two scales in FP32, as in forward.
        values = torch.stack(
            [torch.cat(self.x_adamod(time), dim=0).float() for time in embeddings]
        )
        values[:, 0].add_(1)
        values[:, 2].add_(1)
        self.register_buffer("x_modulation", values, persistent=False)
        if self.a_adamod is not None:
            values = torch.cat(self.a_adamod(embeddings[0]), dim=0).float()
            values[0].add_(1)
            values[2].add_(1)
            self.register_buffer("a_modulation", values, persistent=False)
        self.x_adamod = self.a_adamod = None

    def forward(self, video, audio, selector: Tensor | int, video_rope, audio_rope):
        xs, xg, xms, xmg = self.x_modulation.unbind(1)
        if isinstance(selector, int):
            xs, xg, xms, xmg = xs[selector], xg[selector], xms[selector], xmg[selector]
            selector = None
        video_input = refiner_affine(video, xs, selector=selector)
        audio_input = None
        if audio is not None:
            audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
            audio_input = refiner_affine(audio, audio_attn_scale)
        vx, ax = self.self_attention(video_input, audio_input, video_rope, audio_rope)
        if (
            self._sgl_vidu_s3_fused_ops_enabled
            and video.is_cuda
            and video.dtype == torch.bfloat16
        ):
            video, video_input = vidu_refiner_residual_and_norm(
                vx, xg, video, xms, selector=selector
            )
            video_update = self.x_mlp(video_input)
            video = refiner_affine(video_update, xmg, video, selector=selector)
            if audio is not None:
                audio, audio_input = vidu_refiner_residual_and_norm(ax, ag, audio, ams)
                audio_update = self.a_mlp(audio_input)
                audio = refiner_affine(audio_update, amg, audio)
            return video, audio
        video = refiner_affine(vx, xg, video, selector=selector)
        video_input = refiner_affine(video, xms, selector=selector)
        video_update = self.x_mlp(video_input)
        video = refiner_affine(video_update, xmg, video, selector=selector)
        if audio is not None:
            audio = refiner_affine(ax, ag, audio)
            audio_input = refiner_affine(audio, ams)
            audio_update = self.a_mlp(audio_input)
            audio = refiner_affine(audio_update, amg, audio)
        return video, audio


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int):
        super().__init__()
        self.linear = nn.Linear(hidden, video_channels, dtype=torch.bfloat16)
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden, hidden, dtype=torch.bfloat16)
        )
        self.norm = RMSNorm(hidden, affine=False)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer(
            "scale",
            torch.cat([1 + self.adaln_modulation(time).float() for time in embeddings]),
            persistent=False,
        )
        self.adaln_modulation = None

    def forward(self, video: Tensor, selector: Tensor | int) -> Tensor:
        if isinstance(selector, Tensor) and selector.dtype == torch.bool:
            selector = selector.long()
        return self.linear(
            (self.norm(video.float()) * self.scale[selector]).to(video.dtype)
        )


class UpscaleBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(32, channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels)

    def forward(self, x: Tensor) -> Tensor:
        hidden = F.silu(self.norm1(self.conv1(x)))
        return F.silu(x + self.norm2(self.conv2(hidden)))


class SpatialUpsampler(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, 4 * channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return F.pixel_shuffle(self.conv(x), 2)


class LatentUpscaler(nn.Module):
    def __init__(self, in_channels: int, channels: int, blocks: int):
        super().__init__()
        self.initial_conv = nn.Conv3d(in_channels, channels, 3, padding=1)
        self.initial_norm = nn.GroupNorm(32, channels)
        self.res_blocks = nn.ModuleList(UpscaleBlock(channels) for _ in range(blocks))
        self.upsampler = SpatialUpsampler(channels)
        self.post_upsample_res_blocks = nn.ModuleList(
            UpscaleBlock(channels) for _ in range(blocks)
        )
        self.final_conv = nn.Conv3d(channels, in_channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        batch, _, frames, _, _ = x.shape
        hidden = F.silu(self.initial_norm(self.initial_conv(x)))
        for block in self.res_blocks:
            hidden = block(hidden)
        hidden = self.upsampler(hidden.transpose(1, 2).flatten(0, 1))
        hidden = hidden.unflatten(0, (batch, frames)).transpose(1, 2)
        for block in self.post_upsample_res_blocks:
            hidden = block(hidden)
        skip = F.interpolate(
            x.transpose(1, 2).flatten(0, 1),
            size=hidden.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.final_conv(hidden) + skip.unflatten(0, (batch, frames)).transpose(
            1, 2
        )
