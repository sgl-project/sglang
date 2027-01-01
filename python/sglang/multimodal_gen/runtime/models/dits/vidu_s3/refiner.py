# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/).
"""Vidu S3 high-resolution refiner and latent upscaler."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from sglang.kernels.ops.attention.vidu_s3_rope import (
    RotaryPhases,
    apply_rotary,
    temporal_rotary,
    video_rotary,
)
from sglang.kernels.ops.diffusion import (
    VIDU_S3_FUSED_OPS,
    VIDU_S3_REFINER_SAGE_ATTENTION,
    try_vidu_s3_refiner_sage_attention,
    vidu_qkv_qk_rmsnorm_rope,
    vidu_refiner_norm_quantize,
    vidu_refiner_residual_and_norm,
    vidu_refiner_residual_norm_quantize,
)
from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate
from sglang.multimodal_gen.runtime.distributed.communication_op import (
    gather_sequence,
    sequence_counts,
    split_sequence,
)
from sglang.multimodal_gen.runtime.layers.attention import LocalAttention
from sglang.multimodal_gen.runtime.loader.checkpoints.vidu_s3 import (
    load_weights,
    resolve_checkpoint,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import (
    heads_to_sequence,
    sequence_to_heads,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

from .layers import (
    GatedMLP,
    Int8Linear,
    TimestepEmbedding,
    ViduS3AvatarRefinerRequest,
    ViduS3EditingRefinerRequest,
    prepare_int8_weights,
)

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

    def forward(
        self,
        video: Tensor | None,
        audio: Tensor | None,
        video_rope,
        audio_rope,
        *,
        video_q: tuple[Tensor, Tensor, tuple[int, ...]] | None = None,
    ):
        video_counts = sequence_counts(video_rope.cos.shape[0], self.cp_group)
        if self._sgl_vidu_s3_fused_ops_enabled and (
            (video_q is not None and self.cp_group is None)
            or (
                video is not None
                and video.is_cuda
                and video.dtype == torch.bfloat16
                and video.shape[0] == 1
            )
        ):
            t_v = sum(video_counts)
            if video_q is not None and self.cp_group is None:
                v_q, v_s, v_shape = video_q
                qkv_v = self.x_qkv.forward_quantized(v_q, v_s, v_shape).view(
                    t_v, self.heads, 3, self.head_dim
                )
                dev = v_q.device
            elif self.cp_group is None:
                qkv_v = self.x_qkv(video).view(t_v, self.heads, 3, self.head_dim)
                dev = video.device
            else:
                qkv_v = self.project_qkv(video, self.x_qkv, video_counts).squeeze(2)
                dev = video.device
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
                device=dev,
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
            # [T, H, D] -> [1, H, T, D] for Sage (quality="high"), else flash/SDPA.
            out = try_vidu_s3_refiner_sage_attention(
                self,
                q_all.transpose(0, 1)[None],
                k_all.transpose(0, 1)[None],
                v_all.transpose(0, 1)[None],
                self.attn.softmax_scale,
            )
            if out is None:
                out = self.attn(q_all[None], k_all[None], v_all[None])
            else:
                out = out.transpose(1, 2)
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
        out = try_vidu_s3_refiner_sage_attention(self, q, k, v, self.attn.softmax_scale)
        if out is None:
            out = self.attn(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        else:
            out = out.transpose(1, 2)
        out = out.permute(1, 2, 0, 3)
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

    def forward(
        self,
        video,
        audio,
        selector: Tensor | int,
        video_rope,
        audio_rope,
        *,
        video_q: tuple[Tensor, Tensor, tuple[int, ...]] | None = None,
        next_video_scale: Tensor | None = None,
        next_video_q_spec: tuple[int, bool, torch.dtype] | None = None,
    ):
        xs, xg, xms, xmg = self.x_modulation.unbind(1)
        if isinstance(selector, int):
            xs, xg, xms, xmg = xs[selector], xg[selector], xms[selector], xmg[selector]
            if next_video_scale is not None:
                next_video_scale = next_video_scale[selector]
            selector = None
        video_input = (
            None
            if video_q is not None
            else refiner_affine(video, xs, selector=selector)
        )
        audio_input = None
        if audio is not None:
            audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
            audio_input = refiner_affine(audio, audio_attn_scale)
        vx, ax = self.self_attention(
            video_input, audio_input, video_rope, audio_rope, video_q=video_q
        )
        if (
            self._sgl_vidu_s3_fused_ops_enabled
            and video.is_cuda
            and video.dtype == torch.bfloat16
        ):
            if self.x_mlp.can_accept_prequantized():
                fc1 = self.x_mlp.linear_fc1
                video, m_q, m_s = vidu_refiner_residual_norm_quantize(
                    vx,
                    xg,
                    video,
                    xms,
                    selector=selector,
                    group_size=fc1.group_size,
                    scales_by_group=fc1.scales_by_group,
                    out_dtype=fc1.weight.dtype,
                )
                video_update = self.x_mlp.forward_quantized(
                    m_q, m_s, video.shape, dtype=video.dtype
                )
            else:
                video, video_input = vidu_refiner_residual_and_norm(
                    vx, xg, video, xms, selector=selector
                )
                video_update = self.x_mlp(video_input)
            if audio is not None:
                audio, audio_input = vidu_refiner_residual_and_norm(ax, ag, audio, ams)
                audio_update = self.a_mlp(audio_input)
                audio = refiner_affine(audio_update, amg, audio)
            if next_video_scale is not None:
                if next_video_q_spec is not None:
                    gs, by_grp, q_dtype = next_video_q_spec
                    video, n_q, n_s = vidu_refiner_residual_norm_quantize(
                        video_update,
                        xmg,
                        video,
                        next_video_scale,
                        selector=selector,
                        group_size=gs,
                        scales_by_group=by_grp,
                        out_dtype=q_dtype,
                    )
                    return video, audio, (n_q, n_s, video.shape)
                video, final_in = vidu_refiner_residual_and_norm(
                    video_update, xmg, video, next_video_scale, selector=selector
                )
                return video, audio, final_in
            video = refiner_affine(video_update, xmg, video, selector=selector)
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
        if isinstance(selector, int):
            normed = refiner_affine(video, self.scale[selector])
        else:
            normed = refiner_affine(video, self.scale, selector=selector)
        return self.linear(normed)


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


Positions = tuple[Tensor | int, RotaryPhases, RotaryPhases | None]


class ViduS3DenseRefiner(nn.Module, LayerwiseOffloadableModuleMixin):
    """A learned 2x upscaler followed by one t=0.5 refinement step."""

    ALLOWED_GEMM_BACKENDS = frozenset({"int8", "bf16"})
    DEFAULT_GEMM_BACKEND = "int8"

    layer_names = ["vidu_blocks"]

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        subfolder: str | None = None,
        device: str | int | torch.device | None = None,
        dtype: str | torch.dtype = "bf16",
        gemm_backend: str | None = None,
        task: str = "avatar",
        cp_group: dist.ProcessGroup | None = None,
        tp_group=None,
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        gemm_backend = (
            self.DEFAULT_GEMM_BACKEND if gemm_backend is None else gemm_backend
        )
        if gemm_backend not in self.ALLOWED_GEMM_BACKENDS:
            raise ValueError(
                f"Refiner gemm_backend must be 'int8' or 'bf16', got {gemm_backend!r}"
            )
        if dtype != torch.bfloat16 and not (
            isinstance(dtype, str) and dtype.lower() == "bf16"
        ):
            raise ValueError("Refiner requires BF16 activations")
        if device is None:
            device = "cuda"
        self.device = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device)
        )
        if self.device.type != "cuda":
            raise ValueError("Refiner requires a CUDA device")
        self.task, self.gemm_backend, self.dtype = task, gemm_backend, torch.bfloat16
        self.cp_group = cp_group

        if path is None:
            raise ValueError("Refiner requires a checkpoint path")
        config, self.path = resolve_checkpoint(path, subfolder)
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        depth, ffn = config["num_layers"], config["ffn_hidden_size"]
        avatar = task == "avatar"
        channels = config["video_channels"]
        dac_channels = config["dac_channels"] if avatar else 0
        if heads <= 0 or hidden <= 0 or hidden % (16 * heads) or depth <= 0:
            raise ValueError(
                "The network needs positive depth and a head dimension divisible by 16"
            )
        self.num_heads = heads
        cp_size = dist.get_world_size(cp_group) if cp_group is not None else 1
        if heads % cp_size:
            raise ValueError("Attention heads must be divisible by the CP group size")
        if cp_size == 1:
            self.cp_group = cp_group = None
        elif dist.get_backend(cp_group) != dist.Backend.NCCL:
            raise ValueError("Refiner requires an NCCL CP group")
        self.rope_interpolate_factor = (
            config["rope_interpolate_factor"] if avatar else 1.0
        )
        if (
            not math.isfinite(self.rope_interpolate_factor)
            or self.rope_interpolate_factor <= 0
        ):
            raise ValueError("rope_interpolate_factor must be positive and finite")
        with torch.device("meta"):
            self.patch_embed = nn.Sequential(
                nn.Linear(channels, hidden, dtype=torch.bfloat16), RMSNorm(hidden)
            )
            self.a_embed = (
                nn.Sequential(
                    nn.Linear(dac_channels, hidden, dtype=torch.bfloat16),
                    RMSNorm(hidden),
                )
                if avatar
                else None
            )
            self.timestep_embed = TimestepEmbedding(hidden, dtype=torch.bfloat16)
            self.vidu_blocks = nn.ModuleList(
                RefinerBlock(
                    hidden,
                    heads,
                    ffn,
                    avatar=avatar,
                    quantized=gemm_backend == "int8",
                    cp_group=cp_group,
                    tp_group=tp_group,
                )
                for _ in range(depth)
            )
            self.final_layer = FinalLayer(hidden, channels)
            self.upscaler = LatentUpscaler(
                channels, config["upscaler_channels"], config["upscaler_blocks"]
            ).float()
        load_weights(self, self.path)
        prepare_int8_weights(self, self.device)
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            embeddings = tuple(
                self.timestep_embed(
                    torch.tensor([time], dtype=self.dtype, device="cpu")
                )
                for time in (0.0, 0.5)
            )
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        self.eval().requires_grad_(False)
        self.reset()

    @torch.inference_mode()
    def infer(
        self, request: ViduS3AvatarRefinerRequest | ViduS3EditingRefinerRequest
    ) -> Tensor:
        avatar = self.task == "avatar"
        video = request.video_latent
        channels = self.patch_embed[0].in_features
        if video.ndim != 5 or video.shape[:2] != (1, channels):
            raise ValueError(f"video_latent must have shape [1,{channels},T,h,w]")
        frames, height, width = video.shape[2:]
        previous = self.previous_lr
        first = previous is None
        start, seed = request.latent_start, request.seed
        if start != self.next_start:
            raise ValueError(f"Expected latent_start={self.next_start}, got {start!r}")
        if avatar:
            body = frames - int(first)
            if not 1 <= body <= 3:
                raise ValueError(
                    "Avatar needs an LR head plus 1–3 body frames on its first call; later calls take 1–3 body frames"
                )
        elif frames != 1:
            raise ValueError("Editing requires one LR frame per call")
        reference = request.reference_latent
        prefix = int(avatar or not first)
        if prefix:
            shape = (1, channels, 1, 2 * height, 2 * width)
            if reference is None or reference.shape != shape:
                raise ValueError(
                    f"{self.task} refiner requires an HR reference_latent shaped {shape}"
                )
        elif reference is not None:
            raise ValueError("The first Editing chunk must have reference_latent=None")
        dac = audio = None
        if avatar:
            dac = request.audio_ref
            count, dac_channels = round(25 * body / 3), self.a_embed[0].in_features
            if dac is None or dac.shape != (1, dac_channels, count):
                raise ValueError(
                    f"Avatar requires DAC audio_ref shaped [1,{dac_channels},{count}]"
                )
            dac = dac.to(self.device, self.dtype)
            audio = (
                dac
                if self.dac_tail is None
                else torch.cat((self.dac_tail, dac), dim=-1)
            )

        video = video.to(self.device, torch.float32)
        window = video if first else torch.cat((previous, video), dim=2)
        first_new = start + int(avatar and first)
        with torch.autocast(self.device.type, enabled=False):
            state = self.upscaler(window)
            if reference is not None:
                state[:, :, :1] = reference.to(self.device, torch.float32)
            new = state[:, :, prefix:]
            for offset in range(new.shape[2]):
                # Keep the existing per-frame seed convention independent of chunk boundaries.
                key = f"astra-windowed-refiner-v1:{seed}:{first_new + offset}".encode(
                    "ascii"
                )
                noise_seed = (
                    int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63
                )
                generator = torch.Generator(device=self.device).manual_seed(noise_seed)
                frame = new[0, :, offset]
                noise = torch.randn(
                    frame.shape,
                    generator=generator,
                    device=self.device,
                    dtype=torch.float32,
                )
                frame.copy_(0.5 * frame + 0.5 * noise)
            velocity = self.forward_with_positions(
                state, audio, self.prepare_positions(state, audio)
            )
            new.sub_(0.5 * velocity[:, :, prefix:])
        self.previous_lr = video[:, :, -1:].clone()
        self.dac_tail = None if dac is None else dac[..., -2:].clone()
        self.next_start = start + frames
        return state if avatar and first else new

    def prepare_positions(self, state: Tensor, audio_ref: Tensor | None) -> Positions:
        _, _, frames, height, width = state.shape
        avatar = self.task == "avatar"
        head_dim = self.patch_embed[0].out_features // self.num_heads
        video_rope = video_rotary(
            ((frames, height, width),), 0, head_dim, state.device, mode="exp"
        )
        if not avatar:
            counts = sequence_counts(frames * height * width, self.cp_group)
            rank = dist.get_rank(self.cp_group) if self.cp_group is not None else 0
            start = sum(counts[:rank])
            boundary = (frames - 1) * height * width
            if start >= boundary or start + counts[rank] <= boundary:
                return int(start >= boundary), video_rope, None
        selector = torch.arange(frames, device=state.device) >= (
            1 if avatar else frames - 1
        )
        selector = selector.repeat_interleave(height * width)
        selector = split_sequence(selector, self.cp_group)
        audio_rope = None
        if avatar:
            audio_rope = temporal_rotary(
                0,
                audio_ref.shape[-1],
                head_dim // 4,
                state.device,
                mode="exp",
                interpolation=self.rope_interpolate_factor,
            )
        return selector, video_rope, audio_rope

    def forward_with_positions(
        self, state: Tensor, audio_ref: Tensor | None, positions: Positions
    ) -> Tensor:
        batch, _, frames, height, width = state.shape
        selector, video_rope, audio_rope = positions
        video = state.permute(2, 3, 4, 0, 1).flatten(0, 2).to(self.dtype)
        video = self.patch_embed(split_sequence(video, self.cp_group).transpose(0, 1))
        audio = None
        if self.task == "avatar":
            audio = audio_ref.permute(2, 0, 1).to(self.dtype)
            audio = self.a_embed(split_sequence(audio, self.cp_group).transpose(0, 1))
        blocks = self.vidu_blocks
        first = blocks[0]
        use_cross_block = (
            first._sgl_vidu_s3_fused_ops_enabled
            and self.cp_group is None
            and video.is_cuda
            and video.dtype == torch.bfloat16
            and video.shape[0] == 1
            and isinstance(first.self_attention.x_qkv, Int8Linear)
            and first.self_attention.x_qkv.can_accept_prequantized()
        )
        if use_cross_block:
            qkv0 = first.self_attention.x_qkv
            if isinstance(selector, int):
                xs0, sel0 = first.x_modulation[selector, 0], None
            else:
                xs0, sel0 = first.x_modulation[:, 0], selector
            v_q, v_s = vidu_refiner_norm_quantize(
                video,
                xs0,
                selector=sel0,
                group_size=qkv0.group_size,
                scales_by_group=qkv0.scales_by_group,
                out_dtype=qkv0.weight.dtype,
            )
            video_q: tuple[Tensor, Tensor, tuple[int, ...]] | None = (
                v_q,
                v_s,
                video.shape,
            )
            final_in = None
            depth = len(blocks)
            for idx, block in enumerate(blocks):
                if idx + 1 < depth:
                    nxt = blocks[idx + 1]
                    nxt_qkv = nxt.self_attention.x_qkv
                    if (
                        isinstance(nxt_qkv, Int8Linear)
                        and nxt_qkv.can_accept_prequantized()
                    ):
                        video, audio, video_q = block(
                            video,
                            audio,
                            selector,
                            video_rope,
                            audio_rope,
                            video_q=video_q,
                            next_video_scale=nxt.x_modulation[:, 0],
                            next_video_q_spec=(
                                nxt_qkv.group_size,
                                nxt_qkv.scales_by_group,
                                nxt_qkv.weight.dtype,
                            ),
                        )
                    else:
                        video, audio = block(
                            video,
                            audio,
                            selector,
                            video_rope,
                            audio_rope,
                            video_q=video_q,
                        )
                        video_q = None
                else:
                    video, audio, final_in = block(
                        video,
                        audio,
                        selector,
                        video_rope,
                        audio_rope,
                        video_q=video_q,
                        next_video_scale=self.final_layer.scale,
                    )
            velocity = self.final_layer.linear(final_in).transpose(0, 1)
        else:
            for block in blocks:
                video, audio = block(video, audio, selector, video_rope, audio_rope)
            velocity = self.final_layer(video, selector).transpose(0, 1)
        velocity = gather_sequence(
            velocity,
            sequence_counts(frames * height * width, self.cp_group),
            self.cp_group,
        )
        return (
            velocity.reshape(frames, height, width, batch, -1)
            .permute(3, 4, 0, 1, 2)
            .float()
        )

    def reset(self) -> None:
        self.previous_lr = self.dac_tail = None
        self.next_start = 0
