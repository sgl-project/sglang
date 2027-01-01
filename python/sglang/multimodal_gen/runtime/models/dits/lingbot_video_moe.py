# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import math
import weakref
from typing import Any, Iterable, Iterator, Optional

import torch
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from torch import nn

from sglang.kernels.ops.diffusion import (
    LINGBOT_VIDEO_GATED_RESIDUAL,
    LINGBOT_VIDEO_RMSNORM,
    can_use_lingbot_post_norm_res_mod,
    can_use_lingbot_qknorm_rope,
    can_use_rmsnorm_scale_shift_per_token,
    lingbot_post_norm_gated_residual_mod,
    lingbot_qknorm_interleaved_rope,
    rmsnorm_scale_shift_per_token,
    try_gated_residual,
    try_lingbot_video_rmsnorm,
)
from sglang.multimodal_gen.configs.models.dits.lingbot_video_moe import (
    LingBotVideoMoEConfig,
)
from sglang.multimodal_gen.runtime.distributed import (
    divide,
    get_sp_world_size,
    get_tp_world_size,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_ulysses_parallel_world_size,
)
from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import (
    build_shard_plan,
    gather_seq,
    shard_like,
    tail_attn_meta,
)
from sglang.multimodal_gen.runtime.layers.attention import (
    USPAttention,
    build_varlen_mask_meta,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.moe import (
    LingBotVideoMLP,
    LingBotVideoSparseMoeBlock,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    NDRotaryEmbedding,
    _apply_rotary_emb,
)
from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.utils import is_device_stream_capturing

LINGBOT_VIDEO_FP32_MODULES = (
    "time_embedder",
    "time_modulation",
    "scale_shift_table",
    "norm",
    "norm1",
    "norm2",
    "norm_q",
    "norm_k",
    "norm_post_attn",
    "norm_post_ffn",
    "norm_out",
    "norm_out_modulation",
    "router",
)


logger = logging.getLogger(__name__)

# Latched when the fused RMSNorm+modulate kernel fails; a failed Triton build
# would otherwise be retried at two sites per block on every step.
_norm_modulate_fusion_failed = False


def is_lingbot_block(name: str, _module: object) -> bool:
    return "blocks" in name and name.split(".")[-1].isdigit()


def should_keep_in_fp32(name: str) -> bool:
    return any(
        module_name in name.split(".") for module_name in LINGBOT_VIDEO_FP32_MODULES
    )


def is_compute_dtype(dtype: torch.dtype) -> bool:
    # Quantized weights (fp8) are storage, not a dtype activations can carry.
    return dtype.is_floating_point and dtype.itemsize >= 2


class LingBotVideoRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps
        LINGBOT_VIDEO_RMSNORM.mark(self)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        fused = try_lingbot_video_rmsnorm(
            self, hidden_states, self.weight, self.variance_epsilon
        )
        if fused is not None:
            return fused

        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


def _lingbot_gated_residual(
    block: LingBotVideoBlock,
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    fused = try_gated_residual(
        LINGBOT_VIDEO_GATED_RESIDUAL, block, residual, update, gate
    )
    if fused is not None:
        return fused
    # The reference FP32 multiply form, which "exact" requests always take.
    return residual + (gate * update).to(residual.dtype)


def _lingbot_norm_modulate(
    block: LingBotVideoBlock,
    norm: LingBotVideoRMSNorm,
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """``(norm(x) * scale + shift).to(out_dtype)`` at a block modulate site.

    Uses the request-gated fused RMSNorm+scale+shift kernel when the block's
    quality-gated site is enabled; otherwise the reference chain. ``scale`` is
    the raw ``scale_msa/mlp``; the kernel applies ``x * (1 + scale)``.
    """
    global _norm_modulate_fusion_failed
    if (
        not _norm_modulate_fusion_failed
        and LINGBOT_VIDEO_GATED_RESIDUAL.is_enabled(block)
        and can_use_rmsnorm_scale_shift_per_token(x, norm.weight, scale, shift)
    ):
        try:
            out = rmsnorm_scale_shift_per_token(
                x, norm.weight, scale, shift, norm.variance_epsilon
            )
            return out if out.dtype == out_dtype else out.to(out_dtype)
        except Exception as exc:
            _norm_modulate_fusion_failed = True
            logger.warning(
                "Disabling LingBot Video fused RMSNorm+modulate fast path: %s", exc
            )
    return (norm(x) * (1.0 + scale) + shift).to(out_dtype)


def _joint_position_ids(
    text_lens: torch.Tensor,
    grid_t: int,
    grid_h: int,
    grid_w: int,
    text_len_padded: int,
    device: torch.device,
) -> torch.Tensor:
    # Padding rows are masked in attention, not here.
    B = text_lens.shape[0]
    n_video = grid_t * grid_h * grid_w
    seq_len = n_video + text_len_padded
    text_lens_i = text_lens.to(torch.int32)
    tt = torch.arange(grid_t, device=device, dtype=torch.int32)
    hh = torch.arange(grid_h, device=device, dtype=torch.int32)
    ww = torch.arange(grid_w, device=device, dtype=torch.int32)
    video_t = (text_lens_i + 1)[:, None] + tt[None, :]
    t_g = video_t[:, :, None, None].expand(B, grid_t, grid_h, grid_w)
    h_g = hh[None, None, :, None].expand(B, grid_t, grid_h, grid_w)
    w_g = ww[None, None, None, :].expand(B, grid_t, grid_h, grid_w)
    video_pos = torch.stack([t_g, h_g, w_g], dim=-1).reshape(B, n_video, 3)
    text_t = (
        torch.arange(text_len_padded, device=device, dtype=torch.int32)[None, :] + 1
    )
    real = (
        torch.arange(text_len_padded, device=device, dtype=torch.int32)[None, :]
        < text_lens_i[:, None]
    )
    text_t = torch.where(real, text_t, torch.zeros_like(text_t))
    text_pos = torch.stack(
        [text_t, torch.zeros_like(text_t), torch.zeros_like(text_t)], dim=-1
    )
    return torch.cat([video_pos, text_pos], dim=1).reshape(B * seq_len, 3)


class LingBotVideoTextEmbedder(nn.Module):
    def __init__(self, text_dim: int, hidden_size: int):
        super().__init__()
        self.norm = LingBotVideoRMSNorm(text_dim, eps=1e-6)
        self.linear_1 = nn.Linear(text_dim, hidden_size, bias=True)
        self.linear_2 = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        return self.linear_2(F.silu(self.linear_1(x)))


class LingBotVideoAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        norm_eps: float,
        qkv_bias: bool,
        out_bias: bool,
        prefix: str = "",
        supported_attention_backends: Optional[set[AttentionBackendEnum]] = None,
        quant_config: Optional[QuantizationConfig] = None,
    ):
        super().__init__()
        self.head_dim = hidden_size // num_heads
        tp_size = get_tp_world_size()
        self.local_num_heads = divide(num_heads, tp_size)
        # The ulysses all-to-all splits the TP-local heads again.
        ulysses_size = max(get_ulysses_parallel_world_size(), 1)
        if self.local_num_heads % ulysses_size != 0:
            raise ValueError(
                f"num_heads ({num_heads}) / tp_size ({tp_size}) must be "
                f"divisible by ulysses_degree ({ulysses_size})."
            )

        self.to_q = ColumnParallelLinear(
            hidden_size,
            hidden_size,
            bias=qkv_bias,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("to_q", prefix),
        )
        self.to_k = ColumnParallelLinear(
            hidden_size,
            hidden_size,
            bias=qkv_bias,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("to_k", prefix),
        )
        self.to_v = ColumnParallelLinear(
            hidden_size,
            hidden_size,
            bias=qkv_bias,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("to_v", prefix),
        )
        self.norm_q = LingBotVideoRMSNorm(self.head_dim, norm_eps)
        self.norm_k = LingBotVideoRMSNorm(self.head_dim, norm_eps)
        self.to_out = RowParallelLinear(
            hidden_size,
            hidden_size,
            bias=out_bias,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=add_prefix("to_out", prefix),
        )
        self.attn = USPAttention(
            num_heads=self.local_num_heads,
            global_num_heads=num_heads,
            head_size=self.head_dim,
            dropout_rate=0,
            softmax_scale=None,
            causal=False,
            supported_attention_backends=supported_attention_backends,
            skip_sequence_parallel=False,
            quant_config=quant_config,
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        attn_mask_meta: Optional[dict] = None,
    ) -> torch.Tensor:
        cos, sin = freqs_cis
        q, _ = self.to_q(x)
        k, _ = self.to_k(x)
        v, _ = self.to_v(x)
        q = q.unflatten(2, (self.local_num_heads, self.head_dim))
        k = k.unflatten(2, (self.local_num_heads, self.head_dim))
        v = v.unflatten(2, (self.local_num_heads, self.head_dim))

        if (
            LINGBOT_VIDEO_RMSNORM.is_enabled(self.norm_q)
            and LINGBOT_VIDEO_RMSNORM.is_enabled(self.norm_k)
            and self.norm_q.variance_epsilon == self.norm_k.variance_epsilon
            and can_use_lingbot_qknorm_rope(
                q, k, self.norm_q.weight, self.norm_k.weight, cos, sin
            )
        ):
            q, k = lingbot_qknorm_interleaved_rope(
                q,
                k,
                self.norm_q.weight,
                self.norm_k.weight,
                cos,
                sin,
                self.norm_q.variance_epsilon,
            )
        else:
            q = self.norm_q(q)
            k = self.norm_k(k)
            B, S, H, D = q.shape
            # RoPE over the flattened batch; one batched call, the key mask isolates samples.
            q = _apply_rotary_emb(
                q.reshape(1, B * S, H, D), cos, sin, is_neox_style=False
            ).reshape(B, S, H, D)
            k = _apply_rotary_emb(
                k.reshape(1, B * S, H, D), cos, sin, is_neox_style=False
            ).reshape(B, S, H, D)
        out = self.attn(
            q,
            k,
            v,
            attn_mask=attention_mask,
            attn_mask_meta=attn_mask_meta,
        )
        out = out.flatten(2)
        out, _ = self.to_out(out)
        return out


class LingBotVideoBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        intermediate_size: int,
        norm_eps: float,
        qkv_bias: bool,
        out_bias: bool,
        num_experts: int,
        num_experts_per_tok: int,
        moe_intermediate_size: int,
        decoder_sparse_step: int,
        mlp_only_layers: tuple[int, ...],
        n_shared_experts: int,
        score_func: str,
        norm_topk_prob: bool,
        n_group: int,
        topk_group: int,
        routed_scaling_factor: float,
        layer_idx: int,
        prefix: str = "",
        supported_attention_backends: Optional[set[AttentionBackendEnum]] = None,
        quant_config: Optional[QuantizationConfig] = None,
    ):
        super().__init__()
        h = hidden_size
        self.scale_shift_table = nn.Parameter(torch.zeros(1, 6 * h))
        LINGBOT_VIDEO_GATED_RESIDUAL.mark(self)
        self.norm1 = LingBotVideoRMSNorm(h, norm_eps)
        self.attn = LingBotVideoAttention(
            h,
            num_attention_heads,
            norm_eps,
            qkv_bias,
            out_bias,
            prefix=add_prefix("attn", prefix),
            supported_attention_backends=supported_attention_backends,
            quant_config=quant_config,
        )
        self.norm_post_attn = LingBotVideoRMSNorm(h, norm_eps)
        self.norm2 = LingBotVideoRMSNorm(h, norm_eps)
        if layer_idx not in mlp_only_layers and (
            num_experts > 0 and (layer_idx + 1) % decoder_sparse_step == 0
        ):
            self.ffn = LingBotVideoSparseMoeBlock(
                hidden_size=h,
                intermediate_size=moe_intermediate_size,
                num_experts=num_experts,
                top_k=num_experts_per_tok,
                score_func=score_func,
                norm_topk_prob=norm_topk_prob,
                n_group=n_group,
                topk_group=topk_group,
                routed_scaling_factor=routed_scaling_factor,
                n_shared_experts=n_shared_experts,
            )
        else:
            self.ffn = LingBotVideoMLP(h, intermediate_size)
        self.norm_post_ffn = LingBotVideoRMSNorm(h, norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        temb6: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        attn_mask_meta: Optional[dict] = None,
        pre_attn_in: Optional[torch.Tensor] = None,
        next_norm_mod: Optional[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]
        ] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Optional[torch.Tensor]]:
        if temb6.ndim != 2 or temb6.shape[0] != x.shape[0]:
            raise ValueError(
                "LingBotVideoBlock expects per-sample temb6 with shape "
                f"(B, 6D); got {tuple(temb6.shape)} for hidden states {tuple(x.shape)}."
            )
        mod = (temb6 + self.scale_shift_table).unsqueeze(1)  # (B, 1, 6D)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(
            6, dim=-1
        )
        gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()

        if pre_attn_in is not None:
            attn_in = pre_attn_in
        else:
            attn_in = _lingbot_norm_modulate(
                self, self.norm1, x, scale_msa, shift_msa, x.dtype
            )
        attn_out = self.attn(
            attn_in,
            freqs_cis,
            attention_mask=attention_mask,
            attn_mask_meta=attn_mask_meta,
        )

        fused_block = LINGBOT_VIDEO_GATED_RESIDUAL.is_enabled(self)
        if (
            fused_block
            and LINGBOT_VIDEO_RMSNORM.is_enabled(self.norm_post_attn)
            and LINGBOT_VIDEO_RMSNORM.is_enabled(self.norm2)
            and can_use_lingbot_post_norm_res_mod(
                x,
                attn_out,
                self.norm_post_attn.weight,
                gate_msa,
                self.norm2.weight,
                scale_mlp,
                shift_mlp,
            )
        ):
            x, ffn_in = lingbot_post_norm_gated_residual_mod(
                x,
                attn_out,
                self.norm_post_attn.weight,
                gate_msa,
                self.norm_post_attn.variance_epsilon,
                w_next=self.norm2.weight,
                scale=scale_mlp,
                shift=shift_mlp,
                next_eps=self.norm2.variance_epsilon,
            )
        else:
            x = _lingbot_gated_residual(
                self, x, self.norm_post_attn(attn_out), gate_msa
            )
            ffn_in = _lingbot_norm_modulate(
                self, self.norm2, x, scale_mlp, shift_mlp, x.dtype
            )

        ffn_out = self.ffn(ffn_in)

        if (
            fused_block
            and LINGBOT_VIDEO_RMSNORM.is_enabled(self.norm_post_ffn)
            and next_norm_mod is not None
            and can_use_lingbot_post_norm_res_mod(
                x,
                ffn_out,
                self.norm_post_ffn.weight,
                gate_mlp,
                next_norm_mod[0],
                next_norm_mod[1],
                next_norm_mod[2],
            )
        ):
            return lingbot_post_norm_gated_residual_mod(
                x,
                ffn_out,
                self.norm_post_ffn.weight,
                gate_mlp,
                self.norm_post_ffn.variance_epsilon,
                w_next=next_norm_mod[0],
                scale=next_norm_mod[1],
                shift=next_norm_mod[2],
                next_eps=next_norm_mod[3],
            )

        if (
            fused_block
            and LINGBOT_VIDEO_RMSNORM.is_enabled(self.norm_post_ffn)
            and can_use_lingbot_post_norm_res_mod(
                x,
                ffn_out,
                self.norm_post_ffn.weight,
                gate_mlp,
            )
        ):
            x = lingbot_post_norm_gated_residual_mod(
                x,
                ffn_out,
                self.norm_post_ffn.weight,
                gate_mlp,
                self.norm_post_ffn.variance_epsilon,
            )
        else:
            ffn_normed = self.norm_post_ffn(ffn_out)
            x = _lingbot_gated_residual(self, x, ffn_normed, gate_mlp)

        if next_norm_mod is not None:
            return x, None
        return x


class LingBotVideoTransformer3DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    _no_split_modules = ("LingBotVideoBlock",)
    # norms, router and time embedder stay fp32; FSDP must gather them in their
    # own dtype instead of the bf16 default.
    _fsdp_mixed_dtype_params = True

    _fsdp_shard_conditions = [is_lingbot_block]
    _compile_conditions = [is_lingbot_block]
    # The experts are bare Parameters, so get_quant_method never reaches them.
    supports_runtime_quantization = False
    param_names_mapping = LingBotVideoMoEConfig().param_names_mapping
    reverse_param_names_mapping = LingBotVideoMoEConfig().reverse_param_names_mapping
    lora_param_names_mapping = LingBotVideoMoEConfig().lora_param_names_mapping

    def release_workspaces(self) -> None:
        self._cached_freqs_entries.clear()
        for block in getattr(self, "blocks", ()):
            ffn = getattr(block, "ffn", None)
            if isinstance(ffn, LingBotVideoSparseMoeBlock):
                ffn.release_workspaces()

    def to(self, *args, **kwargs):
        # _parse_to is private but the only exact parser for .to() overloads.
        device, dtype, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None:
            self.release_workspaces()
        if dtype is None or not is_compute_dtype(dtype):
            return super().to(*args, **kwargs)

        if device is not None:
            super().to(device=device, non_blocking=non_blocking)

        for name, param in self.named_parameters():
            if not is_compute_dtype(param.dtype):
                continue
            target_dtype = torch.float32 if should_keep_in_fp32(name) else dtype
            param.data = param.data.to(dtype=target_dtype, non_blocking=non_blocking)
            if param.grad is not None:
                param.grad.data = param.grad.data.to(
                    dtype=target_dtype, non_blocking=non_blocking
                )

        for name, buffer in self.named_buffers():
            if not is_compute_dtype(buffer.dtype):
                continue
            target_dtype = torch.float32 if should_keep_in_fp32(name) else dtype
            buffer.data = buffer.data.to(dtype=target_dtype, non_blocking=non_blocking)

        return self

    def preprocess_loaded_state_dict(
        self, weight_iterator: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        # Pack experts.w1+w3 into experts.w13_weight, gate then up on dim 1; w2 passes through.
        seen: dict[str, list[torch.Tensor | None]] = {}
        for name, tensor in weight_iterator:
            suffix = next(
                (s for s in (".ffn.experts.w1", ".ffn.experts.w3") if name.endswith(s)),
                None,
            )
            if suffix is None:
                yield name, tensor
                continue
            prefix = name[: -len(suffix)]
            pair = seen.setdefault(prefix, [None, None])
            pair[0 if suffix.endswith(".w1") else 1] = tensor
            if pair[0] is not None and pair[1] is not None:
                yield f"{prefix}.ffn.experts.w13_weight", torch.cat(pair, dim=1)
                del seen[prefix]

    def __init__(
        self,
        config: LingBotVideoMoEConfig,
        hf_config: dict[str, Any],
        quant_config: Optional[QuantizationConfig] = None,
    ) -> None:
        super().__init__(config=config, hf_config=hf_config)

        hidden_size = config.hidden_size
        num_attention_heads = config.num_attention_heads
        head_dim = hidden_size // num_attention_heads
        assert head_dim == sum(config.axes_dims), (
            f"head_dim {head_dim} != sum(axes_dims) {sum(config.axes_dims)}"
        )
        mlp_only_layers = tuple(config.mlp_only_layers)

        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.in_channels = config.in_channels
        self.out_channels = config.out_channels
        self.num_channels_latents = config.out_channels
        self.patch_size = config.patch_size

        self.patch_embedder = nn.Linear(
            config.in_channels * math.prod(config.patch_size),
            hidden_size,
            bias=config.patch_embed_bias,
        )
        self.time_proj = Timesteps(
            config.freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0
        )
        self.time_embedder = TimestepEmbedding(
            config.freq_dim,
            hidden_size,
            act_fn="silu",
            sample_proj_bias=config.timestep_mlp_bias,
        )
        self.time_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size)
        )
        self.text_embedder = LingBotVideoTextEmbedder(config.text_dim, hidden_size)
        self.rotary_emb = NDRotaryEmbedding(
            rope_dim_list=list(config.axes_dims),
            rope_theta=config.rope_theta,
            dtype=(
                torch.float64
                if current_platform.is_float64_supported()
                else torch.float32
            ),
        )
        self.blocks = nn.ModuleList(
            [
                LingBotVideoBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    intermediate_size=config.intermediate_size,
                    norm_eps=config.norm_eps,
                    qkv_bias=config.qkv_bias,
                    out_bias=config.out_bias,
                    num_experts=config.num_experts,
                    num_experts_per_tok=config.num_experts_per_tok,
                    moe_intermediate_size=config.moe_intermediate_size,
                    decoder_sparse_step=config.decoder_sparse_step,
                    mlp_only_layers=mlp_only_layers,
                    n_shared_experts=config.n_shared_experts,
                    score_func=config.score_func,
                    norm_topk_prob=config.norm_topk_prob,
                    n_group=config.n_group,
                    topk_group=config.topk_group,
                    routed_scaling_factor=config.routed_scaling_factor,
                    layer_idx=i,
                    prefix=f"blocks.{i}",
                    supported_attention_backends=self._supported_attention_backends,
                    quant_config=quant_config,
                )
                for i in range(config.depth)
            ]
        )
        self.norm_out = nn.LayerNorm(
            hidden_size, elementwise_affine=False, eps=config.norm_eps
        )
        self.norm_out_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size)
        )
        self.proj_out = nn.Linear(
            hidden_size, math.prod(config.patch_size) * config.out_channels
        )

        self.__post_init__()
        self.layer_names = ["blocks"]
        self.sp_size = get_sp_world_size()
        # 2-entry cache keeps both branches warm under alternating serial CFG.
        self._cached_freqs_entries: list[
            tuple[
                tuple,
                weakref.ReferenceType[torch.Tensor] | None,
                int | None,
                tuple[torch.Tensor, torch.Tensor],
            ]
        ] = []

    def _compute_joint_freqs_cis(
        self,
        *,
        B: int,
        gt: int,
        gh: int,
        gw: int,
        L: int,
        joint_seq_len: int,
        device: torch.device,
        encoder_attention_mask: Optional[torch.Tensor],
        shard,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if encoder_attention_mask is not None:
            text_lens = encoder_attention_mask.sum(dim=-1).long()
        else:
            text_lens = torch.full((B,), L, dtype=torch.long, device=device)

        positions = _joint_position_ids(text_lens, gt, gh, gw, L, device)
        if shard is not None:
            positions = shard_like(
                positions.reshape(B, joint_seq_len, 3), shard, pad_mode="repeat_last"
            ).reshape(-1, 3)

        cos, sin = self.rotary_emb.forward_uncached(positions)
        return (cos.float(), sin.float())

    def _get_joint_freqs_cis(
        self,
        *,
        B: int,
        gt: int,
        gh: int,
        gw: int,
        L: int,
        joint_seq_len: int,
        device: torch.device,
        encoder_attention_mask: Optional[torch.Tensor],
        shard,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Bypass caching during breakable CUDA graph warmup/capture (so capture
        # records mask-dependent position math rather than freezing warmup RoPE)
        # and for inference tensors (which do not track _version).
        can_cache = not (
            is_in_breakable_cuda_graph()
            or is_device_stream_capturing(device)
            or (
                encoder_attention_mask is not None
                and encoder_attention_mask.is_inference()
            )
        )
        if can_cache:
            cache_key = (B, gt, gh, gw, L, joint_seq_len, shard, str(device))
            mask_ver = (
                encoder_attention_mask._version
                if encoder_attention_mask is not None
                else None
            )
            for idx, (
                cached_key,
                cached_mask_ref,
                cached_mask_ver,
                cached_freqs,
            ) in enumerate(self._cached_freqs_entries):
                if cached_key != cache_key:
                    continue
                same_mask = (
                    cached_mask_ref is None
                    if encoder_attention_mask is None
                    else (
                        cached_mask_ref is not None
                        and cached_mask_ref() is encoder_attention_mask
                        and cached_mask_ver == mask_ver
                    )
                )
                if same_mask:
                    self._cached_freqs_entries.append(
                        self._cached_freqs_entries.pop(idx)
                    )
                    return cached_freqs

        freqs_cis = self._compute_joint_freqs_cis(
            B=B,
            gt=gt,
            gh=gh,
            gw=gw,
            L=L,
            joint_seq_len=joint_seq_len,
            device=device,
            encoder_attention_mask=encoder_attention_mask,
            shard=shard,
        )
        if can_cache:
            mask_ref = (
                weakref.ref(encoder_attention_mask)
                if encoder_attention_mask is not None
                else None
            )
            # Drop dead weakrefs before inserting and cap at 2 entries (pos/neg CFG).
            live_entries = [
                entry
                for entry in self._cached_freqs_entries
                if entry[1] is None or entry[1]() is not None
            ]
            live_entries.append((cache_key, mask_ref, mask_ver, freqs_cis))
            self._cached_freqs_entries = live_entries[-2:]
        return freqs_cis

    def _shard_sequence(self) -> bool:
        if self.sp_size <= 1:
            return False
        forward_batch = get_forward_context().forward_batch
        return forward_batch is not None and forward_batch.enable_sequence_shard

    def forward(
        self,
        hidden_states: torch.Tensor,  # (B, C, T, H, W)
        timestep: torch.Tensor,  # (B,) in [0, 1000] (= sigma*1000)
        encoder_hidden_states: torch.Tensor,  # (B, L, text_dim)
        encoder_attention_mask: Optional[torch.Tensor] = None,  # (B, L) 1=valid
        **kwargs,
    ) -> torch.Tensor:
        B, C, T, H, W = hidden_states.shape
        pF, pH, pW = self.patch_size
        gt, gh, gw = T // pF, H // pH, W // pW
        n_video = gt * gh * gw
        L = encoder_hidden_states.shape[1]
        device = hidden_states.device

        patch_tokens = hidden_states.reshape(B, C, gt, pF, gh, pH, gw, pW)
        patch_tokens = patch_tokens.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(
            B,
            n_video,
            pF * pH * pW * C,
        )
        x = self.patch_embedder(patch_tokens)

        text = self.text_embedder(encoder_hidden_states)
        joint = torch.cat([x, text], dim=1)  # [video; text]
        joint_seq_len = joint.shape[1]

        attention_mask = None
        # B==1 text is trimmed to true length upstream, so no mask; B>1 may pad, build a key mask.
        if B > 1 and encoder_attention_mask is not None:
            attention_mask = torch.cat(
                [
                    torch.ones(B, n_video, dtype=torch.bool, device=device),
                    encoder_attention_mask.bool(),
                ],
                dim=1,
            )

        # Text shards with the video: attention refuses a replicated segment
        # combined with a key mask.
        shard = None
        if self._shard_sequence():
            shard = build_shard_plan(joint_seq_len)
            joint = shard_like(joint, shard)
            if attention_mask is not None:
                attention_mask = shard_like(attention_mask, shard)

        if attention_mask is not None:
            # Under SP the layer all-gathers the mask and rebuilds this itself.
            attn_mask_meta = (
                None if shard is not None else build_varlen_mask_meta(attention_mask)
            )
        else:
            attn_mask_meta = None if shard is None else tail_attn_meta(shard, B, device)

        freqs_cis = self._get_joint_freqs_cis(
            B=B,
            gt=gt,
            gh=gh,
            gw=gw,
            L=L,
            joint_seq_len=joint_seq_len,
            device=device,
            encoder_attention_mask=encoder_attention_mask,
            shard=shard,
        )

        timestep_proj = self.time_proj(timestep.float())
        t_emb = self.time_embedder(timestep_proj)  # (B, D)
        # Modulation depends only on the timestep, so project once per sample.
        temb6 = self.time_modulation(t_emb)  # (B, 6D)

        num_blocks = len(self.blocks)
        pre_attn_in = None
        can_chain = num_blocks > 1 and not is_layerwise_offloaded_module(self)
        for idx, block in enumerate(self.blocks):
            next_norm_mod = None
            if can_chain and idx + 1 < num_blocks:
                next_block = self.blocks[idx + 1]
                if (
                    type(block) is LingBotVideoBlock
                    and type(next_block) is LingBotVideoBlock
                    and LINGBOT_VIDEO_GATED_RESIDUAL.is_enabled(block)
                    and LINGBOT_VIDEO_RMSNORM.is_enabled(block.norm_post_ffn)
                    and LINGBOT_VIDEO_RMSNORM.is_enabled(next_block.norm1)
                    and next_block.norm1.weight.device == joint.device
                    and next_block.scale_shift_table.device == joint.device
                ):
                    next_mod2 = (
                        temb6[:, : 2 * self.hidden_size]
                        + next_block.scale_shift_table[:, : 2 * self.hidden_size]
                    ).unsqueeze(1)
                    next_shift_msa, next_scale_msa = next_mod2.chunk(2, dim=-1)
                    next_norm_mod = (
                        next_block.norm1.weight,
                        next_scale_msa,
                        next_shift_msa,
                        next_block.norm1.variance_epsilon,
                    )
            if next_norm_mod is not None or pre_attn_in is not None:
                out_b = block(
                    joint,
                    temb6,
                    freqs_cis,
                    attention_mask,
                    attn_mask_meta,
                    pre_attn_in=pre_attn_in,
                    next_norm_mod=next_norm_mod,
                )
                if next_norm_mod is not None:
                    joint, pre_attn_in = out_b
                else:
                    joint = out_b
                    pre_attn_in = None
            else:
                joint = block(
                    joint,
                    temb6,
                    freqs_cis,
                    attention_mask,
                    attn_mask_meta,
                )

        if shard is not None:
            joint = gather_seq(joint, shard.orig_len)

        shift, scale = self.norm_out_modulation(t_emb).unsqueeze(1).chunk(2, dim=-1)
        final_hidden = self.norm_out(joint) * (1.0 + scale) + shift
        projected = self.proj_out(final_hidden.to(self.proj_out.weight.dtype))
        x = projected[:, :n_video]

        Cout = self.out_channels
        x = x.reshape(B, gt, gh, gw, pF, pH, pW, Cout)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(B, Cout, T, H, W)
        return x


EntryClass = [LingBotVideoTransformer3DModel]
