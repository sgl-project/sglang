# Copied and adapted from: mossVG/mova/diffusion/models/wan_video_dit.py
# SPDX-License-Identifier: Apache-2.0
#
# NOTE: This module shares common functions (sinusoidal_embedding_1d, precompute_freqs_cis, etc.)
# with wanvideo.py. These functions are kept here for MOVA-specific model architecture,
# but could be refactored to a common module in the future.

import math
from typing import Any, Tuple

import torch
import torch.nn as nn
from einops import rearrange
from torch.distributed.tensor import DTensor

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    MOVA_FUSED_OPS,
    can_use_linear_gelu,
    can_use_mova_fused_norm,
    fused_linear_gelu_tanh,
    mova_gated_residual_layernorm,
    mova_mul_add,
)
from sglang.multimodal_gen.configs.models.dits.mova_video import MOVAVideoConfig
from sglang.multimodal_gen.configs.models.fsdp import is_block
from sglang.multimodal_gen.runtime.distributed import get_tp_world_size
from sglang.multimodal_gen.runtime.layers.attention import LocalAttention, USPAttention

# Reuse SGLang's optimized RMSNorm instead of torch.nn.RMSNorm or custom SlowRMSNorm
from sglang.multimodal_gen.runtime.layers.layernorm import (
    LayerNormScaleShift,
    RMSNorm,
    ScaleResidualLayerNormScaleShift,
    tensor_parallel_rms_norm,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.mlp import MLP
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    RotaryEmbedding,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)
_is_cuda = current_platform.is_cuda()

if _is_cuda:
    from sglang.kernels.ops.diffusion import (
        can_use_fused_rmsnorm_interleaved_rope,
        fused_rmsnorm_interleaved_rope_,
    )


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(
            10000,
            -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(
                dim // 2
            ),
        ),
    )
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(
    dim: int, end: int = 1024, theta: float = 10000.0, s: float = 1.0
):
    # 1d rope precompute
    # Note: s parameter is used for audio-specific scaling (e.g., tps adjustment)
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
    pos = torch.arange(end, dtype=torch.float64, device=freqs.device) * s
    freqs = torch.outer(pos, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


class _MOVAAttention(nn.Module):
    """shared projections, normalization and TP head partitioning for MOVA"""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        eps: float = 1e-6,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.tp_size = get_tp_world_size()
        if self.num_heads % self.tp_size != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by tp_size ({self.tp_size})."
            )
        self.num_heads_per_rank = self.num_heads // self.tp_size

        # TP strategy: shard Q/K/V over heads (column-parallel), then row-parallel output.
        self.q = ColumnParallelLinear(
            dim, dim, bias=True, gather_output=False, quant_config=quant_config
        )
        self.k = ColumnParallelLinear(
            dim, dim, bias=True, gather_output=False, quant_config=quant_config
        )
        self.v = ColumnParallelLinear(
            dim, dim, bias=True, gather_output=False, quant_config=quant_config
        )
        self.o = RowParallelLinear(
            dim, dim, bias=True, input_is_parallel=True, quant_config=quant_config
        )
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)


class SelfAttention(_MOVAAttention):
    """
    Self-Attention module for MOVA DiT with Sequence Parallelism support.

    SP is handled at the pipeline level (latents are pre-sharded before DiT forward).
    USPAttention internally handles the all-to-all communication for distributed attention.
    Input x should already be the local shard [B, S_local, D] when SP is enabled.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        eps: float = 1e-6,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__(dim, num_heads, eps, quant_config)

        self.rotary_emb = RotaryEmbedding(
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            use_precomputed_cache=False,
            is_neox_style=False,
            complex_dtype=torch.float64,
        )

        self.attn = USPAttention(
            # Local heads per TP rank.
            num_heads=self.num_heads_per_rank,
            global_num_heads=self.num_heads,
            head_size=self.head_dim,
            causal=False,
            softmax_scale=None,
        )
        MOVA_FUSED_OPS.mark(self)

    def forward(self, x, freqs, attn_mask_meta=None, cos_sin_cache=None):
        """
        Forward pass for self-attention.

        Args:
            x: Input tensor [B, S_local, D] - already sharded by SP when SP > 1
            freqs: RoPE frequencies [S_local, 1, head_dim] - should match x's sequence length
            attn_mask_meta: sp_shard tail-pad meta; excludes SP padding from attention
            cos_sin_cache: Optional FP32 [S_local, head_dim] cos/sin table for fused QK-norm+RoPE

        Returns:
            Output tensor [B, S_local, D]
        """
        if isinstance(freqs, DTensor):
            freqs = freqs.to_local()

        # Compute Q, K, V on local sequence
        q, _ = self.q(x)
        k, _ = self.k(x)
        v, _ = self.v(x)

        b, s, d = q.shape
        q2d = q.view(b * s, d)
        k2d = k.view(b * s, d)
        if (
            _is_cuda
            and MOVA_FUSED_OPS.is_enabled(self)
            and self.tp_size == 1
            and cos_sin_cache is not None
            and can_use_fused_rmsnorm_interleaved_rope(
                q2d, self.norm_q.weight, cos_sin_cache, self.head_dim
            )
            and can_use_fused_rmsnorm_interleaved_rope(
                k2d, self.norm_k.weight, cos_sin_cache, self.head_dim
            )
        ):
            fused_rmsnorm_interleaved_rope_(
                q2d,
                self.norm_q.weight,
                cos_sin_cache,
                self.norm_q.variance_epsilon,
                self.head_dim,
            )
            fused_rmsnorm_interleaved_rope_(
                k2d,
                self.norm_k.weight,
                cos_sin_cache,
                self.norm_k.variance_epsilon,
                self.head_dim,
            )
            q = q.view(b, s, self.num_heads_per_rank, self.head_dim)
            k = k.view(b, s, self.num_heads_per_rank, self.head_dim)
            v = v.view(b, s, self.num_heads_per_rank, self.head_dim)
        else:
            # RMSNorm over sharded hidden dimension.
            if self.tp_size > 1:
                q = tensor_parallel_rms_norm(q, self.norm_q)
                k = tensor_parallel_rms_norm(k, self.norm_k)
            else:
                q = self.norm_q(q)
                k = self.norm_k(k)

            q = q.view(b, s, self.num_heads_per_rank, self.head_dim)
            k = k.view(b, s, self.num_heads_per_rank, self.head_dim)
            v = v.view(b, s, self.num_heads_per_rank, self.head_dim)

            # Apply RoPE
            q, k = self.rotary_emb(
                query=q,
                key=k,
                complex_freqs=freqs,
            )

        # USPAttention expects [B, S_local, H, D] format
        # USPAttention handles SP communication internally; the tail meta keeps
        # SP padding out of the softmax.
        out = self.attn(q, k, v, attn_mask_meta=attn_mask_meta)
        out = out.reshape(b, s, -1)

        out, _ = self.o(out)
        return out


class CrossAttention(_MOVAAttention):
    """
    Cross-Attention module for MOVA DiT.

    Cross-attention does NOT require SP communication because:
    - Query comes from the main sequence (already sharded by SP)
    - Key/Value come from context (text embeddings, which are replicated across all ranks)

    Uses LocalAttention instead of USPAttention for efficiency.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        eps: float = 1e-6,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__(dim, num_heads, eps, quant_config)

        # Use LocalAttention for cross-attention (no SP communication needed)
        self.attn = LocalAttention(
            num_heads=self.num_heads_per_rank,
            global_num_heads=self.num_heads,
            head_size=self.head_dim,
            causal=False,
            softmax_scale=None,
            is_cross_attention=True,
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        """
        Forward pass for cross-attention.

        Args:
            x: Query tensor [B, S_local, D] - the main sequence (sharded by SP)
            y: Context tensor [B, S_ctx, D] - text/image embeddings (replicated)

        Returns:
            Output tensor [B, S_local, D]
        """
        ctx = y

        q, _ = self.q(x)
        k, _ = self.k(ctx)
        v, _ = self.v(ctx)

        if self.tp_size > 1:
            q = tensor_parallel_rms_norm(q, self.norm_q)
            k = tensor_parallel_rms_norm(k, self.norm_k)
        else:
            q = self.norm_q(q)
            k = self.norm_k(k)

        q = rearrange(q, "b s (n d) -> b s n d", n=self.num_heads_per_rank)
        k = rearrange(k, "b s (n d) -> b s n d", n=self.num_heads_per_rank)
        v = rearrange(v, "b s (n d) -> b s n d", n=self.num_heads_per_rank)
        x = self.attn(q, k, v)
        x = rearrange(x, "b s n d -> b s (n d)")
        x, _ = self.o(x)
        return x


class _MOVAGELUMLP(MLP):
    """MLP with quality-gated SM100/SM120 cuBLASLt Linear+GELU(tanh) fusion."""

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__(
            dim,
            ffn_dim,
            output_dim=dim,
            act_type="gelu_pytorch_tanh",
            quant_config=quant_config,
        )
        MOVA_FUSED_OPS.mark(self)
        FUSED_LINEAR_GELU.mark(self, "fc_in")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            MOVA_FUSED_OPS.is_enabled(self)
            and FUSED_LINEAR_GELU.is_enabled(self)
            and can_use_linear_gelu(self.fc_in, x)
        ):
            x = fused_linear_gelu_tanh(x, self.fc_in.weight, self.fc_in.bias)
        else:
            x, bias = self.fc_in(x)
            x = self._apply_activation(x, bias)
        x, _ = self.fc_out(x)
        return x


class MulAdd(nn.Module):
    def forward(self, x, gate, residual):
        return residual + gate * x


class DiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        eps: float = 1e-6,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        self.self_attn = SelfAttention(dim, num_heads, eps, quant_config=quant_config)
        self.cross_attn = CrossAttention(dim, num_heads, eps, quant_config=quant_config)
        self.norm1 = LayerNormScaleShift(
            dim, eps=eps, elementwise_affine=False, dtype=torch.float32
        )
        self.self_attn_norm = nn.LayerNorm(dim, eps=eps)
        # Fused: residual + 1 * cross_attn_out → layernorm + scale/shift
        # Replaces the old norm2 (LayerNormScaleShift) + residual add for cross-attention
        self.cross_attn_residual_norm = ScaleResidualLayerNormScaleShift(
            dim, eps=eps, elementwise_affine=False, dtype=torch.float32
        )
        self.ffn = _MOVAGELUMLP(
            dim,
            ffn_dim,
            quant_config=quant_config,
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.mlp_residual = MulAdd()
        MOVA_FUSED_OPS.mark(self)

    def compute_modulations(self, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
        ).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def forward_fused(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        t_mod: torch.Tensor,
        freqs: torch.Tensor,
        *,
        attn_mask_meta=None,
        cos_sin_cache: torch.Tensor | None = None,
        pre_normed_input: torch.Tensor | None = None,
        mods: tuple[torch.Tensor, ...] | None = None,
        next_ln: nn.LayerNorm | None = None,
        next_scale: torch.Tensor | None = None,
        next_shift: torch.Tensor | None = None,
        next_ln_eps: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            mods if mods is not None else self.compute_modulations(t_mod)
        )
        orig_dtype = x.dtype
        input_x = (
            pre_normed_input
            if pre_normed_input is not None
            else self.norm1(x, shift_msa, scale_msa)
        )
        sa_out = self.self_attn(
            input_x, freqs, attn_mask_meta=attn_mask_meta, cos_sin_cache=cos_sin_cache
        )
        if can_use_mova_fused_norm(x, sa_out):
            norm_x, x = mova_gated_residual_layernorm(
                x,
                sa_out,
                gate_msa,
                self.self_attn_norm.weight,
                self.self_attn_norm.bias,
                None,
                None,
                self.self_attn_norm.eps,
            )
        else:
            x = self.mlp_residual(sa_out, gate_msa, x)
            norm_x = self.self_attn_norm(x)

        cross_output = self.cross_attn(norm_x, context)
        if can_use_mova_fused_norm(x, cross_output):
            input_x, x = mova_gated_residual_layernorm(
                x,
                cross_output,
                None,
                None,
                None,
                scale_mlp,
                shift_mlp,
                self.cross_attn_residual_norm.eps,
            )
        else:
            input_x, x = self.cross_attn_residual_norm(
                x, cross_output, 1, shift_mlp, scale_mlp
            )

        ffn_out = self.ffn(input_x)
        next_aux: torch.Tensor | None = None
        if can_use_mova_fused_norm(x, ffn_out):
            if next_ln is not None:
                next_aux, x = mova_gated_residual_layernorm(
                    x,
                    ffn_out,
                    gate_mlp,
                    next_ln.weight,
                    next_ln.bias,
                    None,
                    None,
                    next_ln.eps,
                )
            elif next_scale is not None and next_shift is not None:
                next_aux, x = mova_gated_residual_layernorm(
                    x,
                    ffn_out,
                    gate_mlp,
                    None,
                    None,
                    next_scale,
                    next_shift,
                    next_ln_eps if next_ln_eps is not None else self.norm1.eps,
                )
            else:
                x = mova_mul_add(x, ffn_out, gate_mlp)
        else:
            x = self.mlp_residual(ffn_out, gate_mlp, x)
            if next_ln is not None:
                next_aux = next_ln(x)
        x = x.to(orig_dtype)
        return x, next_aux

    def forward(
        self, x, context, t_mod, freqs, attn_mask_meta=None, cos_sin_cache=None
    ):
        if MOVA_FUSED_OPS.is_enabled(self):
            out, _ = self.forward_fused(
                x,
                context,
                t_mod,
                freqs,
                attn_mask_meta=attn_mask_meta,
                cos_sin_cache=cos_sin_cache,
            )
            return out
        # msa: multi-head self-attention  mlp: multi-layer perceptron
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.compute_modulations(t_mod)
        )
        orig_dtype = x.dtype
        # 1. Self-attention, fuse:
        # - layernorm(x) * (1 + scale_msa) + shift_msa
        input_x = self.norm1(x, shift_msa, scale_msa)
        # 2. torch.compile may fuse mlp_residual and self_attn_norm
        x = self.mlp_residual(
            self.self_attn(input_x, freqs, attn_mask_meta=attn_mask_meta), gate_msa, x
        )
        norm_x = self.self_attn_norm(x)
        # 3. Cross-attention, fuse:
        # - x = x + 1 * cross_output
        # - input_x = layernorm(x) * (1 + scale_mlp) + shift_mlp
        cross_output = self.cross_attn(norm_x, context)
        input_x, x = self.cross_attn_residual_norm(
            x, cross_output, 1, shift_mlp, scale_mlp
        )
        # 4. Feed-forward
        x = self.mlp_residual(self.ffn(input_x), gate_mlp, x)
        x = x.to(orig_dtype)
        return x


class Head(nn.Module):
    def __init__(
        self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float
    ):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = LayerNormScaleShift(
            dim, eps=eps, elementwise_affine=False, dtype=torch.float32
        )
        # Output dim is small for MOVA; replicate to avoid TP shape coupling.
        self.head = ReplicatedLinear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        if len(t_mod.shape) == 3:
            shift, scale = (
                self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device)
                + t_mod.unsqueeze(2)
            ).chunk(2, dim=2)
            x, _ = self.head(self.norm(x, shift.squeeze(2), scale.squeeze(2)))
        else:
            shift, scale = (
                self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
            ).chunk(2, dim=1)
            x, _ = self.head(self.norm(x, shift, scale))
        return x


class Conv3dLocalIsland(nn.Conv3d):
    """
    Inherits from Conv3d and overrides the forward method.

    Key behaviors:
    - Parameters are kept as DTensor to maintain optimizer consistency.
    - The forward pass aggregates input, weight, and bias into a Replicate state,
      then performs the convolution locally using to_local().
    - The output is then redistributed as a DTensor (defaults to Replicate,
      but placements can be customized).
    """

    def forward(self, input):
        if isinstance(input, DTensor):
            # NOTE: DTensor typing stubs are incomplete; at runtime DTensor has
            # to_local() and parameters may also be DTensor.
            x_local = input.to_local()  # type: ignore[attr-defined]
            w_local = self.weight.to_local()  # type: ignore[attr-defined]
            b_local = (
                self.bias.to_local() if self.bias is not None else None  # type: ignore[attr-defined]
            )

            return self._conv_forward(x_local, w_local, b_local)
        else:
            return super().forward(input)


def initialize_mova_transformer_layers(model, config, quant_config):
    """Create shared audio/video layers in checkpoint registration order."""
    model.text_embedding = MLP(
        config.text_dim,
        config.dim,
        output_dim=config.dim,
        act_type="gelu_pytorch_tanh",
        quant_config=quant_config,
    )
    model.time_embedding = MLP(
        config.freq_dim,
        config.dim,
        output_dim=config.dim,
        act_type="silu",
        quant_config=quant_config,
    )
    # Preserve state_dict keys (time_projection.1.weight/bias).
    model.time_projection = nn.Sequential(
        nn.SiLU(),
        ReplicatedLinear(config.dim, config.dim * 6, quant_config=quant_config),
    )
    model.blocks = nn.ModuleList(
        [
            DiTBlock(
                config.dim,
                config.num_heads,
                config.ffn_dim,
                config.eps,
                quant_config=quant_config,
            )
            for _ in range(config.num_layers)
        ]
    )


class WanModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    _fsdp_shard_conditions = [is_block]
    _compile_conditions = [is_block]
    param_names_mapping = MOVAVideoConfig().param_names_mapping
    reverse_param_names_mapping = MOVAVideoConfig().reverse_param_names_mapping
    lora_param_names_mapping = MOVAVideoConfig().lora_param_names_mapping

    def __init__(
        self,
        config: MOVAVideoConfig,
        hf_config: dict[str, Any],
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__(config=config, hf_config=hf_config)

        # Extract parameters from config
        dim = config.dim
        in_dim = config.in_dim
        out_dim = config.out_dim
        freq_dim = config.freq_dim
        eps = config.eps
        patch_size = config.patch_size
        num_heads = config.num_heads
        has_ref_conv = config.has_ref_conv
        separated_timestep = config.separated_timestep
        require_vae_embedding = config.require_vae_embedding
        require_clip_embedding = config.require_clip_embedding
        fuse_vae_embedding_in_latents = config.fuse_vae_embedding_in_latents

        self.dim = dim
        self.freq_dim = freq_dim
        self.patch_size = patch_size
        self.separated_timestep = separated_timestep
        self.require_vae_embedding = require_vae_embedding
        self.require_clip_embedding = require_clip_embedding
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents

        self.patch_embedding = Conv3dLocalIsland(
            in_dim, dim, kernel_size=patch_size, stride=patch_size
        )
        initialize_mova_transformer_layers(self, config, quant_config)
        self.head = Head(dim, out_dim, patch_size, eps)
        self.num_heads = num_heads
        self.freqs = None

        if has_ref_conv:
            self.ref_conv = nn.Conv2d(16, dim, kernel_size=(2, 2), stride=(2, 2))
        self.has_ref_conv = has_ref_conv
        self.hidden_size = dim
        self.num_attention_heads = num_heads
        self.num_channels_latents = out_dim
        self.layer_names = ["blocks"]
        MOVA_FUSED_OPS.mark(self)
        self.__post_init__()

    def _init_freqs(self):
        if self.freqs is not None:
            return
        head_dim = self.dim // self.num_heads
        self.freqs = precompute_freqs_cis_3d(head_dim)

    def patchify(
        self, x: torch.Tensor, control_camera_latents_input: torch.Tensor | None = None
    ):
        if current_platform.is_npu:
            # torch.channels_last_3d is not supported on NPU
            x = x.contiguous()
        else:
            # NOTE(dhyu): avoid slow_conv
            x = x.contiguous(memory_format=torch.channels_last_3d)
        x = self.patch_embedding(x)
        grid_size = x.shape[2:]
        x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()
        return x, grid_size  # x, grid_size: (f, h, w)

    def unpatchify(self, x: torch.Tensor, grid_size: tuple[int, int, int]):
        return rearrange(
            x,
            "b (f h w) (x y z c) -> b c (f x) (h y) (w z)",
            f=grid_size[0],
            h=grid_size[1],
            w=grid_size[2],
            x=self.patch_size[0],
            y=self.patch_size[1],
            z=self.patch_size[2],
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.LongTensor,
    ) -> torch.Tensor:
        # MOVA code historically uses x/context/y/clip_feature naming.
        x = hidden_states
        context = (
            encoder_hidden_states[0]
            if isinstance(encoder_hidden_states, list)
            else encoder_hidden_states
        )
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_proj, _ = self.time_projection(t)
        t_mod = t_proj.unflatten(1, (6, self.dim))
        context = self.text_embedding(context)

        x, (f, h, w) = self.patchify(x)

        freqs = (
            torch.cat(
                [
                    self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                    self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                    self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
                ],
                dim=-1,
            )
            .reshape(f * h * w, 1, -1)
            .to(x.device)
        )

        for block in self.blocks:
            x = block(x, context, t_mod, freqs)

        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x


EntryClass = WanModel
