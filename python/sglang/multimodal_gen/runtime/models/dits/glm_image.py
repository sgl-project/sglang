# Copyright 2025 The CogView team, Tsinghua University & ZhipuAI and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    GLM_IMAGE_SM90_FUSIONS,
    BitExactFusionGate,
    can_use_fused_qk_head_layernorm,
    can_use_glm_sm90_quack_linear_gelu,
    can_use_glm_sm90_quack_packed_qkv,
    can_use_linear_gelu,
    fused_linear_gelu_tanh,
    fused_qk_head_layernorm,
    glm_sm90_dual_stream_ln_modulate,
    glm_sm90_dual_stream_resnorm_modulate,
    glm_sm90_dual_stream_resnorm_modulate_split,
    glm_sm90_packed_qkv_qknorm_rope,
    glm_sm90_qknorm_rope_inplace,
    glm_sm90_quack_linear_gelu,
    glm_sm90_quack_packed_qkv,
    is_plain_layer_norm,
    residual_gate_add,
    tensors_equal,
    unwrap_glm_sm90_linear_params,
)
from sglang.multimodal_gen.configs.models.dits.glmimage import GlmImageDitConfig
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_sp_parallel_rank,
    get_sp_world_size,
    get_tp_world_size,
)
from sglang.multimodal_gen.runtime.layers.attention import USPAttention
from sglang.multimodal_gen.runtime.layers.layernorm import (
    ScaleResidualLayerNormScaleShift,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
    pack_rows_into_one_buffer,
    rows_of_one_buffer,
)
from sglang.multimodal_gen.runtime.layers.mlp import FeedForward
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    RotaryEmbedding,
)
from sglang.multimodal_gen.runtime.layers.visual_embedding import Timesteps
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.models.dits.common import (
    layernorm_modulate_bitexact,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)

logger = init_logger(__name__)

_is_cuda = current_platform.is_cuda()

_GLM_LN_MOD = BitExactFusionGate("GLM fused LN+modulate")
_GLM_QK_LN = BitExactFusionGate("GLM fused qk-LayerNorm")


def _eager_ln_modulate(
    norm: nn.LayerNorm,
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    return norm(x).to(dtype=dtype) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def _glm_ln_modulate(
    norm: nn.LayerNorm,
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Single-kernel ``LN(x) * (1 + scale) + shift``, bit-exact vs eager.

    Bit-exactness depends on which LayerNorm kernel aten dispatches to, so
    the first call verifies ``torch.equal`` against the eager chain and
    disables the fast path permanently on any mismatch.
    """
    if _is_cuda and dtype is x.dtype:
        return layernorm_modulate_bitexact(
            _GLM_LN_MOD,
            norm,
            x,
            scale,
            shift,
            lambda: _eager_ln_modulate(norm, x, scale, shift, dtype),
        )
    return _eager_ln_modulate(norm, x, scale, shift, dtype)


def _glm_qk_layernorm(
    norm_q: nn.LayerNorm,
    norm_k: nn.LayerNorm,
    query: torch.Tensor,
    key: torch.Tensor,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-head LayerNorm over q and k in one launch, bit-exact vs eager.

    First call verifies ``torch.equal`` against the eager pair and falls
    back permanently on any mismatch.
    """
    if (
        _is_cuda
        and query.is_cuda
        and dtype is query.dtype
        and dtype is key.dtype
        and is_plain_layer_norm(norm_q, query.shape[-1])
        and is_plain_layer_norm(norm_k, key.shape[-1])
        and norm_q.eps == norm_k.eps
        and can_use_fused_qk_head_layernorm(query.dtype, query.shape[-1])
    ):
        return _GLM_QK_LN.run(
            lambda: fused_qk_head_layernorm(query, key, norm_q.eps),
            lambda: (norm_q(query).to(dtype=dtype), norm_k(key).to(dtype=dtype)),
            equal=tensors_equal,
            logger=logger,
        )
    return norm_q(query).to(dtype=dtype), norm_k(key).to(dtype=dtype)


class GlmImageLayerKVCache:
    """KV cache for GlmImage model."""

    def __init__(self):
        self.k_cache = None
        self.v_cache = None
        self.mode: Optional[str] = None  # "write", "read", "skip"

    def store(self, k: torch.Tensor, v: torch.Tensor):
        if self.k_cache is None:
            self.k_cache = k
            self.v_cache = v
        else:
            self.k_cache = torch.cat([self.k_cache, k], dim=1)
            self.v_cache = torch.cat([self.v_cache, v], dim=1)

    def get(self):
        return self.k_cache, self.v_cache

    def clear(self):
        self.k_cache = None
        self.v_cache = None
        self.mode = None


class GlmImageKVCache:
    """Container for all layers' KV caches."""

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.caches = [GlmImageLayerKVCache() for _ in range(num_layers)]

    def __getitem__(self, layer_idx: int) -> GlmImageLayerKVCache:
        return self.caches[layer_idx]

    def set_mode(self, mode: Optional[str]):
        if mode is not None and mode not in ["write", "read", "skip"]:
            raise ValueError(
                f"Invalid mode: {mode}, must be one of 'write', 'read', 'skip'"
            )
        for cache in self.caches:
            cache.mode = mode

    def clear(self):
        for cache in self.caches:
            cache.clear()


class GlmImageTimestepEmbedding(nn.Module):
    """
    Replacement for diffusers TimestepEmbedding using ReplicatedLinear.
    Structure: linear_1 -> act(silu) -> linear_2
    """

    def __init__(
        self,
        in_channels: int,
        time_embed_dim: int,
        act_fn: str = "silu",
        out_dim: int = None,
    ):
        super().__init__()
        if out_dim is None:
            out_dim = time_embed_dim
        self.linear_1 = ReplicatedLinear(in_channels, time_embed_dim, bias=True)
        if act_fn == "silu":
            self.act = nn.SiLU()
        elif act_fn == "gelu":
            self.act = nn.GELU(approximate="tanh")
        else:
            self.act = nn.SiLU()
        self.linear_2 = ReplicatedLinear(time_embed_dim, out_dim, bias=True)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        sample, _ = self.linear_1(sample)
        sample = self.act(sample)
        sample, _ = self.linear_2(sample)
        return sample


class GlmImageTextProjection(nn.Module):
    """
    Replacement for diffusers PixArtAlphaTextProjection using ReplicatedLinear.
    Structure: linear_1 -> act_1 -> linear_2
    """

    def __init__(
        self,
        in_features: int,
        hidden_size: int,
        out_features: int = None,
        act_fn: str = "silu",
    ):
        super().__init__()
        if out_features is None:
            out_features = hidden_size
        self.linear_1 = ReplicatedLinear(in_features, hidden_size, bias=True)
        if act_fn == "silu":
            self.act_1 = nn.SiLU()
        elif act_fn == "gelu_tanh":
            self.act_1 = nn.GELU(approximate="tanh")
        else:
            self.act_1 = nn.SiLU()
        self.linear_2 = ReplicatedLinear(hidden_size, out_features, bias=True)

    def forward(self, caption: torch.Tensor) -> torch.Tensor:
        hidden_states, _ = self.linear_1(caption)
        hidden_states = self.act_1(hidden_states)
        hidden_states, _ = self.linear_2(hidden_states)
        return hidden_states


class GlmImageCombinedTimestepSizeEmbeddings(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        condition_dim: int,
        pooled_projection_dim: int,
        timesteps_dim: int = 256,
    ):
        super().__init__()

        self.time_proj = Timesteps(
            num_channels=timesteps_dim, flip_sin_to_cos=True, downscale_freq_shift=0
        )
        self.condition_proj = Timesteps(
            num_channels=condition_dim, flip_sin_to_cos=True, downscale_freq_shift=0
        )
        self.timestep_embedder = GlmImageTimestepEmbedding(
            in_channels=timesteps_dim, time_embed_dim=embedding_dim
        )
        self.condition_embedder = GlmImageTextProjection(
            pooled_projection_dim, embedding_dim, act_fn="silu"
        )

    def forward(
        self,
        timestep: torch.Tensor,
        target_size: torch.Tensor,
        crop_coords: torch.Tensor,
        hidden_dtype: torch.dtype,
    ) -> torch.Tensor:
        timesteps_proj = self.time_proj(timestep)

        crop_coords_proj = self.condition_proj(crop_coords.flatten()).reshape(
            crop_coords.size(0), -1
        )
        target_size_proj = self.condition_proj(target_size.flatten()).reshape(
            target_size.size(0), -1
        )

        # (B, 2 * condition_dim)
        condition_proj = torch.cat([crop_coords_proj, target_size_proj], dim=1)

        timesteps_emb = self.timestep_embedder(
            timesteps_proj.to(dtype=hidden_dtype)
        )  # (B, embedding_dim)
        condition_emb = self.condition_embedder(
            condition_proj.to(dtype=hidden_dtype)
        )  # (B, embedding_dim)

        conditioning = timesteps_emb + condition_emb
        return conditioning


class GlmImageImageProjector(nn.Module):
    def __init__(
        self,
        in_channels: int = 16,
        hidden_size: int = 2560,
        patch_size: int = 2,
    ):
        super().__init__()
        self.patch_size = patch_size

        self.proj = nn.Linear(in_channels * patch_size**2, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, channel, height, width = hidden_states.shape
        post_patch_height = height // self.patch_size
        post_patch_width = width // self.patch_size

        hidden_states = hidden_states.reshape(
            batch_size,
            channel,
            post_patch_height,
            self.patch_size,
            post_patch_width,
            self.patch_size,
        )
        hidden_states = (
            hidden_states.permute(0, 2, 4, 1, 3, 5).flatten(3, 5).flatten(1, 2)
        )
        hidden_states = self.proj(hidden_states)

        return hidden_states


class GlmImageAdaLayerNormZero(nn.Module):
    def __init__(self, embedding_dim: int, dim: int) -> None:
        super().__init__()

        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-5)
        self.norm_context = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-5)
        self.linear = ReplicatedLinear(embedding_dim, 12 * dim, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dtype = hidden_states.dtype

        emb, _ = self.linear(temb)
        (
            shift_msa,
            c_shift_msa,
            scale_msa,
            c_scale_msa,
            gate_msa,
            c_gate_msa,
            shift_mlp,
            c_shift_mlp,
            scale_mlp,
            c_scale_mlp,
            gate_mlp,
            c_gate_mlp,
        ) = emb.chunk(12, dim=1)

        hidden_states = _glm_ln_modulate(
            self.norm, hidden_states, scale_msa, shift_msa, dtype
        )
        encoder_hidden_states = _glm_ln_modulate(
            self.norm_context, encoder_hidden_states, c_scale_msa, c_shift_msa, dtype
        )

        return (
            hidden_states,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            encoder_hidden_states,
            c_gate_msa,
            c_shift_mlp,
            c_scale_mlp,
            c_gate_mlp,
        )


class GlmImageGELU(nn.Module):
    def __init__(
        self,
        dim: int,
        inner_dim: int,
        bias: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.proj = ColumnParallelLinear(
            dim,
            inner_dim,
            bias=bias,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.proj" if prefix else "proj",
        )
        # lossless/high fusion site: up-proj GEMM + tanh-GELU in cublasLt
        # epilogue. Off by default; mounted per batch by the denoising stage.
        FUSED_LINEAR_GELU.mark(self, "proj")
        GLM_IMAGE_SM90_FUSIONS.mark(self)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if GLM_IMAGE_SM90_FUSIONS.is_enabled(
            self
        ) and can_use_glm_sm90_quack_linear_gelu(self.proj, hidden_states):
            w_proj, b_proj = unwrap_glm_sm90_linear_params(self.proj)
            return glm_sm90_quack_linear_gelu(hidden_states, w_proj, b_proj)
        if FUSED_LINEAR_GELU.is_enabled(self) and can_use_linear_gelu(
            self.proj, hidden_states
        ):
            return fused_linear_gelu_tanh(
                hidden_states, self.proj.weight, self.proj.bias
            )
        hidden_states, _ = self.proj(hidden_states)
        return F.gelu(hidden_states, approximate="tanh")


class GlmImageFeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_out: Optional[int] = None,
        mult: int = 4,
        inner_dim: Optional[int] = None,
        bias: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if inner_dim is None:
            inner_dim = int(dim * mult)
        dim_out = dim_out if dim_out is not None else dim

        self.net = nn.ModuleList(
            [
                GlmImageGELU(
                    dim,
                    inner_dim,
                    bias=bias,
                    quant_config=quant_config,
                    prefix=f"{prefix}.net.0" if prefix else "net.0",
                ),
                nn.Dropout(0.0),
                RowParallelLinear(
                    inner_dim,
                    dim_out,
                    bias=bias,
                    input_is_parallel=True,
                    quant_config=quant_config,
                    prefix=f"{prefix}.net.2" if prefix else "net.2",
                ),
            ]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.net[0](hidden_states)
        hidden_states = self.net[1](hidden_states)
        hidden_states, _ = self.net[2](hidden_states)
        return hidden_states


class GlmImageAttention(torch.nn.Module):
    def __init__(
        self,
        query_dim,
        heads,
        dim_head,
        out_dim,
        bias,
        qk_norm,
        elementwise_affine,
        eps,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()

        self.heads = out_dim // dim_head if out_dim is not None else heads
        self.dim_head = dim_head
        self.inner_dim = out_dim if out_dim is not None else dim_head * heads
        self.inner_kv_dim = self.inner_dim
        self.out_dim = out_dim if out_dim is not None else query_dim

        tp_size = get_tp_world_size()
        assert self.heads % tp_size == 0, (
            f"heads ({self.heads}) must be divisible by tp_size ({tp_size})"
        )
        self.num_local_heads = self.heads // tp_size
        self.num_local_kv_heads = self.num_local_heads

        self.to_q = ColumnParallelLinear(
            query_dim,
            self.inner_dim,
            bias=bias,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.to_q" if prefix else "to_q",
        )
        self.to_k = ColumnParallelLinear(
            query_dim,
            self.inner_kv_dim,
            bias=bias,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.to_k" if prefix else "to_k",
        )
        self.to_v = ColumnParallelLinear(
            query_dim,
            self.inner_kv_dim,
            bias=bias,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.to_v" if prefix else "to_v",
        )

        # (dropout omitted)
        self.to_out = nn.ModuleList(
            [
                RowParallelLinear(
                    self.inner_dim,
                    self.out_dim,
                    bias=True,
                    input_is_parallel=True,
                    quant_config=quant_config,
                    prefix=f"{prefix}.to_out.0" if prefix else "to_out.0",
                )
            ]
        )

        if qk_norm is None:
            self.norm_q = None
            self.norm_k = None
        elif qk_norm == "layer_norm":
            self.norm_q = nn.LayerNorm(
                dim_head, eps=eps, elementwise_affine=elementwise_affine
            )
            self.norm_k = nn.LayerNorm(
                dim_head, eps=eps, elementwise_affine=elementwise_affine
            )
        else:
            raise ValueError(
                f"unknown qk_norm: {qk_norm}. Should be one of None, 'layer_norm', 'fp32_layer_norm', 'layer_norm_across_heads', 'rms_norm', 'rms_norm_across_heads', 'l2'."
            )
        self.rotary_emb = RotaryEmbedding(
            head_size=dim_head,
            rotary_dim=dim_head,
            use_precomputed_cache=False,
            is_neox_style=True,
        )

        self.attn = USPAttention(
            num_heads=self.num_local_heads,
            global_num_heads=self.heads,
            head_size=dim_head,
            num_kv_heads=self.num_local_kv_heads,
            dropout_rate=0,
            softmax_scale=None,
            causal=False,
            supported_attention_backends=supported_attention_backends,
            capture_dense_attention=current_arch().is_sm(9, 0),
        )
        self._qkv_packed = False
        GLM_IMAGE_SM90_FUSIONS.mark(self)

    def fuse_projection_weights(self) -> None:
        """Pack to_q/to_k/to_v into consecutive rows of one buffer (zero extra VRAM)."""
        layers = (self.to_q, self.to_k, self.to_v)
        if not all(
            type(layer) is ColumnParallelLinear
            and isinstance(
                getattr(layer, "quant_method", None), UnquantizedLinearMethod
            )
            and layer.weight.is_cuda
            and layer.weight.dtype == torch.bfloat16
            for layer in layers
        ):
            return
        pack_rows_into_one_buffer([layer.weight for layer in layers])
        if all(layer.bias is not None for layer in layers):
            pack_rows_into_one_buffer([layer.bias for layer in layers])
        self._qkv_packed = True

    def _packed_qkv_params(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        layers = (self.to_q, self.to_k, self.to_v)
        if (
            not self._qkv_packed
            or torch.compiler.is_compiling()
            or not all(type(layer) is ColumnParallelLinear for layer in layers)
            or any(layer._forward_hooks or layer._forward_pre_hooks for layer in layers)
            or layers[0].weight.device != device
        ):
            return None
        weight = rows_of_one_buffer([layer.weight for layer in layers])
        if weight is None:
            return None
        if layers[0].bias is None:
            if not all(layer.bias is None for layer in layers):
                return None
            return weight, None
        if any(layer.bias is None for layer in layers):
            return None
        bias = rows_of_one_buffer([layer.bias for layer in layers])
        if bias is None:
            return None
        return weight, bias

    def forward_joint(
        self,
        joint_hidden_states: torch.Tensor,
        text_seq_length: int,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        skip_txt_out: bool = False,
    ) -> torch.Tensor:
        """Unified [txt|img] SM90 fast path: packed QuACK QKV + fused QK-LN/RoPE."""
        packed = self._packed_qkv_params(joint_hidden_states.device)
        if (
            packed is not None
            and image_rotary_emb is not None
            and self.norm_q is not None
            and self.norm_k is not None
            and is_plain_layer_norm(self.norm_q, 128)
            and is_plain_layer_norm(self.norm_k, 128)
            and self.norm_q.eps == self.norm_k.eps
            and self.num_local_heads == self.num_local_kv_heads
            and joint_hidden_states.dtype == torch.bfloat16
        ):
            w_qkv, b_qkv = packed
            if can_use_glm_sm90_quack_packed_qkv(joint_hidden_states, w_qkv, b_qkv):
                qkv = glm_sm90_quack_packed_qkv(joint_hidden_states, w_qkv, b_qkv)
            else:
                qkv = F.linear(joint_hidden_states, w_qkv, b_qkv)
            cos, sin = image_rotary_emb
            query, key, value = glm_sm90_packed_qkv_qknorm_rope(
                qkv,
                cos.contiguous(),
                sin.contiguous(),
                self.num_local_heads,
                text_seq_length,
                self.norm_q.eps,
            )
        else:
            query, _ = self.to_q(joint_hidden_states)
            key, _ = self.to_k(joint_hidden_states)
            value, _ = self.to_v(joint_hidden_states)
            query = query.unflatten(2, (self.num_local_heads, -1))
            key = key.unflatten(2, (self.num_local_kv_heads, -1))
            value = value.unflatten(2, (self.num_local_kv_heads, -1))
            if (
                image_rotary_emb is not None
                and self.norm_q is not None
                and self.norm_k is not None
                and is_plain_layer_norm(self.norm_q, 128)
                and is_plain_layer_norm(self.norm_k, 128)
                and self.norm_q.eps == self.norm_k.eps
                and query.dtype == torch.bfloat16
            ):
                cos, sin = image_rotary_emb
                query, key = glm_sm90_qknorm_rope_inplace(
                    query,
                    key,
                    cos.contiguous(),
                    sin.contiguous(),
                    text_seq_length,
                    self.norm_q.eps,
                )
            else:
                if self.norm_q is not None and self.norm_k is not None:
                    query, key = _glm_qk_layernorm(
                        self.norm_q, self.norm_k, query, key, query.dtype
                    )
                if image_rotary_emb is not None:
                    cos, sin = image_rotary_emb
                    q_img = query[:, text_seq_length:, :, :]
                    k_img = key[:, text_seq_length:, :, :]
                    q_rot, k_rot = self.rotary_emb(
                        query=q_img, key=k_img, cos=cos, sin=sin
                    )
                    if q_rot.data_ptr() != q_img.data_ptr():
                        q_img.copy_(q_rot)
                    if k_rot.data_ptr() != k_img.data_ptr():
                        k_img.copy_(k_rot)

        attn_out = self.attn(query, key, value, num_replicated_prefix=text_seq_length)
        attn_out = attn_out.flatten(2, 3).to(query.dtype)
        if skip_txt_out:
            attn_out = attn_out[:, text_seq_length:]
        attn_out, _ = self.to_out[0](attn_out)
        return attn_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        kv_cache: Optional[GlmImageLayerKVCache] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dtype = encoder_hidden_states.dtype

        batch_size, text_seq_length, embed_dim = encoder_hidden_states.shape
        batch_size, image_seq_length, embed_dim = hidden_states.shape
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

        # 1. QKV projections
        query, _ = self.to_q(hidden_states)
        key, _ = self.to_k(hidden_states)
        value, _ = self.to_v(hidden_states)

        query = query.unflatten(2, (self.num_local_heads, -1))
        key = key.unflatten(2, (self.num_local_kv_heads, -1))
        value = value.unflatten(2, (self.num_local_kv_heads, -1))

        # 2. QK normalization
        if self.norm_q is not None and self.norm_k is not None:
            query, key = _glm_qk_layernorm(self.norm_q, self.norm_k, query, key, dtype)
        else:
            if self.norm_q is not None:
                query = self.norm_q(query).to(dtype=dtype)
            if self.norm_k is not None:
                key = self.norm_k(key).to(dtype=dtype)

        # 3. Rotational positional embeddings applied to latent stream
        if image_rotary_emb is not None:
            cos, sin = image_rotary_emb
            q_img = query[:, text_seq_length:, :, :]
            k_img = key[:, text_seq_length:, :, :]

            q_rot, k_rot = self.rotary_emb(
                query=q_img,
                key=k_img,
                cos=cos,
                sin=sin,
            )
            # The CUDA RoPE rotates contiguous views in place and returns them;
            # torch >= 2.14 rejects copying a tensor onto its own memory.
            if q_rot.data_ptr() != q_img.data_ptr():
                q_img.copy_(q_rot)
            if k_rot.data_ptr() != k_img.data_ptr():
                k_img.copy_(k_rot)

        if kv_cache is not None:
            if kv_cache.mode == "write":
                kv_cache.store(key, value)
            elif kv_cache.mode == "read":
                k_cache, v_cache = kv_cache.get()
                key = torch.cat([k_cache, key], dim=1) if k_cache is not None else key
                value = (
                    torch.cat([v_cache, value], dim=1) if v_cache is not None else value
                )
            elif kv_cache.mode == "skip":
                pass

        # 4. Attention
        if attention_mask is not None:
            text_attn_mask = attention_mask
            assert text_attn_mask.dim() == 2, (
                "the shape of text_attn_mask should be (batch_size, text_seq_length)"
            )
        hidden_states = self.attn(
            query, key, value, num_replicated_prefix=text_seq_length
        )
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        # 5. Output projection
        hidden_states, _ = self.to_out[0](hidden_states)
        # hidden_states = self.to_out[1](hidden_states)         # (dropout omitted)

        encoder_hidden_states, hidden_states = hidden_states.split(
            [text_seq_length, hidden_states.size(1) - text_seq_length], dim=1
        )
        return hidden_states, encoder_hidden_states


class GlmImageTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int = 2560,
        num_attention_heads: int = 64,
        attention_head_dim: int = 40,
        time_embed_dim: int = 512,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()

        # 1. Attention
        self.norm1 = GlmImageAdaLayerNormZero(time_embed_dim, dim)

        self.attn1 = GlmImageAttention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            out_dim=dim,
            bias=True,
            qk_norm="layer_norm",
            elementwise_affine=False,
            eps=1e-5,
            supported_attention_backends=supported_attention_backends,
            prefix=f"{prefix}.attn1",
            quant_config=quant_config,
        )

        # 2. Feedforward
        self.norm2 = ScaleResidualLayerNormScaleShift(
            dim, eps=1e-5, elementwise_affine=False
        )
        self.norm2_context = ScaleResidualLayerNormScaleShift(
            dim, eps=1e-5, elementwise_affine=False
        )
        self.ff = GlmImageFeedForward(
            dim=dim,
            dim_out=dim,
            quant_config=quant_config,
            prefix=f"{prefix}.ff" if prefix else "ff",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[
            Union[
                Tuple[torch.Tensor, torch.Tensor],
                List[Tuple[torch.Tensor, torch.Tensor]],
            ]
        ] = None,
        attention_mask: Optional[Dict[str, torch.Tensor]] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        kv_cache: Optional[GlmImageLayerKVCache] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. Timestep conditioning
        (
            norm_hidden_states,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            norm_encoder_hidden_states,
            c_gate_msa,
            c_shift_mlp,
            c_scale_mlp,
            c_gate_mlp,
        ) = self.norm1(hidden_states, encoder_hidden_states, temb)

        # 2. Attention
        if attention_kwargs is None:
            attention_kwargs = {}

        attn_hidden_states, attn_encoder_hidden_states = self.attn1(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=norm_encoder_hidden_states,
            image_rotary_emb=image_rotary_emb,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
            **attention_kwargs,
        )

        # 3. Feedforward (fused residual + norm + scale/shift)
        norm_hidden_states, hidden_states = self.norm2(
            hidden_states,
            attn_hidden_states,
            gate_msa.unsqueeze(1),
            shift_mlp.unsqueeze(1),
            scale_mlp.unsqueeze(1),
        )
        norm_encoder_hidden_states, encoder_hidden_states = self.norm2_context(
            encoder_hidden_states,
            attn_encoder_hidden_states,
            c_gate_msa.unsqueeze(1),
            c_shift_mlp.unsqueeze(1),
            c_scale_mlp.unsqueeze(1),
        )

        ff_output = self.ff(norm_hidden_states)
        ff_output_context = self.ff(norm_encoder_hidden_states)
        hidden_states = residual_gate_add(
            hidden_states, ff_output, gate_mlp.unsqueeze(1)
        )
        encoder_hidden_states = residual_gate_add(
            encoder_hidden_states, ff_output_context, c_gate_mlp.unsqueeze(1)
        )

        return hidden_states, encoder_hidden_states


class GlmImageRotaryPosEmbed(nn.Module):
    def __init__(self, dim: int, patch_size: int, theta: float = 10000.0) -> None:
        super().__init__()

        self.dim = dim
        self.patch_size = patch_size
        self.theta = theta

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_channels, height, width = hidden_states.shape
        height, width = height // self.patch_size, width // self.patch_size
        device = hidden_states.device

        dim_h, dim_w = self.dim // 2, self.dim // 2
        h_inv_freq = 1.0 / (
            self.theta
            ** (
                torch.arange(0, dim_h, 2, dtype=torch.float32, device=device)[
                    : (dim_h // 2)
                ].float()
                / dim_h
            )
        )
        w_inv_freq = 1.0 / (
            self.theta
            ** (
                torch.arange(0, dim_w, 2, dtype=torch.float32, device=device)[
                    : (dim_w // 2)
                ].float()
                / dim_w
            )
        )
        h_seq = torch.arange(height, device=device)
        w_seq = torch.arange(width, device=device)
        freqs_h = torch.outer(h_seq, h_inv_freq)
        freqs_w = torch.outer(w_seq, w_inv_freq)

        # Create position matrices for height and width
        # [height, 1, dim//4] and [1, width, dim//4]
        freqs_h = freqs_h.unsqueeze(1)
        freqs_w = freqs_w.unsqueeze(0)
        # Broadcast freqs_h and freqs_w to [height, width, dim//4]
        freqs_h = freqs_h.expand(height, width, -1)
        freqs_w = freqs_w.expand(height, width, -1)

        # Concatenate along last dimension to get [height, width, dim//2]
        freqs = torch.cat([freqs_h, freqs_w], dim=-1)
        freqs = freqs.reshape(height * width, -1)  # [height * width, dim//2]
        return (freqs.cos(), freqs.sin())


class GlmImageAdaLayerNormContinuous(nn.Module):
    """
    GlmImage-only final AdaLN: LN(x) -> Linear(cond) -> chunk -> affine. Matches Megatron: **no activation** before the
    Linear on conditioning embedding.
    """

    def __init__(
        self,
        embedding_dim: int,
        conditioning_embedding_dim: int,
        elementwise_affine: bool = True,
        eps: float = 1e-5,
        bias: bool = True,
        norm_type: str = "layer_norm",
    ):
        super().__init__()
        self.linear = nn.Linear(
            conditioning_embedding_dim, embedding_dim * 2, bias=bias
        )
        if norm_type == "layer_norm":
            self.norm = nn.LayerNorm(embedding_dim, eps, elementwise_affine, bias)
            # For now, don’t replace this with sglang’s LayerNorm
            # because the model doesn’t have this parameter and it will break model loading
        elif norm_type == "rms_norm":
            self.norm = nn.RMSNorm(embedding_dim, eps, elementwise_affine)
        else:
            raise ValueError(f"unknown norm_type {norm_type}")

    def forward(
        self, x: torch.Tensor, conditioning_embedding: torch.Tensor
    ) -> torch.Tensor:
        # *** NO SiLU here ***
        emb = self.linear(conditioning_embedding.to(x.dtype))
        scale, shift = torch.chunk(emb, 2, dim=1)
        if is_plain_layer_norm(self.norm, x.shape[-1]):
            return _glm_ln_modulate(self.norm, x, scale, shift, x.dtype)
        x = self.norm(x) * (1 + scale)[:, None, :] + shift[:, None, :]
        return x


class GlmImageTransformer2DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    r"""
    Args:
        patch_size (`int`, defaults to `2`):
            The size of the patches to use in the patch embedding layer.
        in_channels (`int`, defaults to `16`):
            The number of channels in the input.
        num_layers (`int`, defaults to `30`):
            The number of layers of Transformer blocks to use.
        attention_head_dim (`int`, defaults to `40`):
            The number of channels in each head.
        num_attention_heads (`int`, defaults to `64`):
            The number of heads to use for multi-head attention.
        out_channels (`int`, defaults to `16`):
            The number of channels in the output.
        text_embed_dim (`int`, defaults to `1472`):
            Input dimension of text embeddings from the text encoder.
        time_embed_dim (`int`, defaults to `512`):
            Output dimension of timestep embeddings.
        condition_dim (`int`, defaults to `256`):
            The embedding dimension of the input SDXL-style resolution conditions (original_size, target_size,
            crop_coords).
        pos_embed_max_size (`int`, defaults to `128`):
            The maximum resolution of the positional embeddings, from which slices of shape `H x W` are taken and added
            to input patched latents, where `H` and `W` are the latent height and width respectively. A value of 128
            means that the maximum supported height and width for image generation is `128 * vae_scale_factor *
            patch_size => 128 * 8 * 2 => 2048`.
        sample_size (`int`, defaults to `128`):
            The base resolution of input latents. If height/width is not provided during generation, this value is used
            to determine the resolution as `sample_size * vae_scale_factor => 128 * 8 => 1024`
    """

    def __init__(
        self,
        config: GlmImageDitConfig,
        hf_config: dict[str, Any],
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__(config=config, hf_config=hf_config)

        arch_config = self.config

        self.in_channels = arch_config.in_channels
        self.out_channels = arch_config.out_channels
        self.patch_size = arch_config.patch_size
        self.num_layers = arch_config.num_layers
        self.attention_head_dim = arch_config.attention_head_dim
        self.num_attention_heads = arch_config.num_attention_heads
        self.text_embed_dim = arch_config.text_embed_dim
        self.time_embed_dim = arch_config.time_embed_dim

        # GlmImage uses 2 additional SDXL-like conditions - target_size, crop_coords
        # Each of these are sincos embeddings of shape 2 * condition_dim
        pooled_projection_dim = 2 * 2 * arch_config.condition_dim
        inner_dim = arch_config.num_attention_heads * arch_config.attention_head_dim

        # 1. RoPE
        self.rotary_emb = GlmImageRotaryPosEmbed(
            arch_config.attention_head_dim, arch_config.patch_size, theta=10000.0
        )

        # 2. Patch & Text-timestep embedding
        self.image_projector = GlmImageImageProjector(
            arch_config.in_channels, inner_dim, arch_config.patch_size
        )
        self.glyph_projector = FeedForward(
            arch_config.text_embed_dim,
            inner_dim,
            inner_dim=inner_dim,
            activation_fn="gelu",
        )
        self.prior_token_embedding = nn.Embedding(
            arch_config.prior_vq_quantizer_codebook_size, inner_dim
        )
        self.prior_projector = FeedForward(
            inner_dim, inner_dim, inner_dim=inner_dim, activation_fn="linear-silu"
        )

        self.time_condition_embed = GlmImageCombinedTimestepSizeEmbeddings(
            embedding_dim=arch_config.time_embed_dim,
            condition_dim=arch_config.condition_dim,
            pooled_projection_dim=pooled_projection_dim,
            timesteps_dim=arch_config.time_embed_dim,
        )

        # 3. Transformer blocks
        self.transformer_blocks = nn.ModuleList(
            [
                GlmImageTransformerBlock(
                    inner_dim,
                    arch_config.num_attention_heads,
                    arch_config.attention_head_dim,
                    arch_config.time_embed_dim,
                    supported_attention_backends=self._supported_attention_backends,
                    prefix=f"transformer_blocks.{i}",
                    quant_config=quant_config,
                )
                for i in range(arch_config.num_layers)
            ]
        )

        # 4. Output projection
        self.norm_out = GlmImageAdaLayerNormContinuous(
            inner_dim, arch_config.time_embed_dim, elementwise_affine=False
        )
        self.proj_out = nn.Linear(
            inner_dim,
            arch_config.patch_size * arch_config.patch_size * arch_config.out_channels,
            bias=True,
        )
        self._adaln_pack_groups: tuple[tuple[int, int], ...] = ()
        GLM_IMAGE_SM90_FUSIONS.mark(self)

    @torch.no_grad()
    def post_load_weights(self) -> None:
        super().post_load_weights()
        if not current_arch().is_sm(9, 0):
            return
        for block in self.transformer_blocks:
            block.attn1.fuse_projection_weights()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        adaln_linears = [block.norm1.linear for block in self.transformer_blocks]
        if adaln_linears and all(
            type(layer) is ReplicatedLinear
            and isinstance(
                getattr(layer, "quant_method", None), UnquantizedLinearMethod
            )
            and layer.weight.is_cuda
            and layer.weight.dtype == torch.bfloat16
            for layer in adaln_linears
        ):
            # Pack adaLN in 5-block chunks (~240 MiB transient instead of 1.44 GiB
            # monolithic spike) so peak startup VRAM stays flat while eliminating
            # 83% of per-step adaLN GEMV launches.
            groups: list[tuple[int, int]] = []
            chunk = 5
            for start in range(0, len(adaln_linears), chunk):
                end = min(start + chunk, len(adaln_linears))
                sub = adaln_linears[start:end]
                pack_rows_into_one_buffer([layer.weight for layer in sub])
                if all(layer.bias is not None for layer in sub):
                    pack_rows_into_one_buffer([layer.bias for layer in sub])
                groups.append((start, end))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self._adaln_pack_groups = tuple(groups)

    def _packed_adaln_groups(
        self, device: torch.device
    ) -> list[tuple[int, int, torch.Tensor, torch.Tensor | None]] | None:
        if not self._adaln_pack_groups or torch.compiler.is_compiling():
            return None
        layers = [block.norm1.linear for block in self.transformer_blocks]
        if (
            not layers
            or any(layer._forward_hooks or layer._forward_pre_hooks for layer in layers)
            or layers[0].weight.device != device
        ):
            return None
        out: list[tuple[int, int, torch.Tensor, torch.Tensor | None]] = []
        for start, end in self._adaln_pack_groups:
            sub = layers[start:end]
            weight = rows_of_one_buffer([layer.weight for layer in sub])
            if weight is None:
                return None
            if sub[0].bias is None:
                if not all(layer.bias is None for layer in sub):
                    return None
                bias = None
            else:
                if any(layer.bias is None for layer in sub):
                    return None
                bias = rows_of_one_buffer([layer.bias for layer in sub])
                if bias is None:
                    return None
            out.append((start, end, weight, bias))
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        prior_token_id: torch.Tensor,
        prior_token_drop: torch.Tensor,
        timestep: torch.LongTensor,
        target_size: torch.Tensor,
        crop_coords: torch.Tensor,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        kv_caches: Optional[GlmImageKVCache] = None,
        kv_caches_mode: Optional[str] = None,
        freqs_cis: Optional[
            Union[
                Tuple[torch.Tensor, torch.Tensor],
                List[Tuple[torch.Tensor, torch.Tensor]],
            ]
        ] = None,
        ###
        guidance: torch.Tensor = None,
    ) -> Tuple[torch.Tensor]:
        if kv_caches is not None:
            kv_caches.set_mode(kv_caches_mode)

        batch_size, num_channels, height, width = hidden_states.shape

        if isinstance(encoder_hidden_states, list):
            encoder_hidden_states = encoder_hidden_states[0]

        if current_platform.is_npu() and batch_size > 1 and kv_caches is None:

            def slice_batch(value, index):
                if (
                    isinstance(value, torch.Tensor)
                    and value.dim() > 0
                    and value.shape[0] == batch_size
                ):
                    return value[index : index + 1]
                return value

            outputs = []
            for index in range(batch_size):
                sample_encoder_hidden_states = encoder_hidden_states[index : index + 1]
                sample_attention_mask = slice_batch(attention_mask, index)
                if isinstance(sample_attention_mask, torch.Tensor):
                    valid_text_length = int(sample_attention_mask.sum().item())
                    sample_encoder_hidden_states = sample_encoder_hidden_states[
                        :, :valid_text_length
                    ]
                    sample_attention_mask = None

                outputs.append(
                    self.forward(
                        hidden_states=hidden_states[index : index + 1],
                        encoder_hidden_states=sample_encoder_hidden_states,
                        prior_token_id=prior_token_id[index : index + 1],
                        prior_token_drop=prior_token_drop[index : index + 1],
                        timestep=slice_batch(timestep, index),
                        target_size=slice_batch(target_size, index),
                        crop_coords=slice_batch(crop_coords, index),
                        attention_kwargs=attention_kwargs,
                        attention_mask=sample_attention_mask,
                        freqs_cis=freqs_cis,
                        guidance=slice_batch(guidance, index),
                    )
                )
            return torch.cat(outputs, dim=0)

        timestep = timestep - 1.0

        # 1. RoPE
        image_rotary_emb = freqs_cis
        if image_rotary_emb is None:
            image_rotary_emb = self.rotary_emb(hidden_states)
        # 2. Patch & Timestep embeddings
        p = self.config.patch_size
        post_patch_height = height // p
        post_patch_width = width // p

        hidden_states = self.image_projector(hidden_states)
        encoder_hidden_states = self.glyph_projector(encoder_hidden_states)

        prior_embedding = self.prior_token_embedding(prior_token_id)
        if is_in_breakable_cuda_graph():
            prior_embedding = prior_embedding.masked_fill(
                prior_token_drop.unsqueeze(-1), 0
            )
        else:
            # select, not a boolean-mask write: its nonzero syncs the host
            prior_embedding = torch.where(
                prior_token_drop.unsqueeze(-1), prior_embedding * 0.0, prior_embedding
            )

        prior_hidden_states = self.prior_projector(prior_embedding)
        # SP: when latents are H-sharded, hidden_states has fewer patches than prior_hidden_states.
        # Shard prior_hidden_states along seq dim to match (prior is row-major, same as latent patches).
        if (
            get_sp_world_size() > 1
            and prior_hidden_states.shape[1] != hidden_states.shape[1]
        ):
            rank = get_sp_parallel_rank()
            sp_world_size = get_sp_world_size()
            chunk = prior_hidden_states.shape[1] // sp_world_size
            prior_hidden_states = prior_hidden_states[
                :, rank * chunk : (rank + 1) * chunk, :
            ]
        hidden_states = hidden_states + prior_hidden_states

        temb = self.time_condition_embed(
            timestep, target_size, crop_coords, hidden_states.dtype
        )
        temb = F.silu(temb)

        # 3. Transformer blocks
        use_sm90_joint = (
            GLM_IMAGE_SM90_FUSIONS.is_enabled(self)
            and kv_caches is None
            and attention_mask is None
            and not attention_kwargs
            and not self.training
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[-1] == 4096
            and len(self.transformer_blocks) > 0
            and not any(
                b._forward_hooks
                or b._forward_pre_hooks
                or b.norm1._forward_hooks
                or b.attn1._forward_hooks
                or b.norm2._forward_hooks
                or b.norm2_context._forward_hooks
                or b.ff._forward_hooks
                for b in self.transformer_blocks
            )
        )
        if use_sm90_joint:
            num_blocks = len(self.transformer_blocks)
            dim = hidden_states.shape[-1]
            text_seq_length = encoder_hidden_states.shape[1]
            packed_groups = self._packed_adaln_groups(temb.device)
            if packed_groups is not None:
                group_embs = [
                    F.linear(temb, gw, gb).view(temb.shape[0], end - start, 12, dim)
                    for start, end, gw, gb in packed_groups
                ]
                all_embs = (
                    group_embs[0]
                    if len(group_embs) == 1
                    else torch.cat(group_embs, dim=1)
                )
            else:
                all_embs = None

            x_joint = torch.cat([encoder_hidden_states, hidden_states], dim=1)
            split_ff = (
                hidden_states.shape[0] == 1
                and hidden_states.shape[1] >= 2048
                and hidden_states.shape[1] % 256 == 0
                and text_seq_length < 128
            )
            pending_ff = None
            pending_ff_txt = None
            prev_gate_mlp = None
            prev_c_gate_mlp = None
            for idx, block in enumerate(self.transformer_blocks):
                if all_embs is not None:
                    emb = all_embs[:, idx]
                    shift_msa = emb[:, 0]
                    c_shift_msa = emb[:, 1]
                    scale_msa = emb[:, 2]
                    c_scale_msa = emb[:, 3]
                    gate_msa = emb[:, 4]
                    c_gate_msa = emb[:, 5]
                    shift_mlp = emb[:, 6]
                    c_shift_mlp = emb[:, 7]
                    scale_mlp = emb[:, 8]
                    c_scale_mlp = emb[:, 9]
                    gate_mlp = emb[:, 10]
                    c_gate_mlp = emb[:, 11]
                else:
                    emb, _ = block.norm1.linear(temb)
                    (
                        shift_msa,
                        c_shift_msa,
                        scale_msa,
                        c_scale_msa,
                        gate_msa,
                        c_gate_msa,
                        shift_mlp,
                        c_shift_mlp,
                        scale_mlp,
                        c_scale_mlp,
                        gate_mlp,
                        c_gate_mlp,
                    ) = emb.chunk(12, dim=1)

                eps1 = block.norm1.norm.eps
                if pending_ff is None:
                    norm_attn_in = glm_sm90_dual_stream_ln_modulate(
                        x_joint,
                        scale_msa,
                        shift_msa,
                        c_scale_msa,
                        c_shift_msa,
                        text_seq_length,
                        eps1,
                    )
                elif pending_ff_txt is not None:
                    norm_attn_in, x_joint = glm_sm90_dual_stream_resnorm_modulate_split(
                        pending_ff,
                        pending_ff_txt,
                        x_joint,
                        prev_gate_mlp,
                        scale_msa,
                        shift_msa,
                        prev_c_gate_mlp,
                        c_scale_msa,
                        c_shift_msa,
                        text_seq_length,
                        eps1,
                    )
                else:
                    norm_attn_in, x_joint = glm_sm90_dual_stream_resnorm_modulate(
                        pending_ff,
                        x_joint,
                        prev_gate_mlp,
                        scale_msa,
                        shift_msa,
                        prev_c_gate_mlp,
                        c_scale_msa,
                        c_shift_msa,
                        text_seq_length,
                        eps1,
                    )

                is_last = idx == num_blocks - 1
                attn_out = block.attn1.forward_joint(
                    norm_attn_in,
                    text_seq_length=text_seq_length,
                    image_rotary_emb=image_rotary_emb,
                    skip_txt_out=is_last,
                )

                if is_last:
                    x_img = x_joint[:, text_seq_length:].contiguous()
                    norm_img, x_img = block.norm2(
                        x_img,
                        attn_out,
                        gate_msa.unsqueeze(1),
                        shift_mlp.unsqueeze(1),
                        scale_mlp.unsqueeze(1),
                    )
                    ff_img = block.ff(norm_img)
                    hidden_states = residual_gate_add(
                        x_img, ff_img, gate_mlp.unsqueeze(1)
                    )
                else:
                    norm_ff_in, x_joint = glm_sm90_dual_stream_resnorm_modulate(
                        attn_out,
                        x_joint,
                        gate_msa,
                        scale_mlp,
                        shift_mlp,
                        c_gate_msa,
                        c_scale_mlp,
                        c_shift_mlp,
                        text_seq_length,
                        block.norm2.eps,
                    )
                    if split_ff:
                        pending_ff = block.ff(norm_ff_in[:, text_seq_length:])
                        pending_ff_txt = block.ff(norm_ff_in[:, :text_seq_length])
                    else:
                        pending_ff = block.ff(norm_ff_in)
                        pending_ff_txt = None
                    prev_gate_mlp = gate_mlp
                    prev_c_gate_mlp = c_gate_mlp
        else:
            for idx, block in enumerate(self.transformer_blocks):
                hidden_states, encoder_hidden_states = block(
                    hidden_states,
                    encoder_hidden_states,
                    temb,
                    image_rotary_emb,
                    attention_mask,
                    attention_kwargs,
                    kv_cache=kv_caches[idx] if kv_caches is not None else None,
                )

        # 4. Output norm & projection
        hidden_states = self.norm_out(hidden_states, temb)
        hidden_states = self.proj_out(hidden_states)

        # 5. Unpatchify
        hidden_states = hidden_states.reshape(
            batch_size, post_patch_height, post_patch_width, -1, p, p
        )
        output = hidden_states.permute(0, 3, 1, 4, 2, 5).flatten(4, 5).flatten(2, 3)

        return output.float()
        # float()
        # reference: https://github.com/zRzRzRzRzRzRzR/diffusers/blob/6cfc83b4abc5b083fef56a18ec4700f48ba3aaba/src/diffusers/pipelines/glm_image/pipeline_glm_image.py#L737


EntryClass = GlmImageTransformer2DModel
