# Copyright 2026 SGLang Team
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
# ==============================================================================
"""Inference-only Molmo2 multimodal model for SGLang.

Preserves exact HuggingFace Molmo2 numerical semantics:
1. SigLIP2 ViT + 2D attention pooling with float32 SDPA attention (matching
   config ``float32_attention=True``).
2. Additive patch embedding injection (``wte(im_patch) + vision_features``)
   while keeping structural image tokens (``<low_res_im_start>``, ``<im_start>``,
   ``<im_end>``, ``<im_col>``) at their exact ``wte`` embeddings.
3. Bidirectional attention across image tokens during prefill via Triton
   ``custom_mask`` (compatible with RadixAttention prefix caching and CUDA
   graph decode).
4. SwiGLU ``ff_proj`` ``[up, gate]`` -> ``[gate, up]`` weight swap for fused
   ``SiluAndMul``.
5. Split ``wte.embedding`` + ``wte.new_embedding`` into ``VocabParallelEmbedding``
   of size ``vocab_size + additional_vocab_size`` while keeping ``lm_head`` at
   ``vocab_size``.
"""

from __future__ import annotations

import logging
import math
from array import array
from copy import deepcopy
from functools import partial
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.configs.molmo2 import (
    Molmo2AdapterConfig,
    Molmo2Config,
    Molmo2TextConfig,
    Molmo2VitConfig,
)
from sglang.srt.distributed.communication_op import tensor_model_parallel_all_gather
from sglang.srt.distributed.utils import split_tensor_along_last_dim
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding.factory import get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import (
    MultiModalityDataPaddingPatternMultimodalTokens,
    general_mm_embed_routine,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.utils import apply_qk_norm
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import get_bool_env_var

logger = logging.getLogger(__name__)


def _get_vit_act(hidden_act: str):
    if hidden_act in ("gelu_pytorch_tanh", "gelu_new"):
        return partial(F.gelu, approximate="tanh")
    if hidden_act == "gelu":
        return F.gelu
    if hidden_act == "silu":
        return F.silu
    raise ValueError(f"Unsupported Molmo2 ViT activation: {hidden_act}")


# ---------------------------------------------------------------------------
# Vision Transformer & Multimodal Adapter
# ---------------------------------------------------------------------------


class Molmo2ViTMLP(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.w1 = ColumnParallelLinear(
            dim,
            hidden_dim,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("w1", prefix),
        )
        self.act = _get_vit_act(hidden_act)
        self.w2 = RowParallelLinear(
            hidden_dim,
            dim,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("w2", prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.w1(x)
        x = self.act(x)
        x, _ = self.w2(x)
        return x


class Molmo2ViTAttention(nn.Module):
    """Multi-head self-attention for Molmo2 SigLIP2 ViT."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        float32_attention: bool = True,
        use_bias: bool = True,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp_size = get_parallel().tp_size
        self.hidden_size = hidden_size
        self.total_num_heads = num_heads
        self.total_num_kv_heads = num_key_value_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        # Allow optional BF16 ViT attention ablation while keeping HF-exact FP32 default.
        self.float32_attention = float32_attention and not get_bool_env_var(
            "SGLANG_MOLMO2_VIT_BF16_ATTN", "false"
        )

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=use_bias,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.wo = RowParallelLinear(
            self.total_num_heads * head_dim,
            hidden_size,
            bias=use_bias,
            quant_config=quant_config,
            prefix=add_prefix("wo", prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv, _ = self.qkv_proj(x)
        xq, xk, xv = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        xq = xq.view(bsz, seq_len, self.num_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        if self.num_heads != self.num_kv_heads:
            num_groups = self.num_heads // self.num_kv_heads
            xk = xk.repeat_interleave(num_groups, dim=2, output_size=self.num_heads)
            xv = xv.repeat_interleave(num_groups, dim=2, output_size=self.num_heads)

        og_dtype = xq.dtype
        if self.float32_attention:
            xq = xq.to(torch.float32)
            xk = xk.to(torch.float32)
            xv = xv.to(torch.float32)

        attn_output = F.scaled_dot_product_attention(
            xq.transpose(1, 2).contiguous(),
            xk.transpose(1, 2).contiguous(),
            xv.transpose(1, 2).contiguous(),
            attn_mask=None,
            is_causal=False,
            dropout_p=0.0,
        ).transpose(1, 2)

        attn_output = attn_output.to(og_dtype).reshape(bsz, seq_len, self.q_size)
        out, _ = self.wo(attn_output)
        return out


class Molmo2VisionBlock(nn.Module):
    def __init__(
        self,
        config: Molmo2VitConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.attention = Molmo2ViTAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            float32_attention=getattr(config, "float32_attention", True),
            quant_config=quant_config,
            prefix=add_prefix("attention", prefix),
        )
        self.feed_forward = Molmo2ViTMLP(
            dim=config.hidden_size,
            hidden_dim=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=add_prefix("feed_forward", prefix),
        )
        self.attention_norm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.ffn_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feed_forward(self.ffn_norm(x))
        return x


class Molmo2VisionBlockCollection(nn.Module):
    def __init__(
        self,
        config: Molmo2VitConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.resblocks = nn.ModuleList(
            [
                Molmo2VisionBlock(
                    config,
                    quant_config=quant_config,
                    prefix=add_prefix(f"resblocks.{idx}", prefix),
                )
                for idx in range(config.num_hidden_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        hidden_states: List[torch.Tensor] = []
        for block in self.resblocks:
            x = block(x)
            hidden_states.append(x)
        return hidden_states


class Molmo2VisionTransformer(nn.Module):
    def __init__(
        self,
        config: Molmo2VitConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.num_prefix_tokens = 0
        self.patch_num = config.image_num_patch
        self.positional_embedding = nn.Parameter(
            torch.zeros(config.image_num_pos, config.hidden_size)
        )
        image_patch_size = config.image_patch_size
        self.patch_embedding = nn.Linear(
            image_patch_size * image_patch_size * 3,
            config.hidden_size,
            bias=True,
        )
        self.transformer = Molmo2VisionBlockCollection(
            config,
            quant_config=quant_config,
            prefix=add_prefix("transformer", prefix),
        )

    def add_pos_emb(self, x: torch.Tensor, patch_num: Tuple[int, int]) -> torch.Tensor:
        pos_emb = self.positional_embedding
        side = int(math.sqrt(pos_emb.shape[0]))
        pos_emb = pos_emb.reshape((side, side, pos_emb.shape[1]))

        patch_num_0, patch_num_1 = patch_num
        if pos_emb.shape[0] != patch_num_0 or pos_emb.shape[1] != patch_num_1:
            pos_emb = pos_emb.unsqueeze(0).permute(0, 3, 1, 2)
            pos_emb = F.interpolate(
                pos_emb,
                size=(patch_num_0, patch_num_1),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            pos_emb = pos_emb.permute(0, 2, 3, 1).squeeze(0)

        pos_emb = pos_emb.reshape(-1, pos_emb.shape[-1])
        return x + pos_emb[None, :, :].to(x.dtype)

    def forward(
        self, x: torch.Tensor, patch_num: Optional[Tuple[int, int]] = None
    ) -> List[torch.Tensor]:
        if patch_num is None:
            patch_num = self.patch_num
        x = self.patch_embedding(x)
        x = self.add_pos_emb(x, patch_num)
        return self.transformer(x)


class Molmo2ImagePoolingAttention(nn.Module):
    """Cross-attention pooling layer in Molmo2VisionBackbone."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        num_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        float32_attention: bool = True,
        use_bias: bool = True,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp_size = get_parallel().tp_size
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.total_num_heads = num_heads
        self.total_num_kv_heads = num_key_value_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.float32_attention = float32_attention and not get_bool_env_var(
            "SGLANG_MOLMO2_VIT_BF16_ATTN", "false"
        )

        self.q_proj = ColumnParallelLinear(
            input_dim,
            self.total_num_heads * head_dim,
            bias=use_bias,
            quant_config=quant_config,
            prefix=add_prefix("q_proj", prefix),
        )
        self.kv_proj = MergedColumnParallelLinear(
            input_dim,
            [self.total_num_kv_heads * head_dim] * 2,
            bias=use_bias,
            quant_config=quant_config,
            prefix=add_prefix("kv_proj", prefix),
        )
        self.wo = RowParallelLinear(
            self.total_num_heads * head_dim,
            hidden_size,
            bias=use_bias,
            quant_config=quant_config,
            prefix=add_prefix("wo", prefix),
        )

    def forward(
        self,
        inputs_q: torch.Tensor,
        inputs_kv: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = inputs_q.shape
        kv_len = inputs_kv.shape[1]

        xq, _ = self.q_proj(inputs_q)
        kv, _ = self.kv_proj(inputs_kv)
        xk, xv = kv.split([self.kv_size, self.kv_size], dim=-1)

        xq = xq.view(bsz, q_len, self.num_heads, self.head_dim)
        xk = xk.view(bsz, kv_len, self.num_kv_heads, self.head_dim)
        xv = xv.view(bsz, kv_len, self.num_kv_heads, self.head_dim)

        if self.num_heads != self.num_kv_heads:
            num_groups = self.num_heads // self.num_kv_heads
            xk = xk.repeat_interleave(num_groups, dim=2, output_size=self.num_heads)
            xv = xv.repeat_interleave(num_groups, dim=2, output_size=self.num_heads)

        og_dtype = xq.dtype
        if self.float32_attention:
            xq = xq.to(torch.float32)
            xk = xk.to(torch.float32)
            xv = xv.to(torch.float32)

        attn_output = F.scaled_dot_product_attention(
            xq.transpose(1, 2).contiguous(),
            xk.transpose(1, 2).contiguous(),
            xv.transpose(1, 2).contiguous(),
            attn_mask=attn_mask,
            is_causal=False,
            dropout_p=0.0,
        ).transpose(1, 2)

        attn_output = attn_output.to(og_dtype).reshape(bsz, q_len, self.q_size)
        out, _ = self.wo(attn_output)
        return out


class Molmo2ImageProjectorMLP(nn.Module):
    """SwiGLU MLP projecting pooled vision features into LLM hidden space.

    HF computes: ``w2(silu(w1(x)) * w3(x))`` so ``w1`` is gate (shard 0) and
    ``w3`` is up (shard 1).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        assert hidden_act == "silu", f"Unsupported projector act: {hidden_act}"
        self.gate_up_proj = MergedColumnParallelLinear(
            input_dim,
            [hidden_dim, hidden_dim],
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.act_fn = SiluAndMul()
        self.down_proj = RowParallelLinear(
            hidden_dim,
            output_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class Molmo2VisionBackbone(nn.Module):
    def __init__(
        self,
        vit_config: Molmo2VitConfig,
        adapter_config: Molmo2AdapterConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.vit_config = vit_config
        self.adapter_config = adapter_config

        self.vit_layers: List[int] = []
        for layer in adapter_config.vit_layers:
            if layer >= 0:
                self.vit_layers.append(layer)
            else:
                self.vit_layers.append(layer + vit_config.num_hidden_layers)

        self.last_layer_needed = max(self.vit_layers) + 1
        trimmed_vit_config = deepcopy(vit_config)
        if self.last_layer_needed < trimmed_vit_config.num_hidden_layers:
            trimmed_vit_config.num_hidden_layers = self.last_layer_needed

        self.image_vit = Molmo2VisionTransformer(
            trimmed_vit_config,
            quant_config=quant_config,
            prefix=add_prefix("image_vit", prefix),
        )
        self.num_prefix_tokens = self.image_vit.num_prefix_tokens

        pool_dim = vit_config.hidden_size * len(adapter_config.vit_layers)
        self.image_pooling_2d = Molmo2ImagePoolingAttention(
            input_dim=pool_dim,
            hidden_size=adapter_config.hidden_size,
            num_heads=adapter_config.num_attention_heads,
            num_key_value_heads=adapter_config.num_key_value_heads,
            head_dim=adapter_config.head_dim,
            float32_attention=getattr(adapter_config, "float32_attention", True),
            quant_config=quant_config,
            prefix=add_prefix("image_pooling_2d", prefix),
        )
        self.image_projector = Molmo2ImageProjectorMLP(
            input_dim=adapter_config.hidden_size,
            hidden_dim=adapter_config.intermediate_size,
            output_dim=adapter_config.text_hidden_size,
            hidden_act=adapter_config.hidden_act,
            quant_config=quant_config,
            prefix=add_prefix("image_projector", prefix),
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.image_vit.patch_embedding.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.image_vit.patch_embedding.weight.device

    def encode_crops(self, crops: torch.Tensor) -> torch.Tensor:
        """Encode flattened crops [total_crops, num_patches, n_pixels] -> [total_crops, num_patches, pool_dim]."""
        crops = crops.to(device=self.device, dtype=self.dtype)
        all_hidden = self.image_vit(crops)
        features = [all_hidden[layer] for layer in self.vit_layers]
        image_features = torch.cat(features, dim=-1)
        if self.num_prefix_tokens > 0:
            image_features = image_features[:, self.num_prefix_tokens :]
        return image_features

    def forward(
        self,
        crops: torch.Tensor,
        token_pooling: torch.Tensor,
    ) -> torch.Tensor:
        """Encode crops and pool+project patches.

        Args:
            crops: ``[total_crops, num_patches, pixels_per_patch]``
            token_pooling: ``[total_pooled_patches, pool_size]`` with indices into
                flattened ``crops`` patches (``-1`` for padded entries).

        Returns:
            ``[num_valid_pooled_patches, text_hidden_size]``
        """
        image_features = self.encode_crops(crops)  # [C, N, D]
        dim = image_features.shape[-1]
        flat_features = image_features.reshape(-1, dim)  # [C * N, D]

        token_pooling = token_pooling.to(device=self.device, dtype=torch.long)
        valid = token_pooling >= 0  # [P, K]
        valid_token = torch.any(valid, dim=-1)  # [P]

        # Gather [P, K, D] and zero invalid entries
        to_pool = flat_features[torch.clamp(token_pooling, min=0)]
        to_pool = to_pool * valid.to(self.dtype).unsqueeze(-1)

        if self.adapter_config.pooling_attention_mask:
            attn_mask = valid.reshape(-1, 1, 1, valid.shape[-1])
            denom = valid.float().sum(dim=-1)
            denom = torch.where(denom == 0, torch.ones_like(denom), denom)
            query = to_pool.sum(dim=-2, keepdim=True) / denom[:, None, None].to(
                to_pool.dtype
            )
        else:
            attn_mask = None
            query = to_pool.mean(dim=-2, keepdim=True)

        pooled_features = self.image_pooling_2d(query, to_pool, attn_mask=attn_mask)
        pooled_features = pooled_features.squeeze(1)  # [P, adapter_hidden]
        projected = self.image_projector(pooled_features)  # [P, text_hidden]
        if valid_token.all():
            return projected
        return projected[valid_token]


# ---------------------------------------------------------------------------
# Text Language Model (Molmo2TextModel / Molmo2ForCausalLM)
# ---------------------------------------------------------------------------


class Molmo2MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        assert hidden_act == "silu", f"Unsupported Molmo2 LLM act: {hidden_act}"
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.act_fn = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class Molmo2Attention(nn.Module):
    def __init__(
        self,
        config: Molmo2TextConfig,
        layer_id: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.tp_size = get_parallel().tp_size
        self.tp_rank = get_parallel().tp_rank

        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % self.tp_size == 0
        self.num_heads = self.total_num_heads // self.tp_size

        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= self.tp_size:
            assert self.total_num_kv_heads % self.tp_size == 0
        else:
            assert self.tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // self.tp_size)

        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=config.qkv_bias,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )

        self.q_norm: Optional[RMSNorm] = None
        self.k_norm: Optional[RMSNorm] = None
        self.qk_norm_type: Optional[str] = None
        if config.use_qk_norm:
            self.qk_norm_type = config.qk_norm_type
            if config.qk_norm_type == "qwen3":
                self.q_norm = RMSNorm(
                    self.head_dim,
                    eps=config.layer_norm_eps,
                    cast_x_before_out_mul=True,
                )
                self.k_norm = RMSNorm(
                    self.head_dim,
                    eps=config.layer_norm_eps,
                    cast_x_before_out_mul=True,
                )
            else:
                self.q_norm = RMSNorm(
                    self.total_num_heads * self.head_dim,
                    eps=config.layer_norm_eps,
                    cast_x_before_out_mul=True,
                )
                self.k_norm = RMSNorm(
                    self.total_num_kv_heads * self.head_dim,
                    eps=config.layer_norm_eps,
                    cast_x_before_out_mul=True,
                )

        rope_scaling = config.rope_scaling
        if (
            config.rope_scaling_layers is not None
            and layer_id not in config.rope_scaling_layers
        ):
            rope_scaling = None

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=config.max_position_embeddings,
            base=config.rope_theta,
            rope_scaling=rope_scaling,
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

    def _apply_olmo_qk_norm(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.tp_size > 1:
            q = tensor_model_parallel_all_gather(q.contiguous())
            k = tensor_model_parallel_all_gather(k.contiguous())
        q = self.q_norm(q)
        k = self.k_norm(k)
        if self.tp_size > 1:
            q = split_tensor_along_last_dim(q, self.tp_size)[self.tp_rank]
            k = split_tensor_along_last_dim(k, self.tp_size)[self.tp_rank]
        return q, k

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        if self.q_norm is not None and self.k_norm is not None:
            if self.qk_norm_type == "qwen3":
                q, k = apply_qk_norm(
                    q=q,
                    k=k,
                    q_norm=self.q_norm,
                    k_norm=self.k_norm,
                    head_dim=self.head_dim,
                )
            else:
                q, k = self._apply_olmo_qk_norm(q, k)

        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v, forward_batch)
        output, _ = self.o_proj(attn_output)
        return output


class Molmo2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Molmo2TextConfig,
        layer_id: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.norm_after = getattr(config, "norm_after", False)
        self.self_attn = Molmo2Attention(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.mlp = Molmo2MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )
        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.layer_norm_eps,
            cast_x_before_out_mul=True,
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.layer_norm_eps,
            cast_x_before_out_mul=True,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.norm_after:
            if residual is not None:
                hidden_states = hidden_states + residual
            residual = hidden_states
            hidden_states = self.self_attn(positions, hidden_states, forward_batch)
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states = hidden_states + residual

            residual = hidden_states
            hidden_states = self.mlp(hidden_states)
            hidden_states = self.post_attention_layernorm(hidden_states)
            return hidden_states, residual

        # Pre-norm (Molmo2-8B)
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states, forward_batch)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Molmo2TextModel(nn.Module):
    def __init__(
        self,
        config: Molmo2TextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.embedding_size = config.vocab_size + (config.additional_vocab_size or 0)
        self.embed_tokens = VocabParallelEmbedding(
            self.embedding_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.layers = nn.ModuleList(
            [
                Molmo2DecoderLayer(
                    config=config,
                    layer_id=layer_id,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{layer_id}", prefix),
                )
                for layer_id in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.layer_norm_eps,
            cast_x_before_out_mul=True,
        )

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = input_embeds

        residual: Optional[torch.Tensor] = None
        for layer in self.layers:
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                residual=residual,
            )

        if residual is not None:
            hidden_states, _ = self.norm(hidden_states, residual)
        else:
            hidden_states = self.norm(hidden_states)
        return hidden_states


class Molmo2ForCausalLM(nn.Module):
    def __init__(
        self,
        config: Molmo2TextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.model = Molmo2TextModel(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(config)

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.model.get_input_embeddings()

    @property
    def device(self) -> torch.device:
        return self.model.norm.weight.device

    def dtype(self) -> torch.dtype:
        return self.model.norm.weight.dtype

    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = self.model(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=input_embeds,
        )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )


# ---------------------------------------------------------------------------
# Top-level Molmo2ForConditionalGeneration
# ---------------------------------------------------------------------------


class Molmo2ForConditionalGeneration(nn.Module):
    def __init__(
        self,
        config: Molmo2Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config

        # Ensure sub-configs are structured objects (e.g. if loaded from dict/auto_map)
        vit_config = (
            Molmo2VitConfig(**config.vit_config)
            if isinstance(config.vit_config, dict)
            else config.vit_config
        )
        adapter_config = (
            Molmo2AdapterConfig(**config.adapter_config)
            if isinstance(config.adapter_config, dict)
            else config.adapter_config
        )
        text_config = (
            Molmo2TextConfig(**config.text_config)
            if isinstance(config.text_config, dict)
            else config.text_config
        )

        self.vision_backbone = Molmo2VisionBackbone(
            vit_config=vit_config,
            adapter_config=adapter_config,
            quant_config=quant_config,
            prefix=add_prefix("vision_backbone", prefix),
        )
        self.language_model = Molmo2ForCausalLM(
            config=text_config,
            quant_config=quant_config,
            prefix=add_prefix("language_model", prefix),
        )
        self.image_patch_id = config.image_patch_id
        self.vocab_size = text_config.vocab_size
        self.num_fused_qkv_dims = (
            text_config.num_attention_heads * text_config.head_dim,
            text_config.num_key_value_heads * text_config.head_dim,
            text_config.num_key_value_heads * text_config.head_dim,
        )

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.language_model.get_input_embeddings()

    def pad_input_ids(self, input_ids: array, image_inputs: MultimodalInputs) -> array:
        pattern = MultiModalityDataPaddingPatternMultimodalTokens()
        return pattern.pad_input_tokens(input_ids, image_inputs)

    def prepare_attn_masks(
        self,
        forward_batch: ForwardBatch,
        input_ids: torch.Tensor,
        mask_dtype: torch.dtype = torch.bool,
    ) -> None:
        """Enable HF-exact bidirectional attention over Molmo2 image tokens during prefill.

        In HF Molmo2, ``token_type_ids == 1`` for every token inside every image
        span (``<low_res_im_start>``, ``<im_patch>``, ``<im_col>``, ``<im_end>``,
        ``<im_start>``), and attention allows ``causal | (q_is_mm & k_is_mm)``.
        Compatible with RadixAttention prefix caching: when all image tokens are
        already in the cached prefix (``prefix_len > im_end``), the extend mask is
        purely causal and we skip constructing a custom mask.
        """
        attn_backend = get_attn_backend()
        prefill_backend = getattr(attn_backend, "prefill_backend", attn_backend)
        if not isinstance(prefill_backend, TritonAttnBackend):
            logger.warning_once(
                "Molmo2 bidirectional image attention requires TritonAttnBackend; "
                "falling back to causal attention, which may degrade visual accuracy."
            )
            return

        assert forward_batch.forward_mode == ForwardMode.EXTEND

        # Fast check: does any request in this extend batch have image tokens in its
        # uncached extend window? If all images are fully cached in prefix, causal is exact.
        has_uncached_image = False
        for i in range(forward_batch.batch_size):
            mm_inputs = forward_batch.mm_inputs[i]
            if mm_inputs is None:
                continue
            prefix_len = forward_batch.extend_prefix_lens_cpu[i]
            extend_len = forward_batch.extend_seq_lens_cpu[i]
            extend_end = prefix_len + extend_len
            for mm_item in mm_inputs.mm_items:
                if not mm_item.is_image():
                    continue
                for im_begin, im_end in mm_item.offsets:
                    if im_end >= prefix_len and im_begin < extend_end:
                        has_uncached_image = True
                        break
                if has_uncached_image:
                    break
            if has_uncached_image:
                break

        if not has_uncached_image:
            return

        bidirectional_attn_masks_list: List[torch.Tensor] = []
        bidirectional_attn_mask_indptr = torch.zeros(
            forward_batch.batch_size + 1, dtype=torch.int64, device=input_ids.device
        )
        split_images = []

        for i in range(forward_batch.batch_size):
            extend_seq_len = forward_batch.extend_seq_lens_cpu[i]
            prefix_len = forward_batch.extend_prefix_lens_cpu[i]
            total_kv_len = extend_seq_len + prefix_len

            # Start with standard causal mask: row r (abs pos prefix_len + r) attends to [0 .. prefix_len + r]
            mask = torch.ones(
                (extend_seq_len, total_kv_len),
                dtype=mask_dtype,
                device=input_ids.device,
            ).tril(diagonal=prefix_len)

            mm_inputs = forward_batch.mm_inputs[i]
            if mm_inputs is not None:
                q_is_mm = torch.zeros(
                    extend_seq_len, dtype=torch.bool, device=input_ids.device
                )
                k_is_mm = torch.zeros(
                    total_kv_len, dtype=torch.bool, device=input_ids.device
                )
                any_span = False
                for mm_item in mm_inputs.mm_items:
                    if not mm_item.is_image():
                        continue
                    for im_begin, im_end in mm_item.offsets:
                        if im_begin >= prefix_len and im_end < total_kv_len:
                            q_is_mm[im_begin - prefix_len : im_end + 1 - prefix_len] = (
                                True
                            )
                            k_is_mm[im_begin : im_end + 1] = True
                            any_span = True
                        elif im_end < prefix_len:
                            # Image already in cached prefix; mark k_is_mm for multi-image consistency
                            k_is_mm[im_begin : im_end + 1] = True
                        elif im_end >= prefix_len and im_begin < total_kv_len:
                            split_images.append((i, im_begin, im_end))
                if any_span:
                    mask |= q_is_mm[:, None] & k_is_mm[None, :]

            bidirectional_attn_masks_list.append(mask.flatten())
            bidirectional_attn_mask_indptr[i + 1] = (
                bidirectional_attn_mask_indptr[i] + mask.nelement()
            )

        if split_images:
            logger.warning_once(
                f"Molmo2: {len(split_images)} image(s) split across chunked prefill boundaries "
                f"(e.g. {split_images[:3]}). Disable chunked prefill (--chunked-prefill-size=-1) "
                "for full bidirectional attention on very long prompts."
            )

        if bidirectional_attn_masks_list:
            prefill_backend.forward_metadata.mask_indptr = (
                bidirectional_attn_mask_indptr
            )
            prefill_backend.forward_metadata.custom_mask = torch.cat(
                bidirectional_attn_masks_list, dim=0
            )
            prefill_backend.forward_metadata.custom_mask_bidirectional = True

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        """Encode one or more images into full-span LLM input embeddings.

        Matches HF Molmo2 ``build_input_embeddings`` exactly:
        - Structural image tokens (``<low_res_im_start>``, ``<im_start>``,
          ``<im_end>``, ``<im_col>``) keep their exact ``wte`` embeddings.
        - ``<im_patch>`` positions receive ``wte(<im_patch>) + vision_features``.
        """
        device = self.vision_backbone.device
        embed_tokens = self.get_input_embeddings()

        all_crops: List[torch.Tensor] = []
        all_pooling: List[torch.Tensor] = []
        num_pooled_list: List[int] = []
        image_tokens_list: List[torch.Tensor] = []

        crop_patch_offset = 0
        for item in items:
            crops = item.feature
            if isinstance(crops, list):
                crops = torch.cat(crops, dim=0)
            if crops.dim() == 4:
                crops = crops.squeeze(0)
            crops = crops.to(device=device, dtype=self.vision_backbone.dtype)
            n_crops, n_patches, _ = crops.shape

            pooling = item.image_token_pooling
            if isinstance(pooling, list):
                pooling = torch.cat(pooling, dim=0)
            if pooling.dim() == 3:
                pooling = pooling.squeeze(0)
            pooling = pooling.to(device=device, dtype=torch.long)

            if crop_patch_offset > 0:
                pooling = torch.where(
                    pooling >= 0,
                    pooling + crop_patch_offset,
                    pooling,
                )

            img_tokens = item.image_tokens
            if isinstance(img_tokens, list):
                img_tokens = torch.cat(img_tokens, dim=0)
            img_tokens = img_tokens.to(device=device, dtype=torch.long).reshape(-1)

            all_crops.append(crops)
            all_pooling.append(pooling)
            num_pooled_list.append(int(pooling.shape[0]))
            image_tokens_list.append(img_tokens)
            crop_patch_offset += n_crops * n_patches

        batched_crops = torch.cat(all_crops, dim=0)
        batched_pooling = torch.cat(all_pooling, dim=0)
        batched_features = self.vision_backbone(batched_crops, batched_pooling)

        features_per_item = torch.split(batched_features, num_pooled_list, dim=0)
        out_embeds_list: List[torch.Tensor] = []
        for feat_i, tokens_i in zip(features_per_item, image_tokens_list):
            span_embeds = embed_tokens(tokens_i)
            is_patch = tokens_i == self.image_patch_id
            span_embeds[is_patch] = span_embeds[is_patch] + feat_i.to(
                device=span_embeds.device, dtype=span_embeds.dtype
            )
            out_embeds_list.append(span_embeds)

        return torch.cat(out_embeds_list, dim=0)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs: object,
    ):
        if (
            forward_batch.forward_mode == ForwardMode.EXTEND
            and forward_batch.contains_image_inputs()
        ):
            self.prepare_attn_masks(
                forward_batch=forward_batch,
                input_ids=input_ids,
                mask_dtype=torch.bool,
            )

        return general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.language_model,
            multimodal_model=self,
            positions=positions,
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()

        embedding_parts: Dict[str, torch.Tensor] = {}
        last_vit_layer = self.vision_backbone.last_layer_needed
        q_dim, k_dim, v_dim = self.num_fused_qkv_dims

        def _load(param_name: str, weight: torch.Tensor, shard_id: Any = None) -> None:
            if param_name not in params_dict:
                logger.warning("Skipping unexpected target param %s", param_name)
                return
            param = params_dict[param_name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            if shard_id is not None:
                weight_loader(param, weight, shard_id)
            else:
                weight_loader(param, weight)
            loaded_params.add(param_name)

        for name, loaded_weight in weights:
            # 1. Split embeddings: wte.embedding + wte.new_embedding
            if name == "model.transformer.wte.embedding":
                embedding_parts["embedding"] = loaded_weight
                continue
            if name == "model.transformer.wte.new_embedding":
                embedding_parts["new_embedding"] = loaded_weight
                continue

            # 2. LM head
            if name == "lm_head.weight":
                _load("language_model.lm_head.weight", loaded_weight)
                continue

            # 3. Language model final norm
            if name == "model.transformer.ln_f.weight":
                _load("language_model.model.norm.weight", loaded_weight)
                continue

            # 4. Language model blocks
            if name.startswith("model.transformer.blocks."):
                rest = name[len("model.transformer.blocks.") :]
                layer_idx_str, subname = rest.split(".", 1)
                prefix = f"language_model.model.layers.{layer_idx_str}"

                if subname in ("self_attn.att_proj.weight", "self_attn.att_proj.bias"):
                    suffix = subname.rsplit(".", 1)[-1]
                    q_w, k_w, v_w = loaded_weight.split([q_dim, k_dim, v_dim], dim=0)
                    target = f"{prefix}.self_attn.qkv_proj.{suffix}"
                    _load(target, q_w, "q")
                    _load(target, k_w, "k")
                    _load(target, v_w, "v")
                elif subname == "self_attn.attn_out.weight":
                    _load(f"{prefix}.self_attn.o_proj.weight", loaded_weight)
                elif subname in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                    _load(f"{prefix}.{subname}", loaded_weight)
                elif subname == "mlp.ff_proj.weight":
                    # HF Molmo2 LanguageModelMLP: x, gate = ff_proj(x).chunk(2); silu(gate) * x
                    # SGLang SiluAndMul: silu(shard0) * shard1 -> swap [up, gate] to [gate, up].
                    up_w, gate_w = loaded_weight.chunk(2, dim=0)
                    target = f"{prefix}.mlp.gate_up_proj.weight"
                    _load(target, gate_w, 0)
                    _load(target, up_w, 1)
                elif subname == "mlp.ff_out.weight":
                    _load(f"{prefix}.mlp.down_proj.weight", loaded_weight)
                elif subname == "attn_norm.weight":
                    _load(f"{prefix}.input_layernorm.weight", loaded_weight)
                elif subname == "ff_norm.weight":
                    _load(f"{prefix}.post_attention_layernorm.weight", loaded_weight)
                else:
                    raise ValueError(f"Unexpected Molmo2 LLM weight: {name}")
                continue

            # 5. Vision backbone
            if name.startswith("model.vision_backbone."):
                vname = name[len("model.") :]  # starts with "vision_backbone."

                # Skip pruned ViT layers above last_layer_needed if present in checkpoint
                if "image_vit.transformer.resblocks." in vname:
                    after = vname.split("image_vit.transformer.resblocks.", 1)[1]
                    vit_idx = int(after.split(".", 1)[0])
                    if vit_idx >= last_vit_layer:
                        continue

                # ViT self-attention Q/K/V -> merged qkv_proj
                if ".attention.wq." in vname:
                    _load(
                        vname.replace(".attention.wq.", ".attention.qkv_proj."),
                        loaded_weight,
                        "q",
                    )
                elif ".attention.wk." in vname:
                    _load(
                        vname.replace(".attention.wk.", ".attention.qkv_proj."),
                        loaded_weight,
                        "k",
                    )
                elif ".attention.wv." in vname:
                    _load(
                        vname.replace(".attention.wv.", ".attention.qkv_proj."),
                        loaded_weight,
                        "v",
                    )
                # Image pooling 2D cross-attention
                elif ".image_pooling_2d.wq." in vname:
                    _load(
                        vname.replace(
                            ".image_pooling_2d.wq.", ".image_pooling_2d.q_proj."
                        ),
                        loaded_weight,
                    )
                elif ".image_pooling_2d.wk." in vname:
                    _load(
                        vname.replace(
                            ".image_pooling_2d.wk.", ".image_pooling_2d.kv_proj."
                        ),
                        loaded_weight,
                        0,
                    )
                elif ".image_pooling_2d.wv." in vname:
                    _load(
                        vname.replace(
                            ".image_pooling_2d.wv.", ".image_pooling_2d.kv_proj."
                        ),
                        loaded_weight,
                        1,
                    )
                # Image projector SwiGLU: w1=gate (0), w3=up (1), w2=down
                elif ".image_projector.w1." in vname:
                    _load(
                        vname.replace(
                            ".image_projector.w1.", ".image_projector.gate_up_proj."
                        ),
                        loaded_weight,
                        0,
                    )
                elif ".image_projector.w3." in vname:
                    _load(
                        vname.replace(
                            ".image_projector.w3.", ".image_projector.gate_up_proj."
                        ),
                        loaded_weight,
                        1,
                    )
                elif ".image_projector.w2." in vname:
                    _load(
                        vname.replace(
                            ".image_projector.w2.", ".image_projector.down_proj."
                        ),
                        loaded_weight,
                    )
                else:
                    _load(vname, loaded_weight)
                continue

            logger.warning("Skipping unrecognized Molmo2 checkpoint weight: %s", name)

        if "embedding" not in embedding_parts:
            raise ValueError("Checkpoint missing 'model.transformer.wte.embedding'")
        if "new_embedding" in embedding_parts:
            merged_emb = torch.cat(
                [embedding_parts["embedding"], embedding_parts["new_embedding"]],
                dim=0,
            )
        else:
            merged_emb = embedding_parts["embedding"]
        _load("language_model.model.embed_tokens.weight", merged_emb)

        missing = set(params_dict.keys()) - loaded_params
        if missing:
            logger.warning(
                "Unloaded Molmo2 parameters (%d): %s",
                len(missing),
                sorted(missing)[:10],
            )

        return loaded_params


EntryClass = Molmo2ForConditionalGeneration
