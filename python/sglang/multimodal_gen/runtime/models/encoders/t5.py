# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Adapted from transformers: https://github.com/huggingface/transformers/blob/v4.39.0/src/transformers/models/t5/modeling_t5.py

# Derived from T5 implementation posted on HuggingFace; license below:
#
# coding=utf-8
# Copyright 2018 Mesh TensorFlow authors, T5 Authors and HuggingFace Inc. team.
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
"""PyTorch T5 & UMT5 model."""

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from sglang.multimodal_gen.configs.models.encoders import BaseEncoderOutput, T5Config
from sglang.multimodal_gen.runtime.layers.activation import get_act_fn
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.quantization import QuantizationConfig
from sglang.multimodal_gen.runtime.layers.utils import get_group_rank, get_group_size
from sglang.multimodal_gen.runtime.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from sglang.multimodal_gen.runtime.loader.weight_utils import load_stacked_weight
from sglang.multimodal_gen.runtime.models.encoders.base import (
    TextEncoder,
    get_folding_tp_group,
)
from sglang.multimodal_gen.runtime.platforms import current_platform


class AttentionType:
    """
    Attention type.
    Use string to be compatible with `torch.compile`.
    """

    # Decoder attention between previous layer Q/K/V
    DECODER = "decoder"
    # Encoder attention between previous layer Q/K/V for encoder-decoder
    ENCODER = "encoder"


@dataclass
class AttentionMetadata:
    attn_bias: torch.Tensor | None
    relative_buckets: torch.Tensor | None = None


class T5LayerNorm(nn.Module):
    """T5 RMS norm in plain PyTorch, as in HF / the Wan reference: fp32 statistics,
    cast to the weight dtype, then scale. Runs on any device."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            current_platform.is_cuda()
            and not torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
            and hidden_states.is_cuda
            and hidden_states.dtype == self.weight.dtype
            and hidden_states.dtype in (torch.float16, torch.bfloat16)
            and self.weight.is_contiguous()
            and hidden_states.shape[-1] <= 8192
            and hidden_states.numel() > 0
        ):
            from sglang.kernels.ops.diffusion.norm.t5_layer_norm import t5_layer_norm

            return t5_layer_norm(hidden_states, self.weight, self.eps)
        hidden_states = hidden_states * torch.rsqrt(
            hidden_states.float().pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        if self.weight.dtype in (torch.float16, torch.bfloat16):
            hidden_states = hidden_states.to(self.weight.dtype)
        return self.weight * hidden_states


def _t5_layer_norm(config: T5Config) -> nn.Module:
    if getattr(config, "reference_layer_norm", False):
        return T5LayerNorm(config.d_model, eps=config.layer_norm_epsilon)
    return RMSNorm(config.d_model, eps=config.layer_norm_epsilon)


class T5DenseActDense(nn.Module):
    def __init__(
        self, config: T5Config, quant_config: QuantizationConfig | None = None
    ):
        super().__init__()
        tp_group = get_folding_tp_group(config)
        self.wi = MergedColumnParallelLinear(
            config.d_model, [config.d_ff], bias=False, tp_group=tp_group
        )
        self.wo = RowParallelLinear(
            config.d_ff,
            config.d_model,
            bias=False,
            quant_config=quant_config,
            tp_group=tp_group,
        )
        self.act = get_act_fn(config.dense_act_fn)

    def forward(self, hidden_states) -> torch.Tensor:
        hidden_states, _ = self.wi(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states, _ = self.wo(hidden_states)
        return hidden_states


def _gelu_tanh_and_mul_cuda(x: torch.Tensor) -> torch.Tensor | None:
    try:
        import sgl_kernel
    except ImportError:
        return None
    fn = getattr(sgl_kernel, "gelu_tanh_and_mul", None)
    if fn is None:
        return None
    d = x.shape[-1] // 2
    out = torch.empty(x.shape[:-1] + (d,), dtype=x.dtype, device=x.device)
    fn(x, out)
    return out


class T5DenseGatedActDense(nn.Module):
    def __init__(
        self, config: T5Config, quant_config: QuantizationConfig | None = None
    ):
        super().__init__()
        tp_group = get_folding_tp_group(config)
        self.gate_up_proj = MergedColumnParallelLinear(
            config.d_model,
            [config.d_ff, config.d_ff],
            bias=False,
            quant_config=quant_config,
            tp_group=tp_group,
        )
        # Should not run in fp16 unless mixed-precision is used,
        # see https://github.com/huggingface/transformers/issues/20287.
        self.wo = RowParallelLinear(
            config.d_ff,
            config.d_model,
            bias=False,
            quant_config=quant_config,
            tp_group=tp_group,
        )
        self.dense_act_fn = (config.dense_act_fn or "").lower()
        self.act = get_act_fn(config.dense_act_fn)

    def forward(self, hidden_states) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(hidden_states)
        if (
            current_platform.is_cuda()
            and not torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
            and gate_up.is_cuda
            and gate_up.dtype in (torch.bfloat16, torch.float16)
            and self.dense_act_fn in ("gelu_new", "gelu_pytorch_tanh")
        ):
            fused = _gelu_tanh_and_mul_cuda(gate_up)
            if fused is not None:
                hidden_states, _ = self.wo(fused)
                return hidden_states
        hidden_gelu, hidden_linear = gate_up.chunk(2, dim=-1)
        hidden_states = self.act(hidden_gelu) * hidden_linear
        hidden_states, _ = self.wo(hidden_states)
        return hidden_states


class T5LayerFF(nn.Module):
    def __init__(
        self, config: T5Config, quant_config: QuantizationConfig | None = None
    ):
        super().__init__()
        if config.is_gated_act:
            self.DenseReluDense = T5DenseGatedActDense(
                config, quant_config=quant_config
            )
        else:
            self.DenseReluDense = T5DenseActDense(config, quant_config=quant_config)

        self.layer_norm = _t5_layer_norm(config)

    def forward(self, hidden_states) -> torch.Tensor:
        forwarded_states = self.layer_norm(hidden_states)
        forwarded_states = self.DenseReluDense(forwarded_states)
        hidden_states = hidden_states + forwarded_states
        return hidden_states


# T5 has attn_bias and does not use softmax scaling
class T5MultiHeadAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._cudnn_sdpa_failed = False

    def forward(self, q, k, v, attn_bias=None):
        b, _, n, c = q.shape
        if (
            q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)
            and (attn_bias is None or attn_bias.dtype == q.dtype)
        ):
            qt = q.transpose(1, 2)
            kt = k.transpose(1, 2)
            vt = v.transpose(1, 2)
            # Prefer cuDNN SDPA on CUDA for seq_len > 1: faster on Hopper/Blackwell
            # and avoids MemEfficientAttention BF16 mask/softmax error with large
            # negative T5 relative-bias padding masks.
            if (
                not self._cudnn_sdpa_failed
                and k.shape[1] > 1
                and not current_platform.is_rocm()
                and not torch.compiler.is_compiling()
            ):
                try:
                    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                        x = F.scaled_dot_product_attention(
                            qt, kt, vt, attn_mask=attn_bias, scale=1.0
                        )
                    return x.transpose(1, 2).reshape(b, -1, n * c)
                except RuntimeError:
                    self._cudnn_sdpa_failed = True
            x = F.scaled_dot_product_attention(
                qt, kt, vt, attn_mask=attn_bias, scale=1.0
            )
            return x.transpose(1, 2).reshape(b, -1, n * c)
        attn = torch.einsum("binc,bjnc->bnij", q, k)
        if attn_bias is not None:
            attn += attn_bias

        attn = F.softmax(attn.float(), dim=-1).type_as(attn)
        x = torch.einsum("bnij,bjnc->binc", attn, v)
        x = x.reshape(b, -1, n * c)
        return x


class T5Attention(nn.Module):
    def __init__(
        self,
        config: T5Config,
        attn_type: str,
        has_relative_attention_bias=False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.attn_type = attn_type
        # Cross-attention has no relative pos encoding anyway
        self.is_decoder = attn_type == AttentionType.DECODER
        self.has_relative_attention_bias = has_relative_attention_bias
        self.relative_attention_num_buckets = config.relative_attention_num_buckets
        self.relative_attention_max_distance = config.relative_attention_max_distance
        self.d_model = config.d_model
        self.key_value_proj_dim = config.d_kv
        self.total_num_heads = self.total_num_kv_heads = config.num_heads

        # Partition heads across multiple tensor parallel GPUs.
        self.tp_group = get_folding_tp_group(config)
        self.tp_world_size = get_group_size(self.tp_group)
        assert config.num_heads % self.tp_world_size == 0
        self.n_heads = config.num_heads // self.tp_world_size

        self.inner_dim = self.n_heads * self.key_value_proj_dim
        # No GQA in t5.
        # self.n_kv_heads = self.n_heads

        self.qkv_proj = QKVParallelLinear(
            self.d_model,
            self.key_value_proj_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
            tp_group=self.tp_group,
        )

        self.attn = T5MultiHeadAttention()

        if self.has_relative_attention_bias:
            self.relative_attention_bias = VocabParallelEmbedding(
                self.relative_attention_num_buckets,
                self.total_num_heads,
                org_num_embeddings=self.relative_attention_num_buckets,
                padding_size=self.relative_attention_num_buckets,
                quant_config=quant_config,
                tp_group=self.tp_group,
            )
        self.o = RowParallelLinear(
            self.total_num_heads * self.key_value_proj_dim,
            self.d_model,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
            tp_group=self.tp_group,
        )

    @staticmethod
    def _relative_position_bucket(
        relative_position, bidirectional=True, num_buckets=32, max_distance=128
    ) -> torch.Tensor:
        """
        Adapted from Mesh Tensorflow:
        https://github.com/tensorflow/mesh/blob/0cb87fe07da627bf0b7e60475d59f95ed6b5be3d/mesh_tensorflow/transformer/transformer_layers.py#L593
        Translate relative position to a bucket number for relative attention.
        The relative position is defined as memory_position - query_position,
        i.e. the distance in tokens from the attending position to the
        attended-to position. If bidirectional=False, then positive relative
        positions are invalid. We use smaller buckets for small absolute
        relative_position and larger buckets for larger absolute
        relative_positions. All relative positions >=max_distance map to the
        same bucket. All relative positions <=-max_distance map to the same
        bucket. This should allow for more graceful generalization to longer
        sequences than the model has been trained on
        Args:
            relative_position: an int32 Tensor
            bidirectional: a boolean - whether the attention is bidirectional
            num_buckets: an integer
            max_distance: an integer
        Returns:
            a Tensor with the same shape as relative_position, containing int32
            values in the range [0, num_buckets)
        """  # noqa: E501
        relative_buckets = 0
        if bidirectional:
            num_buckets //= 2
            relative_buckets += (relative_position > 0).to(torch.long) * num_buckets
            relative_position = torch.abs(relative_position)
        else:
            relative_position = -torch.min(
                relative_position, torch.zeros_like(relative_position)
            )
        # now relative_position is in the range [0, inf)

        # half of the buckets are for exact increments in positions
        max_exact = num_buckets // 2
        is_small = relative_position < max_exact

        # The other half of the buckets are for logarithmically bigger bins
        # in positions up to max_distance
        relative_position_if_large = max_exact + (
            torch.log(relative_position.float() / max_exact)
            / math.log(max_distance / max_exact)
            * (num_buckets - max_exact)
        ).to(torch.long)
        relative_position_if_large = torch.min(
            relative_position_if_large,
            torch.full_like(relative_position_if_large, num_buckets - 1),
        )

        relative_buckets += torch.where(
            is_small, relative_position, relative_position_if_large
        )
        return relative_buckets

    def compute_bias(self, query_length, key_length, device=None) -> torch.Tensor:
        """Compute binned relative position bias"""
        if device is None:
            device = self.relative_attention_bias.weight.device
        context_position = torch.arange(query_length, dtype=torch.long, device=device)[
            :, None
        ]
        memory_position = torch.arange(key_length, dtype=torch.long, device=device)[
            None, :
        ]
        # max_seq_len, nh
        relative_position = memory_position - context_position
        relative_position_bucket = self._relative_position_bucket(
            relative_position,  # shape (query_length, key_length)
            bidirectional=(not self.is_decoder),
            num_buckets=self.relative_attention_num_buckets,
            max_distance=self.relative_attention_max_distance,
        )
        values = self.relative_attention_bias(
            relative_position_bucket
        )  # shape (query_length, key_length, num_heads)
        x = values.permute([2, 0, 1]).unsqueeze(
            0
        )  # shape (1, num_heads, query_length, key_length)
        return x

    def forward(
        self,
        hidden_states: torch.Tensor,  # (num_tokens, d_model)
        attention_mask: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        bs, seq_len, _ = hidden_states.shape
        num_seqs = bs
        n, c = (
            self.n_heads,
            self.key_value_proj_dim,
        )
        qkv, _ = self.qkv_proj(hidden_states)
        # Projection of 'own' hidden state (self-attention). No GQA here.
        q, k, v = qkv.split(self.inner_dim, dim=-1)
        q = q.reshape(bs, seq_len, n, c)
        k = k.reshape(bs, seq_len, n, c)
        v = v.reshape(bs, seq_len, n, c)

        assert attn_metadata is not None
        attn_bias = attn_metadata.attn_bias
        # Not compatible with CP here (as all encoder-decoder models),
        # as it assumes homogeneous batch (prefills or decodes).
        local_bias_ready = False
        if self.has_relative_attention_bias:
            # Self-attention. Compute T5 relative positional encoding.
            # The bias term is computed on longest sequence in batch. Biases
            # for shorter sequences are slices of the longest.
            assert self.attn_type == AttentionType.ENCODER
            buckets = attn_metadata.relative_buckets
            embedding = self.relative_attention_bias
            weight = getattr(embedding, "weight", None)
            if (
                buckets is not None
                and type(embedding) is VocabParallelEmbedding
                and isinstance(embedding.quant_method, UnquantizedEmbeddingMethod)
                and weight is not None
                and weight.device == q.device == buckets.device
                and weight.dtype == q.dtype == torch.bfloat16
                and weight.shape
                == (self.relative_attention_num_buckets, self.total_num_heads)
                and weight.is_contiguous()
            ):
                from sglang.kernels.ops.diffusion.attention.umt5_relative_bias import (
                    masked_relative_bias,
                )

                head_offset = (
                    get_group_rank(self.tp_group) * self.n_heads
                    if self.tp_world_size > 1
                    else 0
                )
                attn_bias = masked_relative_bias(
                    weight,
                    buckets,
                    attention_mask,
                    head_offset=head_offset,
                    num_heads=self.n_heads,
                )
                attention_mask = None  # the kernel already filled the padded keys
                local_bias_ready = True
            else:
                attn_bias = self.compute_bias(seq_len, seq_len).repeat(
                    num_seqs, 1, 1, 1
                )
            attn_metadata.attn_bias = attn_bias
        else:
            # Encoder/Decoder Self-Attention Layer, attn bias already cached.
            assert attn_bias is not None
            local_bias_ready = attn_bias.shape[1] == self.n_heads

        if attention_mask is not None:
            attention_mask = (
                attention_mask.view(bs, 1, 1, -1)
                if attention_mask.ndim == 2
                else attention_mask.unsqueeze(1)
            )
            mask_val = -1e4 if current_platform.is_mps() else torch.finfo(q.dtype).min
            attn_bias.masked_fill_(attention_mask == 0, mask_val)

        if self.tp_world_size > 1 and not local_bias_ready:
            rank = get_group_rank(self.tp_group)
            attn_bias = attn_bias[
                :, rank * self.n_heads : (rank + 1) * self.n_heads, :, :
            ]

        attn_output = self.attn(q, k, v, attn_bias)
        output, _ = self.o(attn_output)
        return output


class T5LayerSelfAttention(nn.Module):
    def __init__(
        self,
        config,
        has_relative_attention_bias=False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.SelfAttention = T5Attention(
            config,
            AttentionType.DECODER if "decoder" in prefix else AttentionType.ENCODER,
            has_relative_attention_bias=has_relative_attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.SelfAttention",
        )
        self.layer_norm = _t5_layer_norm(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        normed_hidden_states = self.layer_norm(hidden_states)

        attention_output = self.SelfAttention(
            hidden_states=normed_hidden_states,
            attention_mask=attention_mask,
            attn_metadata=attn_metadata,
        )

        hidden_states = hidden_states + attention_output

        return hidden_states


class T5Block(nn.Module):
    def __init__(
        self,
        config: T5Config,
        has_relative_attention_bias=False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.layer = nn.ModuleList()
        self.layer.append(
            T5LayerSelfAttention(
                config,
                has_relative_attention_bias=has_relative_attention_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
            )
        )

        self.layer.append(T5LayerFF(config, quant_config=quant_config))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:

        if attention_mask is None:
            attention_mask = torch.ones(
                hidden_states.shape[:2], device=hidden_states.device
            )

        hidden_states = self.layer[0](
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            attn_metadata=attn_metadata,
        )

        # Apply Feed Forward layer
        hidden_states = self.layer[-1](hidden_states)

        return hidden_states


class T5Stack(nn.Module):
    def __init__(
        self,
        config: T5Config,
        n_layers: int,
        embed_tokens=None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        is_umt5: bool = False,
    ):
        super().__init__()
        self.embed_tokens = embed_tokens
        if is_umt5:
            self.block = nn.ModuleList(
                [
                    T5Block(
                        config,
                        has_relative_attention_bias=True,
                        quant_config=quant_config,
                        prefix=f"{prefix}.blocks.{i}",
                    )
                    for i in range(n_layers)
                ]
            )
        else:
            # Only the first block has relative positional encoding.
            self.block = nn.ModuleList(
                [
                    T5Block(
                        config,
                        has_relative_attention_bias=i == 0,
                        quant_config=quant_config,
                        prefix=f"{prefix}.blocks.{i}",
                    )
                    for i in range(n_layers)
                ]
            )
        self.final_layer_norm = _t5_layer_norm(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)

        for idx, block in enumerate(self.block):
            hidden_states = block(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                attn_metadata=attn_metadata,
            )

        hidden_states = self.final_layer_norm(hidden_states)
        return hidden_states


class T5EncoderModel(TextEncoder):
    # encoder-only: no tied lm_head, the table is reached only by its gather
    host_resident_table_names = ["shared"]
    # dp measured here: 1.9x on the encode stage at batch 2/4/8
    # (2xH100, T5-XXL width), max_abs_diff=0 vs replicated
    supports_dp_encode = True

    def __init__(self, config: T5Config, prefix: str = ""):
        super().__init__(config)

        quant_config = None
        tp_group = get_folding_tp_group(config)
        self.shared = VocabParallelEmbedding(
            config.vocab_size,
            config.d_model,
            org_num_embeddings=config.vocab_size,
            tp_group=tp_group,
        )

        self.encoder = T5Stack(
            config,
            config.num_layers,
            self.shared,
            quant_config=quant_config,
            prefix=f"{prefix}.encoder",
            is_umt5=False,
        )

    def get_input_embeddings(self):
        return self.shared

    def forward(
        self,
        input_ids: torch.Tensor | None,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_hidden_states: bool | None = None,
        **kwargs,
    ) -> BaseEncoderOutput:
        attn_metadata = AttentionMetadata(None)
        hidden_states = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            attn_metadata=attn_metadata,
        )

        return BaseEncoderOutput(last_hidden_state=hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".qkv_proj", ".q", "q"),
            (".qkv_proj", ".k", "k"),
            (".qkv_proj", ".v", "v"),
            (".gate_up_proj", ".wi_0", 0),
            (".gate_up_proj", ".wi_1", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if "decoder" in name or "lm_head" in name:
                continue
            name = load_stacked_weight(
                name, loaded_weight, params_dict, stacked_params_mapping
            )
            if name is not None:
                loaded_params.add(name)
        return loaded_params


class UMT5EncoderModel(TextEncoder):
    # encoder-only: no tied lm_head, the table is reached only by its gather
    host_resident_table_names = ["shared"]
    # dp measured here: 1.9x on the encode stage at batch 2/4/8
    # (2xH100, T5-XXL width), max_abs_diff=0 vs replicated
    supports_dp_encode = True

    def __init__(self, config: T5Config, prefix: str = ""):
        super().__init__(config)

        quant_config = None
        tp_group = get_folding_tp_group(config)
        self.shared = VocabParallelEmbedding(
            config.vocab_size,
            config.d_model,
            org_num_embeddings=config.vocab_size,
            tp_group=tp_group,
        )

        self.encoder = T5Stack(
            config,
            config.num_layers,
            self.shared,
            quant_config=quant_config,
            prefix=f"{prefix}.encoder",
            is_umt5=True,
        )

    def get_input_embeddings(self):
        return self.shared

    def forward(
        self,
        input_ids: torch.Tensor | None,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_hidden_states: bool | None = None,
        **kwargs,
    ) -> BaseEncoderOutput:
        attn_metadata = AttentionMetadata(None)
        if (
            current_platform.is_cuda()
            and not torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
            and attention_mask is not None
            and attention_mask.is_cuda
            and attention_mask.ndim == 2
            and input_ids is not None
            and attention_mask.shape == input_ids.shape
            and 0 < attention_mask.shape[1] < 65536
            and 0 < attention_mask.shape[0] * self.config.num_heads < 65536
        ):
            # Each layer learns different bias values, but uses the same bucket
            # for a given key-query offset. Keep the 2L-1 indices for this call.
            length = attention_mask.shape[1]
            offsets = torch.arange(1 - length, length, device=attention_mask.device)
            attn_metadata.relative_buckets = T5Attention._relative_position_bucket(
                offsets,
                num_buckets=self.config.relative_attention_num_buckets,
                max_distance=self.config.relative_attention_max_distance,
            )
        hidden_states = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            attn_metadata=attn_metadata,
        )

        return BaseEncoderOutput(
            last_hidden_state=hidden_states,
            attention_mask=attention_mask,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            # Wan-native UMT5 checkpoint keys, remapped to this module's names.
            if name.startswith("token_embedding."):
                name = name.replace("token_embedding.weight", "shared.weight")
            elif name == "norm.weight":
                name = "encoder.final_layer_norm.weight"
            elif name.startswith("blocks."):
                name = name.replace("blocks.", "encoder.block.", 1)
                name = name.replace(".norm1.weight", ".layer.0.layer_norm.weight")
                name = name.replace(".attn.q.weight", ".layer.0.SelfAttention.q.weight")
                name = name.replace(".attn.k.weight", ".layer.0.SelfAttention.k.weight")
                name = name.replace(".attn.v.weight", ".layer.0.SelfAttention.v.weight")
                name = name.replace(".attn.o.weight", ".layer.0.SelfAttention.o.weight")
                name = name.replace(".norm2.weight", ".layer.1.layer_norm.weight")
                name = name.replace(
                    ".ffn.gate.0.weight", ".layer.1.DenseReluDense.wi_0.weight"
                )
                name = name.replace(
                    ".ffn.fc1.weight", ".layer.1.DenseReluDense.wi_1.weight"
                )
                name = name.replace(
                    ".ffn.fc2.weight", ".layer.1.DenseReluDense.wo.weight"
                )
                name = name.replace(
                    ".pos_embedding.embedding.weight",
                    ".layer.0.SelfAttention.relative_attention_bias.weight",
                )
            if "decoder" in name or "lm_head" in name:
                continue
            name = load_stacked_weight(
                name,
                loaded_weight,
                params_dict,
                self.config.arch_config.stacked_params_mapping,
            )
            if name is not None:
                loaded_params.add(name)
        return loaded_params


EntryClass = [T5EncoderModel, UMT5EncoderModel]
