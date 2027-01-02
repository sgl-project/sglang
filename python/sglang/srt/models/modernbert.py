# Copyright 2023-2025 SGLang Team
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

"""ModernBert encoder-only model for embedding use cases."""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from transformers import ModernBertConfig

from sglang.srt.hf_transformers.common import get_context_length
from sglang.srt.layers.activation import get_act_fn
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.pooler import EmbeddingPoolerOutput, Pooler, PoolingType
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_parallel


class ModernBertEmbeddings(nn.Module):
    """Token embedding + layer norm + dropout."""

    def __init__(self, config: ModernBertConfig):
        super().__init__()
        self.pad_token_id = config.pad_token_id
        self.tok_embeddings = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
        )
        self.norm = nn.LayerNorm(
            config.hidden_size,
            eps=config.norm_eps,
            bias=config.norm_bias,
        )
        self.drop = nn.Dropout(config.embedding_dropout)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.tok_embeddings(input_ids)
        hidden_states = self.drop(self.norm(hidden_states))
        return hidden_states


class ModernBertSelfAttention(nn.Module):
    """RadixAttention based self-attention for ModernBERT."""

    def __init__(
        self,
        config: ModernBertConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by num_attention_heads",
            )

        self.layer_id = layer_id
        layer_type = config.layer_types[layer_id]
        self.is_global_layer = layer_type == "full_attention"
        self.local_attention = getattr(config, "local_attention", -1)

        tp_world_size = get_parallel().tp_size
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_world_size == 0
        self.num_heads = self.total_num_heads // tp_world_size
        self.total_num_kv_heads = self.total_num_heads
        assert self.total_num_kv_heads % tp_world_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_world_size

        self.head_dim = config.hidden_size // config.num_attention_heads
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.out_proj = RowParallelLinear(
            input_size=config.hidden_size,
            output_size=config.hidden_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=add_prefix("out_proj", prefix),
        )

        # A local layer's window limits which keys a token attends to, not the
        # angles it is rotated by: both layer kinds rotate the true token
        # positions and only the theta differs, as in HF's per-layer-type rope.
        # --json-model-override-args replaces a kind's whole dict, so a partial
        # override can leave out rope_type or rope_theta. The scalar keys take
        # precedence.
        rope_parameters = (config.rope_parameters or {}).get(layer_type) or {}
        rope_types = {
            value
            for value in (rope_parameters.get("rope_type"), rope_parameters.get("type"))
            if value is not None
        }
        if not rope_types:
            raise ValueError(
                f"ModernBERT {layer_type} layers have no rope_type: add "
                f'"rope_type": "default" to rope_parameters[{layer_type!r}] '
                "(or the type the checkpoint really uses)."
            )
        unsupported = sorted(rope_types - {"default"})
        if unsupported:
            raise ValueError(
                f"ModernBERT {layer_type} layers do not support "
                f"rope_type={unsupported[0]!r}, only 'default'."
            )
        # rope_scaling=None below: only the type and the theta reach the table,
        # so a scaling field left in the dict would be silently dropped.
        unused = sorted(set(rope_parameters) - {"rope_type", "type", "rope_theta"})
        if unused:
            raise ValueError(
                f"ModernBERT {layer_type} layers do not apply "
                f"rope_parameters[{layer_type!r}][{unused[0]!r}]: only 'default' "
                "RoPE is applied, so a scaling field is refused."
            )
        scalar_theta = getattr(
            config,
            "global_rope_theta" if self.is_global_layer else "local_rope_theta",
            None,
        )
        rope_theta = rope_parameters.get("rope_theta")
        if scalar_theta is not None:
            rope_theta = scalar_theta
        if rope_theta is None:
            raise ValueError(
                f"ModernBERT {layer_type} layers have no rope_theta: set "
                f"rope_parameters['{layer_type}']['rope_theta']."
            )

        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            max_position=getattr(config, "context_len", None)
            or get_context_length(config),
            base=rope_theta,
            rope_scaling=None,
            is_neox_style=True,
            dtype=torch.float16,
        )
        self.local_attention_window = -1
        if not self.is_global_layer and self.local_attention > 0:
            # The sliding window is symmetric.
            single_side = self.local_attention // 2
            if single_side > 0:
                self.local_attention_window = single_side

        self.attn = RadixAttention(
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            scaling=self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=-1,
            attn_type=AttentionType.ENCODER_ONLY,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )
        self.dropout = nn.Dropout(config.attention_dropout)

    def _forward_local_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        output = torch.empty_like(q)

        if forward_batch.extend_seq_lens_cpu is not None:
            seq_lens = forward_batch.extend_seq_lens_cpu
        elif forward_batch.extend_seq_lens is not None:
            seq_lens = forward_batch.extend_seq_lens.tolist()
        elif forward_batch.seq_lens_cpu is not None:
            seq_lens = forward_batch.seq_lens_cpu.tolist()
        else:
            seq_lens = forward_batch.seq_lens.tolist()

        start = 0
        for seq_len in seq_lens:
            seq_len = int(seq_len)
            if seq_len <= 0:
                continue
            end = min(start + seq_len, q.shape[0])
            if start >= end:
                break

            cur_len = end - start
            # Built in place: an int64 position difference costs 17 bytes per
            # pair, which is GiBs of transient memory at a long prompt.
            local_mask = torch.ones(cur_len, cur_len, dtype=torch.bool, device=q.device)
            local_mask.tril_(self.local_attention_window).triu_(
                -self.local_attention_window
            )

            q_seq = q[start:end].transpose(0, 1).unsqueeze(0)
            k_seq = k[start:end].transpose(0, 1).unsqueeze(0)
            v_seq = v[start:end].transpose(0, 1).unsqueeze(0)
            output_seq = F.scaled_dot_product_attention(
                q_seq,
                k_seq,
                v_seq,
                attn_mask=local_mask,
                dropout_p=0.0,
                scale=self.scaling,
            )
            output[start:end] = output_seq.squeeze(0).transpose(0, 1)
            start = end

        if start < q.shape[0]:
            q_seq = q[start:].transpose(0, 1).unsqueeze(0)
            k_seq = k[start:].transpose(0, 1).unsqueeze(0)
            v_seq = v[start:].transpose(0, 1).unsqueeze(0)
            output[start:] = (
                F.scaled_dot_product_attention(
                    q_seq,
                    k_seq,
                    v_seq,
                    dropout_p=0.0,
                    scale=self.scaling,
                )
                .squeeze(0)
                .transpose(0, 1)
            )

        return output.reshape(-1, self.num_heads * self.head_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        # Apply rotary embeddings
        positions = forward_batch.positions
        if q.dtype == torch.float32:
            # For float32, use forward_native to avoid precision loss
            q, k = self.rotary_emb.forward_native(positions, q, k)
        else:
            q, k = self.rotary_emb.forward(positions, q, k)

        if self.local_attention_window > 0:
            attn_output = self._forward_local_attention(q, k, v, forward_batch)
        else:
            attn_output = self.attn(q, k, v, forward_batch)
        attn_output, _ = self.out_proj(attn_output)
        return attn_output


class ModernBertMLP(nn.Module):
    """ModernBERT MLP uses gated activation."""

    def __init__(
        self,
        config: ModernBertConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.intermediate_size = config.intermediate_size
        self.hidden_size = config.hidden_size
        # The checkpoint's Wi is [input; gate], so the two halves must be
        # sharded as separate outputs: a single ColumnParallelLinear shard of
        # the concatenated rows would give each rank one half, not both.
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=config.hidden_size,
            output_sizes=[config.intermediate_size, config.intermediate_size],
            bias=config.mlp_bias,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        hidden_act = getattr(config, "hidden_activation", "gelu")
        self.activation = get_act_fn(hidden_act)
        self.dropout = nn.Dropout(config.mlp_dropout)
        self.down_proj = RowParallelLinear(
            input_size=config.intermediate_size,
            output_size=config.hidden_size,
            bias=config.mlp_bias,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(hidden_states)
        input, gate = gate_up.chunk(2, dim=-1)
        hidden_states = self.activation(input) * gate
        hidden_states = self.dropout(hidden_states)
        hidden_states, _ = self.down_proj(hidden_states)
        return hidden_states


class ModernBertEncoderLayer(nn.Module):
    def __init__(
        self,
        config: ModernBertConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.layer_id = layer_id

        if layer_id == 0:
            self.attn_norm = nn.Identity()
        else:
            self.attn_norm = nn.LayerNorm(
                config.hidden_size,
                eps=config.norm_eps,
                bias=config.norm_bias,
            )

        self.attention = ModernBertSelfAttention(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attention", prefix),
        )
        self.mlp_norm = nn.LayerNorm(
            config.hidden_size,
            eps=config.norm_eps,
            bias=config.norm_bias,
        )
        self.mlp = ModernBertMLP(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.attn_norm(hidden_states)
        hidden_states = self.attention(hidden_states, forward_batch)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp_norm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class ModernBertEncoder(nn.Module):
    def __init__(
        self,
        config: ModernBertConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                ModernBertEncoderLayer(
                    config=config,
                    layer_id=layer_idx,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{layer_idx}",
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(
            config.hidden_size,
            eps=config.norm_eps,
            bias=config.norm_bias,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states, forward_batch)
        hidden_states = self.final_norm(hidden_states)
        return hidden_states


class ModernBertModel(nn.Module):
    def __init__(
        self,
        config: ModernBertConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.embeddings = ModernBertEmbeddings(config)
        self.encoder = ModernBertEncoder(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("encoder", prefix),
        )
        self.pooler = Pooler(pooling_type=PoolingType.LAST, normalize=True)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        get_embedding: bool = True,
    ) -> EmbeddingPoolerOutput:
        assert get_embedding, "ModernBertModel is only used for embedding"

        # 1. Embeddings
        if input_embeds is None:
            hidden_states = self.embeddings(input_ids=input_ids)
        else:
            hidden_states = self.embeddings(inputs_embeds=input_embeds)

        # 2. Encoder
        hidden_states = self.encoder(hidden_states, forward_batch)

        # 3. Pooling
        return self.pooler(hidden_states, forward_batch)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        params_dict = dict(self.named_parameters())
        replace_rules = (
            ("model.embeddings.tok_embeddings", "embeddings.tok_embeddings"),
            ("model.embeddings.norm", "embeddings.norm"),
            ("model.layers.", "encoder.layers."),
            ("model.final_norm", "encoder.final_norm"),
            (".attn.Wqkv", ".attention.qkv_proj"),
            (".attn.Wo", ".attention.out_proj"),
            (".mlp.Wi", ".mlp.gate_up_proj"),
            (".mlp.Wo", ".mlp.down_proj"),
        )

        for name, loaded_weight in weights:
            # A bare-encoder checkpoint has no `model.` prefix; the rules below need it.
            if name.startswith(("layers.", "final_norm.")):
                name = f"model.{name}"
            for src, dst in replace_rules:
                if src in name:
                    name = name.replace(src, dst)

            if name not in params_dict:
                continue

            param = params_dict[name]
            weight_loader = getattr(
                param,
                "weight_loader",
                default_weight_loader,
            )
            weight_loader(param, loaded_weight)


class ModernBertForMaskedLM(ModernBertModel):
    """ModernBertForMaskedLM is not implemented in SGLang. "
    Please use ModernBertModel for embedding tasks only.
    """

    pass


EntryClass = [ModernBertModel, ModernBertForMaskedLM]
