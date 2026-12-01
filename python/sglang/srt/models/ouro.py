# Copyright 2025-2026 SGLang Team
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
"""Inference-only Ouro (Looped Language Model) compatible with HuggingFace weights.

Reference: ByteDance/Ouro-1.4B and ByteDance/Ouro-2.6B (modeling_ouro.py).

Ouro executes a shared stack of ``num_hidden_layers`` transformer layers across
``total_ut_steps`` Universal Transformer (UT) loop iterations. Each decoder
layer uses sandwich RMSNorm (pre- and post-norm for both attention and MLP),
and ``self.norm`` is applied at the end of every UT iteration. Each ``(ut_idx,
layer_id)`` pair receives a disjoint KV cache slot via a weightless
``RadixAttention`` indexed by ``ut_idx * num_hidden_layers + layer_id``.
"""

import logging
from collections.abc import Iterable

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.hf_transformers import get_rope_config
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)


class OuroMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act!r}. OuroMLP only supports 'silu'."
            )
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class OuroAttention(nn.Module):
    """Multi-head / GQA attention shared across UT loop steps.

    Projection weights (``qkv_proj``, ``o_proj``) are shared across all
    ``total_ut_steps`` passes, while ``self.attn`` holds one weightless
    ``RadixAttention`` per UT step with a unique virtual ``layer_id``.
    """

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int = 0,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        tp_size = get_parallel().tp_size

        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0, (
            f"num_attention_heads ({self.total_num_heads}) must be divisible "
            f"by tp_size ({tp_size})."
        )
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = getattr(
            config, "num_key_value_heads", self.total_num_heads
        )
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0, (
                f"num_key_value_heads ({self.total_num_kv_heads}) must be divisible "
                f"by tp_size ({tp_size})."
            )
        else:
            assert tp_size % self.total_num_kv_heads == 0, (
                f"tp_size ({tp_size}) must be divisible by "
                f"num_key_value_heads ({self.total_num_kv_heads})."
            )
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = getattr(
            config, "head_dim", self.hidden_size // self.total_num_heads
        )
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.total_layers = config.num_hidden_layers
        self.total_ut_steps = int(getattr(config, "total_ut_steps", 4))

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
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

        rope_theta, rope_scaling = get_rope_config(config)
        max_position = getattr(config, "max_position_embeddings", 65536)
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )

        layer_types = getattr(config, "layer_types", None)
        use_swa = (
            layer_types is not None
            and layer_id < len(layer_types)
            and layer_types[layer_id] == "sliding_attention"
        )
        sliding_window = getattr(config, "sliding_window", None) if use_swa else None
        sliding_window_size = -1 if sliding_window is None else int(sliding_window)

        self.attn = nn.ModuleList()
        for ut_idx in range(self.total_ut_steps):
            # Disjoint virtual KV slot per (ut_idx, layer_id) matching HF UniversalTransformerCache.
            virtual_layer_id = ut_idx * self.total_layers + layer_id
            self.attn.append(
                RadixAttention(
                    self.num_heads,
                    self.head_dim,
                    self.scaling,
                    num_kv_heads=self.num_kv_heads,
                    layer_id=virtual_layer_id,
                    sliding_window_size=sliding_window_size,
                    quant_config=quant_config,
                    prefix=add_prefix(f"attn.{ut_idx}", prefix),
                )
            )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        ut_idx: int,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn[ut_idx](q, k, v, forward_batch)
        output, _ = self.o_proj(attn_output)
        return output


class OuroDecoderLayer(nn.Module):
    """Ouro decoder layer with sandwich RMSNorm (4 norms per layer)."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int = 0,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_id = layer_id

        self.self_attn = OuroAttention(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.mlp = OuroMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm_2 = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: torch.Tensor | None,
        ut_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Pre-attention norm (fuses previous layer's post-MLP residual add).
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            ut_idx=ut_idx,
        )
        hidden_states = self.input_layernorm_2(hidden_states)

        # Fused attention residual add + pre-MLP norm.
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_attention_layernorm_2(hidden_states)
        return hidden_states, residual


def _select_exit_step_hidden(
    hidden_states: torch.Tensor,
    gate_logit: torch.Tensor,
    ut_idx: int,
    total_ut_steps: int,
    exit_threshold: float,
    remaining_prob: torch.Tensor | None,
    cum_prob: torch.Tensor | None,
    has_exited: torch.Tensor | None,
    selected_hidden: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Incrementally select each token's hidden state matching HF OuroForCausalLM.

    Computes the same geometric exit distribution over UT steps as HF:
        lambda_i = sigmoid(gate_i)
        p_i = lambda_i * remaining_prob   (for i < total_ut_steps - 1)
        p_{last} = remaining_prob
    and selects the first step where ``cumsum(p) >= exit_threshold`` (or the
    final step if never exceeded). Updating incrementally avoids retaining all
    ``total_ut_steps`` full-sequence hidden tensors in memory at once and stays
    free of host syncs for CUDA-graph compatibility.
    """
    lambda_i = torch.sigmoid(gate_logit)
    if remaining_prob is None:
        remaining_prob = torch.ones_like(lambda_i)
        cum_prob = torch.zeros_like(lambda_i)
        has_exited = torch.zeros(
            lambda_i.shape, dtype=torch.bool, device=lambda_i.device
        )
        selected_hidden = torch.empty_like(hidden_states)

    is_last = ut_idx == total_ut_steps - 1
    if not is_last:
        p_i = lambda_i * remaining_prob
        remaining_prob = remaining_prob * (1.0 - lambda_i)
        cum_prob = cum_prob + p_i
        exited_now = (~has_exited) & (cum_prob >= exit_threshold)
    else:
        cum_prob = cum_prob + remaining_prob
        exited_now = ~has_exited

    selected_hidden = torch.where(
        exited_now.unsqueeze(-1), hidden_states, selected_hidden
    )
    has_exited = has_exited | exited_now
    return remaining_prob, cum_prob, has_exited, selected_hidden


class OuroModel(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        pp_size = get_parallel().pp_group.world_size
        if pp_size != 1:
            raise ValueError(
                f"OuroModel currently only supports pipeline parallelism size 1, got pp_size={pp_size}."
            )

        self.config = config
        self.vocab_size = config.vocab_size
        self.total_ut_steps = int(getattr(config, "total_ut_steps", 4))
        if self.total_ut_steps < 1:
            raise ValueError(
                f"OuroModel requires total_ut_steps >= 1, got {self.total_ut_steps}."
            )

        layer_types = getattr(config, "layer_types", None) or []
        if "sliding_attention" in layer_types and self.total_ut_steps > 1:
            raise ValueError(
                "OuroModel does not yet support sliding_attention combined with total_ut_steps > 1."
            )

        self.early_exit_step = getattr(config, "early_exit_step", None)
        if self.early_exit_step is not None and not (
            0 <= self.early_exit_step < self.total_ut_steps
        ):
            raise ValueError(
                f"OuroModel requires 0 <= early_exit_step < total_ut_steps "
                f"({self.total_ut_steps}), got {self.early_exit_step}."
            )
        self.early_exit_threshold = getattr(config, "early_exit_threshold", None)

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )

        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self.layers = make_layers(
            config.num_hidden_layers,
            lambda idx, prefix: OuroDecoderLayer(
                config=config,
                layer_id=idx,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=add_prefix("layers", prefix),
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Replicated across TP ranks because post-norm hidden states are all-reduced.
        self.early_exit_gate = nn.Linear(config.hidden_size, 1, bias=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_embeds is not None:
            hidden_states = input_embeds
        else:
            hidden_states = self.embed_tokens(input_ids)

        selected_hidden: torch.Tensor | None = None
        remaining_prob: torch.Tensor | None = None
        cum_prob: torch.Tensor | None = None
        has_exited: torch.Tensor | None = None

        use_gate_exit = (
            self.early_exit_step is None and self.early_exit_threshold is not None
        )

        # Match HF OuroModel: run all total_ut_steps so every virtual KV slot is
        # populated consistently across decode steps, applying self.norm at the
        # end of each UT step.
        for ut_idx in range(self.total_ut_steps):
            residual: torch.Tensor | None = None
            for layer in self.layers:
                hidden_states, residual = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                    residual=residual,
                    ut_idx=ut_idx,
                )
            hidden_states, _ = self.norm(hidden_states, residual)

            if self.early_exit_step is not None and ut_idx == self.early_exit_step:
                # Clone so subsequent UT steps' in-place fused RMSNorm cannot overwrite it.
                selected_hidden = hidden_states.clone()
            elif use_gate_exit:
                gate_logit = self.early_exit_gate(hidden_states).squeeze(-1)
                remaining_prob, cum_prob, has_exited, selected_hidden = (
                    _select_exit_step_hidden(
                        hidden_states=hidden_states,
                        gate_logit=gate_logit,
                        ut_idx=ut_idx,
                        total_ut_steps=self.total_ut_steps,
                        exit_threshold=float(self.early_exit_threshold),
                        remaining_prob=remaining_prob,
                        cum_prob=cum_prob,
                        has_exited=has_exited,
                        selected_hidden=selected_hidden,
                    )
                )

        return selected_hidden if selected_hidden is not None else hidden_states


class OuroForCausalLM(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config

        self.model = OuroModel(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
        )

        if config.tie_word_embeddings:
            self.lm_head = self.model.embed_tokens
        else:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=add_prefix("lm_head", prefix),
            )

        self.logits_processor = LogitsProcessor(config)

    @property
    def start_layer(self) -> int:
        return self.model.start_layer

    @property
    def end_layer(self) -> int:
        return self.model.end_layer

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        del self.model.embed_tokens.weight
        del self.lm_head.weight
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
    ):
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        params_dict = dict(self.named_parameters())

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if self.config.tie_word_embeddings and "lm_head.weight" in name:
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                if mapped_name.endswith(".bias") and mapped_name not in params_dict:
                    break
                if mapped_name in params_dict:
                    param = params_dict[mapped_name]
                    weight_loader = param.weight_loader
                    weight_loader(param, loaded_weight, shard_id)
                else:
                    logger.warning(f"Parameter {mapped_name} not found in params_dict")
                break
            else:
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if name in params_dict:
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                else:
                    logger.warning(f"Parameter {name} not found in params_dict")


EntryClass = OuroForCausalLM
