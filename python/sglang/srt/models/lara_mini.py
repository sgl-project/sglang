"""Inference-only Lara Mini model: Gated DeltaNet, sliding-window and NoPE global
attention layers, each followed by a MoE with an ungated shared expert."""

from collections.abc import Iterable
from typing import Optional

import torch
from torch import nn

from sglang.srt.configs.lara_mini import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    SLIDING_ATTENTION,
    LaraMiniConfig,
)
from sglang.srt.hf_transformers import get_rope_config
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateAccumulator
from sglang.srt.layers.layer_boundary import append_stages, declare_attn, declare_ffn
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.qk_norm import apply_qk_norm
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils import get_layer_id
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen2_moe import Qwen2MoeMLP
from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
from sglang.srt.models.qwen3_moe import (
    Qwen3MoeAttention,
    Qwen3MoeForCausalLM,
    Qwen3MoeModel,
    Qwen3MoeSparseMoeBlock,
)


class LaraMiniAttention(Qwen3MoeAttention):
    """Qwen3-MoE attention that applies no positional encoding on the global layers."""

    def __init__(self, *, skip_rope: bool, **kwargs) -> None:
        super().__init__(**kwargs)
        self.skip_rope = skip_rope

    def apply_qk_norm_rope(self, qkv, positions, forward_batch):
        if not self.skip_rope:
            return super().apply_qk_norm_rope(qkv, positions, forward_batch)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = apply_qk_norm(
            q=q,
            k=k,
            q_norm=self.q_norm,
            k_norm=self.k_norm,
            head_dim=self.head_dim,
            alt_stream=self.alt_stream,
        )
        # No positions: RadixAttention applies no RoPE.
        return q, k, v, None


class LaraMiniRouter(ReplicatedLinear):
    """Router with float32 weights and logits, as the model was trained."""

    def forward(self, hidden_states: torch.Tensor):
        return super().forward(hidden_states.float())


class LaraMiniSparseMoeBlock(Qwen3MoeSparseMoeBlock):
    def __init__(
        self,
        layer_id: int,
        config: LaraMiniConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            layer_id=layer_id, config=config, quant_config=quant_config, prefix=prefix
        )
        # Replaces the base block's bf16 router.
        self.gate = LaraMiniRouter(
            config.hidden_size,
            config.num_experts,
            bias=False,
            params_dtype=torch.float32,
            prefix=add_prefix("gate", prefix),
        )
        # All-to-all dispatch returns combined rows and skips the TP all-reduce, so the
        # shared expert is then whole on every rank.
        a2a_backend = get_moe_a2a_backend()
        is_replicated = (
            a2a_backend.is_deepep()
            or a2a_backend.is_deepep_v2()
            or a2a_backend.is_mori()
            or a2a_backend.is_flashinfer()
            or a2a_backend.is_flashinfer_megamoe()
            or a2a_backend.is_megamoe()
            or a2a_backend.is_ascend_ops()
            or a2a_backend.is_ascend_fuseep()
        )
        self.shared_expert = Qwen2MoeMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.shared_expert_intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            reduce_results=False,
            prefix=add_prefix("shared_expert", prefix),
            **(dict(parallel_group="replicated") if is_replicated else {}),
        )

    def _make_topk(
        self, config: LaraMiniConfig, layer_id: int, norm_topk_prob: bool
    ) -> TopK:
        # Route here on the fp32 logits: in-kernel routing rounds them to bf16.
        return TopK(
            top_k=config.num_experts_per_tok,
            renormalize=norm_topk_prob,
            use_grouped_topk=False,
            layer_id=layer_id,
            output_format=TopKOutputFormat.STANDARD,
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: Optional[ForwardBatch] = None
    ) -> torch.Tensor:
        # Before the routed experts, which may update hidden_states in place.
        shared_output = self.shared_expert(hidden_states)
        return super().forward(hidden_states, forward_batch) + shared_output


class LaraMiniDecoderLayer(nn.Module):
    def __init__(
        self,
        config: LaraMiniConfig,
        layer_id: int,
        start_layer: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.is_linear_attention = config.layer_types[layer_id] == LINEAR_ATTENTION
        if self.is_linear_attention:
            self.linear_attn = Qwen3_5GatedDeltaNet(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                alt_stream=alt_stream,
                prefix=add_prefix("linear_attn", prefix),
            )
        else:
            self.self_attn = self._make_attention(
                config=config,
                layer_id=layer_id,
                start_layer=start_layer,
                quant_config=quant_config,
                prefix=add_prefix("self_attn", prefix),
                alt_stream=alt_stream,
            )
        self.mlp = LaraMiniSparseMoeBlock(
            layer_id=layer_id,
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        attn, ffn = self.stage_facts(config, layer_id)
        self.attn_boundary, self.ffn_boundary = append_stages(
            (attn, self.input_layernorm),
            (ffn, self.post_attention_layernorm),
        )

    @staticmethod
    def _make_attention(
        *,
        config: LaraMiniConfig,
        layer_id: int,
        start_layer: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        alt_stream: Optional[torch.cuda.Stream],
    ) -> LaraMiniAttention:
        layer_type = config.layer_types[layer_id]
        rope_theta, rope_scaling = get_rope_config(config)
        return LaraMiniAttention(
            skip_rope=layer_type == FULL_ATTENTION,
            # HF's window counts the current token; SGLang's is the max q-kv distance.
            sliding_window_size=(
                config.sliding_window - 1 if layer_type == SLIDING_ATTENTION else -1
            ),
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            layer_id=layer_id,
            start_layer=start_layer,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=config.max_position_embeddings,
            head_dim=config.head_dim,
            rms_norm_eps=config.rms_norm_eps,
            attention_bias=config.attention_bias,
            config=config,
            quant_config=quant_config,
            prefix=prefix,
            alt_stream=alt_stream,
        )

    @staticmethod
    def stage_facts(config: LaraMiniConfig, layer_id: int):
        return (
            declare_attn(),
            declare_ffn(sparse=True, next_layer_sparse=True),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        captured_last_layer_outputs: Optional[AuxHiddenStateAccumulator] = None,
        capture_output=None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = self.attn_boundary.prepare(
            hidden_states,
            forward_batch,
            capture_gathered=captured_last_layer_outputs,
            capture=capture_output,
            **kwargs,
        )
        if hidden_states.shape[0] != 0:
            if self.is_linear_attention:
                hidden_states = self.linear_attn(hidden_states, forward_batch)
            else:
                hidden_states = self.self_attn(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                )
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        hidden_states = self.mlp(hidden_states, forward_batch)
        return self.ffn_boundary.finish(hidden_states, forward_batch)


class LaraMiniModel(Qwen3MoeModel):
    def __init__(
        self,
        config: LaraMiniConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config,
            quant_config=quant_config,
            prefix=prefix,
            decoder_layer_type=LaraMiniDecoderLayer,
        )


class LaraMiniForCausalLM(Qwen3MoeForCausalLM):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    model_cls = LaraMiniModel

    def __init__(
        self,
        config: LaraMiniConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        # Under PP the head is a copy, on another rank than the embedding.
        if self.pp_group.world_size == 1 and config.tie_word_embeddings:
            self.lm_head = self.model.embed_tokens

    def get_attention_sliding_window_size(self) -> int:
        return self.config.sliding_window - 1

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        stacked_params_mapping = [
            # (param_name, weight_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        params_dict = dict(self.named_parameters())
        tied_lm_head = (
            self.config.tie_word_embeddings
            and self.pp_group.is_last_rank
            and "lm_head.weight" in params_dict
        )
        for name, loaded_weight in weights:
            if self.config.tie_word_embeddings and name == "lm_head.weight":
                continue
            if tied_lm_head and name == "model.embed_tokens.weight":
                self._load_param(params_dict, "lm_head.weight", loaded_weight)
            if not self._is_on_this_pp_stage(name):
                continue
            if name.endswith(".linear_attn.in_proj.weight"):
                self._load_gdn_in_proj(params_dict, name, loaded_weight)
                continue
            if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
                self._load_fused_experts(params_dict, name, loaded_weight)
                continue
            name = name.replace(".linear_attn.out_norm.", ".linear_attn.norm.")
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name in name:
                    name = name.replace(weight_name, param_name)
                    self._load_param(params_dict, name, loaded_weight, shard_id)
                    break
            else:
                self._load_param(params_dict, name, loaded_weight)

    def _is_on_this_pp_stage(self, name: str) -> bool:
        layer_id = get_layer_id(name)
        if layer_id is not None:
            return self.start_layer <= layer_id < self.end_layer
        if name.startswith("model.embed_tokens."):
            return self.pp_group.is_first_rank
        return self.pp_group.is_last_rank

    def _load_param(self, params_dict, name, loaded_weight, *shard_args) -> None:
        if name not in params_dict:
            raise ValueError(f"Unexpected Lara Mini weight: {name}")
        param = params_dict[name]
        weight_loader = getattr(param, "weight_loader", default_weight_loader)
        weight_loader(param, loaded_weight, *shard_args)

    def _load_gdn_in_proj(self, params_dict, name, loaded_weight) -> None:
        # The checkpoint fuses the GDN input projections: rows [q | k | v | z | b | a].
        ba_size = 2 * self.config.linear_num_value_heads
        qkvz, ba = loaded_weight.split(
            [loaded_weight.shape[0] - ba_size, ba_size], dim=0
        )
        qkvz_name = name.replace(".in_proj.", ".in_proj_qkvz.")
        ba_name = name.replace(".in_proj.", ".in_proj_ba.")
        self._load_param(params_dict, qkvz_name, qkvz, (0, 1, 2, 3))
        self._load_param(params_dict, ba_name, ba, (0, 1))

    def _load_fused_experts(self, params_dict, name, loaded_weight) -> None:
        # Stacked: gate_up_proj [E, 2I, H], gate rows first; down_proj [E, H, I].
        if name.endswith(".gate_up_proj"):
            param_name = name.replace(".experts.gate_up_proj", ".experts.w13_weight")
            gate, up = loaded_weight.chunk(2, dim=-2)
            shards = (("w1", gate), ("w3", up))
        else:
            param_name = name.replace(".experts.down_proj", ".experts.w2_weight")
            shards = (("w2", loaded_weight),)
        if param_name not in params_dict:
            raise ValueError(f"Unexpected Lara Mini weight: {name}")
        param = params_dict[param_name]
        # The loader skips experts that live on other EP ranks.
        for shard_id, weight in shards:
            for expert_id in range(self.config.num_experts):
                param.weight_loader(
                    param, weight[expert_id], param_name, shard_id, expert_id
                )


EntryClass = LaraMiniForCausalLM
