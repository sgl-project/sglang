# Copyright 2025 Qwen Team
# Copyright 2025 SGLang Team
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
"""Inference-only Qwen3-VL model compatible with HuggingFace weights."""

import logging
import re
from functools import cached_property
from typing import Iterable, Optional, Tuple, Union

import torch
import torch.nn as nn

from sglang.srt.configs.qwen3_vl import Qwen3VLMoeConfig, Qwen3VLMoeTextConfig
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils import get_layer_id
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.auto_loader import VL_STACKED_MAPPING
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3_moe import Qwen3MoeDecoderLayer, Qwen3MoeModel
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.utils import unquantize_router_if_stored_so
from sglang.srt.runtime_context import get_exec

logger = logging.getLogger(__name__)


class Qwen3MoeLLMModel(Qwen3MoeModel):
    def __init__(
        self,
        *,
        config: Qwen3VLMoeTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        decoder_layer_type=Qwen3MoeDecoderLayer,
    ):
        super().__init__(
            config=config,
            quant_config=quant_config,
            prefix=prefix,
            decoder_layer_type=decoder_layer_type,
        )
        self.hidden_size = config.hidden_size
        # Currently, we use 3 as len(config.vision_config.deepstack_visual_indexes) is not directly accessible here.
        # This approach follows the original implementation.
        # TODO: make config of type Qwen3VLMoeConfig, so that we can directly obtain deepstack_visual_indexes.
        self.deepstack_embed_to_decoder_layer = range(3)
        # Use HF deepstack order only if rl_on_policy_target is set;
        # otherwise, retain original order for inference accuracy.
        self.use_hf_deepstack_order = (
            get_exec().deterministic.rl_on_policy_target is not None
        )

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def get_deepstack_embeds(
        self, layer_idx: int, input_deepstack_embeds: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Get deepstack embeddings for a given layer index, or None if not applicable."""
        if (
            input_deepstack_embeds is None
            or layer_idx not in self.deepstack_embed_to_decoder_layer
        ):
            return None
        sep = self.hidden_size * layer_idx
        return input_deepstack_embeds[:, sep : sep + self.hidden_size]

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        input_deepstack_embeds: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        if self.pp_group.is_first_rank:
            if input_embeds is None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                hidden_states = input_embeds
            residual_batch.start(forward_batch)
        else:
            assert pp_proxy_tensors is not None
            hidden_states = self.layers[self.start_layer].attn_boundary.from_pp(
                pp_proxy_tensors, forward_batch
            )

        aux_hidden_states = AuxHiddenStateList()
        for layer_idx, layer in enumerate(
            self.layers[self.start_layer : self.end_layer]
        ):
            layer_idx += self.start_layer

            if self.use_hf_deepstack_order:
                # HF-order path (RL on-policy / FSDP). SGLang applies residual at the START of the
                # next layer, so to match HF's (hidden_states + residual) + deepstack, deepstack for
                # the previous layer is added after residual via post_residual_addition.
                deepstack_embeds = self.get_deepstack_embeds(
                    layer_idx - 1, input_deepstack_embeds
                )
                hidden_states = layer(
                    positions,
                    hidden_states,
                    forward_batch,
                    post_residual_addition=deepstack_embeds,
                    capture_output=aux_hidden_states.capture
                    if layer_idx in self.layers_to_capture
                    else None,
                )
            else:
                # Inference path: add deepstack directly to hidden_states at the end of the layer
                # (original, grounding-correct order).
                hidden_states = layer(
                    positions,
                    hidden_states,
                    forward_batch,
                    capture_output=aux_hidden_states.capture
                    if layer_idx in self.layers_to_capture
                    else None,
                )
                if (
                    input_deepstack_embeds is not None
                    and layer_idx in self.deepstack_embed_to_decoder_layer
                ):
                    sep = self.hidden_size * layer_idx
                    hidden_states = residual_batch.add_to_output(
                        hidden_states,
                        forward_batch,
                        input_deepstack_embeds[:, sep : sep + self.hidden_size],
                    )

        # Handle deepstack for the last processed layer (HF-order path only).
        last_deepstack = (
            self.get_deepstack_embeds(self.end_layer - 1, input_deepstack_embeds)
            if self.use_hf_deepstack_order
            else None
        )

        if not self.pp_group.is_last_rank:
            return residual_batch.to_pp(hidden_states, forward_batch)
        else:
            hidden_states = residual_batch.final_norm(
                hidden_states,
                forward_batch,
                self.norm,
                post_residual_addition=last_deepstack,
                skip_empty=True,
            )

        if len(aux_hidden_states) == 0:
            return hidden_states

        return hidden_states, aux_hidden_states


class Qwen3MoeWeightLoader:
    """Route VL and Omni checkpoint tensors without assuming one MoE layout per file."""

    _stacked = VL_STACKED_MAPPING
    _optional = (
        ".bias",
        "_bias",
        ".k_scale",
        "_k_scale",
        ".v_scale",
        "_v_scale",
        ".weight_scale",
        "_weight_scale",
        ".input_scale",
        "_input_scale",
    )
    _expert = re.compile(r"experts\.\d+\.[^.]+\.")

    def __init__(
        self, model: nn.Module, num_experts: int, *, skip_missing_experts: bool = False
    ):
        self.model = model
        self.params = dict(model.named_parameters())
        self.skip_missing_experts = skip_missing_experts
        self.num_experts = num_experts

    @cached_property
    def _expert_mapping(self):
        # fused checkpoints never need the per-expert table
        return {
            source: (target, expert_id, shard)
            for target, source, expert_id, shard in FusedMoE.make_expert_params_mapping(
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=self.num_experts,
            )
        }

    def load_stacked(self, name: str, weight: torch.Tensor, shard_id: str) -> None:
        FusedMoE.load_stacked_expert_weights(self.params[name], weight, name, shard_id)

    def _load_expert(self, name: str, weight: torch.Tensor) -> bool:
        if "experts.gate_up_proj" in name:
            target = name.replace("experts.gate_up_proj", "experts.w13_weight")
            gate, up = weight.transpose(-1, -2).chunk(2, dim=-2)
            self.load_stacked(target, gate, "w1")
            self.load_stacked(target, up, "w3")
            return True
        if "experts.down_proj" in name:
            target = name.replace("experts.down_proj", "experts.w2_weight")
            self.load_stacked(target, weight.transpose(-1, -2), "w2")
            return True

        match = self._expert.search(name)
        if not match or match[0] not in self._expert_mapping:
            return False
        target, expert_id, shard = self._expert_mapping[match[0]]
        name = name.replace(match[0], target)
        if name not in self.params and (
            self.skip_missing_experts or name.endswith(self._optional)
        ):
            return True
        param = self.params[name]
        param.weight_loader(param, weight, name, shard_id=shard, expert_id=expert_id)
        return True

    def load(
        self, name: str, weight: torch.Tensor, *, encoder_only: bool = False
    ) -> Optional[str]:
        """Return the missing parameter name only when the caller should report it."""
        name = name.replace("model.language_model.", "model.")
        if "visual" in name:
            name = name.replace("model.visual.", "visual.")
        elif "mlp.experts" in name:
            # expert gate/up must not go through the dense gate_up mapping
            if not encoder_only and self._load_expert(name, weight):
                return None
        else:
            target = self._stacked.try_load(name, weight, self.params)
            if target is not None:
                if target in self.params or target.endswith(self._optional):
                    return None
                return target

        if "visual" in name or "audio_tower" in name:
            name = name.replace("attn.qkv.", "attn.qkv_proj.")
        unquantize_router_if_stored_so(
            self.model, name, weight, self.params, (".mlp.gate",)
        )
        param = self.params.get(name)
        if param is None:
            return None if name.endswith(self._optional) else name
        try:
            loader = param.weight_loader
        except AttributeError:
            loader = default_weight_loader
        loader(param, weight)
        return None


class Qwen3VLMoeForConditionalGeneration(Qwen3VLForConditionalGeneration):
    def __init__(
        self,
        config: Qwen3VLMoeConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        language_model_cls=Qwen3MoeLLMModel,
    ):
        super().__init__(config, quant_config, prefix, language_model_cls)

    _lora_pattern_moe = re.compile(
        r"^(?:model\.layers\.(\d+)\.(?:self_attn\.(?:qkv_proj|o_proj)|mlp\.experts)|lm_head|model\.embed_tokens)$"
    )

    def should_apply_lora(self, module_name: str) -> bool:
        return bool(self._lora_pattern_moe.match(module_name))

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        loader = Qwen3MoeWeightLoader(self, self.config.num_experts)
        encoder_only = self.config.encoder_only
        for name, weight in weights:
            if "visual" in name and self.visual is None:
                continue
            if not encoder_only and "visual" not in name:
                layer = get_layer_id(name)
                if (
                    layer is not None
                    and hasattr(self, "model")
                    and hasattr(self.model, "start_layer")
                    and not self.model.start_layer <= layer < self.model.end_layer
                ):
                    continue

            missing = loader.load(name, weight, encoder_only=encoder_only)
            if missing and not (encoder_only or self.config.language_only):
                logger.warning("Parameter %s not found in params_dict", missing)

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return ModelConfigForExpertLocation(
            num_layers=config.text_config.num_hidden_layers,
            num_logical_experts=config.text_config.num_experts,
            num_groups=None,
        )


EntryClass = Qwen3VLMoeForConditionalGeneration
