# Copyright 2023-2024 SGLang Team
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

import logging

import torch

from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.utils import is_gfx95_supported

logger = logging.getLogger(__name__)

_is_gfx95 = is_gfx95_supported()


class Glm5NextForConditionalGenerationNextN(DeepseekV3ForCausalLMNextN):
    supports_pd_decode_metadata_only_mm_inputs = True

    def prepare_cp_inputs(self, forward_batch, **kwargs):
        # The worker has rotated the target's multimodal embeddings per request.
        # Fill each appended token while indices still address full sequences,
        # then let the runner shard embeddings and target states together.
        input_embeds = self.model.embed_input_ids(
            forward_batch.input_ids, forward_batch
        )
        positions = (
            forward_batch.mrope_positions
            if self.is_mrope_enabled
            else forward_batch.positions
        )
        return input_embeds, positions, {}

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        pp_proxy_tensors=None,
    ):
        if self.is_mrope_enabled:
            positions = forward_batch.mrope_positions
        return super().forward(input_ids, positions, forward_batch, pp_proxy_tensors)

    @classmethod
    def get_hf_to_sglang_mapper(cls, config) -> WeightsMapper:
        text_config = getattr(config, "text_config", config)
        n = text_config.num_hidden_layers
        # lookups arrive as checkpoint and normalized names, so every rule has both forms
        draft_rules: dict[str, str] = {}
        for ckpt_prefix in (f"model.language_model.layers.{n}", f"model.layers.{n}"):
            # eh_proj/enorm/hnorm sit beside the block under `model`, not in `decoder`
            draft_rules[f"{ckpt_prefix}.eh_proj"] = "model.eh_proj"
            draft_rules[f"{ckpt_prefix}.enorm"] = "model.enorm"
            draft_rules[f"{ckpt_prefix}.hnorm"] = "model.hnorm"
            draft_rules[ckpt_prefix] = "model.decoder"
        # target rules still normalize the non-draft layers and vision tower in `exclude`
        return Glm5NextForConditionalGeneration.hf_to_sglang_mapper | WeightsMapper(
            orig_to_new_substr=draft_rules,
        )

    @classmethod
    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
        if not _is_gfx95:
            return super().shared_experts_fusion_disable_reason(hf_config, quant_config)
        reason = Glm5NextForConditionalGeneration.shared_experts_fusion_disable_reason(
            hf_config, quant_config
        )
        if reason:
            return reason
        text_config = getattr(hf_config, "text_config", hf_config)
        n = text_config.num_hidden_layers
        raw = getattr(hf_config, "quantization_config", None) or {}
        if hasattr(raw, "to_dict"):
            raw = raw.to_dict()
        ignored = raw.get("ignore", []) if isinstance(raw, dict) else []
        if f"model.layers.{n}.*" in ignored:
            return "The NextN layer is unquantized while the target's experts are not."
        if quant_config is not None:
            ignored_layers = getattr(quant_config, "ignored_layers", None) or []
            packed_mapping = getattr(quant_config, "packed_modules_mapping", {})
            for module in ("experts", "shared_experts"):
                if is_layer_skipped(
                    f"model.layers.{n}.mlp.{module}", ignored_layers, packed_mapping
                ):
                    return "The NextN layer's routed and shared experts use different layouts."
        return None

    @classmethod
    def num_fusable_shared_experts(cls, hf_config) -> int:
        if not _is_gfx95:
            return super().num_fusable_shared_experts(hf_config)
        text_config = getattr(hf_config, "text_config", hf_config)
        assert text_config.n_shared_experts == 1, (
            f"Only 1 fused shared expert is supported for {cls.__name__}"
        )
        return text_config.n_shared_experts

    def _resolve_nextn_quant_config(self, config, quant_config):
        """Mixed checkpoints list the BF16 NextN block in ``quantization_config.ignore``;
        inheriting global FP8 quantization would corrupt its QKV weights."""
        raw_quant_config = getattr(config, "quantization_config", None) or {}
        if hasattr(raw_quant_config, "to_dict"):
            raw_quant_config = raw_quant_config.to_dict()
        ignored = (
            raw_quant_config.get("ignore", [])
            if isinstance(raw_quant_config, dict)
            else []
        )
        layer_ids = {
            config.num_hidden_layers,
            getattr(config, "loop_physical_num_hidden_layers", None),
        } - {None}
        nextn_ignore_patterns = {
            f"{prefix}.{idx}.*"
            for prefix in ("model.layers", "model.language_model.layers")
            for idx in layer_ids
        }
        matched = sorted(nextn_ignore_patterns & set(ignored))
        if matched:
            logger.warning(
                "GLM5 NextN layer %s is checkpoint-declared unquantized; "
                "using BF16 draft modules",
                matched[0],
            )
            return None
        return super()._resolve_nextn_quant_config(config, quant_config)

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        text_config = getattr(config, "text_config", config)
        super().__init__(
            text_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.visual = None
        self.is_mrope_enabled = not bool(
            getattr(config, "language_model_only", False)
            or getattr(text_config, "language_model_only", False)
        ) and "mrope_section" in (self.config.rope_scaling or {})

    def load_weights(self, weights):
        if not hasattr(self, "fuse_qkv_a_proj"):
            self.fuse_qkv_a_proj = getattr(self.config, "q_lora_rank", None) is not None
        layer_id = self.config.num_hidden_layers
        layer_prefixes = (
            f"model.layers.{layer_id}.",
            f"model.language_model.layers.{layer_id}.",
        )
        nextn_weights = (
            (name, weight)
            for name, weight in weights
            if name.startswith(layer_prefixes)
        )
        return Glm5NextForConditionalGeneration.load_weights(
            self, nextn_weights, is_nextn=True
        )


EntryClass = [Glm5NextForConditionalGenerationNextN]
