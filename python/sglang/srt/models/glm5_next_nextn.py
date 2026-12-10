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

from sglang.srt.environ import envs
from sglang.srt.layers.moe import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.utils import is_gfx95_supported, is_hip

logger = logging.getLogger(__name__)

_is_gfx95 = is_hip() and is_gfx95_supported()


def _moe_runs_on_aiter() -> bool:
    backend = get_moe_runner_backend()
    return backend.is_aiter() or (
        backend.is_auto() and get_moe_a2a_backend().supports_aiter()
    )


class Glm5NextForConditionalGenerationNextN(DeepseekV3ForCausalLMNextN):
    def prepare_cp_inputs(self, forward_batch, **kwargs):
        # The worker has rotated the target's multimodal embeddings per request.
        # Fill each appended token while indices still address full sequences,
        # then let the runner shard embeddings and target states together.
        input_embeds = self.model.embed_input_ids(
            forward_batch.input_ids, forward_batch
        )
        return input_embeds, forward_batch.positions, {}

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
        return Glm5NextForConditionalGeneration.shared_experts_fusion_disable_reason(
            hf_config, quant_config
        )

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
        nextn_layer_pattern = f"model.layers.{config.num_hidden_layers}.*"
        if nextn_layer_pattern in ignored:
            logger.warning(
                "GLM5 NextN layer %s is checkpoint-declared unquantized; "
                "using BF16 draft modules",
                nextn_layer_pattern,
            )
            return None
        quant_config = super()._resolve_nextn_quant_config(config, quant_config)
        if self._experts_as_mxfp4(config, quant_config):
            logger.info("GLM5 NextN: block-FP8 experts run as MXFP4, as the target's")
            quant_config = quant_config.with_block_fp8_moe_as_mxfp4()
        return quant_config

    @staticmethod
    def _experts_as_mxfp4(config, quant_config) -> bool:
        """Run the draft's block-FP8 experts as MXFP4 when the target's routed experts
        are MXFP4 on AITER (gfx950)."""
        return (
            _is_gfx95
            and envs.SGLANG_USE_AITER.get()
            and quant_config is not None
            and quant_config.get_name() == "quark"
            and _moe_runs_on_aiter()
            and quant_config.moe_layer_is_mx_fp4(
                f"model.layers.{config.first_k_dense_replace}.mlp.experts"
            )
        )

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__(
            getattr(config, "text_config", config),
            quant_config=quant_config,
            prefix=prefix,
        )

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
        result = Glm5NextForConditionalGeneration.load_weights(
            self, nextn_weights, is_nextn=True
        )
        # Weight-loading unit tests run this unbound on a stand-in without lm_head.
        if isinstance(self, Glm5NextForConditionalGenerationNextN):
            self._refresh_fp8_lm_head()
        return result

    def post_load_weights(self, is_nextn=True, weight_names=None):
        super().post_load_weights(is_nextn=is_nextn, weight_names=weight_names)
        self._refresh_fp8_lm_head()

    def set_embed_and_head(self, embed, head):
        super().set_embed_and_head(embed, head)
        self._refresh_fp8_lm_head()

    def _refresh_fp8_lm_head(self):
        weight = self.lm_head.weight
        if (
            _is_gfx95
            and envs.SGLANG_USE_AITER.get()
            and weight.dim() == 2
            and weight.dtype == torch.bfloat16
        ):
            self.logits_processor.set_fp8_lm_head(weight)


EntryClass = [Glm5NextForConditionalGenerationNextN]
