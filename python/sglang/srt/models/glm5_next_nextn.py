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

from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_gfx95_supported, is_hip, is_npu
from sglang.srt.utils.aiter import aiter_moe_advertises_block_fp8_clamp

logger = logging.getLogger(__name__)

_is_gfx95 = is_hip() and is_gfx95_supported()


class Glm5NextForConditionalGenerationNextN(DeepseekV3ForCausalLMNextN):
    supports_pd_decode_metadata_only_mm_inputs = True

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
        reason = Glm5NextForConditionalGeneration.shared_experts_fusion_disable_reason(
            hf_config, quant_config
        )
        if reason is not None:
            return reason
        # The target's gate skips the clamp check for Quark MXFP4, but that
        # checkpoint keeps the draft layer's experts in block FP8. As there, fusion
        # under expert parallelism does not run this check.
        parallel = get_parallel()
        if (
            parallel.tp_size == 2
            and parallel.moe_ep_size == 1
            and not aiter_moe_advertises_block_fp8_clamp()
        ):
            return (
                "HIP shared experts fusion of the NextN draft at TP2 without expert "
                "parallelism requires an AITER build that advertises a block-FP8 "
                "clamp at swiglu_limit."
            )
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
        nextn_layer_pattern = f"model.layers.{config.num_hidden_layers}.*"
        if nextn_layer_pattern in ignored:
            logger.warning(
                "GLM5 NextN layer %s is checkpoint-declared unquantized; "
                "using BF16 draft modules",
                nextn_layer_pattern,
            )
            return None
        return super()._resolve_nextn_quant_config(config, quant_config)

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__(
            getattr(config, "text_config", config),
            quant_config=quant_config,
            prefix=prefix,
        )
        self.visual = None
        if (
            is_npu()
            and getattr(quant_config, "requested_kv_cache_dtype", None) == "hif8"
        ):
            from sglang.srt.hardware_backend.npu.modules.deepseek_v2_attention_mla_npu import (
                init_hif8_nextn_kv,
            )

            init_hif8_nextn_kv(self.model.decoder.self_attn, self.config, quant_config)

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
