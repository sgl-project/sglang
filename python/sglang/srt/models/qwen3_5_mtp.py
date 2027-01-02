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

"""Inference-only Qwen3_5 MTP model."""

import copy
import logging
from collections import Counter, defaultdict
from contextlib import ExitStack
from typing import Iterable, Optional, Tuple

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.configs.model_execution import target_model_quantization
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.utils import get_num_fused_shared_experts
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.auto_loader import STANDARD_STACKED_MAPPING
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from sglang.srt.models.qwen3_5 import QWEN3_5_KV_SCALE_MAPPER, Qwen3_5ForCausalLM
from sglang.srt.models.utils import (
    _SHARED_MTP_PREFIXES,
    begin_mtp_full_weight_load,
    record_mtp_loaded_weights,
    validate_mtp_loaded_weights,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_parallel,
    get_spec,
)
from sglang.srt.utils import is_npu

logger = logging.getLogger(__name__)

_is_npu = is_npu()


def _mtp_quant_config(quant_config):
    """The quantization the MTP module itself is built with.

    The MTP module often ships unquantized even though the target checkpoint is
    quantized; the loader's fusion gate has to see the same normalization the
    constructor applies, or it would answer for the target's quantization.
    """
    # Serialized Qwen3.5 ModelOpt checkpoints keep embedded MTP weights in
    # BF16. Disable quantization for those checkpoints; non-serialized
    # modelopt_fp4 still converts MoE expert weights on load.
    if quant_config and quant_config.get_name() == "modelopt_mixed":
        # MIXED_PRECISION lists mtp.* layers only when the MTP head is quantized.
        if any(name.startswith("mtp.") for name in quant_config.quantized_layers):
            return quant_config
        return None
    if quant_config and (
        quant_config.get_name() == "modelopt_fp4"
        and quant_config.is_checkpoint_nvfp4_serialized
    ):
        return None
    if is_npu() and get_spec().speculative_draft_model_quantization is None:
        return None
    # Some Quark-quantized Qwen3.5 MXFP4 checkpoints ship the MTP module
    # entirely in bf16, listing every `mtp.*` layer under the quantization
    # exclude list. Skip quantization for those so linear/MoE weight loaders
    # allocate bf16 shapes (see sgl-project/sglang#23146).
    #
    # Others are mixed: the routed experts stay MXFP4 while attention, the
    # shared expert and fc are excluded. Skipping there would make the MoE
    # loader allocate bf16 experts that the MXFP4 checkpoint shards no longer
    # fit. The routed experts are the bulk of the draft, so use them as the
    # signal and skip only when they are excluded too; the per-layer
    # exclusions keep the remaining bf16 modules bf16 on their own.
    if quant_config and quant_config.get_name() == "quark":
        mtp_excludes = [
            layer
            for layer in getattr(quant_config, "exclude_layers", [])
            if isinstance(layer, str) and layer.startswith("mtp.")
        ]
        if mtp_excludes and any("mlp.experts" in layer for layer in mtp_excludes):
            return None
    # ModelSlim (NPU) ships the MTP module of an otherwise-quantized checkpoint
    # in bf16: every `mtp.*` entry in quant_model_description.json is "FLOAT".
    # Drop the quant config so the whole draft model -- not just the layers that
    # individually fall back -- takes the unquantized path, including the bf16
    # MoE dispatch overrides in Qwen3_5ForCausalLMMTP.forward().
    if quant_config and quant_config.get_name() == "modelslim":
        quant_description = getattr(quant_config, "quant_description", {})
        mtp_schemes = [
            value
            for key, value in quant_description.items()
            if isinstance(key, str) and key.startswith("mtp.")
        ]
        if mtp_schemes and all(scheme == "FLOAT" for scheme in mtp_schemes):
            logger.info_once(
                "ModelSlim checkpoint stores the MTP module unquantized; "
                "loading the draft model in bf16."
            )
            return None
    return quant_config


_EMBEDDING_WEIGHT_NAMES = (
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
)


class Qwen3_5ForCausalLMMTP(nn.Module):
    @staticmethod
    def is_unused_checkpoint_weight(name: str) -> bool:
        if name in _EMBEDDING_WEIGHT_NAMES:
            return False
        return "rotary_emb.inv_freq" in name or "mtp" not in name

    # The loader reads this off the model class and hands it to the quant
    # config, which needs it to expand fused module names (qkv_proj ->
    # q/k/v_proj) before matching them against an exclude list. Without it an
    # excluded attention projection is not recognised as excluded.
    packed_modules_mapping = Qwen3_5ForCausalLM.packed_modules_mapping

    @staticmethod
    def own_quant_config(hf_config, quant_config):
        return _mtp_quant_config(quant_config)

    shared_experts_appended_by_layer = True

    @staticmethod
    def shared_experts_fusion_disable_reason(hf_config, quant_config):
        return Qwen3_5ForCausalLM.shared_experts_fusion_disable_reason(
            getattr(hf_config, "text_config", hf_config),
            _mtp_quant_config(quant_config),
        )

    @staticmethod
    def num_fusable_shared_experts(hf_config) -> int:
        return Qwen3_5ForCausalLM.num_fusable_shared_experts(
            getattr(hf_config, "text_config", hf_config)
        )

    @staticmethod
    def _is_mrope_enabled(hf_config) -> bool:
        if getattr(hf_config, "language_model_only", False):
            return False
        text_cfg = getattr(hf_config, "text_config", hf_config)
        rope_cfg = getattr(text_cfg, "rope_parameters", None) or getattr(
            text_cfg, "rope_scaling", None
        )
        return "mrope_section" in (rope_cfg or {})

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        self._last_loaded_params: set[str] = set()
        self._last_incomplete_params: set[str] = set()
        quant_config = self.own_quant_config(config, quant_config)

        self.is_mrope_enabled = self._is_mrope_enabled(config)
        self.is_multimodal = hasattr(config, "text_config")
        if self.is_multimodal:
            config = config.text_config

        # Deep-copy so MTP mutations below don't leak into the target's config.
        config = copy.deepcopy(config)

        self.config = config
        self.quant_config = quant_config
        self.pp_group = get_parallel().pp_group
        # A fused shared expert is loaded into routed slot `num_experts`.
        self.num_fused_shared_experts = get_num_fused_shared_experts()

        RMSNorm_cls = GemmaRMSNorm
        self.pre_fc_norm_embedding = RMSNorm_cls(
            config.hidden_size, config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = RMSNorm_cls(config.hidden_size, config.rms_norm_eps)
        mtp_config = copy.deepcopy(config)
        mtp_config.num_hidden_layers = 1
        mtp_config.full_attention_interval = 1
        self.model = Qwen3_5ForCausalLM(
            mtp_config,
            quant_config,
            prefix=add_prefix("mtp", prefix),
            is_nextn=True,
        )
        self.fc = ReplicatedLinear(
            2 * config.hidden_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("mtp.fc", prefix),
        )

        if get_parallel().pp_group.is_last_rank:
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

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        text_config = getattr(config, "text_config", config)
        return ModelConfigForExpertLocation(
            num_layers=text_config.num_hidden_layers,
            num_logical_experts=text_config.num_experts,
            num_groups=None,
        )

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        # A last-stage draft can share only the target lm_head under PP; retain its
        # own embedding for the first-stage half it cannot receive.
        if embed is not None:
            del self.model.embed_tokens.weight
            self.model.embed_tokens.weight = embed
        if head is not None and not self.config.tie_word_embeddings:
            del self.lm_head.weight
            self.lm_head.weight = head
        elif (
            head is not None
            and head.shape[0] != self.model.embed_tokens.weight.shape[0]
        ):
            self.lm_head = nn.Module()
            self.lm_head.weight = head
        current_platform.empty_cache()
        current_platform.synchronize()

    def set_lm_head_from_target(self, target_lm_head):
        if self.config.tie_word_embeddings:
            return

        self.lm_head = target_lm_head

    def supports_npu_last_token_prefill(self, *, kv_cache_dtype: torch.dtype) -> bool:
        from sglang.srt.runtime_context import get_memory

        return (
            _is_npu
            and self.quant_config is None
            and self.config.model_type == "qwen3_5_text"
            and len(self.model.layers) == 1
            and kv_cache_dtype in (torch.float16, torch.bfloat16)
            and not get_memory().enable_unified_memory
            and get_parallel().tp_size == 1
            and get_parallel().pp_size == 1
            and not get_parallel().attn_dp_enabled
            and not get_parallel().enable_prefill_cp
            and not get_parallel().dcp_enabled
        )

    def _npu_last_token_prefill(
        self, input_ids, positions, forward_batch, hidden_states
    ):
        from sglang.srt.model_executor.forward_context import (
            forward_context,
            get_attn_backend,
            get_forward_context,
            get_token_to_kv_pool,
        )
        from sglang.srt.runtime_context import get_forward

        layer = self.model.layers[0]
        normalized = layer.input_layernorm(hidden_states)
        qkv = layer._prepare_qkv_gate(positions, normalized, forward_batch)
        _, k, v, _ = qkv
        pool = get_token_to_kv_pool()
        pool.set_kv_buffer(
            layer.attn,
            forward_batch.out_cache_loc,
            k.reshape(-1, layer.num_kv_heads, layer.head_dim),
            v.reshape(-1, layer.num_kv_heads, layer.head_dim),
            layer.attn.k_scale,
            layer.attn.v_scale,
        )

        # Projection shapes stay identical to the full prefill. In particular,
        # do not change BF16 FC/QKV GEMMs from L rows to L-1 plus one row.
        last = (
            forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
        ).long()
        fb = copy.copy(forward_batch)
        bs = forward_batch.batch_size
        from sglang.srt.model_executor.forward_mode import ForwardMode

        # KV already includes the last position: no speculative draft offset.
        fb.forward_mode = ForwardMode.DECODE
        fb.spec_info = None
        fb.input_ids = input_ids[last]
        fb.positions = positions.index_select(-1, last)
        fb.out_cache_loc = forward_batch.out_cache_loc[last]
        # RoPE is already applied. Decode uses the original KV lengths and
        # only needs the CPU query lengths for Ascend's FIA metadata.
        fb.mrope_positions = None
        fb.extend_num_tokens = bs
        fb.extend_seq_lens = None
        fb.extend_seq_lens_cpu = [1] * bs
        fb.extend_prefix_lens = None
        fb.extend_prefix_lens_cpu = None
        fb.extend_start_loc = None
        fb.global_num_token_non_padded_cpu = bs
        if fb.global_num_token_non_padded is not None:
            fb.global_num_token_non_padded = torch.full_like(
                fb.global_num_token_non_padded, bs
            )
        if fb.num_token_non_padded is not None:
            fb.num_token_non_padded = torch.full_like(fb.num_token_non_padded, bs)
        fb._qwen_mtp_qkv = tuple(
            value[last] if value is not None else None for value in qkv
        )
        get_attn_backend().init_forward_metadata(fb)
        with (
            get_forward().scoped(forward_batch=fb),
            forward_context(get_forward_context(), forward_batch=fb),
        ):
            result = self.model(fb.input_ids, fb.positions, fb, hidden_states[last])
            return self.logits_processor(fb.input_ids, result, self.lm_head, fb)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        exit_stack = ExitStack()
        if (
            is_npu()
            and self.quant_config is None
            and target_model_quantization() is not None
        ):
            # ascend mtp unquant
            exit_stack.enter_context(envs.SGLANG_DEEPEP_BF16_DISPATCH.override(True))
            exit_stack.enter_context(
                envs.DEEP_NORMAL_MODE_USE_INT8_QUANT.override(False)
            )

        try:
            assert input_embeds is None
            input_embeds = forward_batch.mm_input_embeds
            if (
                forward_batch.forward_mode.is_extend()
                and forward_batch.contains_mm_inputs()
                and not forward_batch.forward_mode.is_draft_extend_v2()
            ):
                assert input_embeds is not None
                last_indices = (
                    forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
                ).long()
                input_embeds[last_indices] = self.model.embed_tokens(
                    input_ids[last_indices]
                )

            if input_embeds is None:
                input_embeds = self.model.embed_tokens(input_ids)

            hidden_states = forward_batch.spec_info.hidden_states

            if not forward_batch.forward_mode.is_idle():
                input_embeds = self.pre_fc_norm_embedding(input_embeds)
                hidden_states = self.pre_fc_norm_hidden(hidden_states)
            # Captured prefill gives padded embeddings but real-height target states;
            # place the real rows in an equal-height slot whose padding stays unread.
            if hidden_states.shape[0] != input_embeds.shape[0]:
                rows = min(hidden_states.shape[0], input_embeds.shape[0])
                slot = hidden_states.new_zeros(
                    (input_embeds.shape[0], hidden_states.shape[1])
                )
                slot[:rows] = hidden_states[:rows]
                hidden_states = slot

            hidden_states = torch.cat([input_embeds, hidden_states], dim=-1)

            if forward_batch.forward_mode.is_idle():
                hidden_states = hidden_states.new_zeros(
                    (hidden_states.shape[0], self.config.hidden_size)
                )
            else:
                hidden_states, _ = self.fc(hidden_states)

            if self.is_mrope_enabled and forward_batch.mrope_positions is not None:
                positions = forward_batch.mrope_positions
            if forward_batch._qwen_mtp_last_token_only:
                return self._npu_last_token_prefill(
                    input_ids, positions, forward_batch, hidden_states
                )

            with get_global_expert_distribution_recorder().disable_this_region():
                hidden_states = self.model(
                    input_ids,
                    positions,
                    forward_batch,
                    hidden_states,
                )
        finally:
            exit_stack.close()

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def begin_full_weight_load(self) -> None:
        begin_mtp_full_weight_load(self)

    def mark_full_weight_load_complete(self) -> None:
        self._has_loaded_mtp_weights = True

    def validate_loaded_weights(self) -> None:
        validate_mtp_loaded_weights(self)

    def load_weights(
        self, weights: Iterable[Tuple[str, torch.Tensor]], is_mtp: bool = False
    ) -> set[str]:
        weights = QWEN3_5_KV_SCALE_MAPPER.apply(weights)
        stacked_params_mapping = STANDARD_STACKED_MAPPING.mappings

        # Params for MoE experts (non-fused/fused)
        num_experts = getattr(self.config, "num_experts", None)
        # A fused shared expert lives in routed slot `num_experts`.
        num_fused_shared_experts = self.num_fused_shared_experts
        if num_experts is not None:
            expert_params_mapping = FusedMoE.make_expert_params_mapping(
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=num_experts + num_fused_shared_experts,
            )
        else:
            expert_params_mapping = []

        # Skip loading extra parameters for GPTQ/modelopt models.
        ignore_suffixes = (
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

        # Fused checkpoint tensors: experts.gate_up_proj / experts.down_proj.
        # The checkpoint interleaves these with separate shared-expert tensors,
        # so picking one mapping must not affect the next weight.
        fused_expert_params_mapping = [
            ("experts.w13_weight", "experts.gate_up_proj", 0, "w1"),
            ("experts.w2_weight", "experts.down_proj", 0, "w2"),
        ]

        def load_fused_expert_weights(
            name: str,
            params_dict: dict,
            loaded_weight: torch.Tensor,
            shard_id: str,
        ):
            FusedMoE.load_stacked_expert_weights(
                param=params_dict[name],
                loaded_weight=loaded_weight,
                weight_name=name,
                shard_id=shard_id,
            )
            return True

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        num_parts = Counter(
            m[0] for m in (*stacked_params_mapping, *expert_params_mapping)
        )
        parts = defaultdict(set)
        touched_mtp_param = False

        try:
            for name, loaded_weight in weights:
                # The last-stage MTP draft cannot share the target embedding on PP0.
                # Load the checkpoint embedding into its retained local copy instead
                # of leaving the torch.empty() allocation uninitialized.
                if name in _EMBEDDING_WEIGHT_NAMES:
                    param_name = "model.embed_tokens.weight"
                    if param_name in params_dict:
                        param = params_dict[param_name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                        loaded_params.add(param_name)
                    continue

                if self.is_unused_checkpoint_weight(name):
                    continue

                if name.startswith("mtp."):
                    # Remove the mtp. prefix for processing
                    name = name.replace("mtp.", "model.")

                    name = name.replace("model.fc", "fc")
                    name = name.replace("model.pre_fc", "pre_fc")

                if ".self_attn." in name:
                    name = name.replace(".self_attn", "")
                if is_npu() and ".fa_" in name:
                    name = maybe_remap_kv_scale_name(name, params_dict)
                    if name is None:
                        continue

                if num_fused_shared_experts > 0 and "mlp.shared_expert." in name:
                    # Map mlp.shared_expert.xx_proj to mlp.experts.{num_experts}.xx_proj
                    name = name.replace(
                        "mlp.shared_expert.",
                        f"mlp.experts.{num_experts}.",
                    )

                is_fused_expert = (
                    "experts.gate_up_proj" in name or "experts.down_proj" in name
                )
                current_expert_params_mapping = (
                    fused_expert_params_mapping
                    if is_fused_expert
                    else expert_params_mapping
                )

                # 1) Process stacked parameters (q_proj/k_proj/v_proj & gate_proj/up_proj)
                for param_name, weight_name, shard_id in stacked_params_mapping:
                    # Skip non-matching weights
                    if weight_name not in name:
                        continue

                    # Skip MoE experts.* here, handled separately below
                    if "mlp.experts" in name:
                        continue

                    name_mapped = name.replace(weight_name, param_name)

                    # Skip loading extra parameters for GPTQ/modelopt models.
                    if (
                        name_mapped.endswith(ignore_suffixes)
                        and name_mapped not in params_dict
                    ):
                        continue

                    if name_mapped not in params_dict:
                        continue
                    param = params_dict[name_mapped]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    if not name_mapped.startswith(_SHARED_MTP_PREFIXES):
                        touched_mtp_param = True
                    weight_loader(param, loaded_weight, shard_id)
                    loaded_params.add(name_mapped)
                    parts[name_mapped, param_name].add(shard_id)
                    break
                else:
                    # 2) Process MoE expert weights (including fused experts)
                    is_expert_weight = False

                    for mapping in current_expert_params_mapping:
                        param_name, weight_name, expert_id, shard_id = mapping
                        if weight_name not in name:
                            continue

                        is_expert_weight = True
                        name_mapped = name.replace(weight_name, param_name)

                        # Fused experts: single checkpoint weight contains multiple experts
                        if is_fused_expert and num_experts is not None:
                            if (
                                name_mapped.endswith(ignore_suffixes)
                                and name_mapped not in params_dict
                            ):
                                continue
                            if name_mapped not in params_dict:
                                break
                            touched_mtp_param = True
                            if "experts.gate_up_proj" in name:
                                # gate_up_proj fused: split into w1 / w3
                                loaded_w1, loaded_w3 = loaded_weight.chunk(2, dim=-2)
                                load_fused_expert_weights(
                                    name_mapped,
                                    params_dict,
                                    loaded_w1,
                                    "w1",
                                )
                                load_fused_expert_weights(
                                    name_mapped,
                                    params_dict,
                                    loaded_w3,
                                    "w3",
                                )
                                parts[name_mapped, "experts.w13_"].update(
                                    (e, s)
                                    for e in range(loaded_weight.shape[0])
                                    for s in ("w1", "w3")
                                )
                            else:
                                # down_proj fused: distribute entire weight
                                load_fused_expert_weights(
                                    name_mapped,
                                    params_dict,
                                    loaded_weight,
                                    shard_id,
                                )
                                parts[name_mapped, "experts.w2_"].update(
                                    (e, "w2") for e in range(loaded_weight.shape[0])
                                )
                        else:
                            # Non-fused expert, load by expert_id/shard
                            if (
                                name_mapped.endswith(ignore_suffixes)
                                and name_mapped not in params_dict
                            ):
                                continue
                            if name_mapped not in params_dict:
                                break
                            param = params_dict[name_mapped]
                            weight_loader = param.weight_loader
                            touched_mtp_param = True
                            weight_loader(
                                param,
                                loaded_weight,
                                name_mapped,
                                shard_id=shard_id,
                                expert_id=expert_id,
                            )
                            parts[name_mapped, param_name].add((expert_id, shard_id))
                        loaded_params.add(name_mapped)
                        break
                    else:
                        # Skip expert weight if not handled by current rank
                        if is_expert_weight:
                            continue

                        # 3) Regular non-stacked / non-expert parameters, use default loader
                        if name.endswith(ignore_suffixes) and name not in params_dict:
                            continue

                        if name in params_dict:
                            param = params_dict[name]
                            weight_loader = getattr(
                                param, "weight_loader", default_weight_loader
                            )
                            if not name.startswith(_SHARED_MTP_PREFIXES):
                                touched_mtp_param = True
                            weight_loader(param, loaded_weight)
                            loaded_params.add(name)
                        else:
                            logger.warning_once(
                                f"Parameter {name} not found in params_dict, skip loading"
                            )
        except BaseException:
            if touched_mtp_param:
                self._has_loaded_mtp_weights = False
            raise

        incomplete_params = {
            name
            for (name, param_name), got in parts.items()
            if len(got) < num_parts[param_name]
        }
        loaded_params -= incomplete_params
        record_mtp_loaded_weights(self, loaded_params, incomplete_params)
        return loaded_params


EntryClass = [Qwen3_5ForCausalLMMTP]
