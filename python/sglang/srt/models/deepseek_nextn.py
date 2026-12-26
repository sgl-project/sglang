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

"""Inference-only DeepSeek NextN Speculative Decoding."""

import logging
import os
from contextlib import ExitStack
from typing import Iterable, Optional, Tuple

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import PretrainedConfig

from sglang.kernels.ops.layernorm.fused_eh_norm import (
    fused_eh_norm,
    fused_eh_norm_triton,
)
from sglang.srt.configs.model_config import is_deepseek_dsa
from sglang.srt.configs.model_execution import target_model_quantization
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
from sglang.srt.layers.layer_boundary import layer_stack
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.moe.utils import get_num_fused_shared_experts
from sglang.srt.layers.quantization import Fp8Config
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_embedding_tp_kwargs,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.models.deepseek_common.attention_forward_methods import (
    DeepseekMLAForwardMixin,
)
from sglang.srt.models.deepseek_common.utils import enable_nextn_moe_bf16_cast_to_fp8
from sglang.srt.models.deepseek_v2 import DeepseekV2DecoderLayer, DeepseekV3ForCausalLM
from sglang.srt.runtime_context import get_exec, get_model, get_parallel, get_spec
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput
from sglang.srt.utils import BumpAllocator, is_cuda, is_gfx95_supported, is_hip, is_npu

logger = logging.getLogger(__name__)


_is_cuda = is_cuda()
_is_gfx95 = is_hip() and is_gfx95_supported()
_is_npu = is_npu()


class DeepseekModelNextN(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if enable_nextn_moe_bf16_cast_to_fp8(quant_config):
            # refer to real DeepSeek V3 quant config
            moe_quant_config_override = Fp8Config(
                is_checkpoint_fp8_serialized=True,
                weight_block_size=[128, 128],
            )
        else:
            moe_quant_config_override = None

        if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
            logger.debug(
                "Overriding DeepseekV3ForCausalLMNextN quant config for modelopt_fp4 Deepseek model."
            )
            quant_config = None

        self.vocab_size = config.vocab_size

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("embed_tokens", prefix),
            **get_embedding_tp_kwargs(),
        )

        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if quant_config is not None and quant_config.get_name() == "quark":
            self.eh_proj = ReplicatedLinear(
                2 * config.hidden_size,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("eh_proj", prefix),
            )
        else:
            self.eh_proj = nn.Linear(
                2 * config.hidden_size, config.hidden_size, bias=False
            )

        self.rot_weight = None
        if _is_npu:
            rot_weight_path = get_model().model_path + "/rot.safetensors"
            if os.path.isfile(rot_weight_path):
                self.rot_weight = load_file(rot_weight_path)
                self.rot_weight = self.rot_weight["rot.weight"].npu()

        self.alt_stream = (
            torch.cuda.Stream()
            if _is_cuda or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
            else None
        )

        layer_name = "decoder"
        if _is_npu and (
            get_spec().speculative_draft_model_path == get_model().model_path
        ):
            layer_name = "layers." + str(config.num_hidden_layers)

        self.quant_config = quant_config
        with layer_stack():
            self.decoder = DeepseekV2DecoderLayer(
                config,
                0,
                quant_config=quant_config,
                moe_quant_config_override=moe_quant_config_override,
                is_nextn=True,
                prefix=add_prefix(layer_name, prefix),
                alt_stream=self.alt_stream,
                skip_rope=config.qk_rope_head_dim == 0,
            )

        self.shared_head = nn.Module()
        self.shared_head.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def embed_input_ids(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        # MM positions in input_ids hold MM_PAD_SHIFT_VALUE+hash sentinels
        # (far above vocab_size). Use target-produced mm_input_embeds for
        # these positions and only call embed_tokens on the appended
        # next-token to avoid embed OOB.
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
            input_embeds[last_indices] = self.embed_tokens(input_ids[last_indices])
        if input_embeds is None:
            input_embeds = self.embed_tokens(input_ids)
        return input_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
    ) -> torch.Tensor:
        exit_stack = ExitStack()
        if (
            _is_npu
            and self.quant_config is None
            and target_model_quantization() is not None
        ):
            # ascend mtp unquant
            exit_stack.enter_context(envs.SGLANG_DEEPEP_BF16_DISPATCH.override(True))
            exit_stack.enter_context(
                envs.DEEP_NORMAL_MODE_USE_INT8_QUANT.override(False)
            )

        try:
            zero_allocator = BumpAllocator(
                buffer_size=2,
                dtype=torch.float32,
                device=(
                    input_embeds.device
                    if input_embeds is not None
                    else input_ids.device
                ),
            )

            if input_embeds is None:
                input_embeds = self.embed_input_ids(input_ids, forward_batch)
            hidden_states = input_embeds

            if hidden_states.shape[0] > 0:
                hidden_states = self._project_with_target_hidden(
                    hidden_states, forward_batch=forward_batch
                )

            residual_batch.start(forward_batch)
            index_topk_share = IndexTopKShareState.from_mtp_carry(forward_batch)
            with get_global_expert_distribution_recorder().disable_this_region():
                (hidden_states, topk_indices) = self.decoder(
                    positions,
                    hidden_states,
                    forward_batch,
                    zero_allocator,
                    prev_topk_indices=index_topk_share.topk_indices,
                )
            hidden_states = residual_batch.complete_output(hidden_states, forward_batch)
            if not forward_batch.forward_mode.is_idle():
                hidden_states = residual_batch.final_norm(
                    hidden_states, forward_batch, self.shared_head.norm
                )

            index_topk_share.update(topk_indices)
            index_topk_share.publish()
        finally:
            exit_stack.close()

        return hidden_states

    def forward_kv_only(
        self,
        input_ids: torch.Tensor,
        *,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        """Write the draft KV cache of these tokens without computing outputs."""
        # Every row is a prompt position, so the target's multimodal embeddings,
        # when present, are valid for all of them.
        input_embeds = forward_batch.mm_input_embeds
        if input_embeds is None:
            input_embeds = self.embed_tokens(input_ids)
        hidden_states = self._project_with_target_hidden(
            input_embeds, forward_batch=forward_batch
        )
        residual_batch.start(forward_batch)
        try:
            self.decoder.forward_kv_only(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
        finally:
            residual_batch.clear(forward_batch)

    def _project_with_target_hidden(
        self, input_embeds: torch.Tensor, *, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        previous_hidden_states = forward_batch.spec_info.hidden_states
        if self.rot_weight is not None:
            previous_hidden_states = torch.matmul(
                previous_hidden_states, self.rot_weight
            )
        if _is_cuda:
            eh_input = fused_eh_norm(
                input_embeds,
                previous_hidden_states,
                self.enorm.weight,
                self.hnorm.weight,
                self.enorm.variance_epsilon,
            )
        elif (
            _is_gfx95
            and input_embeds.dtype in (torch.float16, torch.bfloat16)
            and input_embeds.dim() == 2
            and input_embeds.stride(1) == 1
            and previous_hidden_states.stride(1) == 1
            and previous_hidden_states.shape == input_embeds.shape
            and input_embeds.shape[1] <= 16384
        ):
            eh_input = fused_eh_norm_triton(
                input_embeds,
                previous_hidden_states,
                self.enorm.weight,
                self.hnorm.weight,
                self.enorm.variance_epsilon,
            )
        else:
            eh_input = torch.cat(
                (
                    self.enorm(input_embeds),
                    self.hnorm(previous_hidden_states),
                ),
                dim=-1,
            )
        if isinstance(self.eh_proj, ReplicatedLinear):
            hidden_states, _ = self.eh_proj(eh_input)
        else:
            hidden_states = self.eh_proj(eh_input)
        return hidden_states


def _nextn_layer_id(config: PretrainedConfig) -> int:
    depth = getattr(config, "num_hidden_layers", None)
    if type(depth) is not int or depth < 1:
        raise ValueError(
            f"NextN requires a positive integer num_hidden_layers, got {depth!r}"
        )
    return 0 if depth == 1 else depth


class _NextNWeightsMapper(WeightsMapper):
    def __init__(self, layer_id: int) -> None:
        prefixes = {}
        self.exact = {}
        for root in ("model.", ""):
            layer = f"{root}layers.{layer_id}"
            decoder = f"{root}decoder"
            self.exact[layer] = decoder
            self.exact[layer + "*"] = decoder + "*"
            prefixes[layer + "."] = decoder + "."
            # Special NextN modules live outside the decoder block.
            for name in ("enorm", "hnorm", "eh_proj", "shared_head.norm"):
                key = f"{layer}.{name}"
                self.exact[key] = root + name
                prefixes[key + "."] = root + name + "."
        super().__init__(orig_to_new_prefix=prefixes)

    def _map_name(self, key: str):
        if key in self.exact:
            return self.exact[key]
        return super()._map_name(key)


class DeepseekV3ForCausalLMNextN(DeepseekV3ForCausalLM):
    # The draft checkpoint reports the NextN architecture name.
    fused_shared_experts_architecture = "DeepseekV3ForCausalLMNextN"

    @classmethod
    def get_hf_to_sglang_mapper(cls, config) -> WeightsMapper:
        # Preserve explicit subclass overrides (e.g., GlmMoeDsaForCausalLMNextN
        # sets `hf_to_sglang_mapper = WeightsMapper()` to keep checkpoint names).
        for base in cls.__mro__:
            if base is DeepseekV3ForCausalLMNextN:
                break
            if "hf_to_sglang_mapper" in base.__dict__:
                return base.__dict__["hf_to_sglang_mapper"]
        return _NextNWeightsMapper(_nextn_layer_id(config))

    def _resolve_nextn_quant_config(self, config, quant_config):
        if quant_config is None or quant_config.get_name() != "quark":
            return quant_config

        layer_id = _nextn_layer_id(config)
        from sglang.srt.layers.quantization.quark.utils import should_ignore_layer

        exclusions = quant_config.exclude_layers
        for root in ("model.", ""):
            for name in (f"{root}layers.{layer_id}", f"{root}decoder"):
                # Quark handles exact names and re: patterns. Only these two
                # literal globs explicitly cover the entire layer.
                if (
                    should_ignore_layer(name, exclusions)
                    or name + "*" in exclusions
                    or name + ".*" in exclusions
                ):
                    return None
        return quant_config

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        self.config = config
        self.quant_config = quant_config
        # if not set, model load will be broken in DeepseekV3ForCausalLM load_weights()
        self.pp_group = get_parallel().pp_group
        self.num_fused_shared_experts = get_num_fused_shared_experts()
        self.use_dsa = is_deepseek_dsa(config)
        nextn_quant_config = self._resolve_nextn_quant_config(config, quant_config)

        self.model = DeepseekModelNextN(
            config, nextn_quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("model.shared_head.head", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config, is_draft=True)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        spec_info = forward_batch.spec_info
        if isinstance(spec_info, EagleDraftExtendInput) and spec_info.kv_only:
            return self.forward_kv_only(
                input_ids, positions=positions, forward_batch=forward_batch
            )
        hidden_states = self.model(input_ids, positions, forward_batch)
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def supports_forward_kv_only(self, *, kv_cache_dtype: torch.dtype) -> bool:
        attn = self.model.decoder.self_attn
        # forward_kv_only writes the rotated latent KV through the pool, as DSA prefill does
        # unless TRT-LLM fuses RoPE into the FP8 write (see _fuse_rope_for_trtllm_mla).
        trtllm_fuses_rope = (
            attn.rotary_emb is not None
            and kv_cache_dtype == torch.float8_e4m3fn
            and "trtllm"
            in (
                get_exec().kernel.dsa_decode_backend,
                get_exec().kernel.dsa_prefill_backend,
            )
        )
        # forward_kv_only runs the indexer and RoPE itself, so an override of these
        # hooks would see only the last-token pass.
        default_hooks = all(
            getattr(getattr(attn, hook), "__func__", None)
            is getattr(DeepseekMLAForwardMixin, hook)
            for hook in ("run_mla_indexer", "prepare_mla_qkv")
        )
        return attn.use_dsa and not trtllm_fuses_rope and default_hooks

    @torch.no_grad()
    def forward_kv_only(
        self,
        input_ids: torch.Tensor,
        *,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> LogitsProcessorOutput:
        """Write the draft KV cache of these tokens; no logits or hidden states."""
        self.model.forward_kv_only(
            input_ids, positions=positions, forward_batch=forward_batch
        )
        return LogitsProcessorOutput(next_token_logits=None)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        super().load_weights(weights, is_nextn=True)

    def post_load_weights(self, is_nextn=True, weight_names=None):
        # `is_nextn` is pinned to True for the NextN subclass; the parameter is kept
        # only because the mixin's `do_load_weights` calls `self.post_load_weights`
        # with `is_nextn=...` as a kwarg.
        super().post_load_weights(is_nextn=True, weight_names=weight_names)


EntryClass = [DeepseekV3ForCausalLMNextN]
