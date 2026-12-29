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

from sglang.kernels.ops.layernorm.fused_eh_norm import fused_eh_norm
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
from sglang.srt.models.deepseek_common.attention_forward_methods import (
    DeepseekMLAForwardMixin,
)
from sglang.srt.models.deepseek_common.utils import enable_nextn_moe_bf16_cast_to_fp8
from sglang.srt.models.deepseek_v2 import DeepseekV2DecoderLayer, DeepseekV3ForCausalLM
from sglang.srt.models.utils import WeightsMapper
from sglang.srt.runtime_context import get_exec, get_model, get_parallel, get_spec
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput
from sglang.srt.utils import BumpAllocator, is_cuda, is_npu

logger = logging.getLogger(__name__)
_H143_XMETA = os.environ.get("SGLANG_OPT_DSA_DRAFT_EXTEND_EARLY_TOPK_METADATA", "0").strip() not in ("", "0")


_is_cuda = is_cuda()
_is_npu = is_npu()
_H86_EMBED_EH_NORM = (
    os.environ.get("SGLANG_OPT_NEXTN_EMBED_EH_NORM_FUSED", "0") == "1"
    and os.environ.get("SGLANG_OPT_EH_NORM_SM103", "0") == "1"
)
_H86_LOGGED = [False]
# SGLANG_OPT_NEXTN_LAZY_ZERO_BUFFER=1: the draft forward's 2-float zero buffer is created at its first allocate() (the fp8
# gate_up path only), so the BF16 draft step does not launch a fill kernel ahead of the embedding. Same zeros, same
# consumers: bit-exact.
_H86_LAZY_ZERO = os.environ.get("SGLANG_OPT_NEXTN_LAZY_ZERO_BUFFER", "0") == "1"
# H98: SGLANG_OPT_NEXTN_DRAFT_HOP=1 runs the draft step boundary (top-1 + embed + eh_norm + eh_proj) in one kernel
_H98_HOP = os.environ.get("SGLANG_OPT_NEXTN_DRAFT_HOP", "0") == "1"


class _H86LazyZeroAllocator(BumpAllocator):
    def __init__(self, buffer_size: int, dtype, device):
        self._args = (buffer_size, dtype, device)
        self._buffer = None
        self._pointer = 0

    def allocate(self, size: int):
        if self._buffer is None:
            n, dtype, device = self._args
            self._buffer = torch.zeros((n,), dtype=dtype, device=device)
        return super().allocate(size)


def _request_nextn_moe_defer_finalize(decoder: nn.Module) -> None:
    """SGLANG_NEXTN_MOE_DEFER_FINALIZE (default off, pure BF16): fuse draft MoE
    finalize with the shared-expert add / next collective (preserves pure-BF16 draft weights and activations)."""
    import os

    if os.environ.get("SGLANG_NEXTN_MOE_DEFER_FINALIZE", "").strip().lower() not in (
        "1",
        "on",
        "true",
    ):
        return
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

    experts = getattr(getattr(decoder, "mlp", None), "experts", None)
    if experts is None:
        return
    qm = getattr(experts, "quant_method", None)
    runner = getattr(qm, "runner", None) if qm is not None else None
    backend = getattr(runner, "runner_backend", None) if runner is not None else None
    cfg = getattr(experts, "moe_runner_config", None)
    if (
        isinstance(qm, UnquantizedFusedMoEMethod)
        and qm.use_flashinfer_trtllm_moe
        and backend is not None
        and backend.is_flashinfer_trtllm()
        and cfg is not None
        and cfg.is_gated
        and cfg.activation == "silu"
        and not getattr(qm, "with_bias", False)
        and not cfg.num_fused_shared_experts
        and cfg.routing_method_type is not None
    ):
        experts.supports_deferred_finalize = True
        logger.info(
            "SGLANG_NEXTN_MOE_DEFER_FINALIZE: draft BF16 MoE finalizes with the shared-expert add (deferred finalize)"
        )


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
        _request_nextn_moe_defer_finalize(self.decoder)

        self.shared_head = nn.Module()
        self.shared_head.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.h86_finalize_norm = self._h86_install_draft_ar_fusion()
        if _is_cuda:
            from sglang.kernels.ops.layernorm.eh_norm_sm103 import (
                is_eh_norm_sm103_enabled,
                prepare_eh_norm_sm103,
            )

            if is_eh_norm_sm103_enabled() and torch.cuda.is_available():
                prepare_eh_norm_sm103()

    def _h86_install_draft_ar_fusion(self):
        """SGLANG_OPT_NEXTN_DRAFT_AR_FUSION: register the push plane and let the draft layer's deferred MoE finalize
        fold into the final norm's fused all-reduce; returns the final-norm adapter or None."""
        from sglang.srt.layers.layer_boundary.fusions.custom_all_reduce_fusion import (
            DraftAllReduceFusion,
        )

        fusion = getattr(self.decoder.__dict__.get("ffn_boundary"), "fusions", None)
        if not isinstance(fusion, DraftAllReduceFusion):
            return None
        from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
            register_fused_all_reduce_comm,
        )

        register_fused_all_reduce_comm()
        experts = getattr(getattr(self.decoder, "mlp", None), "experts", None)
        defers = bool(getattr(experts, "supports_deferred_finalize", False))
        if not fusion.install_terminal(self.shared_head.norm, defers_finalize=defers):
            return None
        logger.info(
            "H86 draft push-plane AR fusion: post-attn AR+add+norm%s",
            " + finalize/AR/add/final norm" if defers else "",
        )
        return fusion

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

    def _try_project_ids(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        """Optional TP4 NextN projection from a plain replicated embedding."""
        mode = forward_batch.forward_mode
        embed = self.embed_tokens
        if not (
            getattr(self.eh_proj, "indexed_eh_enabled", False)
            and input_ids is not None
            and (mode.is_decode() or mode.is_draft_extend_v2())
            and forward_batch.mm_input_embeds is None
            and not forward_batch.contains_mm_inputs()
            and self.rot_weight is None
            and type(embed) is VocabParallelEmbedding
            and not embed.enable_tp
            and embed.quant_config is None
            and embed.output_dtype in (None, torch.bfloat16)
            and embed.org_vocab_size == embed.num_embeddings == self.vocab_size
            and embed.weight.shape == (embed.num_embeddings_padded, 4096)
            and envs.SGLANG_OPT_EH_NORM_SM103.get()
            and envs.SGLANG_OPT_EH_NORM_SM103_HALF_WARPS.get() == 4
        ):
            return None
        from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
        from sglang.srt.utils.async_probe import maybe_detect_oob

        if type(embed.quant_method) is not UnquantizedEmbeddingMethod:
            return None
        maybe_detect_oob(
            input_ids, 0, self.vocab_size, "VocabParallelEmbedding input id"
        )
        return self.eh_proj.try_forward_indexed_eh(
            input_ids,
            embed.weight[: self.vocab_size],
            forward_batch.spec_info.hidden_states,
            self.enorm.weight,
            self.hnorm.weight,
            self.enorm.variance_epsilon,
        )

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
            and get_model().quantization is not None
        ):
            # ascend mtp unquant
            exit_stack.enter_context(envs.SGLANG_DEEPEP_BF16_DISPATCH.override(True))
            exit_stack.enter_context(
                envs.DEEP_NORMAL_MODE_USE_INT8_QUANT.override(False)
            )

        try:
            zero_allocator = (_H86LazyZeroAllocator if _H86_LAZY_ZERO else BumpAllocator)(
                buffer_size=2,
                dtype=torch.float32,
                device=(
                    input_embeds.device
                    if input_embeds is not None
                    else input_ids.device
                ),
            )

            h143x_idx = None
            if _H143_XMETA and not forward_batch.forward_mode.is_idle():
                # H143 XMETA: the draft extend's indexer metadata starts on its side stream now, not after the front
                attn = self.decoder.self_attn
                idx = getattr(attn, "indexer", None)
                if idx is not None and hasattr(idx, "h143_xmeta_pre") and idx.h143_xmeta_pre(
                    forward_batch, attn.layer_id if hasattr(attn, "layer_id") else 0
                ):
                    h143x_idx = idx
            eh_input = None
            h98_hidden = None
            if input_embeds is None and _H98_HOP:
                from sglang.srt.speculative import h98_hop

                # H98: the eh_proj output of the hop kernel (top-1 of the previous step + embed + eh_norm + eh_proj)
                h98_hidden = h98_hop.take(self, input_ids, forward_batch)
            # H98 owns a deferred sink and must consume it before any other path.
            hidden_states = h98_hidden
            if hidden_states is None and input_embeds is None:
                hidden_states = self._try_project_ids(input_ids, forward_batch)
            if hidden_states is None and input_embeds is None:
                eh_input = self._h86_embed_eh_norm(input_ids, forward_batch)
                if eh_input is None:
                    input_embeds = self.embed_input_ids(input_ids, forward_batch)
            if hidden_states is not None:
                pass
            elif eh_input is not None:
                # H86: embedding gather folded into the eh_norm kernel (bit-exact).
                hidden_states = self._eh_project(eh_input)
            else:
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
            if self.h86_finalize_norm is not None and not forward_batch.forward_mode.is_idle():
                # H86: a deferred MoE finalize reaches the final norm's fused kernel; anything else is completed
                # by final_norm's export as before.
                hidden_states = residual_batch.final_norm(
                    hidden_states,
                    forward_batch,
                    self.shared_head.norm,
                    finalize_norm=self.h86_finalize_norm,
                )
            else:
                hidden_states = residual_batch.complete_output(
                    hidden_states, forward_batch
                )
                if not forward_batch.forward_mode.is_idle():
                    hidden_states = residual_batch.final_norm(
                        hidden_states, forward_batch, self.shared_head.norm
                    )

            index_topk_share.update(topk_indices)
            index_topk_share.publish()
            if h143x_idx is not None:
                h143x_idx.h143_xmeta_join(forward_batch)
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
        else:
            eh_input = torch.cat(
                (
                    self.enorm(input_embeds),
                    self.hnorm(previous_hidden_states),
                ),
                dim=-1,
            )
        return self._eh_project(eh_input)

    def _eh_project(self, eh_input: torch.Tensor) -> torch.Tensor:
        if isinstance(self.eh_proj, ReplicatedLinear):
            hidden_states, _ = self.eh_proj(eh_input)
        else:
            hidden_states = self.eh_proj(eh_input)
        return hidden_states

    def _h86_embed_eh_norm(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        """SGLANG_OPT_NEXTN_EMBED_EH_NORM_FUSED: ``eh_norm(embed_tokens(input_ids), prev_hidden)`` in one launch when the
        embedding is a replicated, unquantized BF16 table (SGLANG_ENABLE_EMBED_REPLICATION=1) and no
        multimodal embeddings are carried; else None (the stock gather + eh_norm path)."""
        if not _H86_EMBED_EH_NORM or not _is_cuda or self.rot_weight is not None:
            return None
        if forward_batch.mm_input_embeds is not None:
            return None
        emb = self.embed_tokens
        if getattr(emb, "tp_size", None) != 1 or getattr(emb, "output_dtype", None) is not None:
            return None
        from sglang.srt.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )

        if not isinstance(emb.quant_method, UnquantizedEmbeddingMethod):
            return None
        spec_info = forward_batch.spec_info
        prev = getattr(spec_info, "hidden_states", None) if spec_info is not None else None
        if prev is None or input_ids is None or input_ids.shape[0] == 0:
            return None
        from sglang.kernels.ops.layernorm.eh_norm_sm103 import (
            embed_eh_norm_sm103_supported,
            fused_embed_eh_norm_sm103,
        )

        if not embed_eh_norm_sm103_supported(
            input_ids, emb.weight, prev, self.enorm.weight, self.hnorm.weight
        ):
            return None
        from sglang.srt.utils.async_probe import maybe_detect_oob

        maybe_detect_oob(input_ids, 0, emb.num_embeddings, "NextN H86 embed id")
        if not _H86_LOGGED[0]:
            _H86_LOGGED[0] = True
            logger.info("H86 embed+eh_norm fused: in use (M=%d)", input_ids.shape[0])
        return fused_embed_eh_norm_sm103(
            input_ids,
            emb.weight,
            prev,
            self.enorm.weight,
            self.hnorm.weight,
            self.enorm.variance_epsilon,
        )


class DeepseekV3ForCausalLMNextN(DeepseekV3ForCausalLM):
    # The draft checkpoint reports the NextN architecture name.
    fused_shared_experts_architecture = "DeepseekV3ForCausalLMNextN"

    # Support amd/DeepSeek-R1-0528-MXFP4 renaming: model.layers.61*.
    # Ref: HF config.json for amd/DeepSeek-R1-0528-MXFP4
    # https://huggingface.co/amd/DeepSeek-R1-0528-MXFP4/blob/main/config.json
    hf_to_sglang_mapper = WeightsMapper(
        orig_to_new_substr={
            "model.layers.61": "model.decoder",
        },
    )

    @classmethod
    def get_hf_to_sglang_mapper(cls, config) -> WeightsMapper:
        return cls.hf_to_sglang_mapper

    def _resolve_nextn_quant_config(self, config, quant_config):
        if quant_config is None or quant_config.get_name() != "quark":
            return quant_config

        from sglang.srt.layers.quantization.quark.utils import should_ignore_layer

        ckpt_prefix = f"model.layers.{config.num_hidden_layers}"
        mapped_prefix = self.get_hf_to_sglang_mapper(config)._map_name(ckpt_prefix)
        if should_ignore_layer(mapped_prefix, quant_config.exclude_layers):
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
        self.logits_processor = LogitsProcessor(config)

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
