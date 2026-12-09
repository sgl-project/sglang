"""Inference-only Qwen4-Exp MTP speculative decoding."""

import copy
import logging
from contextlib import ExitStack
from typing import Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.configs.model_execution import target_model_quantization
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.attention.qsa.config import is_qwen_qsa
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.layers.moe.utils import get_num_fused_shared_experts
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.models.qwen4_exp import Qwen4ExpModel
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput
from sglang.srt.utils import is_npu

logger = logging.getLogger(__name__)


class Qwen4ExpForCausalLMMTP(Qwen3_5ForCausalLMMTP):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        quant_config = self.own_quant_config(config, quant_config)

        self.is_multimodal = hasattr(config, "text_config")
        if self.is_multimodal:
            config = config.text_config

        # Deepcopy so MTP-only mutations below don't leak into the main model.
        config = copy.deepcopy(config)
        config.num_hidden_layers = 1
        config.layer_types = ["full_attention"]
        config.full_attention_interval = 1
        config.ple_layer_ids = []

        self.config = config
        self.quant_config = quant_config
        self.pp_group = get_parallel().pp_group
        # A fused shared expert is loaded into routed slot `num_experts`.
        self.num_fused_shared_experts = get_num_fused_shared_experts()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        # The draft passes the fused HC stream in the inputs_embeds position.
        # Register the replay slot at HC width, not the token embedding width.
        self.input_embeds_hidden_size = self.hidden_size * self.hc_count
        self._mtp_input_fusion = self._init_mtp_input_fusion(config)

        self.model = Qwen4ExpModel(
            config,
            quant_config,
            prefix=add_prefix("mtp", prefix),
            is_nextn=True,
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("model.shared_head.head", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config)

    def _init_pre_fc_norms(self, config: PretrainedConfig) -> None:
        self.pre_fc_norm_embedding = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        hidden_norm_size = (
            self.hc_count * config.hidden_size
            if self.hc_count > 1
            else config.hidden_size
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            hidden_norm_size, eps=config.rms_norm_eps
        )

    def _init_linear_projections(self, config: PretrainedConfig) -> None:
        self.fc_embedding = nn.Linear(
            config.hidden_size, config.hidden_size, bias=False
        )
        self.fc_hidden = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def _init_standard_fusion(self, config: PretrainedConfig):
        self.fc = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self._init_pre_fc_norms(config)
        return self._fuse_standard

    def _init_mtp_input_fusion(self, config: PretrainedConfig):
        if self.hc_count <= 1:
            return self._init_standard_fusion(config)

        self._init_linear_projections(config)
        self._init_pre_fc_norms(config)
        return self._fuse_residual_linear_shared

    def _fuse_residual_linear_shared(
        self, input_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        input_embeds = self.fc_embedding(self.pre_fc_norm_embedding(input_embeds))
        orig_shape = hidden_states.shape
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        decoder_view = hidden_states.view(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        encoder_inputs = self.fc_hidden(decoder_view)
        return (input_embeds.unsqueeze(-2) + encoder_inputs).view(orig_shape)

    def _fuse_standard(
        self, input_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        input_embeds = self.pre_fc_norm_embedding(input_embeds)
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        return self.fc(torch.cat((input_embeds, hidden_states), dim=-1))

    def _npu_quant_context(self):
        exit_stack = ExitStack()
        if (
            is_npu()
            and self.quant_config is None
            and target_model_quantization() is not None
        ):
            exit_stack.enter_context(envs.SGLANG_DEEPEP_BF16_DISPATCH.override(True))
            exit_stack.enter_context(
                envs.DEEP_NORMAL_MODE_USE_INT8_QUANT.override(False)
            )
        return exit_stack

    def _prepare_input_embeds(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor],
    ) -> torch.Tensor:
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
        return input_embeds

    def _set_hc_logits_hidden_states(
        self,
        logits_output,
        hc_hidden_states: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ) -> None:
        if hc_hidden_states is None:
            return

        # The EAGLE v2 future map holds one hidden state per request;
        # reduce a token-shaped draft-extend HC tensor to its last token per request.
        if forward_batch.forward_mode.is_draft_extend_v2():
            # Mirror LogitsProcessor: the graph path selects rows via
            # spec_info.select_index and the worker no longer re-indexes them.
            select_index = forward_batch.spec_info.select_index
            if select_index is not None:
                hc_hidden_states = hc_hidden_states[select_index]
        elif (
            forward_batch.extend_seq_lens is not None
            and hc_hidden_states.shape[0] != forward_batch.extend_seq_lens.shape[0]
        ):
            last_index = (
                torch.cumsum(forward_batch.extend_seq_lens.to(torch.int64), dim=0) - 1
            )
            hc_hidden_states = hc_hidden_states[last_index]

        assert hc_hidden_states.shape[-1] == self.hc_count * self.hidden_size
        logits_output.hidden_states = hc_hidden_states

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        spec_info = forward_batch.spec_info
        if isinstance(spec_info, EagleDraftExtendInput) and spec_info.kv_only:
            return self.forward_kv_only(input_ids, positions, forward_batch)
        selected_rows = self._selected_layer_rows(forward_batch)
        if selected_rows is not None:
            return self._forward_selected_rows(
                input_ids, positions, forward_batch, selected_rows
            )
        with self._npu_quant_context():
            input_embeds = self._prepare_input_embeds(
                input_ids, forward_batch, input_embeds
            )
            hidden_states = forward_batch.spec_info.hidden_states
            if not forward_batch.forward_mode.is_idle():
                hidden_states = self._mtp_input_fusion(input_embeds, hidden_states)

            with get_global_expert_distribution_recorder().disable_this_region():
                model_output = self.model(
                    input_ids,
                    positions,
                    forward_batch,
                    hidden_states,
                )

            hc_hidden_states = None
            if isinstance(model_output, tuple):
                hidden_states, hc_hidden_states = model_output
            else:
                hidden_states = model_output

        logits_output = self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )
        self._set_hc_logits_hidden_states(
            logits_output, hc_hidden_states, forward_batch
        )
        return logits_output

    def supports_forward_kv_only(self, *, kv_cache_dtype: torch.dtype) -> bool:
        del kv_cache_dtype
        # The KV-only pass writes through QwenSparseAttnBackend, the QSA draft-extend backend.
        return is_qwen_qsa(self.config)

    @torch.no_grad()
    def forward_kv_only(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> LogitsProcessorOutput:
        """Write draft K/V and index keys of these tokens; no logits or hidden states."""
        spec_info = forward_batch.spec_info
        with self._npu_quant_context():
            # Every row in a KV-only pass is a prompt position, so the target's
            # multimodal embeddings (when present) are valid for all of them.
            input_embeds = forward_batch.mm_input_embeds
            if input_embeds is None:
                input_embeds = self.model.embed_tokens(input_ids)
            hidden_states = spec_info.hidden_states
            if not forward_batch.forward_mode.is_idle():
                hidden_states = self._mtp_input_fusion(input_embeds, hidden_states)
            self.model.forward_kv_only(
                positions=positions,
                forward_batch=forward_batch,
                hidden_states=hidden_states,
            )
        return LogitsProcessorOutput(next_token_logits=None)

    def _selected_layer_rows(self, forward_batch: ForwardBatch):
        from sglang.srt.layers.dp_attention import require_gathered_buffer
        from sglang.srt.layers.layer_boundary.layout import input_scattered_configured

        if (
            forward_batch.forward_mode.is_idle()
            or self.model.end_layer - self.model.start_layer != 1
            or forward_batch.attn_cp_metadata is not None
            or get_parallel().attn_dp_enabled
            or require_gathered_buffer()
            or input_scattered_configured()
        ):
            return None
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            QwenSparseAttnBackend,
        )

        sparse_backend = get_attn_backend().resolve(forward_batch.forward_mode)
        if not isinstance(sparse_backend, QwenSparseAttnBackend):
            return None
        return sparse_backend.selected_draft_extend_rows(forward_batch)

    def _forward_selected_rows(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        selected_rows: torch.Tensor,
    ) -> LogitsProcessorOutput:
        """Write K/V and index keys for all rows, then run the layer on selected_rows."""
        spec_info = forward_batch.spec_info
        with self._npu_quant_context():
            input_embeds = self._prepare_input_embeds(input_ids, forward_batch, None)
            hidden_states = self._mtp_input_fusion(
                input_embeds, spec_info.hidden_states
            )
            self.model.forward_kv_only(
                positions=positions,
                forward_batch=forward_batch,
                hidden_states=hidden_states,
            )
            selected_positions = (
                positions[:, selected_rows]
                if positions.ndim == 2
                else positions[selected_rows]
            )
            spec_info.kv_cached_rows = hidden_states.shape[0]
            try:
                with get_global_expert_distribution_recorder().disable_this_region():
                    model_output = self.model(
                        input_ids[selected_rows],
                        selected_positions,
                        forward_batch,
                        hidden_states[selected_rows],
                    )
                hc_hidden_states = None
                if isinstance(model_output, tuple):
                    hidden_states, hc_hidden_states = model_output
                else:
                    hidden_states = model_output
            finally:
                spec_info.kv_cached_rows = 0
        logits_metadata = LogitsMetadata.from_forward_batch(forward_batch)
        logits_metadata.draft_extend_select_index = None
        logits_output = self.logits_processor(
            input_ids[selected_rows], hidden_states, self.lm_head, logits_metadata
        )
        if hc_hidden_states is not None:
            assert hc_hidden_states.shape[-1] == self.hc_count * self.hidden_size
            logits_output.hidden_states = hc_hidden_states
        return logits_output


EntryClass = [Qwen4ExpForCausalLMMTP]
