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
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.layers.moe.utils import (
    get_moe_a2a_backend,
    get_num_fused_shared_experts,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_full_prefill_graph,
)
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.models.qwen4_exp import Qwen4ExpAttentionDecoderLayer, Qwen4ExpModel
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.srt.utils import is_npu

logger = logging.getLogger(__name__)


class Qwen4ExpForCausalLMMTP(Qwen3_5ForCausalLMMTP):
    draft_extend_hidden_only = False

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

    def _query_select_index(
        self,
        forward_batch: ForwardBatch,
        num_tokens: int,
    ) -> Optional[torch.Tensor]:
        """Return the row indices whose post-KV outputs are needed, or None.

        For a single-layer QSA MTP model, tokens outside the returned indices
        only need their KV cache and QSA indexer key-state/compressed-K writes;
        scoring, sparse attention, output projection, hyper-connection updates,
        and MoE FFN run solely on the selected rows. Shared by both decode
        ``DRAFT_EXTEND_V2`` and prefill ``EXTEND``/``MIXED``.
        """
        mode = forward_batch.forward_mode
        if (
            num_tokens <= 1
            or mode.is_idle()
            or getattr(forward_batch, "_original_forward_mode", None) is not None
        ):
            return None
        if (
            not self.pp_group.is_first_rank
            or not self.pp_group.is_last_rank
            or len(self.model.layers) != 1
            or self.model.start_layer != 0
            or self.model.end_layer != 1
        ):
            return None
        layer = self.model.layers[0]
        if (
            not isinstance(layer, Qwen4ExpAttentionDecoderLayer)
            or not layer.is_qsa
            or layer.ple is not None
        ):
            return None

        parallel = get_parallel()
        global_non_padded = getattr(
            forward_batch, "global_num_token_non_padded_cpu", None
        )
        if (
            parallel.attn_dp_size != 1
            or parallel.attn_cp_size != 1
            or parallel.moe_ep_size != 1
            or get_attn_tp_context().input_scattered
            or get_forward().sp_active
            or getattr(forward_batch, "attn_tp_sequence_sharded", False)
            or not get_moe_a2a_backend().is_none()
            or getattr(layer.mlp, "_use_mega_moe", False)
            or (global_non_padded is not None and int(global_non_padded) != num_tokens)
            or is_in_breakable_cuda_graph()
            or is_in_full_prefill_graph()
        ):
            return None

        spec_info = forward_batch.spec_info
        if (
            getattr(layer, "_is_layer_to_capture", False)
            or self.model.capture_final_mix
            or getattr(spec_info, "dsa_seed_topk_capture", None) is not None
        ):
            return None

        sparse_backend = get_attn_backend().resolve(mode)
        should_capture = getattr(
            sparse_backend, "should_capture_mtp_sparse_indices", None
        )
        should_reuse = getattr(sparse_backend, "should_reuse_mtp_sparse_indices", None)
        if (
            should_capture is None
            or should_reuse is None
            or getattr(sparse_backend, "_kv_shard_pool", None) is not None
            or should_capture(forward_batch)
            or should_reuse(forward_batch)
        ):
            return None

        skips_logits = self.draft_extend_hidden_only and mode.is_draft_extend_v2()
        if not skips_logits:
            capture_mode = forward_batch.capture_hidden_mode
            if (
                forward_batch.return_logprob
                or (capture_mode is not None and capture_mode.is_full())
                or forward_batch.token_indices_to_pool is not None
                or forward_batch.multi_item_delimiter_indices is not None
                or forward_batch.is_prefill_only
            ):
                return None

        if mode.is_draft_extend_v2():
            select_index = getattr(spec_info, "select_index", None)
            if select_index is None or not 0 < select_index.numel() < num_tokens:
                return None
            return select_index

        if mode.is_extend_or_draft_extend_or_mixed(
            include_draft_extend_v2=False
        ) and not (mode.is_mixed() and is_npu()):
            extend_seq_lens = forward_batch.extend_seq_lens
            if (
                extend_seq_lens is None
                or extend_seq_lens.ndim != 1
                or not 0 < extend_seq_lens.numel() < num_tokens
            ):
                return None
            extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
            if extend_seq_lens_cpu is not None:
                if (
                    len(extend_seq_lens_cpu) != extend_seq_lens.numel()
                    or any(int(length) <= 0 for length in extend_seq_lens_cpu)
                    or sum(int(length) for length in extend_seq_lens_cpu) != num_tokens
                ):
                    return None
            elif (
                not bool((extend_seq_lens > 0).all())
                or int(extend_seq_lens.sum()) != num_tokens
            ):
                return None
            return torch.cumsum(extend_seq_lens.to(torch.int64), dim=0) - 1

        return None

    def _set_hc_logits_hidden_states(
        self,
        logits_output,
        hc_hidden_states: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        *,
        already_selected: bool = False,
    ) -> None:
        if hc_hidden_states is None:
            return

        if not already_selected:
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
                    torch.cumsum(forward_batch.extend_seq_lens.to(torch.int64), dim=0)
                    - 1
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
        with self._npu_quant_context():
            input_embeds = self._prepare_input_embeds(
                input_ids, forward_batch, input_embeds
            )
            hidden_states = forward_batch.spec_info.hidden_states
            if not forward_batch.forward_mode.is_idle():
                hidden_states = self._mtp_input_fusion(input_embeds, hidden_states)

            query_select_index = self._query_select_index(
                forward_batch, hidden_states.shape[0]
            )
            with get_global_expert_distribution_recorder().disable_this_region():
                hidden_states, hc_hidden_states, _ = self.model(
                    input_ids,
                    positions,
                    forward_batch,
                    hidden_states,
                    query_select_index=query_select_index,
                )

        if (
            self.draft_extend_hidden_only
            and hc_hidden_states is not None
            and forward_batch.forward_mode.is_draft_extend_v2()
        ):
            logits_output = LogitsProcessorOutput(next_token_logits=None)
        else:
            logits_metadata = forward_batch
            if query_select_index is not None:
                logits_metadata = LogitsMetadata.from_forward_batch(forward_batch)
                logits_metadata.rows_already_pruned = True
            logits_output = self.logits_processor(
                input_ids, hidden_states, self.lm_head, logits_metadata
            )
        self._set_hc_logits_hidden_states(
            logits_output,
            hc_hidden_states,
            forward_batch,
            already_selected=query_select_index is not None,
        )
        return logits_output


EntryClass = [Qwen4ExpForCausalLMMTP]
