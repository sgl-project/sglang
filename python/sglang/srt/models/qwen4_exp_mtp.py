"""Inference-only Qwen4-Exp MTP speculative decoding."""

import copy
import logging
import os
from contextlib import ExitStack
from typing import Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.dp_attention import is_sm107_tep
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    g3_select_rows,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP, _mtp_quant_config
from sglang.srt.models.qwen4_exp import Qwen4ExpModel
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.srt.utils import add_prefix, is_npu

logger = logging.getLogger(__name__)

# SGLANG_L44_ELFOLD (default off): the input fusion's broadcast add and layer 0's hc_norm in one kernel.
_L44_ELFOLD = __import__("os").environ.get("SGLANG_L44_ELFOLD", "0") == "1"
# L69 stk5: HEADGEM mtp_entry and ELFOLD fuse the same MTP-entry add+norm via different side state; never both.
assert not (_L44_ELFOLD and __import__("os").environ.get("SGLANG_Q38_HEAD_GEMM_FOLD", "0") == "1"), "set only one of SGLANG_L44_ELFOLD / SGLANG_Q38_HEAD_GEMM_FOLD"


_HEAD_GEMM_FOLD = os.environ.get("SGLANG_Q38_HEAD_GEMM_FOLD", "0") == "1"  # L42: see hyperconnection.py
_l42_zero_gate = None
# LLK2: fc_embedding / fc_hidden through the SM107 small-M routes (SGLANG_Q38_TP1_LOWM_ROUTES keys N=K=2560)
_MTP_FC_ROUTE = os.environ.get("SGLANG_Q38_MTP_FC_ROUTE", "0") == "1"
# Rubin TEP: norms + fc_embedding + fc_hidden + add as one CuTe DSL launch (T <= 4 rows)
from sglang.kernels.ops.speculative import q38_mtp_input_fused as i1a  # noqa: E402


def _mtp_fc(linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    if _MTP_FC_ROUTE:
        from sglang.srt.layers.quantization import sm107_bf16_smallm

        out = sm107_bf16_smallm.gemm(x, linear.weight)
        if out is not None:
            return out
    return linear(x)


# SGLANG_Q38_DRAFT_ENTRY_CAT (default 0): the input fusion as entry_prep + one GEMM on [W_e | W_h] (MOED2 2b);
# 1 = cuBLAS, mm = mid_rows MidMm KS 8 up to 96 GEMM rows (cuBLAS above; moed2-ecat1: MidMm -8.3 / -6.7 us vs stock
# at 64 / 96 rows, cuBLAS better from 192). Q2: one bf16 rounding instead of three.
_ENTRY_CAT = os.environ.get("SGLANG_Q38_DRAFT_ENTRY_CAT", "0")
assert _ENTRY_CAT == "0" or not (_L44_ELFOLD or _HEAD_GEMM_FOLD), "SGLANG_Q38_DRAFT_ENTRY_CAT replaces the folded add"
_ENTRY_KS = int(os.environ.get("SGLANG_Q38_DRAFT_ENTRY_KS", "8"))  # MidMm K split; 0 = default_plan
_ENTRY_MM_MAX = int(os.environ.get("SGLANG_Q38_DRAFT_ENTRY_MM_MAX_ROWS", "96"))
# SGLANG_Q38_DRAFT_ENTRY_GATHER (default off; DRAFT1 F2): with DRAFT_ENTRY_CAT on, the
# entry prep reads embed_tokens rows by token id itself instead of after a separate gather kernel (Q1: same rows).
_ENTRY_GATHER = os.environ.get("SGLANG_Q38_DRAFT_ENTRY_GATHER", "0") == "1"
_ENTRY_LOGGED = set()


class Qwen4ExpForCausalLMMTP(Qwen3_5ForCausalLMMTP):
    def checkpoint_key_filter(self, name: str) -> bool:
        return "mtp" in name or name in (
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
        )

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)

        self.is_multimodal = hasattr(config, "text_config")
        if self.is_multimodal:
            config = config.text_config

        # Deepcopy so MTP-only mutations below don't leak into the main model.
        config = copy.deepcopy(config)
        config.num_hidden_layers = 1
        config.layer_types = ["full_attention"]
        config.full_attention_interval = 1
        config.ple_layer_ids = []

        quant_config = _mtp_quant_config(quant_config)

        self.config = config
        self.quant_config = quant_config
        self.pp_group = get_parallel().pp_group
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
        self.logits_processor._q38_is_draft_lm_head = True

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

    def _entry_cat(self, input_embeds: torch.Tensor, hidden_states: torch.Tensor, ids: Optional[torch.Tensor] = None):
        """[R, G*H] = fc_embedding(norm_e(e)) + fc_hidden(norm_h(h)) per stream, or None to take the stock path.
        With ids, input_embeds is the embedding table and e = input_embeds[ids]."""
        rows = input_embeds.shape[0] if ids is None else ids.numel()
        if not (
            input_embeds.dim() == 2
            and hidden_states.dim() == 2
            and hidden_states.shape == (rows, self.hc_count * self.hidden_size)
            and input_embeds.dtype == hidden_states.dtype == torch.bfloat16
            and input_embeds.stride(1) == 1
            and hidden_states.stride(1) == 1
        ):
            return None
        from sglang.kernels.ops.layernorm import q38_draft_entry as qde

        w = getattr(self, "_entry_w", None)
        if w is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            w = self._entry_w = qde.cat_weight(self.fc_embedding.weight.data, self.fc_hidden.weight.data)
        a = qde.entry_prep(
            input_embeds, hidden_states,
            self.pre_fc_norm_embedding.weight.data, self.pre_fc_norm_embedding.variance_epsilon,
            self.pre_fc_norm_hidden.weight.data, self.pre_fc_norm_hidden.variance_epsilon,
            self.hc_count, ids=ids,
        )
        m = a.shape[0]
        mm = _ENTRY_CAT == "mm" and 0 < m <= min(_ENTRY_MM_MAX, 256)
        if mm:
            from sglang.kernels.ops.gemm.mid_rows.mid_rows_mm import Plan, default_plan, mid_mm_raw, mma_rows

            if _ENTRY_KS:
                st = max(2, min(10, (200 << 10) // ((128 + mma_rows(m)) * 128)))
                plan = Plan(_ENTRY_KS, 4, st, 1)
            else:
                plan = default_plan(w.shape[0], w.shape[1], m, False)
            out = mid_mm_raw(a, w, plan, pdl=True)
        else:
            out = torch.mm(a, w.T)
        if (m, mm, ids is not None) not in _ENTRY_LOGGED:
            _ENTRY_LOGGED.add((m, mm, ids is not None))
            logger.info("Q38_DRAFT_ENTRY_CAT_ENGAGED rows=%d gemm_rows=%d gemm=%s gather=%d", rows, m,
                        "midmm" if mm else "cublas", ids is not None)
        return out.view(rows, self.hc_count * self.hidden_size)

    def _fuse_residual_linear_shared(
        self, input_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if not _HEAD_GEMM_FOLD and not _L44_ELFOLD and self.hc_count == 4 and is_sm107_tep():
            ws = (self.fc_embedding.weight, self.fc_hidden.weight)
            if i1a.eligible(input_embeds, hidden_states) and all(
                w.dtype == torch.bfloat16 and w.is_contiguous() and w.shape == (2560, 2560) for w in ws
            ):
                return i1a.fused_input(
                    input_embeds, hidden_states,
                    self.pre_fc_norm_embedding.weight.data, self.pre_fc_norm_hidden.weight.data, *ws,
                    self.pre_fc_norm_embedding.variance_epsilon, self.pre_fc_norm_hidden.variance_epsilon,
                )
        if _ENTRY_CAT != "0":
            fused = self._entry_cat(input_embeds, hidden_states)
            if fused is not None:
                return fused
        input_embeds = _mtp_fc(self.fc_embedding, self.pre_fc_norm_embedding(input_embeds))
        orig_shape = hidden_states.shape
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        decoder_view = hidden_states.view(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        encoder_inputs = _mtp_fc(self.fc_hidden, decoder_view)
        if _HEAD_GEMM_FOLD and input_embeds.dim() == 2 and input_embeds.dtype == torch.bfloat16:
            # L42: the add and the first read's HC norm in one kernel (2 sigmoid(0) = 1); the read takes the norm.
            from sglang.kernels.ops.gemm.hc_mix_splitk import hc_inject_norm

            global _l42_zero_gate
            rows = input_embeds.shape[0]
            if _l42_zero_gate is None or _l42_zero_gate.shape[0] < rows or _l42_zero_gate.device != input_embeds.device:
                _l42_zero_gate = torch.zeros(max(rows, 4096), self.hc_count, dtype=torch.bfloat16, device=input_embeds.device)
            hc = self.model.layers[0].attn_hyper_connection
            fused, normed = hc_inject_norm(
                encoder_inputs.reshape(rows, -1), input_embeds.contiguous(), _l42_zero_gate[:rows],
                hc.hc_norm.weight, hc.hc_norm.variance_epsilon, self.hc_count,
            )
            hc._fold_entry = (fused, normed)
            return fused.view(orig_shape)
        if _L44_ELFOLD:
            fused = self._l44_elfold_add_norm(input_embeds, encoder_inputs, orig_shape)
            if fused is not None:
                return fused
        return (input_embeds.unsqueeze(-2) + encoder_inputs).view(orig_shape)

    def _l44_elfold_add_norm(self, addend, encoder_inputs, orig_shape):
        """Returns the fused sum (bit-identical to the add) and leaves layer 0's normalized streams for
        its attn mix (GatedResidual._mtp_prenorm); None keeps the stock add."""
        mixer = self.model.layers[self.model.start_layer].attn_hyper_connection
        mixer._mtp_prenorm = None
        norm = mixer.hc_norm
        rows = addend.shape[0]
        if not (
            len(orig_shape) == 2
            and rows > 0
            and addend.shape == (rows, self.hidden_size)
            and encoder_inputs.shape == (rows, self.hc_count, self.hidden_size)
            and addend.is_cuda
            and addend.dtype == encoder_inputs.dtype == norm.weight.dtype == torch.bfloat16
            and addend.is_contiguous()
            and encoder_inputs.is_contiguous()
            and mixer.config.hc_per_branch_norm
            and norm._jit_group_size == self.hidden_size
            and norm.weight.numel() == self.hc_count * self.hidden_size
        ):
            return None
        from sglang.kernels.ops.layernorm.l44_add_grouped_gemma_rmsnorm import (
            add_grouped_gemma_rmsnorm,
        )

        hidden = encoder_inputs.view(orig_shape)
        normed = add_grouped_gemma_rmsnorm(
            hidden, addend, norm.weight, self.hidden_size, norm.variance_epsilon
        )
        mixer._mtp_prenorm = (hidden, normed)
        return hidden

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
            and get_model().quantization is not None
        ):
            exit_stack.enter_context(envs.SGLANG_DEEPEP_BF16_DISPATCH.override(True))
            exit_stack.enter_context(
                envs.DEEP_NORMAL_MODE_USE_INT8_QUANT.override(False)
            )
        return exit_stack

    def _entry_gather_table(self, input_ids: torch.Tensor, forward_batch: ForwardBatch, input_embeds):
        """DRAFT_ENTRY_GATHER: the embedding table when the stock _prepare_input_embeds would only gather rows of it
        (tp 1, unquantized, no folded / first / multimodal embeddings), else None."""
        if not (_ENTRY_GATHER and _ENTRY_CAT != "0" and self.hc_count > 1 and input_embeds is None) or (
            forward_batch.forward_mode.is_idle()
        ):
            return None
        if (
            getattr(forward_batch, "_q38_step_fold_embedding", None) is not None
            or getattr(forward_batch, "_q38_full_first_embedding", None) is not None
            or forward_batch.mm_input_embeds is not None
        ):
            return None
        emb = self.model.embed_tokens
        w = getattr(emb, "weight", None)
        if not (
            isinstance(emb, VocabParallelEmbedding)
            and emb.tp_size == 1
            and isinstance(emb.quant_method, UnquantizedEmbeddingMethod)
            and emb.output_dtype is None
            and w is not None
            and w.dim() == 2
            and w.shape[1] == self.hidden_size
            and input_ids.dim() == 1
            and input_ids.is_cuda
            and input_ids.is_contiguous()
            and input_ids.dtype in (torch.int32, torch.int64)
        ):
            return None
        return w

    def _prepare_input_embeds(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor],
    ) -> torch.Tensor:
        assert input_embeds is None
        folded = getattr(forward_batch, "_q38_step_fold_embedding", None)
        if folded is not None:
            forward_batch._q38_step_fold_embedding = None
            return folded
        first = getattr(forward_batch, "_q38_full_first_embedding", None)
        if first is not None:
            forward_batch._q38_full_first_embedding = None
            return first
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
            if (
                select_index is not None
                and not getattr(forward_batch, "_q38_full_tail", False)
                and not getattr(forward_batch, "_k14_pruned", False)
            ):
                hc_hidden_states = g3_select_rows(hc_hidden_states, select_index)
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
        with self._npu_quant_context():
            hidden_states = forward_batch.spec_info.hidden_states
            table = self._entry_gather_table(input_ids, forward_batch, input_embeds)
            fused = None if table is None else self._entry_cat(table, hidden_states, ids=input_ids)
            if fused is not None:
                hidden_states = fused
            else:
                input_embeds = self._prepare_input_embeds(
                    input_ids, forward_batch, input_embeds
                )
                if not forward_batch.forward_mode.is_idle():
                    hidden_states = self._mtp_input_fusion(input_embeds, hidden_states)

            forward_batch._k14_pruned = False
            forward_batch._k14_attn_selected = False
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

        logits_metadata = forward_batch
        if getattr(forward_batch, "_k14_pruned", False):
            # The layer already kept the select_index rows (SGLANG_K14_DRAFT_EXTEND_PRUNE).
            logits_metadata = LogitsMetadata.from_forward_batch(forward_batch)
            logits_metadata.draft_extend_select_index = None
        logits_output = self.logits_processor(
            input_ids, hidden_states, self.lm_head, logits_metadata
        )
        self._set_hc_logits_hidden_states(
            logits_output, hc_hidden_states, forward_batch
        )
        return logits_output


EntryClass = [Qwen4ExpForCausalLMMTP]

# DRAFT1 F6 (SGLANG_Q38_MTP_LAMPORT_REGION, default off): one LamportSteps region per MTP forward, one advance per
# workspace per draft pass instead of one per launch (the net slot move is the same).
_MTP_REGION = os.environ.get("SGLANG_Q38_MTP_LAMPORT_REGION", "0") == "1"
if os.environ.get("SGLANG_Q38_DP_LAMPORT", "0") == "1":
    from sglang.srt.layers.q38_dp import lamport as _dp_lamport

    if _dp_lamport._STEPS is not None:
        _mtp_forward = Qwen4ExpForCausalLMMTP.forward

        def _mtp_region_forward(self, *a, **k):
            if not _MTP_REGION:
                return _mtp_forward(self, *a, **k)
            with _dp_lamport._STEPS.region():
                out = _mtp_forward(self, *a, **k)
                _dp_lamport.flush()
                return out

        Qwen4ExpForCausalLMMTP.forward = _mtp_region_forward
