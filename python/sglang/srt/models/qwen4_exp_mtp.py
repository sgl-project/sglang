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
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.moe.utils import get_num_fused_shared_experts
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.models.qwen4_exp import Qwen4ExpModel
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_npu

logger = logging.getLogger(__name__)


class _DraftQuantLMHeadMethod:
    """Draft-only quantized lm_head linear method (target lm_head stays exact BF16)."""

    def __init__(self, mode: str, weight: torch.Tensor) -> None:
        self.mode = mode
        self.vocab_size = int(weight.shape[0])
        self.hidden_size = int(weight.shape[1])
        w_bf16 = weight.detach().to(torch.bfloat16).contiguous()
        if mode == "nvfp4":
            from flashinfer import NVFP44Over6Config, SfLayout, nvfp4_quantize

            self._nvfp4_max = 6.0 * 448.0
            nvfp4_4o6 = NVFP44Over6Config(
                e4m3_max=448, err_mode="MSE", err_use_fast_math=True
            )
            w_amax = w_bf16.abs().nan_to_num().amax().float().clamp(min=1e-6)
            self.w_scale_2 = (w_amax / self._nvfp4_max).reshape(1).contiguous()
            w_fp4, w_sf = nvfp4_quantize(
                w_bf16,
                1.0 / self.w_scale_2,
                sfLayout=SfLayout.layout_128x4,
                backend="cute-dsl",
                nvfp4_4over6=nvfp4_4o6,
            )
            self.w_fp4_t = w_fp4.T
            self.w_sf_t = w_sf.T
            self.backend = envs.SGLANG_DRAFT_LM_HEAD_FP4_BACKEND.get()
            logger.info(
                "Enabled draft-only NVFP4 4-over-6 lm_head (backend=%s, shape=%s, w_fp4=%s)",
                self.backend,
                tuple(w_bf16.shape),
                tuple(w_fp4.shape),
            )
        elif mode == "fp8":
            w_amax = w_bf16.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-6)
            w_scale = (w_amax / 448.0).contiguous()
            w_fp8 = (
                (w_bf16.float() / w_scale)
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .contiguous()
            )
            self.w_fp8_t = w_fp8.t()
            self.w_scale_t = w_scale.t()
            logger.info(
                "Enabled draft-only FP8 rowwise lm_head (shape=%s)",
                tuple(w_bf16.shape),
            )
        else:
            raise ValueError(f"Unsupported SGLANG_DRAFT_LM_HEAD_QUANT={mode!r}")

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        m = x_2d.shape[0]
        if m == 0:
            return x.new_empty((*orig_shape[:-1], self.vocab_size))
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        if self.mode == "nvfp4":
            from flashinfer import SfLayout, mm_fp4, nvfp4_quantize

            if (x_2d.numel() & 7) == 0:
                from sglang.kernels.ops.quantization.nvfp4_scales import (
                    compute_nvfp4_scales,
                )

                x_gscale, alpha = compute_nvfp4_scales(x_2d, self.w_scale_2)
            else:
                x_amax = x_2d.abs().amax().float().clamp(min=1e-6)
                x_scale_2 = (x_amax / self._nvfp4_max).reshape(1)
                x_gscale = 1.0 / x_scale_2
                alpha = x_scale_2 * self.w_scale_2
            x_fp4, x_sf = nvfp4_quantize(
                x_2d,
                x_gscale,
                sfLayout=SfLayout.layout_128x4,
                backend="cute-dsl",
            )
            out = mm_fp4(
                x_fp4,
                self.w_fp4_t,
                x_sf,
                self.w_sf_t,
                alpha,
                out_dtype=x.dtype,
                backend=self.backend,
            )
        else:
            from sgl_kernel import sgl_per_token_quant_fp8

            x_q = torch.empty(x_2d.shape, dtype=torch.float8_e4m3fn, device=x_2d.device)
            x_s = torch.empty((m, 1), dtype=torch.float32, device=x_2d.device)
            sgl_per_token_quant_fp8(x_2d, x_q, x_s)
            out = torch._scaled_mm(
                x_q,
                self.w_fp8_t,
                scale_a=x_s,
                scale_b=self.w_scale_t,
                out_dtype=x.dtype,
            )

        if bias is not None:
            out = out + bias
        return out.reshape(*orig_shape[:-1], self.vocab_size)


class _DraftQuantizedLMHead(nn.Module):
    """Thin nn.Module proxy around target lm_head overriding only quant_method for draft."""

    def __init__(self, target_lm_head: nn.Module, mode: str) -> None:
        super().__init__()
        object.__setattr__(self, "_target_lm_head", target_lm_head)
        object.__setattr__(
            self, "quant_method", _DraftQuantLMHeadMethod(mode, target_lm_head.weight)
        )

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_target_lm_head"), name)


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

        self.is_mrope_enabled = self._is_mrope_enabled(config)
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
        if self.is_mrope_enabled and forward_batch.mrope_positions is not None:
            positions = forward_batch.mrope_positions
        with self._npu_quant_context():
            input_embeds = self._prepare_input_embeds(
                input_ids, forward_batch, input_embeds
            )
            hidden_states = forward_batch.spec_info.hidden_states
            if not forward_batch.forward_mode.is_idle():
                hidden_states = self._mtp_input_fusion(input_embeds, hidden_states)

            with get_global_expert_distribution_recorder().disable_this_region():
                hidden_states, hc_hidden_states, _ = self.model(
                    input_ids,
                    positions,
                    forward_batch,
                    hidden_states,
                )

        if (
            self.draft_extend_hidden_only
            and hc_hidden_states is not None
            and forward_batch.forward_mode.is_draft_extend_v2()
        ):
            logits_output = LogitsProcessorOutput(next_token_logits=None)
        else:
            logits_output = self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch
            )
        self._set_hc_logits_hidden_states(
            logits_output, hc_hidden_states, forward_batch
        )
        return logits_output

    def set_lm_head_from_target(self, target_lm_head):
        if self.config.tie_word_embeddings:
            return
        mode = envs.SGLANG_DRAFT_LM_HEAD_QUANT.get().strip().lower()
        if (
            mode in ("nvfp4", "fp8")
            and hasattr(target_lm_head, "weight")
            and target_lm_head.weight.dtype == torch.bfloat16
        ):
            self.lm_head = _DraftQuantizedLMHead(target_lm_head, mode)
        else:
            self.lm_head = target_lm_head


EntryClass = [Qwen4ExpForCausalLMMTP]
