# Copyright 2026 SGLang Team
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
"""Mistral 5 built-in Multi-Token Prediction (MTP, depth=3) draft model.

One repeated layer (``mtp_layers.0``) serves every speculative step: the
previous step's final-normed hidden state and the next token's embedding are
RMS-normed (``mtp_norm_e``, ``mtp_norm_h``), concatenated and projected via
``mtp_linear``, run through a single-residual NoPE MQA + MXFP4 Latent MoE
block (with pre-attention shortcut MoE on Nano where ``mtp_shortcut_moe=True``,
and post-attention MoE on Flash where ``mtp_shortcut_moe=False``), and finally
RMS-normed via ``mtp_norm`` before the target's LM head.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.mistral5_sp_collectives import sp_fused_all_gather_linear
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.mistral5 import (
    Mistral5MTPDecoderLayer,
    _load_linear_tensor,
    _load_simple_param,
    load_mistral5_block_weight,
    warn_unloaded_params,
)
from sglang.srt.runtime_context import get_parallel

_MTP_LAYER_PREFIX = "mtp_layers.0."
# Empirical crossover on 4x Blackwell where sequence-sharded eh_proj +
# all-gather beats replicated eh_proj across both Nano and Flash MTP extend.
_MTP_SP_MIN_TOKENS = 4096


class Mistral5MTPLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        hidden = config.hidden_size
        self.enorm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.eh_proj = ReplicatedLinear(
            2 * hidden,
            hidden,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("eh_proj", prefix),
        )
        # Draft KV pool holds this single attention layer as layer 0.
        self.block = Mistral5MTPDecoderLayer(
            config,
            0,
            quant_config,
            add_prefix("block", prefix),
            shortcut_moe=bool(getattr(config, "mtp_shortcut_moe", False)),
            use_dsa=False,
        )
        self.final_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)

    def _can_slice_last_token_extend(
        self, x: torch.Tensor, forward_batch: ForwardBatch
    ) -> bool:
        """Whether prefill extend can skip o_proj/MoE/final_norm on non-last tokens.

        The MTP drafter is a single layer, so non-last prompt tokens only need
        their K/V written into the draft KV cache; LogitsProcessor only reads
        each request's last token when return_logprob is False and
        capture_hidden_mode != FULL.
        """
        return (
            forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_target_verify()
            and not forward_batch.forward_mode.is_idle()
            and not forward_batch.return_logprob
            and forward_batch.capture_hidden_mode != CaptureHiddenMode.FULL
            and forward_batch.extend_seq_lens is not None
            and forward_batch.batch_size > 0
            and forward_batch.extend_seq_lens.shape[0] == forward_batch.batch_size
            and x.shape[0] > forward_batch.batch_size
            and not self.block.moe.gather_tokens
            and not is_in_breakable_cuda_graph()
            and not is_batch_invariant_mode_enabled()
        )

    def forward(
        self,
        input_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        num_tokens = input_embeds.shape[0]
        if num_tokens == 0:
            return self.final_layernorm(self.block(input_embeds, forward_batch))

        if self._can_slice_last_token_extend(input_embeds, forward_batch):
            block = self.block
            self_attn = block.self_attn
            last_idx = torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1
            parallel = get_parallel()
            tp_size = parallel.tp_size
            tp_group = parallel.tp_group
            if (
                tp_size > 1
                and tp_group is not None
                and tp_group.world_size == tp_size
                and num_tokens >= _MTP_SP_MIN_TOKENS
                and not is_dp_attention_enabled()
                and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
            ):
                tp_rank = parallel.tp_rank
                local_t = -(-num_tokens // tp_size)
                start = tp_rank * local_t
                end = min(start + local_t, num_tokens)
                ie_local = input_embeds[start:end]
                hs_local = hidden_states[start:end]
                if end - start < local_t:
                    pad = local_t - (end - start)
                    ie_local = F.pad(ie_local, (0, 0, 0, pad))
                    hs_local = F.pad(hs_local, (0, 0, 0, pad))
                x_local, _ = self.eh_proj(
                    torch.cat((self.enorm(ie_local), self.hnorm(hs_local)), dim=-1)
                )
                norm_local = block.input_layernorm(x_local)
                out_buf, qkv = sp_fused_all_gather_linear(
                    norm_local, self_attn.qkv_proj, num_tokens, tp_group
                )
                x_last, _ = self.eh_proj(
                    torch.cat(
                        (
                            self.enorm(input_embeds[last_idx]),
                            self.hnorm(hidden_states[last_idx]),
                        ),
                        dim=-1,
                    )
                )
            else:
                out_buf, _ = self.eh_proj(
                    torch.cat(
                        (self.enorm(input_embeds), self.hnorm(hidden_states)), dim=-1
                    )
                )
                x_last = out_buf[last_idx]
                qkv, _ = self_attn.qkv_proj(block.input_layernorm(out_buf))
            routed_input = (
                block.shortcut_input_layernorm(x_last) if block.shortcut_moe else None
            )
            q, k, v = qkv.split(
                [self_attn.q_size, self_attn.kv_size, self_attn.kv_size], dim=-1
            )
            attn_out = self_attn.attn(q, k, v, forward_batch)
            attn_last, _ = self_attn.o_proj(attn_out[last_idx])
            x_last = x_last + attn_last
            shared_input = block.pre_moe_layernorm(x_last)
            if routed_input is None:
                routed_input = shared_input
            moe_last = block.moe(routed_input, shared_input, forward_batch)
            out_buf[last_idx] = self.final_layernorm(x_last + moe_last)
            return out_buf

        x, _ = self.eh_proj(
            torch.cat((self.enorm(input_embeds), self.hnorm(hidden_states)), dim=-1)
        )
        x = self.block(x, forward_batch)
        return self.final_layernorm(x)


class Mistral5ForCausalLMMTP(nn.Module):
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    prefers_last_token_extend = True

    def __init__(
        self,
        *,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        text_config = (
            config.get_text_config() if hasattr(config, "get_text_config") else config
        )
        self.config = config
        self.text_config = text_config
        self.quant_config = quant_config
        self.image_token_id = getattr(config, "image_token_id", 10)
        self.embed_tokens = VocabParallelEmbedding(
            text_config.vocab_size,
            text_config.hidden_size,
            use_attn_tp_group=is_dp_attention_enabled(),
            prefix=add_prefix("model.language_model.embed_tokens", prefix),
        )
        self.mtp = Mistral5MTPLayer(
            text_config, quant_config, prefix=add_prefix("mtp", prefix)
        )
        self.lm_head: nn.Module = ParallelLMHead(
            text_config.vocab_size,
            text_config.hidden_size,
            quant_config=None,
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(text_config)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        del positions, kwargs
        if input_embeds is None:
            input_ids = torch.where(
                input_ids >= self.text_config.vocab_size,
                self.image_token_id,
                input_ids,
            )
            input_embeds = self.embed_tokens(input_ids)
        hidden_states = self.mtp(
            input_embeds, forward_batch.spec_info.hidden_states, forward_batch
        )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def get_embed_and_head(self):
        return self.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        del self.embed_tokens.weight
        self.embed_tokens.weight = embed
        if head is not None and hasattr(self.lm_head, "weight"):
            del self.lm_head.weight
            self.lm_head.weight = head
        torch.cuda.empty_cache()

    def set_lm_head_from_target(self, target_lm_head: nn.Module) -> None:
        self.lm_head = target_lm_head
        torch.cuda.empty_cache()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        params_dict = {
            name: param
            for name, param in self.named_parameters()
            if not name.startswith(("embed_tokens.", "lm_head."))
        }
        loaded: set[str] = set()
        partial_tracker: dict[str, set[str]] = {}
        for name, loaded_weight in weights:
            if name == "mtp_norm_e.weight":
                _load_simple_param(
                    params_dict, loaded, "mtp.enorm.weight", loaded_weight
                )
            elif name == "mtp_norm_h.weight":
                _load_simple_param(
                    params_dict, loaded, "mtp.hnorm.weight", loaded_weight
                )
            elif name == "mtp_norm.weight":
                _load_simple_param(
                    params_dict, loaded, "mtp.final_layernorm.weight", loaded_weight
                )
            elif name.startswith("mtp_linear."):
                suffix = name.removeprefix("mtp_linear.")
                _load_linear_tensor(
                    params_dict, loaded, "mtp.eh_proj", suffix, loaded_weight
                )
            elif name.startswith(_MTP_LAYER_PREFIX):
                subkey = name.removeprefix(_MTP_LAYER_PREFIX)
                load_mistral5_block_weight(
                    block=self.mtp.block,
                    block_prefix="mtp.block",
                    subkey=subkey,
                    loaded_weight=loaded_weight,
                    params_dict=params_dict,
                    loaded=loaded,
                    partial_tracker=partial_tracker,
                    is_mtp=True,
                )
        warn_unloaded_params(params_dict, loaded)


EntryClass = [Mistral5ForCausalLMMTP]
