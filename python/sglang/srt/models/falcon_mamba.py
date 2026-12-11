# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-2025 SGLang Team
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
"""Inference-only Falcon-Mamba model (tiiuae/falcon-mamba-7b) for SGLang.

Falcon-Mamba is a pure **Mamba-1** (selective-scan) state-space model: each
decoder layer is a pre-norm followed by a Mamba-1 mixer, with no MLP sublayer
and no attention. It differs from Mamba-2 (see ``models/mamba2.py``) in the SSM
math (full-rank ``A``, low-rank ``dt`` via ``x_proj``/``dt_proj``, conv over the
intermediate channels only) and adds a weightless RMSNorm on ``B``/``C``/``dt``.

The Mamba-1 mixer (``MambaMixer1``) rides the shared Mamba2 attention backend,
memory pool and kernels; see ``layers/attention/mamba/mamba1.py``.

Reference: https://huggingface.co/tiiuae/falcon-mamba-7b
"""

import logging
from typing import Iterable, Optional, Set, Tuple

import torch
from torch import nn

from sglang.srt.layers.attention.mamba.mamba1 import MambaMixer1
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.model_loader.weight_validation import handle_unloaded_weights

logger = logging.getLogger(__name__)


class FalconMambaDecoderLayer(nn.Module):
    """Falcon-Mamba decoder layer: pre-norm + Mamba-1 mixer (no MLP)."""

    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_bc_dt_rms: bool = True,
    ):
        super().__init__()
        self.layer_id = layer_id

        # Pre-normalization (checkpoint key: backbone.layers.N.norm)
        self.norm = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)

        self.mixer = MambaMixer1(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            state_size=config.state_size,
            conv_kernel=config.conv_kernel,
            time_step_rank=config.time_step_rank,
            use_conv_bias=config.use_conv_bias,
            use_bias=config.use_bias,
            activation=config.hidden_act,
            # Falcon-Mamba stabilizes with a weightless RMSNorm on B/C/dt; plain
            # Mamba (MambaForCausalLM) sets this False.
            use_bc_dt_rms=use_bc_dt_rms,
            rms_eps=config.mixer_rms_eps if use_bc_dt_rms else 1e-6,
            quant_config=quant_config,
            prefix=add_prefix("mixer", prefix),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Pre-norm (with fused residual add) -> Mamba-1 mixer.
        if residual is None:
            residual = hidden_states
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, residual = self.norm(hidden_states, residual)

        # Run the mixer through the Mamba2 attention backend (owns the conv/ssm
        # state cache). use_triton_causal_conv keeps the conv portable off-CUDA.
        attn_backend = get_attn_backend()
        output = torch.empty_like(hidden_states)
        attn_backend.forward(
            self.mixer,
            hidden_states,
            output,
            layer_id=self.layer_id,
            forward_batch=forward_batch,
            use_triton_causal_conv=True,
        )
        return output, residual


class FalconMambaModel(nn.Module):
    """Falcon-Mamba backbone (no LM head)."""

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_bc_dt_rms: bool = True,
    ):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("embed_tokens", prefix),
        )

        self.layers = make_layers(
            config.num_hidden_layers,
            lambda idx, prefix: FalconMambaDecoderLayer(
                config=config,
                layer_id=idx,
                quant_config=quant_config,
                prefix=prefix,
                use_bc_dt_rms=use_bc_dt_rms,
            ),
            prefix=add_prefix("layers", prefix),
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    def forward(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(hidden_states, forward_batch, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class FalconMambaForCausalLM(nn.Module):
    """Falcon-Mamba (Mamba-1) model with a language modeling head.

    Also serves as the base for plain Mamba (models/mamba.py), which only flips
    ``use_bc_dt_rms`` off; the tied vs untied LM head follows
    ``config.tie_word_embeddings``.
    """

    # Falcon-Mamba applies the weightless B/C/dt RMSNorm; plain Mamba sets False.
    use_bc_dt_rms: bool = True

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        cache_config=None,
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config

        self.model = FalconMambaModel(
            config=config,
            quant_config=quant_config,
            prefix="model",
            use_bc_dt_rms=self.use_bc_dt_rms,
        )

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix="lm_head",
        )
        # Tie to the input embeddings when the checkpoint has no separate lm_head
        # (state-spaces Mamba); Falcon-Mamba is untied (tie_word_embeddings=False).
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

        self.logits_processor = LogitsProcessor(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        hidden_states = self.model(input_ids, forward_batch)
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()

        for name, loaded_weight in weights:
            # Remap checkpoint names to SGLang modules: backbone.* -> model.*,
            # embeddings./embedding. (plural -hf / singular raw state-spaces) ->
            # embed_tokens., norm_f -> norm. Keep A_log as-is (the mixer computes
            # A = -exp(A_log)).
            if name.startswith("backbone."):
                name = "model." + name[len("backbone.") :]
            name = name.replace("embeddings.", "embed_tokens.")
            name = name.replace("embedding.", "embed_tokens.")
            name = name.replace("norm_f.", "norm.")

            if name not in params_dict:
                logger.warning(f"Skipping parameter {name} - not found in model")
                continue

            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(name)

        unloaded_params = set(params_dict.keys()) - loaded_params
        # A tied lm_head is legitimately absent from the checkpoint.
        unloaded_params = {p for p in unloaded_params if not p.startswith("lm_head")}
        handle_unloaded_weights(
            unloaded_params,
            model=self,
            params_dict=params_dict,
            message_prefix="The following parameters were not loaded",
            log=logger,
        )
        return loaded_params


EntryClass = FalconMambaForCausalLM
