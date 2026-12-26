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
"""Mistral 5 NoPE DSA indexer: multi-head E4M3 queries against one E4M3 key per token.

Computes ``score(t, s) = sum_h w[t, h] * relu(q[t, h] . k[s])`` with block-128
power-of-two scales and query scale + ``(head_dim * n_heads)^-0.5`` folded into ``w``.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.kernels.ops.gemm.tiny_gemm import can_use_tiny_gemm, tiny_gemm_bf16
from sglang.srt.layers.attention.graph_variants import DSA_DENSE
from sglang.srt.layers.layernorm import LayerNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.quantization.mxfp8_input import batch_invariant_or_deterministic
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.runner_utils.capture_mode import (
    get_capture_attention_variant,
)

# DeepGEMM's MQA-logits kernels take 32 or 64 query heads.
_DEEP_GEMM_HEADS = (32, 64)
_QUANT_BLOCK = 128


class MistralLarge5Indexer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        hidden = config.hidden_size
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        if self.head_dim != _QUANT_BLOCK:
            raise ValueError(
                f"Mistral 5 index head_dim must be {_QUANT_BLOCK}, got {self.head_dim}"
            )
        self.padded_heads = next(h for h in _DEEP_GEMM_HEADS if h >= self.n_heads)
        self.weights_scale = self.head_dim**-0.5 * self.n_heads**-0.5
        eps = config.index_norm_eps
        self.q_input_norm = LayerNorm(hidden, eps=eps)
        self.wq_b = ReplicatedLinear(
            hidden,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )
        # Both projections are unquantized. Pad the head weights to keep
        # the combined GEMM aligned to 32 output channels.
        self.wk_weights = ReplicatedLinear(
            hidden,
            self.head_dim + self.padded_heads,
            bias=False,
            prefix=add_prefix("wk_weights", prefix),
        )
        self.tiny_kw = torch.cuda.is_available() and can_use_tiny_gemm(
            self.head_dim + self.padded_heads, hidden
        )
        self.k_norm = nn.LayerNorm(self.head_dim, eps=eps)

    def forward(
        self, hidden_states: torch.Tensor
    ) -> dict[str, torch.Tensor | nn.LayerNorm | None]:
        from sglang.kernels.ops.attention.dsa.sparse_mqa_indexer import (
            quantize_sparse_mqa_queries,
        )
        from sglang.srt.layers.attention.dsa.flashinfer_throwaway_topk import (
            can_use_ml5_throwaway_primsts,
        )

        num_tokens = hidden_states.shape[0]
        if (
            self.tiny_kw
            and 16 < num_tokens <= 128
            and hidden_states.is_cuda
            and hidden_states.dtype == self.wk_weights.weight.dtype == torch.bfloat16
            and not batch_invariant_or_deterministic()
        ):
            kw = tiny_gemm_bf16(hidden_states.contiguous(), self.wk_weights.weight)
        else:
            kw, _ = self.wk_weights(hidden_states)
        k = kw[:, : self.head_dim]
        # Even when every key is causal, a later step can cross the top-k
        # threshold. Keep writing K while omitting the query projection.
        q_fp8 = weights = None
        if get_capture_attention_variant() != DSA_DENSE:
            q, _ = self.wq_b(self.q_input_norm(hidden_states))
            weights = kw[:, self.head_dim : self.head_dim + self.n_heads]
            q = q.view(num_tokens, self.n_heads, self.head_dim)
            q_heads = (
                self.n_heads if can_use_ml5_throwaway_primsts() else self.padded_heads
            )
            q_fp8, weights = quantize_sparse_mqa_queries(
                q, weights, q_heads, self.weights_scale
            )
        return {
            "mqa_index_q": q_fp8,
            "mqa_index_k": k,
            "mqa_index_norm": self.k_norm,
            "mqa_index_weights": weights,
        }
