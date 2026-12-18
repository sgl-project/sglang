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
"""Mistral 5 DSA lightning indexer (NoPE): multi-head FP8 index queries with
per-token head weights against one FP8 index key per token.

score(t, s) = sum_h w[t, h] * relu(q[t, h] . k[s]), with q and k quantized to
OCP E4M3 with power-of-two scales per 128 values; the query scale and
(head_dim * n_heads)^-0.5 fold into w. The sparse MQA attention backend
caches the keys and scores them with DeepGEMM on CUDA or AITER on gfx950.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix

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
        self.q_input_norm = nn.LayerNorm(hidden, eps=eps)
        self.wq_b = ReplicatedLinear(
            hidden,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )
        self.wk = ReplicatedLinear(
            hidden,
            self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wk", prefix),
        )
        self.weights_proj = ReplicatedLinear(
            hidden,
            self.n_heads,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("weights_proj", prefix),
        )
        self.k_norm = nn.LayerNorm(self.head_dim, eps=eps)

    def forward(self, hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:
        """The sparse MQA backend's index inputs: E4M3 queries [T, padded_heads, 128],
        FP32 head weights [T, padded_heads] and BF16 keys [T, 128]."""
        from sglang.kernels.ops.quantization.act_quant_triton import act_quant

        num_tokens = hidden_states.shape[0]
        q, _ = self.wq_b(self.q_input_norm(hidden_states))
        k, _ = self.wk(hidden_states)
        k = self.k_norm(k)
        weights, _ = self.weights_proj(hidden_states)
        q = q.view(num_tokens, self.n_heads, self.head_dim)
        if num_tokens == 0:
            q_fp8 = q.to(torch.float8_e4m3fn)
            q_scale = q.new_empty(num_tokens, self.n_heads, dtype=torch.float32)
        else:
            q_fp8, q_scale = act_quant(q.contiguous(), _QUANT_BLOCK, "ue8m0")
            q_scale = q_scale.view(num_tokens, self.n_heads)
        weights = weights.float() * q_scale * self.weights_scale
        pad = self.padded_heads - self.n_heads
        if pad:
            q_fp8 = F.pad(q_fp8.view(torch.uint8), (0, 0, 0, pad)).view(
                torch.float8_e4m3fn
            )
            weights = F.pad(weights, (0, pad))
        return {
            "mqa_index_q": q_fp8,
            "mqa_index_k": k,
            "mqa_index_weights": weights,
        }
