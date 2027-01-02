# Copyright 2025 SGLang Team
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
"""Local attention shared by the Gemma 3n and Gemma 4 audio encoders."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.srt.layers.linear import ColumnParallelLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix


def local_causal_mask(chunk_size: int, past: int, future: int) -> torch.Tensor:
    """Row i sees keys [i, i + past + future] within the padded block."""
    context_size = chunk_size + past + future
    lower = torch.tril(torch.ones(context_size, chunk_size, dtype=torch.bool)).T
    upper = torch.tril(
        torch.ones(chunk_size, context_size, dtype=torch.bool), diagonal=past + future
    )
    return upper & lower


class GemmaAudioRelativePositionEmbedding(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        projection_size: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ):
        super().__init__()
        self.pos_proj = ColumnParallelLinear(
            hidden_size,
            projection_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("pos_proj", prefix),
        )
        count = hidden_size // 2
        increment = math.log(1.0e4) / max(count - 1, 1)
        inv_timescales = torch.exp(torch.arange(count) * -increment)
        self.register_buffer(
            "inv_timescales", inv_timescales.float()[None, None, :], persistent=False
        )

    def _project_positions(self, signal: torch.Tensor) -> torch.Tensor:
        return self.pos_proj(signal)[0]

    def forward(
        self, queries: torch.Tensor, keys: torch.Tensor, past: int, future: int
    ) -> torch.Tensor:
        batch, blocks, chunk, heads, dim = queries.shape
        context = keys.shape[2]
        positions = torch.arange(past, -future - 1, -1, device=queries.device)
        span = positions.shape[0]
        angles = positions.float()[None, :, None] * self.inv_timescales.to(
            device=queries.device, dtype=torch.float32
        )
        signal = torch.cat([angles.sin(), angles.cos()], dim=-1).to(queries.dtype)
        embeddings = self._project_positions(signal).reshape(span, heads, dim)

        q = queries.permute(0, 3, 1, 2, 4)
        content = torch.matmul(q, keys.permute(0, 3, 1, 4, 2))
        relative = torch.matmul(
            q.reshape(batch, heads, blocks * chunk, dim), embeddings.permute(1, 2, 0)
        ).reshape(batch, heads, blocks, chunk, span)

        # Pad each row by one extra column, then read with stride `context`.
        # This shifts row i right by i to align relative offsets with key columns.
        padded = F.pad(relative, (0, context + 1 - span))
        shifted = padded.flatten(-2)[..., : chunk * context].reshape_as(content)
        return content + shifted


def _pad_time(x: torch.Tensor, left: int, right: int) -> torch.Tensor:
    return F.pad(x, (0, 0) * (x.ndim - 2) + (left, right, 0, 0))


class GemmaAudioAttention(nn.Module):
    """Apply sliding-window attention to already projected and scaled Q/K/V."""

    relative_position_embedding: GemmaAudioRelativePositionEmbedding
    softcap: torch.Tensor

    def __init__(self, *, chunk_size: int, context_left: int, context_right: int):
        super().__init__()
        self.chunk_size = chunk_size
        # The configured left context counts the current frame.
        self.max_past_horizon = max(0, context_left - 1)
        self.max_future_horizon = context_right
        self.context_size = chunk_size + self.max_past_horizon + self.max_future_horizon

    def _block_context(self, x: torch.Tensor) -> torch.Tensor:
        x = _pad_time(
            x, self.max_past_horizon, self.max_future_horizon + self.chunk_size - 1
        )
        blocks = x.unfold(1, self.context_size, self.chunk_size)
        if x.ndim > 2:
            blocks = blocks.movedim(-1, 2)
        return blocks.contiguous()

    def _attend(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor,
        causal_valid_mask: torch.Tensor,
        invalid_logits_value: float | None = None,
    ) -> torch.Tensor:
        batch, time, heads, dim = query.shape
        chunk, context = self.chunk_size, self.context_size
        blocks = (time + chunk - 1) // chunk
        if padding := blocks * chunk - time:
            query = _pad_time(query, 0, padding)
        queries = query.reshape(batch, blocks, chunk, heads, dim).contiguous()
        keys = self._block_context(key)
        values = self._block_context(value)

        # Padding is True in the input mask. Pad after inversion so synthetic
        # frames in both the left context and the last chunk stay invalid.
        valid = self._block_context(~mask).reshape(batch, blocks, context)
        allowed = valid[:, None, :, None, :] & causal_valid_mask.to(valid.device)
        logits = self.relative_position_embedding(
            queries, keys, self.max_past_horizon, self.max_future_horizon
        )
        cap = self.softcap.to(logits.device)
        logits = torch.tanh(logits / cap) * cap
        if invalid_logits_value is None:
            invalid_logits_value = torch.finfo(logits.dtype).min
        logits = torch.where(allowed, logits, invalid_logits_value)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32).to(values.dtype)

        # Fold batch, block and head into the batch dimension for the value product.
        probs = probs.permute(0, 2, 1, 3, 4).reshape(-1, chunk, context)
        values = values.permute(0, 1, 3, 2, 4).reshape(-1, context, dim)
        output = torch.bmm(probs, values).reshape(batch, blocks, heads, chunk, dim)
        return output.transpose(2, 3).reshape(batch, blocks * chunk, heads, dim)[
            :, :time
        ]
