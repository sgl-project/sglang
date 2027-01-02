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
# ==============================================================================
"""FP32 255-code readout logits processor for MOBIUS `d4-code-readout-v1` packages."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sglang.srt.configs.mobius_decision import MobiusDecisionConfig
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding


class MobiusLogitsProcessor(LogitsProcessor):
    """Scores the 255 MOBIUS answer codes in FP32 with optional scale and softcap."""

    def __init__(
        self,
        config,
        mobius_config: MobiusDecisionConfig,
        skip_all_gather: bool = True,
    ):
        super().__init__(config, skip_all_gather=skip_all_gather)
        self.mobius_config = mobius_config
        self.register_buffer(
            "readout_weight",
            torch.empty(
                len(mobius_config.code_token_ids),
                config.hidden_size,
                dtype=torch.float32,
            ),
            persistent=True,
        )
        self.register_buffer(
            "code_token_ids",
            torch.tensor(mobius_config.code_token_ids, dtype=torch.long),
            persistent=False,
        )

    def load_readout_weight(self, weight: torch.Tensor) -> None:
        if weight.shape != self.readout_weight.shape:
            raise ValueError(
                f"readout.safetensors weight shape {tuple(weight.shape)} does not "
                f"match expected {tuple(self.readout_weight.shape)}"
            )
        self.readout_weight.copy_(weight.to(dtype=torch.float32))

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata,
        embedding_bias: torch.Tensor | None = None,
        use_logits_buffer: bool = True,
    ) -> torch.Tensor:
        code_logits = F.linear(hidden_states.float(), self.readout_weight)
        multiplier = self.mobius_config.multiplier
        if multiplier != 1.0:
            code_logits = code_logits * multiplier
        softcap = self.mobius_config.softcap
        if softcap is not None:
            code_logits = softcap * torch.tanh(code_logits / softcap)

        vocab_size = self.config.vocab_size
        full_logits = torch.full(
            (hidden_states.shape[0], vocab_size),
            float("-inf"),
            dtype=torch.float32,
            device=hidden_states.device,
        )
        full_logits.index_copy_(1, self.code_token_ids, code_logits)
        return full_logits
