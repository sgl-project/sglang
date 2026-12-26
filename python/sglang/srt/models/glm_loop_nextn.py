# Copyright 2023-2024 SGLang Team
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
"""The GLM LoopLM MTP/NextN draft head."""

from __future__ import annotations

import logging
from typing import Iterable, Optional, Tuple

import torch

from sglang.srt.configs.glm_loop import resolve_glm_loop_layout
from sglang.srt.layers.attention.dsa.dsa_loop import PaddedQueryBuffer
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.models.deepseek_nextn import DeepseekModelNextN
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.models.glm5_next_nextn import Glm5NextForConditionalGenerationNextN
from sglang.srt.models.glm_loop import (
    attach_padded_query_buffer,
    iter_glm_loop_nextn_weights,
)

logger = logging.getLogger(__name__)


class _GlmLoopModelNextN(DeepseekModelNextN):
    def __init__(
        self,
        config,
        quant_config=None,
        prefix: str = "",
        *,
        fuse_eh_norm: bool = True,
        query_buffer: PaddedQueryBuffer,
    ) -> None:
        super().__init__(
            config,
            quant_config=quant_config,
            prefix=prefix,
            fuse_eh_norm=fuse_eh_norm,
        )
        self._query_buffer = query_buffer

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # PrefillCudaGraphRunner and EagerRunner._execute_extend_cp invoke
        # model.model.forward directly, so query_buffer cleanup lives here.
        try:
            return super().forward(
                input_ids, positions, forward_batch, input_embeds=input_embeds
            )
        finally:
            self._query_buffer.reset()

    def forward_kv_only(
        self,
        input_ids: torch.Tensor,
        *,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        try:
            super().forward_kv_only(
                input_ids, positions=positions, forward_batch=forward_batch
            )
        finally:
            self._query_buffer.reset()


class GlmLoopForConditionalGenerationNextN(Glm5NextForConditionalGenerationNextN):
    supports_pd_decode_metadata_only_mm_inputs = True
    # enorm/hnorm run on RMSNorm like every target norm, so the draft keeps the
    # reference's eh_proj input bit for bit.
    fuse_eh_norm = False
    # A per-layer quantization map names the checkpoint shards of the fused
    # projections; the loader resolves the draft's through the target's mapping.
    packed_modules_mapping = Glm5NextForConditionalGeneration.packed_modules_mapping

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        self.query_buffer = PaddedQueryBuffer()
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        attn = self.model.decoder.self_attn
        attn.loop_force_mla = True
        attn.attn_mqa.loop_force_mla = True
        attach_padded_query_buffer(attn, self.query_buffer)

    def _build_model(self, config, quant_config, prefix: str) -> _GlmLoopModelNextN:
        return _GlmLoopModelNextN(
            config,
            quant_config=quant_config,
            prefix=prefix,
            fuse_eh_norm=self.fuse_eh_norm,
            query_buffer=self.query_buffer,
        )

    @classmethod
    def get_hf_to_sglang_mapper(cls, config) -> WeightsMapper:
        """Module-name rules for the draft, keyed on physical and expanded MTP ids."""
        layout = _require_layout(config)
        physical = layout.physical_layers
        draft_rules: dict[str, str] = {}
        for ckpt_prefix in (
            f"model.language_model.layers.{physical}",
            f"model.layers.{physical}",
            f"model.layers.{layout.effective_layers}",
        ):
            # eh_proj/enorm/hnorm sit beside the block under `model`.
            draft_rules[f"{ckpt_prefix}.eh_proj"] = "model.eh_proj"
            draft_rules[f"{ckpt_prefix}.enorm"] = "model.enorm"
            draft_rules[f"{ckpt_prefix}.hnorm"] = "model.hnorm"
            draft_rules[ckpt_prefix] = "model.decoder"
        return Glm5NextForConditionalGeneration.hf_to_sglang_mapper | WeightsMapper(
            orig_to_new_substr=draft_rules,
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        layout = _require_layout(self.config)
        return super().load_weights(iter_glm_loop_nextn_weights(weights, layout))


def _require_layout(config):
    layout = resolve_glm_loop_layout(getattr(config, "text_config", config))
    if layout is None:
        raise ValueError(
            "GlmLoopForConditionalGenerationNextN requires the loop_* layout "
            "fields in the checkpoint config"
        )
    return layout


EntryClass = [GlmLoopForConditionalGenerationNextN]
