# SPDX-License-Identifier: Apache-2.0
# Adapted from sensenova/SenseNova-Decision-4B (Apache-2.0):
# https://huggingface.co/sensenova/SenseNova-Decision-4B
"""SenseNova-Decision model and readout pooler built on the Qwen3.5 backbone."""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.srt.configs.sensenova_decision import (
    LAYOUT_MODE_BBOX,
    LAYOUT_MODE_CLASSIFICATION,
    SenseNovaDecisionConfig,
    load_sensenova_decision_config,
    parse_sensenova_decision_layout,
)
from sglang.srt.layers.pooler import EmbeddingPoolerOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from sglang.srt.runtime_context import get_model

_HEAD_PREFIXES = (
    "lm_head.",
    "bbox_head.",
    "bbox_confidence_head.",
    "temporal_head.",
    "temporal_confidence_head.",
)


class ScalarHead(nn.Module):
    """Project marker hidden states into one coordinate per slot or one quality score."""

    def __init__(self, hidden_size: int, width: int, slots: int = 1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.in_proj = nn.Linear(hidden_size * slots, width)
        self.out_proj = nn.Linear(width, 1)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        features = self.norm(states).reshape(-1, self.in_proj.in_features)
        return self.out_proj(F.silu(self.in_proj(features))).squeeze(-1)


class SenseNovaDecisionPooler(nn.Module):
    """Read classification logits or localization coordinates from final hidden states."""

    def __init__(
        self,
        hidden_size: int,
        num_classes: int,
        bbox_intermediate_size: int,
        bbox_confidence_size: int,
        temporal_intermediate_size: int,
        temporal_confidence_size: int,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.lm_head = nn.Linear(hidden_size, num_classes, bias=False)
        self.bbox_head = ScalarHead(hidden_size, bbox_intermediate_size, slots=1)
        self.temporal_head = ScalarHead(
            hidden_size, temporal_intermediate_size, slots=1
        )
        self.bbox_confidence_head = ScalarHead(
            hidden_size, bbox_confidence_size, slots=4
        )
        self.temporal_confidence_head = ScalarHead(
            hidden_size, temporal_confidence_size, slots=2
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> EmbeddingPoolerOutput:
        lengths = forward_batch.extend_seq_lens_cpu
        raw_layouts = forward_batch.decision_layouts
        if raw_layouts is None or lengths is None:
            empty = hidden_states.new_empty((0,), dtype=torch.float32)
            return EmbeddingPoolerOutput(
                embeddings=[empty for _ in range(forward_batch.batch_size)]
            )

        prefix_lengths = forward_batch.extend_prefix_lens_cpu or [0] * len(lengths)
        outputs: list[torch.Tensor] = []
        offset = 0
        for layout, prefix_len, length in zip(raw_layouts, prefix_lengths, lengths):
            seq_hidden = hidden_states[offset : offset + length]
            offset += length
            if layout is None or prefix_len != 0 or length <= 0:
                outputs.append(hidden_states.new_empty((0,), dtype=torch.float32))
                continue
            try:
                mode, params = parse_sensenova_decision_layout(
                    layout,
                    length,
                    num_classes=self.num_classes,
                )
            except ValueError:
                outputs.append(hidden_states.new_empty((0,), dtype=torch.float32))
                continue

            if mode == LAYOUT_MODE_CLASSIFICATION:
                num_keys = params[0]
                logits = self.lm_head(seq_hidden[-1])[:num_keys].float()
                outputs.append(logits)
            elif mode == LAYOUT_MODE_BBOX:
                idx = torch.tensor(params, device=seq_hidden.device, dtype=torch.long)
                states = seq_hidden.index_select(0, idx)
                # Preserve checkpoint sigmoid cast order: BF16 sigmoid before FP32 cast.
                values = self.bbox_head(states).sigmoid().float()
                quality = self.bbox_confidence_head(states).float().sigmoid().reshape(1)
                outputs.append(torch.cat((values, quality), dim=0))
            else:
                idx = torch.tensor(params, device=seq_hidden.device, dtype=torch.long)
                states = seq_hidden.index_select(0, idx)
                values = self.temporal_head(states).float().sigmoid()
                quality = (
                    self.temporal_confidence_head(states).float().sigmoid().reshape(1)
                )
                outputs.append(torch.cat((values, quality), dim=0))

        return EmbeddingPoolerOutput(embeddings=outputs)


class SenseNovaDecisionModel(Qwen3_5ForConditionalGeneration):
    """Qwen3.5 multimodal hybrid backbone paired with SenseNova-Decision readout heads."""

    def __init__(
        self,
        config: SenseNovaDecisionConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        model = get_model()
        sidecar = load_sensenova_decision_config(model.model_path, model.revision)
        head_cfg = sidecar["head"]
        bbox_cfg = head_cfg["bbox"]
        temporal_cfg = head_cfg["temporal"]
        self.pooler = SenseNovaDecisionPooler(
            hidden_size=self.config.hidden_size,
            num_classes=int(head_cfg["num_classes"]),
            bbox_intermediate_size=int(bbox_cfg["intermediate_size"]),
            bbox_confidence_size=int(bbox_cfg["confidence_size"]),
            temporal_intermediate_size=int(temporal_cfg["intermediate_size"]),
            temporal_confidence_size=int(temporal_cfg["confidence_size"]),
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        pooler_params = dict(self.pooler.named_parameters())
        loaded_head_params: set[str] = set()
        backbone_weights: list[Tuple[str, torch.Tensor]] = []

        for name, loaded_weight in weights:
            stripped = name[len("model.") :] if name.startswith("model.") else name
            if stripped.startswith(_HEAD_PREFIXES):
                if stripped not in pooler_params:
                    raise ValueError(
                        f"Unexpected SenseNova-Decision head weight '{name}'"
                    )
                param = pooler_params[stripped]
                default_weight_loader(param, loaded_weight)
                loaded_head_params.add(stripped)
            elif stripped.startswith(("model.language_model.", "model.visual.")):
                backbone_weights.append((stripped, loaded_weight))
            else:
                raise ValueError(
                    f"Unexpected SenseNova-Decision checkpoint weight '{name}'"
                )

        missing_head_params = sorted(set(pooler_params) - loaded_head_params)
        if missing_head_params:
            raise ValueError(
                "Missing SenseNova-Decision head weights: "
                + ", ".join(missing_head_params)
            )
        return super().load_weights(backbone_weights)


EntryClass = SenseNovaDecisionModel
