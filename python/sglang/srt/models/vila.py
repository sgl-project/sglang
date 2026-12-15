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
"""Inference-only VILA (VILA1.5) model compatible with its HuggingFace weights.

VILA is a LLaVA-derived model with two differences that matter here:

* the HF config uses ``architectures=["LlavaLlamaModel"]`` and nested config
  objects (see ``sglang.srt.configs.vila``);
* the multimodal projector is ``mlp_downsample``: a 2x2 patch downsample block,
  LayerNorm, two Linear layers. Its checkpoint keys are
  ``model.mm_projector.layers.{1,2,4}.*``.

Everything else — padding, image embedding, forward, sampling — is shared with
the LLaVA Llama path.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch
from torch import nn
from transformers import SiglipVisionModel

from sglang.srt.configs.vila import VILAConfig
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.llava import LlavaLlamaForCausalLM
from sglang.srt.models.nvila import NVILAMultiModalProjectorDownsampleBlock
from sglang.srt.utils import logger


class VILAMultiModalProjector(nn.Module):
    """VILA's ``mlp_downsample`` projector.

    Checkpoint layout: layers.1 = LayerNorm(4*vision_hidden),
    layers.2 = Linear(4*vision_hidden, text_hidden), layers.4 =
    Linear(text_hidden, text_hidden); layers.0/3 have no parameters.
    """

    def __init__(self, config: VILAConfig):
        super().__init__()
        vision_hidden = config.mm_hidden_size
        text_hidden = config.text_config.hidden_size
        self.layers = nn.Sequential(
            NVILAMultiModalProjectorDownsampleBlock(),
            nn.LayerNorm(4 * vision_hidden),
            nn.Linear(4 * vision_hidden, text_hidden),
            nn.GELU(),
            nn.Linear(text_hidden, text_hidden),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class LlavaLlamaModel(LlavaLlamaForCausalLM):
    """VILA1.5: SigLIP tower + mlp_downsample projector + Llama language model.

    The class name must stay ``LlavaLlamaModel`` because SGLang's model registry
    keys on ``class.__name__`` and VILA's HF config declares that architecture.
    """

    def __init__(
        self,
        config: VILAConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.multi_modal_projector = VILAMultiModalProjector(config)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        vision_path = self.config.mm_vision_tower
        if not vision_path:
            raise ValueError("VILA config has no vision tower path")
        device = next(self.language_model.parameters()).device
        self.vision_tower = SiglipVisionModel.from_pretrained(
            vision_path, torch_dtype=torch.float16
        ).to(device)
        self.vision_tower.eval()

        # VILA selects patch tokens (mm_vision_select_feature="cls_patch" in the
        # checkpoint); the downsample block expects a square patch grid.
        self.vision_feature_layer = self.config.mm_vision_select_layer
        self.vision_feature_select_strategy = "patch"
        self.image_size = self.vision_tower.config.image_size
        self.patch_size = self.vision_tower.config.patch_size
        patches = self.image_size // self.patch_size
        padded = patches + (patches % 2)
        self.image_feature_len = (padded // 2) ** 2

        self.mm_patch_merge_type = "flat"
        self.image_aspect_ratio = "square"
        self.image_grid_pinpoints = None

        weight_map = {
            "model.mm_projector.": "multi_modal_projector.",
            "model.vision_tower.vision_tower.": "vision_tower.",
            "vision_tower.vision_model.": "vision_tower.",
            "model.image_newline": "language_model.model.image_newline",
        }
        params = dict(self.named_parameters())
        for name, loaded_weight in weights:
            if "projector" in name or "vision_tower" in name or "image_newline" in name:
                for old, new in weight_map.items():
                    if old in name:
                        name = name.replace(old, new)
                if name not in params:
                    logger.warning("Skipping unmatched VILA weight: %s", name)
                    continue
                param = params[name]
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, loaded_weight)
            else:
                self.language_model.load_weights([(name, loaded_weight)])


EntryClass = [LlavaLlamaModel]
