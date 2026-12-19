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
* the LLM, SigLIP tower and downsampling projector are stored separately.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch
from torch import nn
from transformers import SiglipVisionModel

from sglang.srt.configs.vila import VILAConfig
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils import add_prefix
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.llama import LlamaForCausalLM
from sglang.srt.models.llava import LlavaBaseForCausalLM
from sglang.srt.models.nvila import NVILAMultiModalProjectorDownsampleBlock
from sglang.srt.runtime_context import get_model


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


class LlavaLlamaModel(LlavaBaseForCausalLM):
    """VILA1.5: SigLIP tower + mlp_downsample projector + Llama language model.

    The class name must stay ``LlavaLlamaModel`` because SGLang's model registry
    keys on ``class.__name__`` and VILA's HF config declares that architecture.
    """

    allow_patterns_overrides = ["llm/*.safetensors"]
    safetensors_index_file = "llm/model.safetensors.index.json"
    fall_back_to_pt_during_load = False

    def __init__(
        self,
        config: VILAConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        if config.mm_projector_type != "mlp_downsample":
            raise ValueError(f"Unsupported VILA projector: {config.mm_projector_type}")

        self.language_model = LlamaForCausalLM(
            config.text_config,
            quant_config=quant_config,
            prefix=add_prefix("language_model", prefix),
        )
        self.vision_tower = SiglipVisionModel(config.vision_config)
        self.multi_modal_projector = VILAMultiModalProjector(config)

        self.vision_feature_layer = config.mm_vision_select_layer
        self.vision_feature_select_strategy = "full"
        self.image_size = self.vision_tower.config.image_size
        self.patch_size = self.vision_tower.config.patch_size
        self.image_feature_len = ((self.num_patches_per_side + 1) // 2) ** 2

        self.mm_patch_merge_type = "flat"
        self.image_aspect_ratio = "square"
        self.image_grid_pinpoints = None

        model_config = get_model()
        self.secondary_weights = [
            DefaultModelLoader.Source(
                model_or_path=model_config.model_path,
                revision=model_config.revision,
                prefix=weight_prefix,
                allow_patterns_overrides=[f"{subfolder}/model.safetensors"],
                safetensors_index_file=None,
            )
            for subfolder, weight_prefix in (
                ("vision_tower", "vision_tower."),
                ("mm_projector", "multi_modal_projector."),
            )
        ]

    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return super().encode_images(pixel_values.to(dtype=self.vision_tower.dtype))

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        params = dict(self.named_parameters())

        def language_weights():
            for name, tensor in weights:
                if not name.startswith(("vision_tower.", "multi_modal_projector.")):
                    yield name, tensor
                    continue
                if name not in params and name.startswith("vision_tower.vision_model."):
                    name = name.replace(
                        "vision_tower.vision_model.", "vision_tower.", 1
                    )
                param = params[name]
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, tensor)

        self.language_model.load_weights(language_weights())


EntryClass = [LlavaLlamaModel]
