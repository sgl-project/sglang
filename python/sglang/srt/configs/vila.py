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
"""VILA config.

VILA checkpoints publish ``model_type="llava_llama"`` and
``architectures=["LlavaLlamaModel"]``, with the language, vision and projector
settings nested under ``llm_cfg`` / ``vision_tower_cfg`` / ``mm_projector_cfg``.
Vanilla Transformers cannot load that shape, so SGLang registers this config for
the ``llava_llama`` model type and flattens the nested fields into the Llava
attributes the shared multimodal code expects.
"""

from __future__ import annotations

import os
from typing import Any

from transformers import LlamaConfig, PretrainedConfig, SiglipVisionConfig


class VILAConfig(PretrainedConfig):
    model_type = "llava_llama"
    _auto_class = "AutoConfig"

    def __init__(
        self,
        *,
        llm_cfg: dict[str, Any] | None = None,
        vision_tower_cfg: dict[str, Any] | None = None,
        mm_projector_cfg: dict[str, Any] | None = None,
        text_config: dict[str, Any] | None = None,
        vision_config: dict[str, Any] | None = None,
        mm_vision_select_layer: int = -2,
        mm_vision_select_feature: str = "cls_patch",
        mm_projector_type: str = "mlp_downsample",
        image_aspect_ratio: str = "resize",
        image_token_index: int = -200,
        mm_vision_tower: str | None = None,
        **kwargs,
    ) -> None:
        llm = llm_cfg or text_config or {}
        vision = vision_tower_cfg or vision_config or {}
        projector = mm_projector_cfg or {}

        self.text_config = LlamaConfig(**llm) if isinstance(llm, dict) else llm
        self.vision_config = (
            SiglipVisionConfig(**vision) if isinstance(vision, dict) else vision
        )

        # Flattened attributes consumed by sglang.srt.models.llava.
        self.hidden_size = self.text_config.hidden_size
        self.mm_hidden_size = self.vision_config.hidden_size
        self.mm_vision_select_layer = mm_vision_select_layer
        self.mm_vision_select_feature = mm_vision_select_feature
        self.mm_projector_type = projector.get("mm_projector_type", mm_projector_type)
        self.image_aspect_ratio = image_aspect_ratio
        self.image_token_index = image_token_index

        # VILA stores the SigLIP tower inside the checkpoint directory. The
        # config itself has no path, so derive it from the model location.
        model_path = kwargs.get("_name_or_path") or ""
        # VILA checkpoints keep the SigLIP tower in a local `vision_tower/`
        # directory, referenced by vision_tower_cfg._name_or_path.
        local_vision_path = vision.get("_name_or_path") if isinstance(vision, dict) else None
        self.mm_vision_tower = mm_vision_tower or local_vision_path or os.path.join(
            model_path, "vision_tower"
        )

        super().__init__(**kwargs)
