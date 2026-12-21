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

from typing import Any

from transformers import LlamaConfig, PretrainedConfig, SiglipVisionConfig


class VILAConfig(PretrainedConfig):
    model_type = "llava_llama"
    _auto_class = "AutoConfig"
    sub_configs = {"text_config": LlamaConfig, "vision_config": SiglipVisionConfig}

    def __init__(
        self,
        *,
        llm_cfg: dict[str, Any] | None = None,
        vision_tower_cfg: dict[str, Any] | None = None,
        mm_projector_cfg: dict[str, Any] | None = None,
        text_config: dict[str, Any] | None = None,
        vision_config: dict[str, Any] | None = None,
        mm_vision_select_layer: int = -2,
        mm_projector_type: str = "mlp_downsample",
        image_aspect_ratio: str = "resize",
        image_token_index: int | None = None,
        s2: bool = False,
        **kwargs,
    ) -> None:
        if s2:
            raise ValueError(
                "VILA1.5 S2 checkpoints require multiscale vision encoding"
            )
        self.s2 = s2
        llm = llm_cfg or text_config or {}
        vision = vision_tower_cfg or vision_config or {}
        projector = mm_projector_cfg or {}

        self.text_config = LlamaConfig(**llm) if isinstance(llm, dict) else llm
        self.vision_config = (
            SiglipVisionConfig(**vision) if isinstance(vision, dict) else vision
        )

        self.hidden_size = self.text_config.hidden_size
        self.vocab_size = self.text_config.vocab_size
        self.mm_hidden_size = self.vision_config.hidden_size
        self.mm_vision_select_layer = mm_vision_select_layer
        self.mm_projector_type = projector.get("mm_projector_type", mm_projector_type)
        self.image_aspect_ratio = image_aspect_ratio
        self.image_token_index = (
            self.vocab_size if image_token_index is None else image_token_index
        )

        super().__init__(**kwargs)
