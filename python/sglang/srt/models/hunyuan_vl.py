# Copyright 2025 The HunYuan team.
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
"""HunyuanOCR (HunYuanVL): the Hy4 vision tower feeding a HunYuan dense decoder."""

from typing import Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.configs.hy_v4 import HYV4VLVisionConfig
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.managers.mm_utils import pad_mm_tokens, prepare_mm_inputs
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.hunyuan import HunYuanDenseV1ForCausalLM
from sglang.srt.models.hunyuan_v4_vl import HYV4VisionPatchEmbed, HYV4VisionTransformer

_VISION_PREFIXES = ("vit.vit.", "model.vit.", "vit.")


def xdrope_axis_of_dim(mrope_section: list[int]) -> torch.Tensor:
    """The position row each rotary dim reads, for one head."""
    # Both halves of a rotation pair read one row, as in Tencent's release and vLLM 0.28;
    # transformers 5.x splits them across rows, which scores worse on OmniDocBench.
    half = torch.arange(len(mrope_section)).repeat_interleave(
        torch.tensor(mrope_section)
    )
    return half.repeat(2)


class HunYuanVLRotaryEmbedding(nn.Module):
    """XD-RoPE: rotary dims read the [position, width, height, image index] rows."""

    def __init__(self, rope: RotaryEmbedding, mrope_section: list[int]):
        super().__init__()
        if not rope.is_neox_style or rope.rotary_dim != rope.head_size:
            raise ValueError("HunYuanVL XD-RoPE rotates whole heads in neox layout")
        if 2 * sum(mrope_section) != rope.rotary_dim:
            raise ValueError(
                f"mrope_section {mrope_section} does not cover half of a "
                f"{rope.rotary_dim}-dim head"
            )
        self.rope = rope
        self.register_buffer(
            "axis_of_dim", xdrope_axis_of_dim(mrope_section), persistent=False
        )
        self.register_buffer(
            "angle_of_dim",
            torch.arange(rope.rotary_dim) % (rope.rotary_dim // 2),
            persistent=False,
        )

    def forward(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if positions.ndim == 1:
            return self.rope(positions, query, key)
        cos, sin = self.rope.cos_sin_cache[positions].float().chunk(2, dim=-1)
        cos = cos[self.axis_of_dim, :, self.angle_of_dim].t().unsqueeze(1)
        sin = sin[self.axis_of_dim, :, self.angle_of_dim].t().unsqueeze(1)
        return self._rotate(query, cos, sin), self._rotate(key, cos, sin)

    def _rotate(
        self, states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        heads = states.reshape(states.shape[0], -1, self.rope.head_size).float()
        first, second = heads.chunk(2, dim=-1)
        rotated = heads * cos + torch.cat((-second, first), dim=-1) * sin
        return rotated.to(states.dtype).reshape(states.shape)


class HunYuanVLPatchEmbed(HYV4VisionPatchEmbed):
    def forward(
        self, pixel_values: torch.Tensor, grid_thw: list[list[int]]
    ) -> torch.Tensor:
        config = self.config
        patches = pixel_values.reshape(
            -1, config.num_channels, config.patch_size, config.patch_size
        )
        patches = self.patch_embedding(patches).flatten(1).unsqueeze(0)
        positions = (
            self.position_embedding.weight[1:]
            .float()
            .reshape(1, self.position_edge, self.position_edge, config.hidden_size)
            .permute(0, 3, 1, 2)
        )
        positional = []
        for t, h, w in grid_thw:
            # transformers resizes to the grid; Hy4 scales by (h + 0.1) / edge instead.
            resized = F.interpolate(
                positions,
                size=(h, w),
                mode=config.interpolate_mode,
                align_corners=False,
            )
            positional.append(
                resized.flatten(2).transpose(1, 2).to(patches.dtype).repeat(1, t, 1)
            )
        return patches + torch.cat(positional, dim=1)


def _vision_tower_config(config: PretrainedConfig) -> HYV4VLVisionConfig:
    vision = config.vision_config
    return HYV4VLVisionConfig(
        hidden_size=vision.hidden_size,
        intermediate_size=vision.intermediate_size,
        num_hidden_layers=vision.num_hidden_layers,
        num_attention_heads=vision.num_attention_heads,
        num_channels=vision.num_channels,
        patch_size=vision.patch_size,
        spatial_merge_size=vision.spatial_merge_size,
        temporal_patch_size=vision.temporal_patch_size,
        out_hidden_size=vision.text_hidden_size,
        hidden_act=vision.hidden_act,
        rms_norm_eps=vision.rms_norm_eps,
        max_image_size=vision.max_image_size,
        interpolate_mode=vision.interpolate_mode,
        cat_extra_token=1,
    )


class HunYuanVLForConditionalGeneration(HunYuanDenseV1ForCausalLM):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
    ) -> None:
        text_config = config.text_config
        # Every HunYuanVL checkpoint normalizes rotated queries and keys.
        text_config.use_qk_norm = True
        super().__init__(text_config, quant_config)
        vision_config = _vision_tower_config(config)
        self.visual = HYV4VisionTransformer(
            vision_config, quant_config=None, prefix="visual"
        )
        self.visual.embeddings = HunYuanVLPatchEmbed(vision_config)
        xdrope = HunYuanVLRotaryEmbedding(
            self.model.layers[0].self_attn.rotary_emb,
            text_config.rope_parameters["mrope_section"],
        )
        for layer in self.model.layers:
            layer.self_attn.rotary_emb = xdrope

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def pad_input_ids(self, input_ids, mm_inputs: MultimodalInputs):
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        pixel_values = torch.cat([item.feature for item in items], dim=0)
        grid_thw = torch.cat([item.image_grid_thw for item in items], dim=0)
        return torch.cat(self.visual(pixel_values, grid_thw.tolist()), dim=0)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not forward_batch.forward_mode.is_decode():
            # The runtime carries [width, height, image index]; row 0 is the position.
            positions = torch.cat(
                (positions.unsqueeze(0), forward_batch.mrope_positions)
            )
        if input_embeds is None:
            input_embeds = prepare_mm_inputs(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self,
                kwargs={},
                multimodal_model=self,
            )
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        vision_weights = []

        def text_weights():
            for name, loaded_weight in weights:
                for prefix in _VISION_PREFIXES:
                    if name.startswith(prefix):
                        vision_weights.append(
                            (name.removeprefix(prefix), loaded_weight)
                        )
                        break
                else:
                    yield name, loaded_weight

        super().load_weights(text_weights())
        self.visual.load_weights(vision_weights)


EntryClass = [HunYuanVLForConditionalGeneration]
