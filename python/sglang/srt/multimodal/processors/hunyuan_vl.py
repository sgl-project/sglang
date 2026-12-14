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
"""Multimodal processor for HunyuanOCR (HunYuanVL)."""

from typing import List, Union

import torch

from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.models.hunyuan_vl import HunYuanVLForConditionalGeneration
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)


def get_hunyuan_vl_mrope_positions(
    num_tokens: int,
    image_spans: list[tuple[int, int]],
    image_grid_thw: list[list[int]],
    spatial_merge_size: int,
) -> torch.Tensor:
    """[width, height, image index] rows; tokens off an image grid keep their index.

    `image_spans` are the inclusive placeholder spans, in prompt order.
    """
    positions = torch.arange(num_tokens).repeat(3, 1)
    if len(image_spans) != len(image_grid_thw):
        raise ValueError(
            f"HunYuanVL prompt has {len(image_spans)} image placeholder span(s) "
            f"for {len(image_grid_thw)} image grid(s)"
        )
    for image_index, (span, grid) in enumerate(zip(image_spans, image_grid_thw)):
        start, end = span
        rows = grid[1] // spatial_merge_size
        # Each grid row ends with a newline embedding.
        cols = grid[2] // spatial_merge_size + 1
        if end - start + 1 != rows * cols + 2:
            raise ValueError(
                f"HunYuanVL image placeholder span of {end - start + 1} tokens does "
                f"not match its {rows}x{cols} grid"
            )
        # The span opens with the image-begin embedding and closes with image-end.
        grid_slice = slice(start + 1, end)
        positions[0, grid_slice] = torch.arange(cols).repeat(rows)
        positions[1, grid_slice] = torch.arange(rows).repeat_interleave(cols)
        positions[2, grid_slice] = image_index
    return positions


def _image_spans_and_grids(
    mm_items: List[MultimodalDataItem],
) -> tuple[list[tuple[int, int]], list[list[int]]]:
    spans_with_grids = []
    for item in mm_items:
        if item.modality != Modality.IMAGE:
            continue
        grid = item.model_specific_data.get("image_grid_thw")
        if grid is None:
            raise ValueError("HunYuanVL image item is missing image_grid_thw")
        grids = torch.as_tensor(grid).reshape(-1, 3).tolist()
        if len(grids) != len(item.offsets):
            raise ValueError(
                f"HunYuanVL image item has {len(item.offsets)} placeholder span(s) "
                f"for {len(grids)} image grid(s)"
            )
        spans_with_grids.extend(zip(item.offsets, grids))
    spans_with_grids.sort(key=lambda pair: pair[0][0])
    return (
        [span for span, _ in spans_with_grids],
        [grid for _, grid in spans_with_grids],
    )


class HunYuanVLMultimodalProcessor(BaseMultimodalProcessor):
    models = [HunYuanVLForConditionalGeneration]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.mm_tokens = MultimodalSpecialTokens(
            image_token=(
                _processor.image_start_token
                + _processor.image_token
                + _processor.image_end_token
            ),
            image_token_id=hf_config.image_token_id,
        ).build(_processor)

    def compute_mrope_positions(self, input_ids, mm_items):
        image_spans, image_grid_thw = _image_spans_and_grids(mm_items)
        mrope_positions = get_hunyuan_vl_mrope_positions(
            num_tokens=len(input_ids),
            image_spans=image_spans,
            image_grid_thw=image_grid_thw,
            spatial_merge_size=self.hf_config.vision_config.spatial_merge_size,
        )
        # Generated tokens continue from the prompt length on every row.
        return mrope_positions, torch.zeros((1, 1), dtype=torch.long)

    async def process_mm_data_async(
        self,
        image_data: List[Union[str, bytes]],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ) -> MultimodalProcessorOutput:
        base_output = await self.load_mm_data(
            prompt=input_text,
            image_data=image_data,
            multimodal_tokens=self.mm_tokens,
        )
        mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(
            base_output, self.mm_tokens
        )
        input_ids = input_ids.flatten().tolist()
        mrope_positions, mrope_position_delta = self.compute_mrope_positions(
            input_ids, mm_items
        )
        return MultimodalProcessorOutput(
            input_ids=input_ids,
            mm_items=mm_items,
            im_start_id=self.hf_config.im_start_id,
            im_end_id=self.hf_config.im_end_id,
            im_token_id=self.mm_tokens.image_token_id,
            mrope_positions=mrope_positions,
            mrope_position_delta=mrope_position_delta,
        )
