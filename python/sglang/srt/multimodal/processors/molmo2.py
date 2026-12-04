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
"""SGLang multimodal processor for Molmo2."""

from __future__ import annotations

import asyncio
from typing import Dict, List, Optional, Tuple, Union

import torch

from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.models.molmo2 import Molmo2ForConditionalGeneration
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.molmo2 import (
    IMAGE_PROMPT,
    VIDEO_PROMPT,
    Molmo2HFProcessor,
)
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor as SGLangBaseProcessor,
)
from sglang.srt.multimodal.processors.base_processor import (
    MultimodalSpecialTokens,
)


class Molmo2SGLangProcessor(SGLangBaseProcessor):
    """Multimodal processor for Molmo2 matching HF Molmo2Processor bit-for-bit."""

    models = [Molmo2ForConditionalGeneration]
    # Keep PIL decoding exact to match HF Molmo2Processor without GPU JPEG LSB drift.
    gpu_image_decode = False

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.IM_START_TOKEN_ID = hf_config.image_start_token_id
        self.IM_END_TOKEN_ID = hf_config.image_end_token_id
        self.IM_PATCH_TOKEN_ID = hf_config.image_patch_id
        self.LOW_RES_IM_START_TOKEN_ID = hf_config.low_res_image_start_token_id
        self.IM_COL_TOKEN_ID = hf_config.image_col_id

        self.mm_tokens = MultimodalSpecialTokens(
            image_token=IMAGE_PROMPT,
            image_token_id=hf_config.image_patch_id,
            video_token=VIDEO_PROMPT,
            video_token_id=hf_config.image_patch_id,
        ).build(_processor)

        self.ATTR_NAME_TO_MODALITY["image_token_pooling"] = Modality.IMAGE
        self.ATTR_NAME_TO_MODALITY["image_tokens"] = Modality.IMAGE
        self.ATTR_NAME_TO_MODALITY["image_grids"] = Modality.IMAGE
        self.ATTR_NAME_TO_MODALITY["image_num_crops"] = Modality.IMAGE

    def _preprocess_images_and_tokenize(
        self,
        input_text: str,
        images: list,
    ) -> Tuple[List[int], List[MultimodalDataItem]]:
        proc: Molmo2HFProcessor = self._processor
        tokenizer = proc.tokenizer
        image_processor = proc.image_processor

        num_placeholders = input_text.count(IMAGE_PROMPT)
        if images and num_placeholders == 0:
            # Mirror Molmo2 chat_template placement when caller omits <|image|>
            if len(images) == 1:
                input_text = IMAGE_PROMPT + input_text
            else:
                prefix = "".join(
                    f"Image {i + 1}{IMAGE_PROMPT}" for i in range(len(images))
                )
                input_text = prefix + input_text
            num_placeholders = len(images)

        if images and num_placeholders != len(images):
            raise ValueError(
                f"Number of <|image|> placeholders ({num_placeholders}) does not match "
                f"number of images ({len(images)})"
            )

        # Split prompt around each <|image|> placeholder so we obtain exact spans
        # while keeping tokenization 100% identical to HF Molmo2Processor.
        segments = input_text.split(IMAGE_PROMPT) if images else [input_text]

        bos_id = proc.get_bos_token_id()
        full_input_ids: List[int] = []
        mm_items: List[MultimodalDataItem] = []

        # Tokenize segment 0 first and prepend BOS if absent (HF insert_bos logic).
        seg0_ids = (
            tokenizer.encode(segments[0], add_special_tokens=False)
            if segments[0]
            else []
        )
        if not seg0_ids or seg0_ids[0] != bos_id:
            full_input_ids.append(bos_id)
        full_input_ids.extend(seg0_ids)

        for img_idx, image in enumerate(images):
            grid, crops, pooled_idx = image_processor.process_single_image(image)
            img_token_ids = proc.get_image_token_ids(grid)

            span_start = len(full_input_ids)
            full_input_ids.extend(img_token_ids)
            span_end = len(full_input_ids) - 1  # inclusive

            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=torch.from_numpy(crops),
                offsets=[(span_start, span_end)],
                model_specific_data={
                    "image_token_pooling": torch.from_numpy(pooled_idx),
                    "image_tokens": torch.tensor(img_token_ids, dtype=torch.long),
                },
            )
            item.set_pad_value()
            mm_items.append(item)

            seg_next = segments[img_idx + 1]
            if seg_next:
                full_input_ids.extend(
                    tokenizer.encode(seg_next, add_special_tokens=False)
                )

        return full_input_ids, mm_items

    async def process_mm_data_async(
        self,
        image_data: Optional[List[Union[str, bytes, Dict]]] = None,
        input_text: Union[str, List[int]] = "",
        request_obj=None,
        *args,
        **kwargs,
    ) -> MultimodalProcessorOutput:
        if kwargs.get("video_data"):
            raise NotImplementedError("Molmo2 video input is not yet supported.")
        if kwargs.get("audio_data"):
            raise NotImplementedError("Molmo2 audio input is not supported.")
        base_output = await self.load_mm_data(
            prompt=input_text,
            image_data=image_data,
            multimodal_tokens=self.mm_tokens,
            discard_alpha_channel=True,
        )

        # Offload CPU-bound torchvision resize/patchify to thread pool so the
        # tokenizer event loop stays responsive under concurrent requests.
        loop = asyncio.get_running_loop()
        input_ids, mm_items = await loop.run_in_executor(
            self.io_executor,
            self._preprocess_images_and_tokenize,
            base_output.input_text,
            base_output.images or [],
        )

        return MultimodalProcessorOutput(
            input_ids=input_ids,
            mm_items=mm_items,
            im_token_id=self.IM_PATCH_TOKEN_ID,
            im_start_id=self.IM_START_TOKEN_ID,
            im_end_id=self.IM_END_TOKEN_ID,
        )
