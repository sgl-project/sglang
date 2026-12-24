# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Multimodal processor for Granite Docling (IBM).

The heavy lifting (page tiling, prompt expansion) lives in the vendored
``GraniteDoclingProcessor``; this class only wires it into SGLang's
multimodal pipeline.
"""

from typing import List, Optional, Union

from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.models.granite_docling import GraniteDoclingForConditionalGeneration
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)


class GraniteDoclingMultimodalProcessor(BaseMultimodalProcessor):
    models = [GraniteDoclingForConditionalGeneration]
    gpu_image_decode = False

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.IMAGE_TOKEN_ID = hf_config.image_token_id
        # Tile padding mask travels with the image feature; without the
        # mapping the collection would drop it.
        self.ATTR_NAME_TO_MODALITY["pixel_attention_mask"] = Modality.IMAGE
        self.mm_tokens = MultimodalSpecialTokens(
            image_token="<image>",
            image_token_id=self.IMAGE_TOKEN_ID,
        ).build(_processor)

    async def process_mm_data_async(
        self,
        image_data: Optional[List[Union[str, bytes]]],
        audio_data,
        input_text: str,
        request_obj,
        **kwargs,
    ):
        if not image_data:
            input_ids = self._tokenizer(
                input_text, return_tensors="pt", add_special_tokens=False
            ).input_ids
            return MultimodalProcessorOutput(
                input_ids=input_ids.squeeze(0).tolist(),
                mm_items=[],
                im_token_id=self.IMAGE_TOKEN_ID,
            )

        base_output = await self.load_mm_data(
            prompt=input_text,
            image_data=image_data,
            multimodal_tokens=self.mm_tokens,
        )
        mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(
            base_output, self.mm_tokens
        )

        return MultimodalProcessorOutput(
            input_ids=input_ids.tolist(),
            mm_items=mm_items,
            im_token_id=self.IMAGE_TOKEN_ID,
        )
