# Copyright 2023-2026 SGLang Team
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
"""SGLang multimodal processor for Muse Glimmer (images)."""

from typing import Dict, List, Union

from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.models.muse_glimmer import MuseGlimmerForConditionalGeneration
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor as SGLangBaseProcessor,
)
from sglang.srt.multimodal.processors.base_processor import (
    MultimodalSpecialTokens,
)


class MuseGlimmerMultimodalProcessor(SGLangBaseProcessor):
    models = [MuseGlimmerForConditionalGeneration]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)

        self.image_token_id = _processor.image_token_id
        self.image_boundary_ids = None
        if _processor.image_processor.use_ij_pos_encoding:
            self.image_boundary_ids = _processor.tokenizer.convert_tokens_to_ids(
                ["<|image_start|>", "<|image_end|>"]
            )

        self.mm_tokens = MultimodalSpecialTokens(
            image_token=_processor.image_token,
            image_token_id=self.image_token_id,
        ).build(_processor)

    async def process_mm_data_async(
        self,
        image_data: List[Union[str, bytes, Dict]],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        base_output = await self.load_mm_data(
            prompt=input_text,
            image_data=image_data,
            multimodal_tokens=self.mm_tokens,
        )
        if self.image_boundary_ids and any(
            not isinstance(image, dict) for image in base_output.images
        ):
            base_output.input_text = base_output.input_text.replace(
                "<|image_start|><|patch|><|image_end|>", "<|patch|>"
            )
            # Pretokenized prompts expand from the caller's IDs, bypassing replace_image_token.
            ids = base_output.input_ids
            if ids is not None:
                start, end = self.image_boundary_ids
                wrapped = []
                for i, token in enumerate(ids):
                    if token == self.image_token_id and (i == 0 or ids[i - 1] != start):
                        wrapped.append(start)
                    wrapped.append(token)
                    if token == self.image_token_id and (
                        i + 1 == len(ids) or ids[i + 1] != end
                    ):
                        wrapped.append(end)
                base_output.input_ids = wrapped
        mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(
            base_output, self.mm_tokens
        )
        return MultimodalProcessorOutput(
            input_ids=input_ids.tolist(),
            mm_items=mm_items,
            im_token_id=self.image_token_id,
        )
