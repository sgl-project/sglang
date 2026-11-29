from typing import List, Union

from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.models.clip import CLIPModel
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)


class ClipImageProcessor(BaseMultimodalProcessor):
    models = [CLIPModel]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        # CLIP encodes each image independently and has no image token. Its
        # empty prompt ends in EOS, which can mark the image for the scheduler.
        self.mm_tokens = MultimodalSpecialTokens(
            image_token_id=self._tokenizer.eos_token_id
        ).build(_processor)

    async def process_mm_data_async(
        self, image_data: List[Union[str, bytes]], input_text, *args, **kwargs
    ):
        if image_data and len(image_data) > 1:
            raise ValueError("CLIP accepts one image per embedding input.")
        base_output = await self.fast_load_mm_data(
            prompt="" if image_data else input_text,
            multimodal_tokens=self.mm_tokens,
            image_data=image_data,
        )

        mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(
            base_output, self.mm_tokens
        )

        return MultimodalProcessorOutput(
            mm_items=mm_items,
            input_ids=input_ids.tolist(),
        )
