from typing import List, Optional, Union

import torch

from sglang.srt.models.jina_ocr import JinaOCRForCausalLM
from sglang.srt.multimodal.modality import MultimodalInputFormat
from sglang.srt.multimodal.multimodal_processor_mixin import MultimodalProcessorMixin
from sglang.srt.multimodal.processors.deepseek_ocr import DeepseekOCRProcessor


def _count_pages(*, item) -> int:
    if not isinstance(item, dict):
        return 1
    if (
        MultimodalProcessorMixin._get_preprocessed_input_format(item)
        != MultimodalInputFormat.PROCESSOR_OUTPUT
    ):
        return 1
    spatial_crop = item.get("images_spatial_crop")
    pixel_values = item.get("pixel_values")
    crop_pages = 1 if spatial_crop is None else _leading_count(spatial_crop, rank=1)
    view_pages = 1 if pixel_values is None else _leading_count(pixel_values, rank=3)
    return max(crop_pages, view_pages)


def _leading_count(tensor, *, rank: int) -> int:
    """Entries stacked in front of the last `rank` dims of one page's data."""
    try:
        shape = torch.as_tensor(tensor).shape
    except (TypeError, RuntimeError, ValueError) as error:
        raise ValueError(
            f"Jina-OCR cannot read the page count of a processor_output: {error}"
        ) from error
    return shape[-rank - 1] if len(shape) > rank else 1


def require_single_image(
    *, image_data: Optional[List[Union[str, bytes, dict]]]
) -> None:
    # we reject multi-page requests, as the underlying deepseek ocr implementation cannot handle them
    if image_data is None:
        return
    pages = sum(_count_pages(item=item) for item in image_data)
    if pages > 1:
        raise ValueError(
            "Jina-OCR supports one image per request, "
            f"got {pages}; send each page as its own request."
        )


class JinaOCRProcessor(DeepseekOCRProcessor):
    models = [JinaOCRForCausalLM]

    async def process_mm_data_async(
        self, image_data: List[Union[str, bytes]], input_text, *args, **kwargs
    ):
        require_single_image(image_data=image_data)
        return await super().process_mm_data_async(
            image_data, input_text, *args, **kwargs
        )
