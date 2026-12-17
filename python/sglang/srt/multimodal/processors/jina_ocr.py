from typing import List, Optional, Union

from sglang.srt.models.jina_ocr import JinaOCRForCausalLM
from sglang.srt.multimodal.processors.deepseek_ocr import DeepseekOCRProcessor


def require_single_image(*, image_data: Optional[List[Union[str, bytes]]]) -> None:
    # we reject multi-page requests, as the underlying deepseek ocr implementation cannot handle them
    if image_data is not None and len(image_data) > 1:
        raise ValueError(
            "Jina-OCR supports one image per request, "
            f"got {len(image_data)}; send each page as its own request."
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
