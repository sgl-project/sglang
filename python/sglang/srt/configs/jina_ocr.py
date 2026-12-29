"""Hugging Face-level processor for Jina-OCR-v1.

Jina's processor_config.json only carries its own remote-code fields (base_size,
crop_mode, image_size), while DeepseekOCRProcessor requires the three geometry
fields defaulted below. They are DeepSeek-OCR's values, which Jina's own processing
code also uses (1024 base view, 16 px patches, 4x downsample). The local crop limit
differs: Jina's code allows 9, DeepSeek-OCR's 6.
"""

from typing import Tuple

from transformers import LlamaTokenizerFast, PretrainedConfig

from sglang.srt.configs.deepseek_ocr import DeepseekOCRProcessor
from sglang.srt.configs.draft_model_config import register_draft_model_config
from sglang.srt.multimodal.customized_mm_processor_utils import (
    register_customized_processor,
)


class JinaOCRHFProcessor(DeepseekOCRProcessor):
    def __init__(
        self,
        tokenizer: LlamaTokenizerFast,
        candidate_resolutions: Tuple[Tuple[int, int]] = ((1024, 1024),),
        patch_size: int = 16,
        downsample_ratio: int = 4,
        max_crops: int = 9,
        **kwargs,
    ):
        super().__init__(
            tokenizer=tokenizer,
            candidate_resolutions=candidate_resolutions,
            patch_size=patch_size,
            downsample_ratio=downsample_ratio,
            max_crops=max_crops,
            **kwargs,
        )


@register_customized_processor(processor_class=JinaOCRHFProcessor)
class JinaOCRConfig(PretrainedConfig):
    model_type = "jina-ocr"


def is_jina_ocr_config(config) -> bool:
    return hasattr(config, "mtp_num_heads")


def _configure_jina_ocr_draft(model_config) -> None:
    model_config.hf_config.architectures[0] = "JinaOCRForCausalLMNextN"
    # The FastMTP draft has one attention layer; size its KV pool for it.
    model_config.hf_text_config.num_hidden_layers = 1


register_draft_model_config("JinaOCRForCausalLM", _configure_jina_ocr_draft)
