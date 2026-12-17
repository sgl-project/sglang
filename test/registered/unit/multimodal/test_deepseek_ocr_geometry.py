"""A large square page must get Jina-OCR's 3x3 local crop grid, while DeepSeek-OCR
stays capped at 6 crops. Jina-OCR takes one page per prompt.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image
from transformers import ProcessorMixin

from sglang.srt.configs.deepseek_ocr import DeepseekOCRProcessor
from sglang.srt.configs.jina_ocr import JinaOCRHFProcessor
from sglang.srt.multimodal.processors.deepseek_ocr import apply_ocr_geometry
from sglang.srt.multimodal.processors.jina_ocr import require_single_image
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _ocr1_config() -> SimpleNamespace:
    """DeepSeek-OCR: deeplip_b_l vision encoder, 2048-dim projector."""
    return SimpleNamespace(
        vision_config=SimpleNamespace(model_name="deeplip_b_l"),
        projector_config=SimpleNamespace(input_dim=2048),
    )


def _stub_tokenizer() -> MagicMock:
    tokenizer = MagicMock(bos_token_id=0, eos_token_id=1, pad_token_id=2)
    tokenizer.vocab = {"<image>": 3}
    tokenizer.encode.return_value = []
    return tokenizer


class TestDeepseekOcrGeometry(CustomTestCase):
    def test_crop_limit_is_9_for_jina_and_6_for_deepseek(self):
        page = Image.new("RGB", (1920, 1920))
        jina = (JinaOCRHFProcessor, {}, [3, 3])
        deepseek = (
            DeepseekOCRProcessor,
            dict(
                candidate_resolutions=((1024, 1024),),
                patch_size=16,
                downsample_ratio=4,
            ),
            [2, 2],
        )
        for processor_class, kwargs, expected_grid in (jina, deepseek):
            with patch.object(ProcessorMixin, "__init__", return_value=None):
                processor = processor_class(tokenizer=_stub_tokenizer(), **kwargs)
            apply_ocr_geometry(processor, _ocr1_config())

            _, _, images_crop, _, spatial_crop, _, _ = processor.tokenize_with_images(
                conversation="<image>", images=[page]
            )

            self.assertEqual(spatial_crop.tolist(), [expected_grid])
            self.assertEqual(images_crop.shape[1], expected_grid[0] * expected_grid[1])

    def test_jina_rejects_more_than_one_page(self):
        # Two pages would otherwise reach the model with every page's crops and
        # crash its crop reshape, after the request was already scheduled.
        with self.assertRaisesRegex(ValueError, "one image per request"):
            require_single_image(image_data=["a.png", "b.png"])

        for accepted in (None, [], ["a.png"]):
            require_single_image(image_data=accepted)


if __name__ == "__main__":
    unittest.main()
