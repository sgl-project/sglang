import unittest

from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaTokenizerFast

from sglang.srt.configs.deepseek_ocr import DeepseekOCRProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_CROP_SIZE = 640
_PAD_GRAY = (127.0 / 255 - 0.5) / 0.5


def _make_processor() -> DeepseekOCRProcessor:
    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2, "<pad>": 3, "<image>": 4, "SVG": 5}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = LlamaTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    processor = DeepseekOCRProcessor(
        tokenizer,
        candidate_resolutions=((_CROP_SIZE, _CROP_SIZE),),
        patch_size=16,
        downsample_ratio=4,
    )
    return processor


def _image_token_count(processor, output) -> int:
    return int((output.input_ids == processor.image_token_id).sum())


class TestDeepseekOCRGeometry(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.processor = _make_processor()
        self.image = Image.new("RGB", (300, 200), (255, 0, 0))

    def _call(self, **geometry):
        return self.processor(text=["<image> SVG:"], images=[self.image], **geometry)

    def test_default_geometry_keeps_the_deepseek_ocr_view(self):
        """Per-call geometry must not move the DeepSeek-OCR default: one 1024
        global view of 16 * (16 + 1) + 1 image tokens."""
        output = self._call()

        self.assertEqual(_image_token_count(self.processor, output), 273)
        self.assertEqual(tuple(output.pixel_values.shape), (1, 3, 1024, 1024))

    def test_per_call_geometry_sets_view_size_and_token_count(self):
        """A 2048 non-crop view is 32 rows of (32 + 1) tokens plus the view
        separator, so 1057 image tokens."""
        output = self._call(base_size=2048, image_size=2048, crop_mode=False)

        self.assertEqual(_image_token_count(self.processor, output), 32 * (32 + 1) + 1)
        self.assertEqual(tuple(output.pixel_values.shape), (1, 3, 2048, 2048))
        self.assertFalse(output.has_local_crops)

    def test_view_larger_than_the_crop_size_pads_instead_of_stretching(self):
        """A 300x200 page in a 2048 view keeps its aspect ratio with gray bars
        above and below; stretching it would fill the whole canvas."""
        red = self._call(base_size=2048, image_size=2048, crop_mode=False)
        red = red.pixel_values[0, 0]

        self.assertAlmostEqual(float(red[1024, 0]), 1.0, places=2)
        self.assertAlmostEqual(float(red[1024, 1024]), 1.0, places=2)
        self.assertAlmostEqual(float(red[0, 1024]), _PAD_GRAY, places=2)


if __name__ == "__main__":
    unittest.main()
