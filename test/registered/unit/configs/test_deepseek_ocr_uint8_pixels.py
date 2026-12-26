"""Raw uint8 OCR pixels plus the transform's lookup table give the floats exactly."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from sglang.srt.configs.deepseek_ocr import ImageTransform, unify_pixel_dtype
from sglang.srt.managers.mm_utils import _is_placeholder_crop
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HALF = (0.5, 0.5, 0.5)


def _image(mode: str = "RGB", size=(37, 23)) -> Image.Image:
    rng = np.random.default_rng(20261223)
    pixels = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(pixels).convert(mode)


def _transform() -> ImageTransform:
    return ImageTransform(mean=HALF, std=HALF, normalize=True)


class TestUint8Pixels(CustomTestCase):
    def test_lookup_table_reproduces_the_float_transform(self):
        transform = _transform()
        image = _image()
        raw = transform.as_uint8(image)
        self.assertEqual(raw.dtype, torch.uint8)
        self.assertEqual(tuple(raw.shape), (3, 23, 37))
        lut = transform.uint8_lut()
        self.assertTrue(torch.equal(lut[raw.long()], transform(image)))

    def test_only_rgb_and_normalized_images_ship_raw(self):
        self.assertIsNone(_transform().as_uint8(_image(mode="L")))
        plain = ImageTransform(mean=HALF, std=HALF, normalize=False)
        self.assertIsNone(plain.as_uint8(_image()))

    def test_mixed_lists_expand_to_floats(self):
        transform = _transform()
        image = _image()
        raw = transform.as_uint8(image)
        floats = transform(image)

        kept = unify_pixel_dtype(transform, [raw], [raw])
        self.assertTrue(all(t.dtype == torch.uint8 for lst in kept for t in lst))

        globals_, crops = unify_pixel_dtype(transform, [raw], [floats])
        self.assertTrue(torch.equal(globals_[0], floats))
        self.assertTrue(torch.equal(crops[0], floats))


class TestPlaceholderCrop(CustomTestCase):
    def _item(self, has_local_crops):
        return SimpleNamespace(model_specific_data={"has_local_crops": has_local_crops})

    def test_flags_of_every_shape(self):
        self.assertTrue(_is_placeholder_crop(self._item(torch.tensor(False))))
        self.assertTrue(_is_placeholder_crop(self._item(torch.tensor([False]))))
        self.assertTrue(_is_placeholder_crop(self._item(False)))
        self.assertFalse(_is_placeholder_crop(self._item(torch.tensor(True))))
        self.assertFalse(_is_placeholder_crop(self._item([True, False])))
        self.assertFalse(_is_placeholder_crop(self._item([])))
        self.assertFalse(_is_placeholder_crop(self._item(None)))


if __name__ == "__main__":
    unittest.main()
