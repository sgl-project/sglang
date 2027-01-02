"""Raw uint8 OCR pixels plus the transform's lookup table give the floats exactly."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from sglang.srt.configs.deepseek_ocr import ImageTransform
from sglang.srt.environ import envs
from sglang.srt.managers import mm_utils
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HALF = (0.5, 0.5, 0.5)


def _image() -> Image.Image:
    rng = np.random.default_rng(20261223)
    return Image.fromarray(rng.integers(0, 256, size=(23, 37, 3), dtype=np.uint8))


class TestUint8Pixels(CustomTestCase):
    def setUp(self):
        self.transform = ImageTransform(mean=HALF, std=HALF, normalize=True)

    def test_lookup_table_reproduces_the_float_transform(self):
        image = _image()
        raw = self.transform.as_uint8(image)
        self.assertEqual(raw.dtype, torch.uint8)
        self.assertEqual(tuple(raw.shape), (3, 23, 37))
        lut = self.transform.uint8_lut()
        self.assertTrue(torch.equal(lut[raw.long()], self.transform(image)))

    def test_scheduler_handoff_keeps_uint8(self):
        """The float32 hashing buffer would turn the pixels into floats in [0, 255]."""
        raw = self.transform.as_uint8(_image())
        item = MultimodalDataItem(modality=Modality.IMAGE, feature=raw)
        output = MultimodalProcessorOutput(input_ids=[1, 2, 3], mm_items=[item])
        with (
            envs.SGLANG_MM_BUFFER_SIZE_MB.override(1),
            patch.object(mm_utils, "_GPU_FEATURE_BUFFER", torch.empty(raw.numel())),
            patch.object(mm_utils, "_BUFFER_OFFSET", 0),
        ):
            feature = MultimodalInputs.from_processor_output(output).mm_items[0].feature
        self.assertEqual(feature.dtype, torch.uint8)
        self.assertTrue(torch.equal(feature, raw))

    def test_placeholder_crop_flags(self):
        for flag, expected in (
            (torch.tensor(False), True),
            (False, True),
            ([True, False], False),
            (None, False),
        ):
            with self.subTest(flag=flag):
                item = SimpleNamespace(model_specific_data={"has_local_crops": flag})
                self.assertEqual(mm_utils._is_placeholder_crop(item), expected)


if __name__ == "__main__":
    unittest.main()
