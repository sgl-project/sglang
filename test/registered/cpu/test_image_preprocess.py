import unittest
from unittest import mock

import sgl_kernel  # noqa: F401
import torch
from transformers import Qwen2VLImageProcessor

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import precision
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="extra-test-cpu-intel")

# taken before the import of the SGLang processor below replaces it
_hf_preprocess = Qwen2VLImageProcessor._preprocess

import sglang.srt.multimodal.processors.qwen_vl  # noqa: E402, F401


class TestImagePreprocess(CustomTestCase):
    def _compare(self, shapes, uses_kernel=True, **config):
        torch.manual_seed(0)
        images = [
            torch.randint(0, 256, (3, *shape), dtype=torch.uint8) for shape in shapes
        ]
        processor = Qwen2VLImageProcessor(merge_size=2, **config)
        with mock.patch.object(Qwen2VLImageProcessor, "_preprocess", _hf_preprocess):
            expected = processor(images=images, return_tensors="pt")
        actual = processor(images=images, return_tensors="pt")

        self.assertEqual(
            actual["pixel_values"].dtype,
            torch.bfloat16 if uses_kernel else torch.float32,
        )
        torch.testing.assert_close(actual["image_grid_thw"], expected["image_grid_thw"])
        atol = rtol = precision[torch.bfloat16]
        torch.testing.assert_close(
            actual["pixel_values"].float(),
            expected["pixel_values"],
            atol=atol,
            rtol=rtol,
        )

    def test_qwen2_5_vl(self):
        self._compare([(224, 224), (300, 500), (30, 90)], patch_size=14)

    def test_qwen3_vl(self):
        half = [0.5, 0.5, 0.5]
        self._compare(
            [(224, 224), (300, 500), (30, 90)],
            patch_size=16,
            image_mean=half,
            image_std=half,
        )

    def test_size_halfway_between_two_multiples(self):
        """720 is 22.5 times 32; Python rounds ties to even."""
        self._compare([(720, 1280)], patch_size=16)

    def test_settings_without_kernel_support(self):
        self._compare(
            [(224, 224)], uses_kernel=False, patch_size=14, do_normalize=False
        )


if __name__ == "__main__":
    unittest.main()
