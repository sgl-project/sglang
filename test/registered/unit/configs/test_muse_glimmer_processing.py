import unittest

from PIL import Image

from sglang.srt.configs.muse_glimmer_processing import MuseGlimmerImageProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestGlimmerImageBudget(CustomTestCase):
    def test_thin_images_fit_the_token_budget(self):
        """Rounding a sub-token side up to one must not exceed the image limit."""
        processor = MuseGlimmerImageProcessor(max_image_tokens=16)
        for width, height in ((1792, 56), (56, 1792)):
            with self.subTest(width=width, height=height):
                result = processor(
                    images=[Image.new("RGB", (width, height))], return_tensors="pt"
                )
                patches = processor.get_number_of_image_patches(height, width)
                self.assertEqual(result.pixel_values.shape[0], patches)
                self.assertEqual(patches // processor.merge_size**2, 16)


if __name__ == "__main__":
    unittest.main()
