"""MiMoProcessor.smart_resize must reject >200:1 aspect ratios even when the
short side is below `factor`: moving the ratio guard back under the upscaling
`elif` lets a 1x1000 strip bypass validation and be magnified to 32x32000.
"""

import unittest

from sglang.srt.multimodal.processors.mimo_v2 import MiMoProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMimoSmartResizeAspectRatio(CustomTestCase):
    def test_extreme_ratio_with_short_side_below_factor_is_rejected(self):
        for height, width, factor, min_pixels, max_pixels in (
            (10, 10000, 28, 1, 1_000_000_000),
            (1, 1000, 32, 65536, 4_194_304),
            (10000, 10, 28, 1, 1_000_000_000),
        ):
            with self.subTest(height=height, width=width, factor=factor):
                with self.assertRaisesRegex(ValueError, "aspect ratio"):
                    MiMoProcessor.smart_resize(
                        height, width, factor, min_pixels, max_pixels
                    )

    def test_extreme_ratio_with_sides_above_factor_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            MiMoProcessor.smart_resize(100, 30000, 28, 1, 1_000_000_000)

    def test_small_image_within_ratio_limit_is_upscaled(self):
        self.assertEqual(
            MiMoProcessor.smart_resize(10, 100, 28, 1, 1_000_000), (28, 280)
        )


if __name__ == "__main__":
    unittest.main()
