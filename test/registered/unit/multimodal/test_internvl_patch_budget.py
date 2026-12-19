import unittest

from sglang.srt.multimodal.internvl_utils import (
    compute_budgeted_image_sizes,
    compute_dynamic_image_size,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class TestInternVLPatchBudget(CustomTestCase):
    def test_thin_images_fit_aligned_grid(self):
        for w, h in ((16384, 16), (16, 16384)):
            width, height, tokens = compute_dynamic_image_size(w, h, 16, 0.5, 4, 64)
            self.assertEqual((width % 32, height % 32), (0, 0))
            self.assertGreater(min(width, height), 0)
            self.assertEqual(tokens, width * height // (32 * 32))
            self.assertLessEqual(tokens, 16)

    def test_joint_budget(self):
        images = [(16384, 16), (16, 16384)]
        sizes = compute_budgeted_image_sizes(images, 16, 16, 0.5, 4, 64)
        self.assertLessEqual(sum(s[2] for s in sizes), 16)
        with self.assertRaisesRegex(ValueError, "budget"):
            compute_budgeted_image_sizes(images, 1, 16, 0.5, 4, 64)
        self.assertEqual(
            compute_dynamic_image_size(128, 128, 16, 0.5, 4, 64), (128, 128, 16)
        )


if __name__ == "__main__":
    unittest.main()
