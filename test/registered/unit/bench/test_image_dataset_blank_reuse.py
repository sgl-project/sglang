"""Identical blank image payloads need one encode per fixed-resolution batch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from sglang.benchmark.datasets import image
from sglang.benchmark.datasets.common import DatasetRow
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestImageDatasetBlankReuse(CustomTestCase):
    def test_fixed_blank_images_reuse_payload_but_not_mutable_image(self):
        for resolution, expected_encodes in (
            ("32x48", 1),
            ("random:32x48-32x48", 6),
        ):
            with self.subTest(resolution=resolution):
                self.check_encoding(resolution, expected_encodes)

    def check_encoding(self, resolution, expected_encodes):
        original_save = Image.Image.save
        encoded_images = []

        def save(img, *args, **kwargs):
            encoded_images.append(img.size)
            return original_save(img, *args, **kwargs)

        def process(prompt, images, data_uris, output_len, processor, backend):
            for img in images:
                self.assertEqual(img.size, (48, 32))
                self.assertEqual(img.getpixel((0, 0)), (255, 255, 255))
                img.putpixel((0, 0), (0, 0, 0))
            return DatasetRow(
                prompt=prompt, prompt_len=2, output_len=output_len, image_data=data_uris
            )

        with (
            patch.object(Image.Image, "save", save),
            patch.object(image, "gen_mm_prompt", return_value="short prompt"),
            patch.object(image, "create_mm_data_row", side_effect=process),
        ):
            rows = image.sample_image_requests(
                num_requests=3,
                image_count=2,
                input_len=2,
                output_len=3,
                range_ratio=1,
                processor=SimpleNamespace(),
                image_content="blank",
                image_format="png",
                image_resolution=resolution,
                backend="sglang",
            )
        self.assertEqual(len(rows), 3)
        urls = [uri for row in rows for uri in row.image_data]
        self.assertEqual(len(urls), 6)
        self.assertEqual(len(set(urls)), 1)
        self.assertEqual(len(encoded_images), expected_encodes)


if __name__ == "__main__":
    unittest.main()
