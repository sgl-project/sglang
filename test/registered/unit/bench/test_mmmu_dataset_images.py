"""MMMU multimodal replays preserve the images belonging to a question."""

import base64
import io
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from sglang.benchmark.datasets import mmmu
from sglang.benchmark.datasets.common import DatasetRow
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMMMUImages(CustomTestCase):
    def test_phi4_native_uses_one_placeholder_per_image(self):
        class Phi4MMProcessor:
            def apply_chat_template(self, messages, **kwargs):
                return messages[0]["content"]

            def __call__(self, text, images=(), **kwargs):
                if text[0].count("<|endoftext10|>") != len(images):
                    raise ValueError("Expected one Phi-4 token per image")
                return {"input_ids": torch.zeros(1, 2 + len(images))}

        examples = [
            {
                "question": "Compare <image 3> with <image 1>. See <image 3> again.",
                "image_1": Image.new("RGB", (2, 2), "red"),
                "image_3": Image.new("RGB", (2, 2), "blue"),
            }
        ]
        with patch.object(mmmu, "load_dataset", return_value=examples):
            rows = mmmu.sample_mmmu_requests(1, processor=Phi4MMProcessor())
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(len(row.image_data), 2)
        self.assertIn("Image 1: <|endoftext10|>\nImage 3: <|endoftext10|>", row.prompt)
        self.assertIn(examples[0]["question"], row.prompt)

    def test_keeps_all_images_in_column_order(self):
        examples = [
            {
                "question": "Compare <image 1> with <image 2>.",
                "image_1": Image.new("RGBA", (2, 2), (255, 0, 0, 255)),
                "image_2": Image.new("RGB", (2, 2), (0, 0, 255)),
                "image_3": None,
            },
            {"question": "One image", "image_1": Image.new("RGB", (2, 2), "green")},
            {"question": "No images", "image_1": None},
        ]
        observed = []

        def build_row(
            prompt, images, image_data, output_len, processor, backend, *, image_numbers
        ):
            pixels = []
            for img, uri in zip(images, image_data, strict=True):
                self.assertEqual(img.mode, "RGB")
                self.assertTrue(uri.startswith("data:image/png;base64,"))
                with Image.open(
                    io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))
                ) as decoded:
                    self.assertEqual(decoded.getpixel((0, 0)), img.getpixel((0, 0)))
                pixels.append(img.getpixel((0, 0)))
            observed.append(pixels)
            return DatasetRow(
                prompt=prompt,
                prompt_len=2,
                output_len=output_len,
                image_data=image_data,
            )

        with (
            patch.object(mmmu, "load_dataset", return_value=examples),
            patch.object(mmmu, "create_mm_data_row", side_effect=build_row),
        ):
            rows = mmmu.sample_mmmu_requests(3, processor=None, fixed_output_len=9)
        self.assertEqual(observed, [[(255, 0, 0), (0, 0, 255)], [(0, 128, 0)]])
        self.assertEqual([len(row.image_data) for row in rows], [2, 1])
        self.assertEqual([row.output_len for row in rows], [9, 9])


if __name__ == "__main__":
    unittest.main()
