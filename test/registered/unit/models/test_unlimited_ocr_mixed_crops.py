"""Regression test for the Unlimited-OCR mixed-crop batch crash.

Two image requests with different numbers of local crops scheduled into the same
prefill batch reached ``torch.stack`` in ``_stack_crop_inputs`` with tensors of
different sizes ("stack expects each tensor to be equal size, but got
[1, 20, 3, 640, 640] at entry 0 and [1, 12, 3, 640, 640] at entry 1"), which
killed the scheduler. ``_process_image_input`` must encode such items
individually and still return the features in request order.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.models.unlimited_ocr import UnlimitedOCRForCausalLM
from sglang.srt.models.unlimited_ocr_v2 import UnlimitedOCRV2ForCausalLM
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

FEATURE_DIM = 4


def _make_item(num_crops: int) -> SimpleNamespace:
    return SimpleNamespace(
        feature=torch.zeros(1, 3, 4, 4),
        images_crop=torch.zeros(1, num_crops, 3, 4, 4),
        images_spatial_crop=torch.zeros(1, 1, 2),
        has_local_crops=num_crops > 0,
    )


def _make_model():
    model = MagicMock()
    model.vision_model.dtype = torch.float32
    model._collect_mm_flag = UnlimitedOCRForCausalLM._collect_mm_flag
    model._stack_crop_inputs = lambda *args, **kwargs: (
        UnlimitedOCRForCausalLM._stack_crop_inputs(model, *args, **kwargs)
    )
    model._process_image_input = lambda items: (
        UnlimitedOCRForCausalLM._process_image_input(model, items)
    )

    def encode(pixel_values, images_crop, images_spatial_crop, has_local_crops):
        num_crops = images_crop.shape[2]
        return [
            torch.full((num_crops + 1, FEATURE_DIM), float(num_crops))
            for _ in range(pixel_values.shape[0])
        ]

    model._pixel_values_to_embedding.side_effect = encode
    return model


class TestUnlimitedOCRMixedCrops(CustomTestCase):
    def test_items_with_different_crop_counts_keep_request_order(self):
        model = _make_model()

        features = UnlimitedOCRForCausalLM._process_image_input(
            model, [_make_item(20), _make_item(12), _make_item(6)]
        )

        self.assertEqual(model._pixel_values_to_embedding.call_count, 3)
        self.assertEqual(features.shape, (21 + 13 + 7, FEATURE_DIM))
        self.assertEqual(features[0, 0].item(), 20.0)
        self.assertEqual(features[21, 0].item(), 12.0)
        self.assertEqual(features[34, 0].item(), 6.0)

    def test_items_with_equal_crop_counts_stay_batched(self):
        model = _make_model()

        features = UnlimitedOCRForCausalLM._process_image_input(
            model, [_make_item(12), _make_item(12)]
        )

        self.assertEqual(model._pixel_values_to_embedding.call_count, 1)
        self.assertEqual(features.shape, (2 * 13, FEATURE_DIM))

    def test_v2_inherits_mixed_crop_handling(self):
        model = _make_model()
        model._process_image_input = lambda items: (
            UnlimitedOCRV2ForCausalLM._process_image_input(model, items)
        )

        features = UnlimitedOCRV2ForCausalLM._process_image_input(
            model, [_make_item(20), _make_item(12)]
        )

        self.assertEqual(model._pixel_values_to_embedding.call_count, 2)
        self.assertEqual(features.shape, (21 + 13, FEATURE_DIM))
        self.assertEqual(features[0, 0].item(), 20.0)
        self.assertEqual(features[21, 0].item(), 12.0)


if __name__ == "__main__":
    unittest.main()
