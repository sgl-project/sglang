"""Pageable CPU multimodal features are uploaded as one pinned copy.

On CPU: same-shape features become views of one upload and keep their values;
a mixed or already pinned set is left to the per-item copies.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers import mm_schedule
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _features(*shapes, dtype=torch.bfloat16):
    return [
        SimpleNamespace(feature=torch.randn(shape, dtype=dtype).contiguous())
        for shape in shapes
    ]


class TestPackedFeatureUpload(CustomTestCase):
    def setUp(self):
        # The upload target is the accelerator; the copies here stay on the host.
        patcher = mock.patch.object(
            mm_schedule, "is_pin_memory_available", return_value=True
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_features_are_uploaded_as_one_tensor_with_their_values(self):
        items = _features((5, 3, 4), (7, 3, 4), (1, 3, 4))
        expected = [item.feature.clone() for item in items]

        packed = mm_schedule._pack_cpu_features(items, torch.device("cpu"))

        self.assertEqual(packed.shape, (13, 3, 4))
        for item, want in zip(items, expected):
            self.assertTrue(item.feature.data_ptr() >= packed.data_ptr())
            self.assertTrue(torch.equal(item.feature, want))
        # The items cover the upload row by row, without overlap.
        row = 3 * 4
        offsets = sorted(item.feature.storage_offset() // row for item in items)
        self.assertEqual(offsets, [0, 5, 12])

    def test_the_move_falls_back_to_copies_per_item(self):
        items = _features((2, 8), (3, 8))
        with mock.patch.object(mm_schedule, "_pack_cpu_features", return_value=None):
            mm_schedule._move_items_to_device(items, torch.device("meta"), None)
        self.assertEqual([item.feature.device.type for item in items], ["meta", "meta"])

    def test_mixed_or_pinned_features_are_left_to_the_per_item_copies(self):
        float32, bf16 = _features((2, 3), dtype=torch.float32), _features((2, 3))
        cases = {
            "dtype": [float32[0], bf16[0]],
            "shape": _features((2, 3), (2, 4)),
            "scalar": [SimpleNamespace(feature=torch.tensor(1.0))],
            "pinned": [SimpleNamespace(feature=torch.zeros(2, 3).pin_memory())],
        }
        for name, items in cases.items():
            with self.subTest(name):
                before = [item.feature for item in items]
                self.assertIsNone(
                    mm_schedule._pack_cpu_features(items, torch.device("cpu"))
                )
                self.assertEqual([item.feature for item in items], before)

    def test_nothing_is_uploaded_for_an_empty_batch(self):
        self.assertIsNone(mm_schedule._pack_cpu_features([], torch.device("cpu")))


if __name__ == "__main__":
    unittest.main()
