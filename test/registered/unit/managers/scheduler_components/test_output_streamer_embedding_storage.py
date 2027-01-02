import pickle
import unittest

import torch

from sglang.srt.managers.scheduler_components.output_streamer import (
    _with_own_storage,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestWithOwnStorage(CustomTestCase):
    def test_row_views_get_storage_sized_to_the_row(self):
        batch = torch.arange(32 * 1024, dtype=torch.float32).view(32, 1024)
        rows = [_with_own_storage(row) for row in batch]

        for i, row in enumerate(rows):
            self.assertTrue(torch.equal(row, batch[i]))
            self.assertEqual(
                row.untyped_storage().nbytes(),
                row.numel() * row.element_size(),
            )

        # The pickle frame grows with the logical payload, not with one
        # copy of the whole batch storage per row.
        frame = pickle.dumps(rows)
        self.assertLess(len(frame), batch.untyped_storage().nbytes() * 2)

    def test_exact_storage_is_passed_through_untouched(self):
        tensor = torch.randn(1024)
        self.assertIs(_with_own_storage(tensor), tensor)

    def test_offset_slice_is_cloned_to_its_payload(self):
        tensor = torch.arange(1025, dtype=torch.float32)[1:]
        owned = _with_own_storage(tensor)
        self.assertTrue(torch.equal(owned, tensor))
        self.assertEqual(owned.untyped_storage().nbytes(), 1024 * 4)
        self.assertEqual(owned.storage_offset(), 0)


if __name__ == "__main__":
    unittest.main()
