"""Check the private PyTorch/Torch MLU constructors used by BCG tensor aliases.

Verifies that a strided alias preserves its view, shares writes, and can be
released without invalidating the original allocation. Run on one MLU with:
    python test/registered/cuda_graph/breakable/test_weak_ref_tensor_mlu.py
"""

import unittest

import torch

from sglang.srt.hardware_backend.mlu.graph_runner.weak_ref_tensor import weak_ref_tensor
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=10, suite="extra-test-1-mlu")


class TestWeakRefTensorMLU(CustomTestCase):
    def test_strided_alias_preserves_original_allocation(self):
        expected = torch.arange(25, dtype=torch.float32).reshape(5, 5)
        original = expected.to("mlu")
        view = original[1:4, 2:5]
        alias = weak_ref_tensor(view)

        self.assertEqual(alias.data_ptr(), view.data_ptr())
        self.assertEqual(alias.stride(), view.stride())
        self.assertEqual(alias.storage_offset(), view.storage_offset())
        torch.testing.assert_close(alias.cpu(), expected[1:4, 2:5])

        alias[0, 0] = 777
        expected[1, 2] = 777
        torch.testing.assert_close(original.cpu(), expected)

        del alias
        original.add_(1)
        torch.testing.assert_close(original.cpu(), expected + 1)


if __name__ == "__main__":
    unittest.main()
