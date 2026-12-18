"""The platform hook that can supply DP-attention-padded batch inputs.

ForwardBatch._pad_tensor_to_size asks SRTPlatform.get_padded_forward_input for
prepared rows, and otherwise allocates and copies as before.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_PLATFORM = "sglang.srt.model_executor.forward_batch_info.current_platform"


def _platform(padded_input=None):
    """A platform whose hook answers with ``padded_input`` (a callable or None)."""
    hook = Mock(side_effect=padded_input or (lambda *args, **kwargs: None))
    return SimpleNamespace(get_padded_forward_input=hook)


class TestPadForwardInputPlatform(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.batch = ForwardBatch.__new__(ForwardBatch)

    def test_default_pads_with_the_fill_value(self):
        with patch(_PLATFORM, _platform()):
            zeros = self.batch._pad_tensor_to_size(torch.tensor([3, 4]), 4)
            ones = self.batch._pad_tensor_to_size(torch.tensor([[3, 4]]), 3, value=1)
        self.assertEqual(zeros.tolist(), [3, 4, 0, 0])
        self.assertEqual(ones.tolist(), [[3, 4], [1, 1], [1, 1]])

    def test_platform_rows_are_returned_without_a_copy(self):
        # A buffer that already holds the padded rows; the batch reads its head.
        buffer = torch.tensor([7, 8, 9, 1, 1, 1])
        prepared = buffer[:3]
        platform = _platform(
            lambda batch, tensor, size, value: (
                buffer[:size] if tensor is prepared and value == 1 else None
            )
        )
        with patch(_PLATFORM, platform):
            padded = self.batch._pad_tensor_to_size(prepared, 5, value=1)
            other = self.batch._pad_tensor_to_size(torch.tensor([5]), 2)
        self.assertEqual(padded.data_ptr(), buffer.data_ptr())
        self.assertEqual(padded.tolist(), [7, 8, 9, 1, 1])
        self.assertEqual(other.tolist(), [5, 0])
        platform.get_padded_forward_input.assert_any_call(
            self.batch, prepared, 5, value=1
        )

    def test_platform_rows_of_the_wrong_shape_fail(self):
        for bad in (
            torch.zeros(4, dtype=torch.long),
            torch.zeros(5, 2, dtype=torch.long),
        ):
            with self.subTest(shape=tuple(bad.shape)):
                with patch(_PLATFORM, _platform(lambda *args, **kwargs: bad)):
                    with self.assertRaises(AssertionError):
                        self.batch._pad_tensor_to_size(torch.tensor([1, 2]), 5)


if __name__ == "__main__":
    unittest.main()
