"""replace_parameter must keep a Parameter's storage pointer across reloads.

Callers in process_weights_after_loading and weight reload pass a plain Tensor
(or a different Parameter class) to replace an existing nn.Parameter. Skipping
the in-place path reallocates storage, so captured CUDA graphs keep reading the
retired data_ptr(). Same-or-smaller-byte relayouts (transpose, dtype repack)
must also keep that pointer while adopting the new shape, dtype, and values.
"""

import unittest

import torch
from torch import nn

from sglang.srt.layers.parameter import ModelWeightParameter
from sglang.srt.layers.quantization.utils import replace_parameter
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _noop_loader(*_args, **_kwargs):
    return None


def _module_with_param(param: nn.Parameter, name: str = "weight") -> nn.Module:
    mod = nn.Module()
    mod.register_parameter(name, param)
    return mod


def _model_weight(data: torch.Tensor) -> ModelWeightParameter:
    return ModelWeightParameter(
        data=data,
        input_dim=1,
        output_dim=0,
        weight_loader=_noop_loader,
    )


class TestReplaceParameterPreservesStorage(CustomTestCase):
    def _assert_plain_parameter(self, tensor: torch.Tensor) -> None:
        self.assertIs(type(tensor), nn.Parameter)
        self.assertFalse(tensor.requires_grad)

    def test_parameter_replaced_by_tensor_keeps_data_ptr_and_updates_values(self):
        old = nn.Parameter(
            torch.arange(6, dtype=torch.float32).reshape(2, 3), requires_grad=False
        )
        mod = _module_with_param(old)
        old_ptr = old.data_ptr()
        new = torch.arange(6, dtype=torch.float32).reshape(2, 3) + 10

        replace_parameter(mod, "weight", new)

        self._assert_plain_parameter(mod.weight)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertTrue(torch.equal(mod.weight.data, new))

    def test_parameter_subclass_replaced_by_tensor_keeps_data_ptr(self):
        old = _model_weight(torch.arange(6, dtype=torch.float32).reshape(2, 3))
        mod = _module_with_param(old)
        old_ptr = old.data_ptr()
        new = torch.arange(6, dtype=torch.float32).reshape(2, 3) + 7

        replace_parameter(mod, "weight", new)

        self._assert_plain_parameter(mod.weight)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertTrue(torch.equal(mod.weight.data, new))

    def test_parameter_subclass_replaced_by_parameter_keeps_data_ptr(self):
        old = _model_weight(torch.arange(6, dtype=torch.float32).reshape(2, 3))
        mod = _module_with_param(old)
        old_ptr = old.data_ptr()
        new = nn.Parameter(
            torch.arange(6, dtype=torch.float32).reshape(2, 3) + 3, requires_grad=False
        )

        replace_parameter(mod, "weight", new)

        self._assert_plain_parameter(mod.weight)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertTrue(torch.equal(mod.weight.data, new.data))

    def test_transposed_relayout_keeps_data_ptr_and_updates_shape(self):
        old = nn.Parameter(
            torch.arange(6, dtype=torch.float32).reshape(2, 3), requires_grad=False
        )
        mod = _module_with_param(old)
        old_ptr = old.data_ptr()
        new = (old.data.t() + 1).contiguous()
        self.assertEqual(
            old.untyped_storage().nbytes(), new.numel() * new.element_size()
        )

        replace_parameter(mod, "weight", new)

        self._assert_plain_parameter(mod.weight)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertEqual(tuple(mod.weight.shape), tuple(new.shape))
        self.assertEqual(mod.weight.dtype, new.dtype)
        self.assertTrue(torch.equal(mod.weight.data, new))

    def test_dtype_repack_same_nbytes_keeps_data_ptr(self):
        old = nn.Parameter(torch.arange(8, dtype=torch.bfloat16), requires_grad=False)
        mod = _module_with_param(old)
        old_ptr = old.data_ptr()
        new = torch.arange(4, dtype=torch.int32) + 11
        self.assertEqual(
            old.untyped_storage().nbytes(), new.numel() * new.element_size()
        )

        replace_parameter(mod, "weight", new)

        self._assert_plain_parameter(mod.weight)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertEqual(tuple(mod.weight.shape), tuple(new.shape))
        self.assertEqual(mod.weight.dtype, new.dtype)
        self.assertTrue(torch.equal(mod.weight.data, new))

    def test_smaller_byte_repack_keeps_data_ptr(self):
        old = nn.Parameter(torch.arange(8, dtype=torch.float32), requires_grad=False)
        mod = _module_with_param(old)
        old_ptr = old.data_ptr()
        new = torch.arange(8, dtype=torch.uint8) + 2
        self.assertGreater(
            old.untyped_storage().nbytes(), new.numel() * new.element_size()
        )

        replace_parameter(mod, "weight", new)

        self._assert_plain_parameter(mod.weight)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertEqual(tuple(mod.weight.shape), tuple(new.shape))
        self.assertEqual(mod.weight.dtype, new.dtype)
        self.assertTrue(torch.equal(mod.weight.data, new))

    def test_larger_replacement_falls_back_to_new_parameter(self):
        old = nn.Parameter(torch.arange(4, dtype=torch.float32), requires_grad=False)
        mod = _module_with_param(old)
        old_ptr = old.data_ptr()
        new = torch.arange(8, dtype=torch.float32) + 5

        replace_parameter(mod, "weight", new)

        self._assert_plain_parameter(mod.weight)
        self.assertNotEqual(mod.weight.data_ptr(), old_ptr)
        self.assertEqual(tuple(mod.weight.shape), tuple(new.shape))
        self.assertTrue(torch.equal(mod.weight.data, new))

    def test_different_device_falls_back_to_new_parameter(self):
        old = nn.Parameter(torch.arange(4, dtype=torch.float32), requires_grad=False)
        mod = _module_with_param(old)
        new = torch.arange(4, dtype=torch.float32, device="meta") + 1

        replace_parameter(mod, "weight", new)

        self._assert_plain_parameter(mod.weight)
        self.assertEqual(mod.weight.device.type, "meta")
        self.assertEqual(tuple(mod.weight.shape), tuple(new.shape))
        self.assertEqual(mod.weight.dtype, new.dtype)

    def test_non_parameter_falls_back_to_new_parameter(self):
        mod = nn.Module()
        mod.weight = torch.arange(4, dtype=torch.float32)
        new = torch.arange(4, dtype=torch.float32) + 9

        replace_parameter(mod, "weight", new)

        self._assert_plain_parameter(mod.weight)
        self.assertTrue(torch.equal(mod.weight.data, new))

    def _replace_square_with_column_major(self, new: torch.Tensor):
        old = nn.Parameter(
            torch.arange(16, dtype=torch.float32).reshape(4, 4), requires_grad=False
        )
        self.assertEqual(old.stride(), (4, 1))
        self.assertEqual(tuple(new.shape), (4, 4))
        self.assertEqual(new.stride(), (1, 4))
        expected = new.detach().clone()
        mod = _module_with_param(old)
        old_ptr = old.data_ptr()

        replace_parameter(mod, "weight", new)

        self._assert_plain_parameter(mod.weight)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertEqual(mod.weight.stride(), (1, 4))
        self.assertTrue(torch.equal(mod.weight.data, expected))

    def test_square_matrix_column_major_relayout_from_fresh_tensor(self):
        new = torch.arange(16, dtype=torch.float32).reshape(4, 4).t().contiguous().t()
        self._replace_square_with_column_major(new)

    def test_square_matrix_column_major_relayout_from_aliased_transpose(self):
        old = nn.Parameter(
            torch.arange(16, dtype=torch.float32).reshape(4, 4), requires_grad=False
        )
        self.assertEqual(old.stride(), (4, 1))
        mod = _module_with_param(old)
        old_ptr = old.data_ptr()
        new = old.data.t()
        expected = new.detach().clone()
        self.assertEqual(new.stride(), (1, 4))

        replace_parameter(mod, "weight", new)

        self._assert_plain_parameter(mod.weight)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertEqual(mod.weight.stride(), (1, 4))
        self.assertTrue(torch.equal(mod.weight.data, expected))

    def test_expanded_zero_stride_replacement_does_not_crash(self):
        old = nn.Parameter(torch.arange(4, dtype=torch.float32), requires_grad=False)
        mod = _module_with_param(old)
        new = torch.ones(1, dtype=torch.float32).expand(4)
        self.assertEqual(new.stride(), (0,))

        replace_parameter(mod, "weight", new)

        self._assert_plain_parameter(mod.weight)
        self.assertTrue(torch.equal(mod.weight.data, new))


if __name__ == "__main__":
    unittest.main()
