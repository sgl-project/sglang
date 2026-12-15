"""Unit tests for NPU EPLB storage-layout recovery."""

import unittest

import torch
import torch_npu  # noqa: F401

from sglang.srt.hardware_backend.npu.eplb.weights import _inspect_expert_storage
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=9, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=9, suite="nightly-test-1-npu-a3", nightly=True)


class TestExpertStorageLayout(CustomTestCase):
    def test_nd_layout(self):
        weight = torch.randn(4, 8, 16, device="npu", dtype=torch.bfloat16)
        layout, _ = _inspect_expert_storage(weight)
        self.assertEqual(layout.shape, (4, 8, 16))
        self.assertEqual(layout.dtype, torch.bfloat16)
        self.assertEqual(layout.total_experts, 4)
        self.assertFalse(layout.needs_storage_alias)
        self.assertEqual(layout.expert_byte_shape[0], 4)

    def test_prefix_rows(self):
        weight = torch.randn(4, 8, 16, device="npu", dtype=torch.bfloat16)
        prefix = weight[:2]
        layout, _ = _inspect_expert_storage(prefix)
        # prefix may cover fewer experts than the backing allocation
        self.assertGreaterEqual(layout.total_experts, 2)
        self.assertEqual(layout.shape, (2, 8, 16))

    def test_storage_offset_rejected(self):
        weight = torch.randn(4, 8, 16, device="npu", dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            _inspect_expert_storage(weight[1:])

    def test_inner_step_rejected(self):
        weight = torch.randn(4, 8, 16, device="npu", dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            _inspect_expert_storage(weight[:, ::2])


if __name__ == "__main__":
    unittest.main()
