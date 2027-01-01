"""Check the guarded NPU shared-expert merge without loading a model."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.moe import shared_experts


class TestSharedExperts(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.shared = torch.ones(2, 4096, dtype=torch.bfloat16)
        self.routed = self.shared.clone()
        self.config = SimpleNamespace(model_type="deepseek_v41")
        self.capture = self.enterContext(
            patch.object(shared_experts, "get_is_capture_mode", return_value=True)
        )
        self.arch = self.enterContext(
            patch.object(shared_experts, "is_npu_arch22", return_value=True)
        )
        self.resolve = self.enterContext(
            patch.object(shared_experts, "get_dsv41_fused_op")
        )
        self.context = self.enterContext(patch.object(shared_experts, "get_context"))
        self.model = self.enterContext(
            patch.object(
                shared_experts,
                "process_model_config",
                return_value=SimpleNamespace(hf_config=self.config),
            )
        )

    def test_supported_graph_uses_scale_once(self):
        self.assertTrue(
            shared_experts.try_merge_routed_experts(self.shared, self.routed, 2.2)
        )
        self.resolve.return_value.assert_called_once_with(self.shared, self.routed, 2.2)

    def test_other_model_or_unpublished_config(self):
        self.context.return_value.is_config_namespace_published.return_value = False
        self.assertFalse(
            shared_experts.try_merge_routed_experts(self.shared, self.routed, 2.2)
        )
        self.model.assert_not_called()
        self.context.return_value.is_config_namespace_published.return_value = True
        self.config.model_type = "deepseek_v3"
        self.assertFalse(
            shared_experts.try_merge_routed_experts(self.shared, self.routed, 2.2)
        )
        self.resolve.return_value.assert_not_called()

    def test_eager_other_arch_and_missing_op(self):
        self.capture.return_value = False
        self.assertFalse(
            shared_experts.try_merge_routed_experts(self.shared, self.routed, 2.2)
        )
        self.capture.return_value = True
        self.arch.return_value = False
        self.assertFalse(
            shared_experts.try_merge_routed_experts(self.shared, self.routed, 2.2)
        )
        self.resolve.assert_not_called()
        self.arch.return_value = True
        self.resolve.return_value = None
        self.assertFalse(
            shared_experts.try_merge_routed_experts(self.shared, self.routed, 2.2)
        )
        self.model.assert_not_called()

    def test_unsupported_inputs_are_untouched(self):
        storage = torch.ones(3, 4096, dtype=torch.bfloat16)
        large = self.shared.new_empty(257, 4096)
        for shared, routed, scale in (
            (storage[:-1], storage[1:], 2.2),
            (self.shared, self.routed.float(), 2.2),
            (self.shared, self.routed[:1], 2.2),
            (self.shared, self.routed.clone().requires_grad_(), 2.2),
            (large, large.clone(), 2.2),
            (self.shared[:, :128], self.routed[:, :128], 2.2),
            (self.shared, self.routed, float("nan")),
            (self.shared, self.routed, torch.tensor(2.2)),
        ):
            self.assertFalse(
                shared_experts.try_merge_routed_experts(shared, routed, scale)
            )
        self.resolve.return_value.assert_not_called()
        torch.testing.assert_close(storage, torch.ones_like(storage))


if __name__ == "__main__":
    unittest.main()
