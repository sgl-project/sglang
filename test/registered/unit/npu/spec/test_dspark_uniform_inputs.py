"""Exercise the NPU verify-input dispatch without a model or device."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.kernels.ops.speculative import cache_locs
from sglang.srt.hardware_backend.npu.dsv4 import verify_inputs


class TestUniformVerifyInputs(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            patch.multiple(
                cache_locs,
                _is_npu=True,
                _is_cuda=False,
                _is_musa=False,
                _is_hip=False,
                _is_xpu=False,
            )
        )
        self.oot = self.enterContext(
            patch.object(
                cache_locs, "_get_oot_speculative_cache_locs_fn", return_value=None
            )
        )
        self.fallback = self.enterContext(
            patch.object(cache_locs, "assign_extend_cache_locs_func")
        )
        self.context = self.enterContext(
            patch.object(verify_inputs, "get_context")
        ).return_value
        self.config = SimpleNamespace(model_type="deepseek_v41")
        self.enterContext(
            patch.object(
                verify_inputs,
                "process_model_config",
                return_value=SimpleNamespace(hf_config=self.config),
            )
        )
        self.build = Mock(return_value=torch.arange(6, dtype=torch.int32))
        self.resolve = self.enterContext(
            patch.object(verify_inputs, "get_dsv41_fused_op", return_value=self.build)
        )
        self.inputs = dict(
            req_pool_indices=torch.tensor([2, 1]),
            req_to_token=torch.arange(48, dtype=torch.int32).view(3, 16),
            start_offset=torch.tensor([4, 6]),
            batch_size=2,
            draft_token_num=3,
            device="cpu",
            positions_out=torch.full((2, 3), -1),
            anchor_src=torch.tensor([13, 29]),
            anchor_out=torch.full((2, 2), -1),
        )

    def test_fused_returns_virtual_ids_and_uses_both_views(self):
        args = self.inputs
        result = cache_locs.assign_extend_cache_locs_uniform_func(**args)
        self.assertIs(result, self.build.return_value)
        self.build.assert_called_once_with(
            args["req_pool_indices"],
            args["req_to_token"],
            args["start_offset"],
            args["anchor_src"],
            positions_out=args["positions_out"],
            anchor_out=args["anchor_out"],
        )
        self.fallback.assert_not_called()

    def test_missing_operator_retains_writes_and_end_offsets(self):
        self.resolve.return_value = None
        result = cache_locs.assign_extend_cache_locs_uniform_func(**self.inputs)
        self.assertIs(result, self.fallback.return_value)
        self.assertEqual(self.fallback.call_args.kwargs["end_offset"].tolist(), [7, 9])
        self.assertEqual(self.inputs["positions_out"].tolist(), [[4, 5, 6], [6, 7, 8]])
        self.assertEqual(self.inputs["anchor_out"].tolist(), [[13, -1], [29, -1]])

    def test_skip_unrelated_calls(self):
        for override in (
            dict(anchor_out=None),
            dict(positions_out=None),
            dict(anchor_src=torch.ones(2)),
            dict(positions_out=torch.zeros(2, 3, dtype=torch.int32)),
        ):
            cache_locs.assign_extend_cache_locs_uniform_func(
                **dict(self.inputs, **override)
            )
        self.oot.return_value = Mock()
        cache_locs.assign_extend_cache_locs_uniform_func(**self.inputs)
        self.oot.return_value = None
        self.config.model_type = "other"
        cache_locs.assign_extend_cache_locs_uniform_func(**self.inputs)
        self.context.is_config_namespace_published.return_value = False
        cache_locs.assign_extend_cache_locs_uniform_func(**self.inputs)
        self.assertEqual(self.fallback.call_count, 7)
        self.resolve.assert_not_called()

    def test_no_retry_after_kernel_error(self):
        self.build.side_effect = RuntimeError("kernel failure")
        with self.assertRaisesRegex(RuntimeError, "kernel failure"):
            cache_locs.assign_extend_cache_locs_uniform_func(**self.inputs)
        self.fallback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
