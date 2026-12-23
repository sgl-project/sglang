"""A fused checkpoint can supply only part of a merged projection."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.linear import MergedColumnParallelLinear
from sglang.srt.layers.parameter import BlockQuantScaleParameter, ModelWeightParameter

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMergedColumnWeightLoader(CustomTestCase):
    def test_partial_weight_uses_destination_ids_in_checkpoint_order(self):
        layer = MergedColumnParallelLinear(
            2, [2, 1, 3, 2], bias=False, parallel_group="replicated"
        )
        param = ModelWeightParameter(
            data=torch.full((8, 2), -1.0),
            input_dim=1,
            output_dim=0,
            weight_loader=layer.weight_loader_v2,
        )
        checkpoint = torch.arange(6, dtype=torch.float32).view(3, 2)
        layer.weight_loader_v2(param, checkpoint, (3, 1))
        expected = torch.full((8, 2), -1.0)
        expected[6:8] = checkpoint[:2]
        expected[2] = checkpoint[2]
        torch.testing.assert_close(param, expected)

    def test_partial_block_scales_leave_other_projections_untouched(self):
        layer = MergedColumnParallelLinear(
            128, [128, 128, 256, 256], bias=False, parallel_group="replicated"
        )
        layer.quant_method.quant_config = SimpleNamespace(weight_block_size=[128, 128])
        scales = BlockQuantScaleParameter(
            data=torch.full((6, 1), -1.0),
            input_dim=1,
            output_dim=0,
            weight_loader=layer.weight_loader_v2,
        )
        # Qwen3-Next can load QKV and Z from separate checkpoint tensors.
        layer.weight_loader_v2(scales, torch.arange(4.0).view(-1, 1), (0, 1, 2))
        self.assertEqual(scales.flatten().tolist(), [0, 1, 2, 3, -1, -1])
        layer.weight_loader_v2(scales, torch.tensor([[7.0], [8.0], [9.0]]), (3, 0))
        self.assertEqual(scales.flatten().tolist(), [9, 1, 2, 3, 7, 8])


if __name__ == "__main__":
    unittest.main()
