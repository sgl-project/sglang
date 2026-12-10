"""Unit tests for NPU MoE routing kernels."""

import unittest

import torch
import torch_npu  # noqa: F401

from sglang.srt.hardware_backend.npu.moe.routing import (
    npu_moe_finalize_routing,
    npu_moe_init_routing,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=10, suite="nightly-test-1-npu-a3", nightly=True)


class TestNpuMoeInitRouting(CustomTestCase):
    def test_scale_reuse_requires_quant_mode(self):
        hidden = torch.zeros(4, 8, device="npu", dtype=torch.bfloat16)
        topk_ids = torch.zeros(4, 2, dtype=torch.int32, device="npu")
        with self.assertRaises(ValueError):
            npu_moe_init_routing(
                hidden,
                topk_ids,
                num_experts=4,
                quant_mode=-1,
                scale=torch.zeros(4, 8, device="npu", dtype=torch.uint8),
            )

    def test_bf16_routing_shapes(self):
        hidden = torch.randn(4, 8, device="npu", dtype=torch.bfloat16)
        topk_ids = torch.tensor(
            [[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.int32, device="npu"
        )
        out = npu_moe_init_routing(
            hidden, topk_ids, num_experts=4, quant_mode=-1, active_num=topk_ids.numel()
        )
        self.assertEqual(out.hidden_states.shape[-1], 8)
        self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
        self.assertEqual(out.expert_tokens.shape[0], 4)
        self.assertEqual(out.expert_tokens.dtype, torch.int64)
        self.assertIsNone(out.scale)

    def test_active_expert_range(self):
        hidden = torch.randn(4, 8, device="npu", dtype=torch.bfloat16)
        topk_ids = torch.tensor(
            [[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.int32, device="npu"
        )
        out = npu_moe_init_routing(
            hidden,
            topk_ids,
            num_experts=4,
            quant_mode=-1,
            active_num=topk_ids.numel(),
            active_expert_range=[0, 2],
        )
        self.assertEqual(out.hidden_states.shape[-1], 8)


class TestNpuMoeFinalizeRouting(CustomTestCase):
    def test_shape_mismatch_raises(self):
        hidden = torch.zeros(4, 8, device="npu", dtype=torch.bfloat16)
        expanded = torch.zeros(3, dtype=torch.int32, device="npu")
        with self.assertRaises(RuntimeError):
            npu_moe_finalize_routing(hidden, expanded)

    def test_round_trip_shapes(self):
        hidden = torch.randn(4, 8, device="npu", dtype=torch.bfloat16)
        topk_ids = torch.tensor(
            [[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.int32, device="npu"
        )
        routed = npu_moe_init_routing(
            hidden, topk_ids, num_experts=4, quant_mode=-1, active_num=topk_ids.numel()
        )
        final = npu_moe_finalize_routing(routed.hidden_states, routed.expanded_row_idx)
        self.assertEqual(final.shape[-1], 8)


if __name__ == "__main__":
    unittest.main()
