import unittest

import torch

from sglang.kernels.ops.moe.ep_moe_kernels import zero_experts_compute_triton
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")
# backend-specific: Exercise Triton's HIP codegen for row-strided BF16 loads.
register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestZeroExpertsComputeTriton(CustomTestCase):
    def test_zero_expert_routes_keep_valid_ids(self):
        num_experts = 4
        hidden_states = torch.arange(
            2 * 512, dtype=torch.float32, device="cuda"
        ).reshape(2, 512)
        expert_indices = torch.tensor(
            [[0, 4, 1], [5, 2, 6]], dtype=torch.int64, device="cuda"
        )
        expert_scales = torch.tensor(
            [[0.1, 0.3, 0.2], [0.4, 0.5, 0.6]],
            dtype=torch.float32,
            device="cuda",
        )
        original_indices = expert_indices.clone()
        original_scales = expert_scales.clone()

        output = zero_experts_compute_triton(
            expert_indices=expert_indices,
            expert_scales=expert_scales,
            num_experts=num_experts,
            zero_expert_type="identity",
            hidden_states=hidden_states,
        )
        torch.cuda.synchronize()

        zero_expert_mask = original_indices >= num_experts
        normal_expert_mask = ~zero_expert_mask
        self.assertTrue(torch.all(expert_indices >= 0).item())
        torch.testing.assert_close(
            expert_indices[normal_expert_mask],
            original_indices[normal_expert_mask],
        )
        torch.testing.assert_close(
            expert_indices[zero_expert_mask],
            torch.zeros_like(expert_indices[zero_expert_mask]),
        )
        torch.testing.assert_close(
            expert_scales[normal_expert_mask],
            original_scales[normal_expert_mask],
        )
        torch.testing.assert_close(
            expert_scales[zero_expert_mask],
            torch.zeros_like(expert_scales[zero_expert_mask]),
        )

        expected_scale = (
            original_scales * zero_expert_mask.to(original_scales.dtype)
        ).sum(dim=-1, keepdim=True)
        torch.testing.assert_close(output, hidden_states * expected_scale)

    def test_identity_with_padded_rows_and_transposed_scales(self):
        """Row padding and transposed scales must not mix up token contributions."""
        values = torch.arange(1, 1025, dtype=torch.float32, device="cuda").view(2, 512)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                hidden = values.to(dtype)[:, :256]
                indices = torch.tensor([[0, 4], [4, 5]], device="cuda")
                scales = torch.tensor(
                    [[0.75, 0.5], [0.25, 0.5]], dtype=torch.float32, device="cuda"
                ).T
                output = zero_experts_compute_triton(
                    expert_indices=indices,
                    expert_scales=scales,
                    num_experts=4,
                    zero_expert_type="identity",
                    hidden_states=hidden,
                )
                self.assertTrue(output.is_contiguous())
                torch.testing.assert_close(output[0], hidden[0] * 0.25)
                torch.testing.assert_close(output[1], hidden[1])

    def test_invalid_inputs_preserve_routes(self):
        """Invalid shapes, layouts or devices must raise before modifying routes."""
        hidden = torch.ones((1, 512), device="cuda")
        indices = torch.tensor([[4, 5]], device="cuda")
        scales = torch.tensor([[0.75, 0.25]], device="cuda")
        for case, states, ids, weights in (
            ("short block", hidden[:, :128], indices, scales),
            ("partial last block", hidden[:, :300], indices, scales),
            ("non-unit column stride", hidden[:, ::2], indices, scales),
            ("3D hidden states", hidden.unsqueeze(0), indices, scales),
            ("empty 3D hidden states", hidden.unsqueeze(0)[:0], indices, scales),
            ("3D routes", hidden, indices.unsqueeze(0), scales.unsqueeze(0)),
            ("missing routing row", hidden.expand(2, -1), indices, scales),
            ("different top-k", hidden, indices, scales[:, :1]),
            ("CPU hidden states", hidden.cpu(), indices, scales),
            ("CPU indices", hidden, indices.cpu(), scales),
            ("CPU scales", hidden, indices, scales.cpu()),
        ):
            with self.subTest(case=case):
                input_ids = ids.clone()
                input_weights = weights.clone()
                with self.assertRaises(ValueError):
                    zero_experts_compute_triton(
                        expert_indices=input_ids,
                        expert_scales=input_weights,
                        num_experts=4,
                        zero_expert_type="identity",
                        hidden_states=states,
                    )
                torch.testing.assert_close(input_ids, ids)
                torch.testing.assert_close(input_weights, weights)

    def test_unsupported_type_preserves_routes(self):
        """Unsupported expert types must raise without modifying routing inputs."""
        indices = torch.tensor([[4]], device="cuda")
        scales = torch.ones((1, 1), device="cuda")
        hidden = torch.ones((1, 256), device="cuda")
        with self.assertRaisesRegex(ValueError, "zero_expert_type"):
            zero_experts_compute_triton(
                expert_indices=indices,
                expert_scales=scales,
                num_experts=4,
                zero_expert_type="unsupported",
                hidden_states=hidden,
            )
        self.assertEqual(indices.item(), 4)
        self.assertEqual(scales.item(), 1.0)


if __name__ == "__main__":
    unittest.main()
