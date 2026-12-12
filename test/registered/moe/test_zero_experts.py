import unittest

import torch

from sglang.kernels.ops.moe.ep_moe_kernels import zero_experts_compute_triton
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")
# backend-specific: ROCm compiles the strided loads and masked tail stores with Triton's HIP backend.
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

    def test_identity_covers_partial_blocks_and_strided_inputs(self):
        """Every hidden column contributes, including the tail of a strided row."""
        values = torch.arange(1, 1025, dtype=torch.float32, device="cuda").view(2, 512)
        for hidden in (
            values[:, :128].contiguous(),
            values[:, :300],
            values[:, ::2],
            values.T.contiguous().T,
        ):
            with self.subTest(shape=hidden.shape, strides=hidden.stride()):
                indices = torch.tensor([[0, 4], [4, 5]], device="cuda")
                scales = torch.tensor([[0.75, 0.25], [0.5, 0.5]], device="cuda")
                output = zero_experts_compute_triton(
                    indices, scales, 4, "identity", hidden
                )
                torch.testing.assert_close(output[0], hidden[0] * 0.25)
                torch.testing.assert_close(output[1], hidden[1])

    def test_unsupported_type_preserves_routes(self):
        indices = torch.tensor([[4]], device="cuda")
        scales = torch.ones((1, 1), device="cuda")
        hidden = torch.ones((1, 256), device="cuda")
        with self.assertRaisesRegex(ValueError, "zero_expert_type"):
            zero_experts_compute_triton(indices, scales, 4, "unsupported", hidden)
        self.assertEqual(indices.item(), 4)
        self.assertEqual(scales.item(), 1.0)


if __name__ == "__main__":
    unittest.main()
