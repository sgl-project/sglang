"""Unit tests for the Triton hash_topk kernel (DeepSeek-V4 sqrtsoftplus routing)."""

import math
import unittest

import torch

from sglang.kernels.ops.moe.triton_hash_topk import hash_topk_triton
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, suite="base-a-jit-kernel-unit-test-amd")


def _reference_hash_topk_f64(
    router_logits: torch.Tensor,
    input_ids: torch.Tensor,
    tid2eid: torch.Tensor,
    num_fused_shared_experts: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, num_routed_experts = router_logits.shape
    topk_routed = tid2eid.shape[1]
    topk_fused = topk_routed + num_fused_shared_experts
    weights = torch.empty((num_tokens, topk_fused), dtype=torch.float64)
    ids = torch.empty((num_tokens, topk_fused), dtype=torch.int32)

    logits_cpu = router_logits.detach().cpu().to(torch.float64)
    input_ids_cpu = input_ids.detach().cpu().to(torch.int64)
    tid2eid_cpu = tid2eid.detach().cpu().to(torch.int32)

    for t in range(num_tokens):
        eids = tid2eid_cpu[input_ids_cpu[t]]
        ids[t, :topk_routed] = eids
        row_w = []
        for eid in eids.tolist():
            x = float(logits_cpu[t, eid].item())
            if x < -30.0:
                w = math.exp(0.5 * x)
            else:
                sp = max(x, 0.0) + math.log1p(math.exp(-abs(x)))
                w = math.sqrt(sp)
            row_w.append(w)
        denom = sum(row_w) + 1e-20
        for j, w in enumerate(row_w):
            weights[t, j] = w / denom
        for s in range(num_fused_shared_experts):
            ids[t, topk_routed + s] = num_routed_experts + s
            weights[t, topk_routed + s] = 1.0 / routed_scaling_factor

    return weights.to(torch.float32), ids


@unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm device required")
class TestTritonHashTopK(CustomTestCase):
    def test_negative_tail_mixed_and_extreme_underflow(self):
        device = torch.device("cuda")
        num_experts = 384
        topk_routed = 6
        num_shared = 1
        routed_scaling_factor = 1.5

        torch.manual_seed(0)
        router_logits = torch.randn(
            (4, num_experts), dtype=torch.float32, device=device
        )
        tid2eid = torch.arange(topk_routed, dtype=torch.int32, device=device).repeat(
            4, 1
        )
        input_ids = torch.arange(4, dtype=torch.int64, device=device)

        # Row 0: negative tail spanning -14.9, -15.0, and below fp32 log(1+exp(x)) collapse (-16.64).
        router_logits[0, :topk_routed] = torch.tensor(
            [-14.9, -15.0, -17.0, -20.0, -25.0, -30.0], device=device
        )
        # Row 1: mixed negative-tail and moderate logits.
        router_logits[1, :topk_routed] = torch.tensor(
            [-20.0, -10.0, -1.0, 0.5, 1.5, 3.0], device=device
        )
        # Row 2: full underflow below fp32 subnormal range (exp(-125) == 0 even without FTZ).
        router_logits[2, :topk_routed] = -250.0
        # Row 3: normal and large positive logits (non-regression).
        router_logits[3, :topk_routed] = torch.tensor(
            [-10.0, -2.0, 0.0, 4.0, 12.0, 25.0], device=device
        )

        got_w, got_ids = hash_topk_triton(
            router_logits=router_logits,
            input_ids=input_ids,
            tid2eid=tid2eid,
            num_fused_shared_experts=num_shared,
            routed_scaling_factor=routed_scaling_factor,
            scoring_func="sqrtsoftplus",
        )
        ref_w, ref_ids = _reference_hash_topk_f64(
            router_logits, input_ids, tid2eid, num_shared, routed_scaling_factor
        )

        self.assertTrue(torch.isfinite(got_w).all(), f"non-finite weights: {got_w}")
        self.assertTrue(torch.equal(got_ids.cpu(), ref_ids))
        # Row 0 & Row 1 & Row 3: relative accuracy including negative tail.
        torch.testing.assert_close(got_w[0].cpu(), ref_w[0], rtol=1e-5, atol=0.0)
        self.assertGreater(got_w[1, 0].item(), 0.0)
        torch.testing.assert_close(got_w[1].cpu(), ref_w[1], rtol=1e-5, atol=0.0)
        # Row 2: zero routed weights and exact shared weight, zero NaNs.
        self.assertTrue(
            torch.equal(got_w[2, :topk_routed].cpu(), torch.zeros(topk_routed))
        )
        torch.testing.assert_close(
            got_w[2, topk_routed:].cpu(), ref_w[2, topk_routed:], rtol=1e-6, atol=0.0
        )
        torch.testing.assert_close(got_w[3].cpu(), ref_w[3], rtol=1e-5, atol=0.0)


if __name__ == "__main__":
    unittest.main()
