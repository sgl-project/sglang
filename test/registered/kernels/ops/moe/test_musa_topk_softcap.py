import unittest
from typing import Optional, Tuple

import torch

from sglang.test.ci.ci_register import register_musa_ci
from sglang.test.test_utils import CustomTestCase

register_musa_ci(est_time=30, suite="nightly-test-1-gpu-musa", nightly=True)


def _reference_topk_softmax(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool = False,
    moe_softcapping: float = 0.0,
    correction_bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logits = gating_output.to(torch.float64)
    if moe_softcapping > 0.0:
        logits = moe_softcapping * torch.tanh(logits / moe_softcapping)
    if correction_bias is not None:
        logits = logits + correction_bias.to(torch.float64)
    probs = torch.softmax(logits, dim=-1)
    weights, indices = torch.topk(probs, k=topk, dim=-1, sorted=True)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights.to(torch.float32), indices.to(torch.int32)


@unittest.skipIf(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    "MUSA device not available",
)
class TestMusaTopkSoftmax(CustomTestCase):
    def test_non_power_of_two_experts_with_softcapping(self):
        from sglang.srt.hardware_backend.musa.kernels.topk import topk_softmax

        torch.manual_seed(0)
        for num_experts in (60, 144):
            for softcap in (1.0, 2.0):
                for renormalize in (False, True):
                    with self.subTest(
                        num_experts=num_experts,
                        softcap=softcap,
                        renormalize=renormalize,
                    ):
                        num_tokens = 16
                        topk = 4
                        gating = torch.randn(
                            num_tokens,
                            num_experts,
                            device="musa",
                            dtype=torch.float32,
                        )
                        topk_weights = torch.empty(
                            (num_tokens, topk), device="musa", dtype=torch.float32
                        )
                        topk_ids = torch.empty(
                            (num_tokens, topk), device="musa", dtype=torch.int32
                        )

                        topk_softmax(
                            topk_weights,
                            topk_ids,
                            gating,
                            renormalize=renormalize,
                            moe_softcapping=softcap,
                        )

                        ref_weights, ref_ids = _reference_topk_softmax(
                            gating,
                            topk=topk,
                            renormalize=renormalize,
                            moe_softcapping=softcap,
                        )
                        torch.testing.assert_close(
                            topk_weights, ref_weights, atol=1e-5, rtol=1e-5
                        )
                        self.assertTrue(torch.equal(topk_ids, ref_ids))

    def test_softcapping_before_correction_bias(self):
        from sglang.srt.hardware_backend.musa.kernels.topk import topk_softmax

        torch.manual_seed(1)
        num_tokens = 16
        num_experts = 64
        topk = 4
        softcap = 2.0
        gating = torch.randn(
            num_tokens, num_experts, device="musa", dtype=torch.float32
        )
        bias = torch.randn(num_experts, device="musa", dtype=torch.float32) * 0.5
        topk_weights = torch.empty(
            (num_tokens, topk), device="musa", dtype=torch.float32
        )
        topk_ids = torch.empty((num_tokens, topk), device="musa", dtype=torch.int32)

        topk_softmax(
            topk_weights,
            topk_ids,
            gating,
            renormalize=True,
            moe_softcapping=softcap,
            correction_bias=bias,
        )

        ref_weights, ref_ids = _reference_topk_softmax(
            gating,
            topk=topk,
            renormalize=True,
            moe_softcapping=softcap,
            correction_bias=bias,
        )
        torch.testing.assert_close(topk_weights, ref_weights, atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.equal(topk_ids, ref_ids))


if __name__ == "__main__":
    unittest.main()
