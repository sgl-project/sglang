"""EKA applies each FP32 routing weight inside the expert before projection."""

import unittest

import torch
import torch.nn.functional as F

from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts_impl
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestEkaExpertActivation(CustomTestCase):
    def test_weighted_swiglu(self):
        x = torch.arange(-32, 32, device="cuda", dtype=torch.bfloat16)[None] / 8
        x = torch.cat((x, -x))
        eye = torch.eye(64, device=x.device, dtype=x.dtype)
        up = torch.stack((torch.cat((eye, eye)), torch.cat((-eye, eye))))
        down = torch.stack((eye + eye.roll(1, 0), eye - eye.roll(2, 0)))
        weights = torch.tensor([[0.37, 0.63], [0.91, 0.09]], device=x.device)
        ids = torch.tensor([[0, 1], [1, 0]], device=x.device, dtype=torch.int32)
        expected = []
        for values, row_ids, probs in zip(x, ids, weights, strict=True):
            partials = []
            for expert, prob in zip(row_ids, probs, strict=True):
                gate, linear = F.linear(values, up[expert]).chunk(2)
                h = (F.silu(gate) * linear).float() * prob
                partials.append(F.linear(h.to(x.dtype), down[expert]))
            expected.append(sum(partials))
        with (
            get_context().override_server_args(enable_deterministic_inference=False),
            get_parallel().override(tp_group=None),
        ):
            actual = fused_experts_impl(
                x,
                up,
                down,
                weights,
                ids,
                activation="silu_rounded_weighted",
                filter_expert=False,
            )
        torch.testing.assert_close(actual, torch.stack(expected), atol=0, rtol=0)

    def test_six_route_reduction(self):
        """BF16 atomic additions can change the selected token across identical rows."""
        x = torch.arange(-32, 32, device="cuda", dtype=torch.bfloat16)[None] / 8
        eye = torch.eye(64, device=x.device, dtype=x.dtype)
        up = torch.cat((eye, eye)).repeat(6, 1, 1)
        down = torch.stack([eye.roll(i, 0) for i in range(6)])
        weights = torch.tensor([[0.13, 0.22, 0.36, 0.44, 0.57, 0.78]], device=x.device)
        ids = torch.arange(6, device=x.device, dtype=torch.int32)[None]
        h = F.silu(x) * x
        routes = torch.stack([h.roll(i, 1) for i in range(6)], dim=1)
        weighted = (routes.float() * weights[..., None]).to(x.dtype)
        expected = weighted.float().sum(1).to(x.dtype)

        def run(**kwargs):
            return fused_experts_impl(
                x,
                up,
                down,
                weights,
                ids,
                activation="silu_rounded_weighted",
                filter_expert=False,
                **kwargs,
            )

        with (
            get_context().override_server_args(
                enable_deterministic_inference=True,
                enable_fused_moe_sum_all_reduce=True,
            ),
            get_parallel().override(tp_group=None),
        ):
            torch.testing.assert_close(run(), expected, atol=0, rtol=0)
            torch.testing.assert_close(run(no_combine=True), routes, atol=0, rtol=0)
            torch.testing.assert_close(
                run(no_combine=True, no_combine_keep_router_weight=True),
                weighted,
                atol=0,
                rtol=0,
            )
            with self.assertRaisesRegex(ValueError, "weight the expert input"):
                run(apply_router_weight_on_input=True)


if __name__ == "__main__":
    unittest.main()
