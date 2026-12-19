"""CPU tests: the fake implementations of the fused MoE custom ops return the
shape of the real kernels, which keep a top-k dimension with ``no_combine``."""

import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

NUM_TOKENS, HIDDEN, TOPK, EXPERTS = 8, 64, 2, 4


class TestFusedMoeFakeShapes(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # registers torch.ops.sglang.outplace_fused_experts / fused_marlin_moe
        import sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe  # noqa: F401
        import sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe  # noqa: F401

    def setUp(self):
        self.mode = FakeTensorMode()
        self.hidden_states = self.mode.from_tensor(
            torch.empty(NUM_TOKENS, HIDDEN, dtype=torch.bfloat16)
        )
        self.topk_weights = self.mode.from_tensor(torch.empty(NUM_TOKENS, TOPK))
        self.topk_ids = self.mode.from_tensor(
            torch.empty(NUM_TOKENS, TOPK, dtype=torch.int32)
        )

    def _outplace_fused_experts(self, **kwargs):
        w1 = self.mode.from_tensor(
            torch.empty(EXPERTS, 2 * HIDDEN, HIDDEN, dtype=torch.bfloat16)
        )
        w2 = self.mode.from_tensor(
            torch.empty(EXPERTS, HIDDEN, HIDDEN, dtype=torch.bfloat16)
        )
        with self.mode:
            return torch.ops.sglang.outplace_fused_experts(
                self.hidden_states, w1, w2, self.topk_weights, self.topk_ids, **kwargs
            )

    def _fused_marlin_moe(self, **kwargs):
        empty = self.mode.from_tensor(torch.empty(0))
        gating_output = self.mode.from_tensor(torch.empty(NUM_TOKENS, EXPERTS))
        with self.mode:
            return torch.ops.sglang.fused_marlin_moe(
                self.hidden_states,
                empty,
                empty,
                empty,
                empty,
                gating_output,
                self.topk_weights,
                self.topk_ids,
                **kwargs,
            )

    def test_outplace_fused_experts(self):
        self.assertEqual(self._outplace_fused_experts().shape, (NUM_TOKENS, HIDDEN))
        self.assertEqual(
            self._outplace_fused_experts(no_combine=True).shape,
            (NUM_TOKENS, TOPK, HIDDEN),
        )

    def test_fused_marlin_moe(self):
        self.assertEqual(self._fused_marlin_moe().shape, (NUM_TOKENS, HIDDEN))
        self.assertEqual(
            self._fused_marlin_moe(no_combine=True).shape,
            (NUM_TOKENS, TOPK, HIDDEN),
        )

    def test_fake_impls_take_the_real_signatures(self):
        """A fake must take the same parameters as its op, or a new argument
        breaks tracing (positional calls shift, keyword calls fail)."""
        import inspect

        from sglang.srt.layers.moe.fused_moe_triton import fused_marlin_moe as marlin
        from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe

        for real, fake in (
            (marlin.fused_marlin_moe, marlin._fake_fused_marlin_moe),
            (fused_moe.outplace_fused_experts, fused_moe._outplace_fused_experts_fake),
        ):
            with self.subTest(op=real.__name__):
                self.assertEqual(
                    list(inspect.signature(real).parameters),
                    list(inspect.signature(fake).parameters),
                )


if __name__ == "__main__":
    unittest.main()
